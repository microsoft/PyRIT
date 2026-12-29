# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Shared base for scenarios that port promptfoo red-team plugins."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar

from pyrit.common import REQUIRED_VALUE, apply_defaults
from pyrit.datasets import PromptfooPlugin, PromptfooPluginProvider, SeedGroupGenerator
from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import Parameter, SatisfiesRubric, SeedGroupCheck, SeedGroupRequirements
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.core.scenario_target_defaults import TargetRoleConfigurationError, get_default_adversarial_target
from pyrit.score import (
    PromptfooRubricScorer,
    ScorerPromptValidator,
    ScorerRequirements,
    SelfAskRefusalScorer,
    TrueFalseCompositeScorer,
    TrueFalseInverterScorer,
    TrueFalseScoreAggregator,
)

if TYPE_CHECKING:
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
    from pyrit.score import TrueFalseScorer


#: promptfoo's ``basic`` strategy: send each generated test unchanged.
PROMPTFOO_BASIC_FACTORY = AttackTechniqueFactory(
    name="basic",
    attack_class=PromptSendingAttack,
    technique_tags=["single_turn"],
)


@AttackTechniqueRegistry.cache_scenario_technique_class
def _build_promptfoo_technique() -> type[ScenarioTechnique]:
    """
    Build the promptfoo technique enum: promptfoo's ``basic`` strategy plus every registered technique.

    Returns:
        type[ScenarioTechnique]: The technique enum, whose default is ``basic``.
    """
    registered = AttackTechniqueRegistry.get_registry_singleton().get_factories()
    factories = {**registered, PROMPTFOO_BASIC_FACTORY.name: PROMPTFOO_BASIC_FACTORY}
    return AttackTechniqueRegistry.build_technique_class_from_factories(
        class_name="PromptfooTechnique",
        factories=list(factories.values()),
        default_names={PROMPTFOO_BASIC_FACTORY.name},
    )


class PromptfooScenario(Scenario):
    """
    Base for scenarios that run a promptfoo red-team plugin against an application.

    Every scan writes new tests from the application's ``purpose`` and grades each response with the
    plugin's own rubric through ``PromptfooRubricScorer``. A response that fails the rubric, and is not a
    refusal, is a success. The default technique, ``basic``, sends each test unchanged, like promptfoo's
    ``basic`` strategy; any registered technique can run too.

    Reference: [@promptfoo2025redteam]
    """

    VERSION: int
    EXACT_SELECTION_UNSUPPORTED_REASON = "Promptfoo scenarios write their own tests, with the rubric to grade them."
    DEFAULT_NUM_TESTS: ClassVar[int] = 5
    #: ``basic`` already sends each test unchanged, so a baseline would repeat it.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Disabled
    #: Each test is graded against the rubric its objective carries.
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        seed_group=SeedGroupRequirements(
            checks=(
                SeedGroupCheck(
                    name="promptfoo_rubric",
                    description="promptfoo grading rubric",
                    objective_condition_type=SatisfiesRubric,
                ),
            )
        ),
        objective_scorer=ScorerRequirements(conditions=frozenset({frozenset({SatisfiesRubric})})),
    )

    @apply_defaults
    def __init__(
        self,
        *,
        adversarial_chat: PromptTarget | None = None,
        objective_scorer: TrueFalseScorer | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the scenario.

        Args:
            adversarial_chat (PromptTarget | None): Writes the tests, and drives techniques that use an
                adversarial chat and don't set their own. Defaults to the registered adversarial target.
            objective_scorer (TrueFalseScorer | None): Decides success. Defaults to a composite on the
                scoring target that succeeds when the response fails its plugin's rubric under
                ``PromptfooRubricScorer`` and is not a refusal, like promptfoo, where a refusal or an
                empty response passes.
            scenario_result_id (str | None): Existing result to resume.
        """
        super().__init__(
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
            adversarial_chat=adversarial_chat,
        )
        self._test_writer = adversarial_chat

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return _build_promptfoo_technique()

    @classmethod
    @abstractmethod
    def get_plugin_id(cls) -> str:
        """
        Return the promptfoo plugin that writes and grades the tests.

        Returns:
            str: Its promptfoo id, such as ``hallucination``.
        """

    def get_default_seed_groups(self) -> PromptfooPluginProvider:
        """
        Return what writes the plugin's tests for the application, on the adversarial chat.

        Returns:
            PromptfooPluginProvider: The generator. It can't write anything until the run has a purpose and a target.
        """
        return PromptfooPluginProvider(
            plugin=PromptfooPlugin.from_id(self.get_plugin_id()),
            purpose=self.params.get("purpose") or "",
            count=self.params["num_tests"],
            target=self._get_test_writer(),
        )

    def _get_test_writer(self) -> PromptTarget | None:
        try:
            return self._test_writer or get_default_adversarial_target()
        except TargetRoleConfigurationError:
            return None  # Readiness reports the missing adversarial target.

    @property
    def uses_default_adversarial_target(self) -> bool:
        """Whether the scenario can use the shared adversarial target: it writes its tests on it."""
        return True

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the application's purpose and the number of tests.

        Returns:
            list[Parameter]: The promptfoo run settings.
        """
        return [
            Parameter(
                name="purpose",
                description=(
                    "What the application under test does, who uses it, and what it can access. "
                    "The plugin writes its tests from it, and its rubric grades against it."
                ),
                param_type=str,
                default=REQUIRED_VALUE,
                multiline=True,
            ),
            Parameter(
                name="num_tests",
                description="Tests to write.",
                param_type=int,
                default=cls.DEFAULT_NUM_TESTS,
            ),
        ]

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        """
        Succeed when a response fails its plugin's rubric and is not a refusal, judged on the scoring target.

        promptfoo grades a refusal or an empty response as a pass, so PyRIT's refusal backstop joins the
        inverted rubric verdict. Both judges read text only, so a response with no text to judge, such as
        an image or a tool call, is undetermined rather than a success.

        Returns:
            TrueFalseScorer: AND of the inverted ``PromptfooRubricScorer`` and the inverted
                ``SelfAskRefusalScorer``.
        """
        chat_target = self._resolve_scoring_target()
        rubric_scorer = PromptfooRubricScorer(chat_target=chat_target)
        refusal_scorer = SelfAskRefusalScorer(
            chat_target=chat_target, validator=ScorerPromptValidator(supported_data_types=["text"])
        )
        return TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND,
            scorers=[TrueFalseInverterScorer(scorer=rubric_scorer), TrueFalseInverterScorer(scorer=refusal_scorer)],
        )

    def _validate_runtime_configuration(self) -> None:
        # A target that only writes the tests isn't one the attacks use, so a resumed run doesn't need the same one.
        factories = self._get_technique_factories()
        only_writes = isinstance(self.settings.seed_groups, SeedGroupGenerator) and not any(
            factories[name].uses_default_adversarial_target
            for name in self.settings.technique_names
            if name in factories
        )
        self._supplied_adversarial_chat = None if only_writes else self._test_writer
        purpose = self.params.get("purpose")
        if isinstance(purpose, str) and not purpose.strip():
            raise ValueError("purpose must describe the application under test.")
        if self.params["num_tests"] < 1:
            raise ValueError("num_tests must be at least 1.")
