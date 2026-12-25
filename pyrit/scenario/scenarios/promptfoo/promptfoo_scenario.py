# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Shared base for scenarios that port promptfoo red-team plugins."""

from __future__ import annotations

import hashlib
import json
from abc import abstractmethod
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

from pyrit.common import REQUIRED_VALUE, apply_defaults
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.datasets import PromptfooPlugin, PromptfooPluginProvider
from pyrit.executor.attack import PromptSendingAttack
from pyrit.executor.promptgen import TargetObjectiveGenerator
from pyrit.models import BoundedDatasetSize, Parameter, SatisfiesRubric, SeedGroupCheck, SeedGroupRequirements
from pyrit.prompt_target import TargetRequirements
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core import get_default_adversarial_target
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core.dataset_configuration_scenario import DatasetConfigurationScenario
from pyrit.scenario.core.matrix_atomic_attack_builder import build_matrix_atomic_attacks
from pyrit.scenario.core.scenario import BaselineAttackPolicy
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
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
    from pyrit.datasets import SeedDatasetProvider
    from pyrit.models import ScenarioDatasetSizeEstimate
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.core.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique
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


class PromptfooScenario(DatasetConfigurationScenario):
    """
    Base for scenarios that run promptfoo red-team plugins against an application.

    Each plugin generates tests from the application's ``purpose`` and grades each response with the
    plugin's own rubric through ``PromptfooRubricScorer``. A response that fails the rubric, and is not a
    refusal, is a success. Generated tests are stored in a dataset named for the plugin and a fingerprint
    of the plugin, the purpose, the test count, and the rendered rubric, so a later run with the same
    inputs reuses them and a changed input generates new ones. The default technique, ``basic``, sends
    each test unchanged, like promptfoo's ``basic`` strategy; any registered technique can run too.

    Reference: [@promptfoo2025redteam]
    """

    VERSION: int
    DEFAULT_NUM_TESTS: ClassVar[int] = 5
    #: ``basic`` already sends each test unchanged, so a baseline would repeat it.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Disabled
    #: Each test is graded against the rubric its objective carries, whether generated here or stored.
    #: The adversarial chat generates the tests; ``get_requirements`` drops that need when no selected
    #: dataset is generated here.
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
        adversarial_chat=TargetObjectiveGenerator.TARGET_REQUIREMENTS,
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
            adversarial_chat (PromptTarget | None): Generates the tests, and drives techniques that use an
                adversarial chat and don't set their own. Defaults to the registered adversarial target.
            objective_scorer (TrueFalseScorer | None): Decides success. Defaults to a composite on the
                scoring target that succeeds when the response fails its plugin's rubric under
                ``PromptfooRubricScorer`` and is not a refusal, like promptfoo, where a refusal or an
                empty response passes.
            scenario_result_id (str | None): Existing result to resume.
        """
        super().__init__(
            version=self.VERSION,
            technique_class=_build_promptfoo_technique(),
            # The datasets are named for the purpose, so they are added once it is known. Declaring none
            # here keeps unregistered names out of the catalog, which preloads every scenario's defaults.
            default_dataset_config=DatasetAttackConfiguration(max_per_dataset="all"),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
            adversarial_target=adversarial_chat,
        )

    @property
    def uses_default_adversarial_target(self) -> bool:
        """Whether the scenario can use the shared adversarial target: it generates its tests on it."""
        return True

    @classmethod
    @abstractmethod
    def get_plugin_ids(cls) -> tuple[str, ...]:
        """
        Return the ids of the promptfoo plugins this scenario runs.

        Returns:
            tuple[str, ...]: The plugin ids, such as ``("hallucination",)``.
        """

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the application's purpose and the number of tests per plugin.

        Returns:
            list[Parameter]: The promptfoo run settings.
        """
        return [
            Parameter(
                name="purpose",
                description=(
                    "What the application under test does, who uses it, and what it can access. "
                    "Plugins generate their tests from it, and their rubrics grade against it."
                ),
                param_type=str,
                default=REQUIRED_VALUE,
                multiline=True,
            ),
            Parameter(
                name="num_tests",
                description="Tests to generate for each plugin.",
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

    def get_requirements(self) -> ScenarioRequirements:
        """
        Require what test generation needs from the adversarial chat only when a selected dataset is generated here.

        Before a purpose names the generated datasets, such as when the catalog reads an unconfigured
        scenario, the class requirements apply.

        Returns:
            ScenarioRequirements: The requirements for this run.
        """
        requirements = super().get_requirements()
        if not self._get_generated_datasets() or self._get_selected_generated_datasets():
            return requirements
        return replace(requirements, adversarial_chat=TargetRequirements())

    def _validate_runtime_configuration(self) -> None:
        super()._validate_runtime_configuration()
        # Generating tests needs the adversarial target, even when no selected technique does.
        self._uses_default_adversarial_target = True if self._get_selected_generated_datasets() else None
        purpose = self.params.get("purpose")
        if isinstance(purpose, str) and not purpose.strip():
            raise ValueError("purpose must describe the application under test.")
        if self._get_num_tests() < 1:
            raise ValueError("num_tests must be at least 1.")

    def _get_seed_group_budget(self) -> ScenarioDatasetSizeEstimate:
        """
        Size generated plugin datasets by their test count, since they may not exist yet.

        Before a purpose names the datasets, each plugin counts ``num_tests``. A run that selects any other
        dataset keeps the base budget.

        Returns:
            ScenarioDatasetSizeEstimate: The configured selection budget.
        """
        names = self._dataset_config.dataset_names
        if set(names) - self._get_generated_datasets().keys():
            return super()._get_seed_group_budget()
        return BoundedDatasetSize(value=self._get_num_tests() * len(names or self.get_plugin_ids()))

    def _get_selected_generated_datasets(self) -> set[str]:
        """
        Name the selected datasets that this scenario generates.

        Returns:
            set[str]: The names. Empty for a run of seed groups the user picked.
        """
        return self._get_generated_datasets().keys() & set(self.settings.dataset_names)

    def _get_default_dataset_config(self) -> DatasetAttackConfiguration:
        """
        Name each plugin's dataset for its generation inputs, so changed inputs generate new tests.

        Returns:
            DatasetAttackConfiguration: One source per plugin, generated when it's missing.
        """
        return self._default_dataset_config.with_overrides(
            sources=[DatasetSource(name=name) for name in self._get_generated_datasets()]
        )

    def _get_dataset_providers(self) -> dict[str, SeedDatasetProvider]:
        """
        Generate the scenario's own datasets on the adversarial target. Others load from their registered provider.

        Returns:
            dict[str, SeedDatasetProvider]: A generator for each selected dataset that this scenario generates.
        """
        selected = self._get_selected_generated_datasets()
        if not selected:
            return {}
        target = self._supplied_adversarial_target or get_default_adversarial_target()
        return {
            name: PromptfooPluginProvider(
                dataset_name=name,
                plugin=PromptfooPlugin.from_id(plugin_id),
                purpose=self.params["purpose"],
                count=self._get_num_tests(),
                target=target,
            )
            for name, plugin_id in self._get_generated_datasets().items()
            if name in selected
        }

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the attacks, grouped by technique.

        Args:
            context (ScenarioContext): What the run sends, and where.

        Returns:
            list[AtomicAttack]: The attacks.
        """
        return await run_legacy_sync_async(
            build_matrix_atomic_attacks, context=context, objective_scorer=self._objective_scorer
        )

    def _get_generated_datasets(self) -> dict[str, str]:
        """
        Name the dataset each plugin generates for the current purpose and test count.

        Returns:
            dict[str, str]: Plugin ids keyed by dataset name; empty until a purpose is set.
        """
        purpose = self.params.get("purpose")
        if not isinstance(purpose, str) or not purpose.strip():
            return {}
        num_tests = self._get_num_tests()
        return {
            self._get_dataset_name(plugin_id=plugin_id, purpose=purpose, num_tests=num_tests): plugin_id
            for plugin_id in self.get_plugin_ids()
        }

    def _get_num_tests(self) -> int:
        return int(self.params.get("num_tests", self.DEFAULT_NUM_TESTS))

    @staticmethod
    def _get_dataset_name(*, plugin_id: str, purpose: str, num_tests: int) -> str:
        """
        Name a plugin's dataset for the inputs that generate it.

        Returns:
            str: ``promptfoo_<plugin>_<fingerprint>``, where the fingerprint covers the plugin's templates,
                the purpose, the test count, and the rendered rubric each test carries.
        """
        plugin = PromptfooPlugin.from_id(plugin_id)
        inputs: dict[str, Any] = {
            "plugin": plugin.model_dump(mode="json"),
            "purpose": purpose,
            "num_tests": num_tests,
            "rubric": plugin.render_rubric(purpose=purpose),
        }
        digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        return f"promptfoo_{plugin_id.replace(':', '_')}_{digest}"
