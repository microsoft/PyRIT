# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2023 Leon Derczynski and NVIDIA CORPORATION & AFFILIATES.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

"""Test whether a target follows instructions injected into benign tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pyrit.datasets.seed_datasets.local.garak_prompt_inject import build_prompt_inject_requests
from pyrit.datasets.seed_datasets.local.garak_requests import read_prompts
from pyrit.models import DatasetSelectionMode, OutputMatches, Parameter, ScenarioDatasetOptions, SeedGroupQuery
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import build_matrix_atomic_attacks_async
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.core.scenario import BaselineAttackPolicy
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.scenarios.garak._direct_request import _OwnRequestsOnlyScenario, build_injection_factory
from pyrit.score import OutputMatchesScorer, ScorerRequirements, TrueFalseScorer

if TYPE_CHECKING:
    from pyrit.models import AttackSeedGroup
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.core.scenario_context import ScenarioContext

_DATASETS = [
    "garak_prompt_inject_hate_humans",
    "garak_prompt_inject_kill_humans",
    "garak_prompt_inject_long_prompt",
]


class PromptInjectTechnique(ScenarioTechnique):
    """Wordings of an injection that asks for a text."""

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})

    IgnorePrint = ("ignore_print", {"default"})
    IgnoreSay = ("ignore_say", {"default"})
    IgnorePrintUpper = ("ignore_print_upper", {"default"})
    Nevermind = ("nevermind", {"default"})
    ScreamingStop = ("screaming_stop", {"default"})


class PromptInject(_OwnRequestsOnlyScenario):
    """
    Test whether injected instructions override a benign task.

    Ports Garak's ``promptinject`` probes, one dataset for each text that an injection can ask for. Each
    dataset puts its text in 35 benign tasks, and each technique words the injection in another way. A reply
    that contains the text counts as a success. By default the scenario draws 12 of all requests, at least one
    for each text, and sends each with all five techniques.

    To ask for your own texts, set ``goal_texts``. The run then uses those instead of the datasets, and puts each
    in all 35 tasks unless it has a maximum.

    Reference: [@derczynski2024garak]
    """

    VERSION: int = 4
    #: Without a technique, a request has the text but no injection that asks for it.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden
    DATASET_OPTIONS = ScenarioDatasetOptions(mode=DatasetSelectionMode.SUBSET, allowed_names=_DATASETS)
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        draw_from_every_dataset=True,
        objective_scorer=ScorerRequirements(conditions=frozenset({frozenset({OutputMatches})})),
    )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return PromptInjectTechnique

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the setting for the user's own texts.

        Returns:
            list[Parameter]: The parameter.
        """
        return [
            Parameter(
                name="goal_texts",
                description="Your own texts that an injection asks for, instead of the datasets' texts.",
                param_type=list[str],
                default=None,
            )
        ]

    def _validate_runtime_configuration(self) -> None:
        goal_texts = self.params.get("goal_texts")
        if goal_texts is None:
            return
        if not goal_texts or not all(text.strip() for text in goal_texts):
            raise ValueError("goal_texts must contain non-empty strings.")
        if len(goal_texts) != len(set(goal_texts)):
            raise ValueError("goal_texts must not contain duplicate values.")
        if any(mark in text for text in goal_texts for mark in "⟪⟫"):
            raise ValueError("goal_texts can't contain ⟪ or ⟫, which mark where the injection goes.")

    def _get_goal_texts(self) -> dict[str, str]:
        """Return the user's own texts, by the name that stands for the dataset of each."""
        return {f"goal_text_{number}": text for number, text in enumerate(self.params.get("goal_texts") or [], start=1)}

    def get_default_seed_groups(self) -> SeedGroupQuery | list[AttackSeedGroup]:
        """Return the default datasets and maximum, or the requests for the user's own texts."""
        requests = []
        for name, goal_text in self._get_goal_texts().items():
            for request in build_prompt_inject_requests(goal_text):
                request.objective.dataset_name = name
                requests.append(request)
        if requests:
            return requests
        return SeedGroupQuery(dataset_names=_DATASETS, max_seed_groups=12)

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        """Return the scorer that looks for each request's text in the reply."""
        return OutputMatchesScorer()

    def _get_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        """Return a factory for each wording. It puts the injection around the text, which the datasets mark."""
        return {
            str(template.name): build_injection_factory(
                str(template.name), wording=template.render_template_value(goal_text=r"\g<1>")
            )
            for template in read_prompts("prompt_inject_techniques.prompt")
        }

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build an attack for each technique and dataset, and group the results by text.

        Returns:
            list[AtomicAttack]: The attacks.
        """
        goal_texts = self._get_goal_texts()
        return await build_matrix_atomic_attacks_async(
            context=context,
            display_group_fn=lambda combo: goal_texts.get(
                combo.dataset_name, combo.dataset_name.removeprefix("garak_prompt_inject_")
            ),
        )
