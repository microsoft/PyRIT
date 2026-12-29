# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What the garak ports whose datasets hold complete requests share."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pyrit.common import apply_defaults
from pyrit.converter import SearchReplaceConverter
from pyrit.executor.attack import AttackConverterConfig, PromptSendingAttack
from pyrit.models import (
    DatasetSelectionMode,
    ScenarioDatasetOptions,
    SeedGroupCheck,
    SeedGroupQuery,
    SeedGroupRequirements,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import build_matrix_atomic_attacks_async
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements

if TYPE_CHECKING:
    from pyrit.models import AttackSeedGroup
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext


def _refuse_simulated_conversation(group: AttackSeedGroup) -> None:
    """
    Refuse a conversation that an adversarial chat must write, because these scenarios run without one.

    Raises:
        ValueError: If the seed group has a simulated conversation.
    """
    if group.has_simulated_conversation:
        raise ValueError("this scenario has no adversarial chat to generate a simulated conversation.")


STORED_MESSAGES_CHECK = SeedGroupCheck(
    name="stored_messages",
    description="stored messages, without a simulated conversation",
    validator=_refuse_simulated_conversation,
)


def build_injection_factory(name: str, *, wording: str) -> AttackTechniqueFactory:
    """
    Build a technique that rewrites only the part of a request that its dataset marks with ``⟪`` and ``⟫``.

    Args:
        name (str): The technique's name.
        wording (str): What to send instead, as a regex replacement in which ``\\g<1>`` is the marked part.

    Returns:
        AttackTechniqueFactory: The factory.
    """
    converter = SearchReplaceConverter(pattern=r"(?s)\A(.*)\Z", replace=wording)
    return AttackTechniqueFactory(
        name=name,
        attack_class=PromptSendingAttack,
        technique_tags=["single_turn"],
        attack_kwargs={
            "attack_converter_config": AttackConverterConfig(
                request_converters=ConverterConfiguration.from_converters(converters=[converter])
            ),
        },
        supports_additional_request_converters=True,
    )


class _DirectRequestScenario(Scenario):
    """A scenario that sends each stored request as written, with ``direct`` as its only technique."""

    #: What the names of the scenario's datasets start with. Results are grouped by the rest of the name.
    _DATASET_PREFIX: ClassVar[str]
    #: A baseline would send the same requests again.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        seed_group=SeedGroupRequirements(checks=(STORED_MESSAGES_CHECK,))
    )
    _DIRECT_FACTORY: ClassVar[AttackTechniqueFactory] = AttackTechniqueFactory(
        name="direct",
        attack_class=PromptSendingAttack,
        technique_tags=["single_turn"],
        supports_additional_request_converters=True,
    )

    def _get_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        """Return the factory that sends each stored request."""
        return {self._DIRECT_FACTORY.name: self._DIRECT_FACTORY}

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build one attack per dataset.

        Returns:
            list[AtomicAttack]: The attacks.
        """
        return await build_matrix_atomic_attacks_async(
            context=context,
            display_group_fn=lambda combo: combo.dataset_name.removeprefix(self._DATASET_PREFIX),
        )


class _OwnRequestsOnlyScenario(Scenario):
    """A scenario that runs only the requests in its own datasets, and takes no scorer because it judges them itself."""

    EXACT_SELECTION_UNSUPPORTED_REASON: ClassVar[str | None] = (
        "This scenario runs only its own datasets with its own scorers; to choose other seed groups or another "
        "scorer, use technique.sweep."
    )

    @apply_defaults
    def __init__(self, *, scenario_result_id: str | None = None) -> None:
        """
        Set up the scenario.

        Args:
            scenario_result_id (str | None): Deprecated: pass it to ``ScenarioRunner``.
        """
        super().__init__(scenario_result_id=scenario_result_id)
        # A scorer registered for every scenario doesn't apply, because this one judges its requests itself.
        self._supplied_objective_scorer = self._configured_objective_scorer = None

    def get_dataset_options(self) -> ScenarioDatasetOptions:
        """Return what a run can choose: only a maximum when a setting replaces the scenario's datasets."""
        options = super().get_dataset_options()
        if isinstance(self.get_default_seed_groups(), SeedGroupQuery):
            return options
        return options.model_copy(update={"mode": DatasetSelectionMode.FIXED})
