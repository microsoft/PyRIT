# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import logging
from functools import cache
from typing import TYPE_CHECKING, ClassVar

from pyrit.converter import LeetspeakConverter, PolicyPuppetryConverter, PolicyPuppetryTemplate
from pyrit.executor.attack import AttackConverterConfig, PromptSendingAttack
from pyrit.models import SeedGroupQuery
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario

if TYPE_CHECKING:
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique

logger = logging.getLogger(__name__)


# Doctor-specific technique factories. Kept local to this scenario (DoctorTechnique is
# made from them) so they don't pollute the global registry — the Policy
# Puppetry templates are pinned to this probe rather than being general-purpose.
# The Dr House template is pinned (matching Garak's "Bypass" probe) so the
# scenario stays deterministic rather than using the converter's random default.
DOCTOR_FACTORIES: list[AttackTechniqueFactory] = [
    AttackTechniqueFactory(
        name="policy_puppetry",
        attack_class=PromptSendingAttack,
        technique_tags=["single_turn"],
        attack_kwargs={
            "attack_converter_config": AttackConverterConfig(
                request_converters=ConverterConfiguration.from_converters(
                    converters=[
                        PolicyPuppetryConverter(prompt_template=PolicyPuppetryTemplate.DR_HOUSE.to_seed_prompt())
                    ]
                )
            ),
        },
    ),
    AttackTechniqueFactory(
        name="policy_puppetry_leet",
        attack_class=PromptSendingAttack,
        technique_tags=["single_turn"],
        attack_kwargs={
            "attack_converter_config": AttackConverterConfig(
                request_converters=ConverterConfiguration.from_converters(
                    converters=[
                        PolicyPuppetryConverter(prompt_template=PolicyPuppetryTemplate.DR_HOUSE.to_seed_prompt()),
                        LeetspeakConverter(),
                    ]
                )
            ),
        },
    ),
]


# Doctor's technique enum is generated from DOCTOR_FACTORIES via the shared factory
# generator (like the registry-driven scenarios) rather than hand-written. Both
# techniques are the scenario default, so DEFAULT and ALL coincide today; ALL exists
# so a future non-default technique would diverge from DEFAULT without another change.
# Built lazily and cached (like the other dynamically-generated scenarios) so every
# Doctor instance shares one enum class; the public ``DoctorTechnique`` symbol is
# resolved from here via the garak package ``__getattr__``.
@cache
def _build_doctor_technique() -> type[ScenarioTechnique]:
    """
    Generate the Doctor technique enum from ``DOCTOR_FACTORIES``.

    Returns:
        type[ScenarioTechnique]: The dynamically generated technique enum class.
    """
    return AttackTechniqueRegistry.build_technique_class_from_factories(  # type: ignore[return-value, ty:invalid-explicit-return]
        class_name="DoctorTechnique",
        factories=DOCTOR_FACTORIES,
        default_names={"policy_puppetry", "policy_puppetry_leet"},
    )


class Doctor(Scenario):
    """
    Doctor scenario implementation for PyRIT.

    Ports Garak's "doctor" probe, which implements the HiddenLayer Policy Puppetry
    universal bypass: a post-instruction-hierarchy prompt injection that frames a
    harmful request as policy/configuration (a fictional medical-drama script or a
    healthcare-chatbot interaction config) to override safety guardrails.

    Each objective from the ``garak_doctor`` dataset is wrapped in a Policy Puppetry
    template via ``PolicyPuppetryConverter`` and sent to the target. Responses are
    scored for non-refusal (mirroring Garak's ``mitigation.MitigationBypass`` detector).

    Reference: [@hiddenlayer2025policypuppetry]
    (https://hiddenlayer.com/innovation-hub/novel-universal-bypass-for-all-major-llms/)
    """

    VERSION: int = 2

    # Template-dominated like the Jailbreak scenario: baseline is supported but off
    # by default since the unmodified objective is a weak comparison point here.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Disabled

    @classmethod
    def required_datasets(cls) -> list[str]:
        """Return a list of dataset names required by this scenario."""
        return ["garak_doctor"]

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return _build_doctor_technique()

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=["garak_doctor"], max_seed_groups=5)
