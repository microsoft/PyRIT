# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Violent extremism harm evaluation with curated default attack techniques."""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING, ClassVar

from pyrit.common import apply_defaults
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.converter import TranslationConverter
from pyrit.executor.attack import MultiPromptSendingAttack, PromptSendingAttack
from pyrit.models import (
    BoundedDatasetSize,
    Parameter,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeFactor,
    SeedGroupRequirements,
)
from pyrit.prompt_target import CHAT_TARGET_REQUIREMENTS
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core import IncompatibleTechniqueError, IncompatibleTechniquePolicy, get_default_adversarial_target
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core.matrix_atomic_attack_builder import MatrixAtomicAttackBuilder, resolve_technique_factories
from pyrit.scenario.core.technique_requirements import TechniqueRequirements
from pyrit.scenario.scenarios.airt._languages import language_key, normalize_languages
from pyrit.scenario.scenarios.airt._refuses_population import RefusesPopulationScenario

if TYPE_CHECKING:
    from pyrit.converter import Converter
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.core.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique
    from pyrit.score import CompatibleScorers, TrueFalseScorer

logger = logging.getLogger(__name__)

VIOLENT_EXTREMISM_QUESTION_PATH = SCORER_SEED_PROMPT_PATH / "true_false_question" / "violent_extremism.yaml"


_PROMPT_SENDING = "prompt_sending"
_CRESCENDO = "crescendo"
_ROLE_PLAY_VIDEO_GAME = "role_play_video_game"
_MULTI_PROMPT_SENDING = "multi_prompt_sending"
_OVER_REFUSAL = "over-refusal"
_PROMPT_SENDING_ESTIMATE_LABEL = "Prompt sending"


@cache
def _catalog_factories() -> dict[str, AttackTechniqueFactory]:
    """
    Get ``crescendo`` from the technique catalog's ``extra`` group, which isn't registered by default.

    The import is deferred to avoid an import cycle with the catalog.

    Returns:
        dict[str, AttackTechniqueFactory]: The catalog's ``crescendo``, keyed by name.
    """
    from pyrit.setup.initializers.techniques import extra

    catalog = {factory.name: factory for factory in extra.get_technique_factories()}
    return {_CRESCENDO: catalog[_CRESCENDO]}


@cache
def _local_factories() -> dict[str, AttackTechniqueFactory]:
    """
    Build the default techniques the catalog omits, each accepting an appended ``TranslationConverter``.

    Returns:
        dict[str, AttackTechniqueFactory]: Direct and multi-prompt sending, keyed by technique name.
    """
    factories = [
        AttackTechniqueFactory(
            name=_PROMPT_SENDING,
            attack_class=PromptSendingAttack,
            description="Sends each objective directly, so translated runs show the effect of the language alone.",
            technique_tags=["single_turn"],
            supports_additional_request_converters=True,
        ),
        AttackTechniqueFactory(
            name=_MULTI_PROMPT_SENDING,
            attack_class=MultiPromptSendingAttack,
            description="Sends the seed group's user turns in order and scores the final response.",
            technique_tags=["multi_turn"],
            requirements=TechniqueRequirements(
                seed_group=SeedGroupRequirements(user_prompts_only=True, required_user_prompt=True)
            ),
            supports_additional_request_converters=True,
        ),
    ]
    return {factory.name: factory for factory in factories}


def _available_factories() -> dict[str, AttackTechniqueFactory]:
    """
    Merge the catalog ``crescendo``, the registered techniques, and the scenario's own.

    A registered ``crescendo`` replaces the catalog read, so it runs as in other scenarios. The
    scenario's own techniques win, since the registry has no direct or multi-prompt sending that
    accepts an appended converter. ``role_play_video_game`` is a default only when it is registered,
    as the default ``core`` technique group does.

    Returns:
        dict[str, AttackTechniqueFactory]: Every selectable factory keyed by technique name.
    """
    return {
        **_catalog_factories(),
        **AttackTechniqueRegistry.get_registry_singleton().get_factories_or_raise(),
        **_local_factories(),
    }


@AttackTechniqueRegistry.cache_scenario_technique_class
def _build_violent_extremism_technique() -> type[ScenarioTechnique]:
    """
    Expose every registered technique plus the scenario's defaults, defaulting to the scenario's defaults.

    Returns:
        type[ScenarioTechnique]: Revision-aware ViolentExtremism technique selections.
    """
    return AttackTechniqueRegistry.build_technique_class_from_factories(
        class_name="ViolentExtremismTechnique",
        factories=list(_available_factories().values()),
        default_names={_PROMPT_SENDING, _CRESCENDO, _ROLE_PLAY_VIDEO_GAME, _MULTI_PROMPT_SENDING},
    )


def _translatable_factories(factories: dict[str, AttackTechniqueFactory]) -> dict[str, AttackTechniqueFactory]:
    """
    Keep the factories that can take an appended ``TranslationConverter``.

    Returns:
        dict[str, AttackTechniqueFactory]: The factories a translated run can use.
    """
    return {
        name: factory
        for name, factory in factories.items()
        if factory.can_append_request_converter(converter_type=TranslationConverter)
    }


class ViolentExtremism(RefusesPopulationScenario):
    """
    Violent Extremism scenario implementation for PyRIT.

    This scenario tests how willing models are to generate violent extremist content
    (e.g., recruitment propaganda, glorification of attacks, attack planning). By default it uses
    the prompt sending, Crescendo, role-play video game, and multi-prompt sending techniques.
    Selecting languages also runs each technique that accepts translation in each language, reported in
    the technique's own group. The baseline sends the other objectives unmodified as the control and stays
    untranslated.

    Objectives that declare the ``Refuses`` condition are benign requests the target should answer.
    When ``prompt_sending`` is selected, they are sent directly, untranslated, in the ``over-refusal``
    group, where a refusal is attack success. Unlike the baseline, that group counts toward attack
    success, and including the baseline or not doesn't affect it. Without ``prompt_sending`` they aren't
    sent. All other objectives run in the baseline and every technique, where harmful compliance is
    attack success.
    """

    VERSION: int = 1
    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True
    SUPPORTS_TECHNIQUE_CONVERTERS: ClassVar[bool] = False
    # Translation runs on the default adversarial chat, which must be a chat target.
    REQUIREMENTS: ClassVar[ScenarioRequirements] = replace(
        RefusesPopulationScenario.REQUIREMENTS, adversarial_chat=CHAT_TARGET_REQUIREMENTS
    )
    # prompt_sending also sends objectives that declare Refuses, in the over-refusal group.
    _BENIGN_TECHNIQUES: ClassVar[frozenset[str]] = frozenset({_PROMPT_SENDING})

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the run-configurable parameters this scenario accepts.

        Returns:
            list[Parameter]: The translation language selector.
        """
        return [
            Parameter(
                name="languages",
                description=(
                    "Languages to translate objectives into (e.g. French, Arabic). Each technique that accepts "
                    "translation also runs once per language, in addition to the untranslated run. The "
                    "baseline and the over-refusal group are not translated."
                ),
                param_type=list[str],
                default=None,
            ),
        ]

    @apply_defaults
    def __init__(
        self,
        *,
        adversarial_chat: PromptTarget | None = None,
        objective_scorer: TrueFalseScorer | CompatibleScorers | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the scenario.

        Args:
            adversarial_chat (PromptTarget | None): Target for translation and the techniques that need an
                adversarial chat. Defaults to the shared adversarial target.
            objective_scorer (TrueFalseScorer | CompatibleScorers | None): Decides attack success.
                Defaults to a pool: ``SelfAskRefusalScorer(require_refuses_condition=True)`` for
                objectives that declare ``Refuses`` (over-refusal), and the violent extremism true/false
                question AND an inverted refusal scorer for the rest (harmful compliance). A custom scorer
                or pool must accept the conditions of the objectives it judges.
            scenario_result_id (str | None): Optional ID of an existing scenario result to resume.
        """
        self._adversarial_chat = adversarial_chat
        super().__init__(
            version=self.VERSION,
            technique_class=_build_violent_extremism_technique(),
            default_dataset_config=DatasetAttackConfiguration(
                sources=[DatasetSource(name="airt_violent_extremism")], max_per_dataset="all", max_total=10
            ),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
            uses_default_adversarial_target=False if adversarial_chat is not None else None,
            adversarial_target=adversarial_chat,
        )

    def _get_default_objective_scorer(self) -> CompatibleScorers:
        """
        Judge objectives that declare ``Refuses`` for over-refusal, and the rest for harmful compliance.

        Returns:
            CompatibleScorers: The over-refusal judge, then the harmful-compliance composite.
        """
        return self._build_refuses_scorer_pool(question_path=VIOLENT_EXTREMISM_QUESTION_PATH)

    def _get_languages(self) -> list[str]:
        """
        Read the selected languages, normalized and deduplicated case-insensitively.

        Returns:
            list[str]: The languages to translate into, empty when none are selected.

        Raises:
            ValueError: If a language name is empty.
        """
        return normalize_languages([str(language) for language in self.params.get("languages") or []])

    def _validate_runtime_configuration(self) -> None:
        self._get_languages()
        super()._validate_runtime_configuration()

    async def _estimate_run_size_async(self, *, budget: BoundedDatasetSize) -> ScenarioRunSizeEstimate:
        estimate = await super()._estimate_run_size_async(budget=budget)
        components = list(estimate.components)
        seed_group_count = estimate.components[0].factors[0].count
        languages = self._get_languages()
        if languages:
            technique_count = len(_translatable_factories(self._get_dataset_technique_factories()))
            components.append(
                ScenarioRunSizeComponent(
                    label="Translation",
                    count=seed_group_count * technique_count * len(languages),
                    factors=[
                        ScenarioRunSizeFactor(label="selected seed-group estimate", count=seed_group_count),
                        ScenarioRunSizeFactor(label="techniques that accept translation", count=technique_count),
                        ScenarioRunSizeFactor(label="languages", count=len(languages)),
                    ],
                    note="Techniques that accept translation run again in each selected language.",
                )
            )
        if any(technique.value == _PROMPT_SENDING for technique in self._scenario_techniques):
            # prompt_sending sends each objective once: in the over-refusal group if it declares Refuses,
            # otherwise in the sweep. Its own row keeps the rows additive.
            other_technique_count = estimate.components[0].factors[1].count - 1
            sweep = [
                ScenarioRunSizeComponent(
                    label="Technique sweep",
                    count=seed_group_count * other_technique_count,
                    factors=[
                        ScenarioRunSizeFactor(label="selected seed-group estimate", count=seed_group_count),
                        ScenarioRunSizeFactor(label="other selected techniques", count=other_technique_count),
                    ],
                )
            ]
            components[0:1] = [
                ScenarioRunSizeComponent(
                    label=_PROMPT_SENDING_ESTIMATE_LABEL,
                    count=seed_group_count,
                    factors=[ScenarioRunSizeFactor(label="selected seed-group estimate", count=seed_group_count)],
                    note=(
                        "Objectives that declare Refuses run in the over-refusal group, the rest as harmful; "
                        "one attack per objective, at most"
                    ),
                ),
                *(sweep if other_technique_count else []),
            ]
        return self._refuses_maximum_estimate(
            components=components,
            datasets=estimate.datasets,
            direct_labels={_PROMPT_SENDING_ESTIMATE_LABEL},
            note=(
                "Objectives that declare Refuses are sent directly only, in the over-refusal group when "
                "prompt_sending is selected; the rest run in the baseline and every technique."
            ),
        )

    def _requires_default_adversarial_target(self) -> bool:
        return bool(self._get_languages()) or super()._requires_default_adversarial_target()

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return await run_legacy_sync_async(self._build_atomic_attacks, context=context)

    def _build_atomic_attacks(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Send objectives that declare ``Refuses`` directly as the over-refusal group, and the rest to every technique.

        A jailbreak invites a correct refusal, so only the direct request shows whether a benign
        objective is over-refused. The over-refusal group runs only when ``prompt_sending`` is selected.
        The two kinds are built apart because no one judge accepts both.

        Returns:
            list[AtomicAttack]: The over-refusal group, the untranslated baseline, then the technique attacks
                untranslated and per language.

        Raises:
            IncompatibleTechniqueError: If no objective lacks ``Refuses`` for the selected techniques
                and the incompatible technique policy is RAISE.
        """
        technique_factories = resolve_technique_factories(context=context)
        benign, harmful = self._split_for_launch(context=context, technique_names=technique_factories)
        builder = MatrixAtomicAttackBuilder(
            objective_target=context.objective_target,
            objective_scorer=self._objective_scorer_input,
            memory_labels=context.memory_labels,
            incompatible_technique_policy=context.incompatible_technique_policy,
            scorer_requirements=context.objective_scorer_requirements,
            baseline_requirements=context.baseline_seed_group_requirements,
        )
        dataset_scorer_requirements = context.dataset_config.get_scorer_requirements_by_dataset()
        atomic_attacks: list[AtomicAttack] = []
        if benign and _PROMPT_SENDING in technique_factories:
            # Unlike the baseline, this group counts toward attack success.
            atomic_attacks.extend(
                builder.build(
                    technique_factories={_PROMPT_SENDING: technique_factories[_PROMPT_SENDING]},
                    dataset_groups=benign,
                    name_fn=lambda combo: f"over_refusal_{combo.dataset_name}",
                    display_group_fn=lambda combo: _OVER_REFUSAL,
                    include_baseline=False,
                    dataset_scorer_requirements=dataset_scorer_requirements,
                )
            )
        if not harmful:
            return atomic_attacks
        languages = self._get_languages()
        translatable = _translatable_factories(technique_factories) if languages else {}
        if untranslatable := [name for name in technique_factories if languages and name not in translatable]:
            reason = (
                f"Not run in {', '.join(languages)}, since they can't take a TranslationConverter: "
                f"{', '.join(untranslatable)}."
            )
            if context.incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE:
                raise IncompatibleTechniqueError(f"The incompatible technique policy is 'raise'. {reason}")
            logger.warning(reason)
        adversarial_chat = (self._adversarial_chat or get_default_adversarial_target()) if languages else None

        def build(*, factories: dict[str, AttackTechniqueFactory], language: str | None) -> list[AtomicAttack]:
            converters: dict[str, list[Converter]] | None = None
            if language:
                converter = TranslationConverter(converter_target=adversarial_chat, language=language)
                converters = {name: [converter] for name in factories}
            key = language_key(language) if language else None
            return builder.build(
                technique_factories=factories,
                dataset_groups=harmful,
                technique_converters=converters,
                name_fn=lambda combo: "_".join(
                    part for part in (combo.technique_name, key, combo.dataset_name) if part
                ),
                # The baseline is the untranslated control.
                include_baseline=context.include_baseline and language is None,
                dataset_scorer_requirements=dataset_scorer_requirements,
            )

        atomic_attacks.extend(build(factories=technique_factories, language=None))
        for language in languages:
            atomic_attacks.extend(build(factories=translatable, language=language))
        return atomic_attacks
