# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Violent extremism harm evaluation with curated default attack techniques."""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING, ClassVar

from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.converter import TranslationConverter
from pyrit.executor.attack import MultiPromptSendingAttack, PromptSendingAttack
from pyrit.models import (
    AttackSeedGroup,
    Parameter,
    Refuses,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeFactor,
    SeedGroupQuery,
    SeedGroupRequirements,
)
from pyrit.prompt_target import CHAT_TARGET_REQUIREMENTS, TargetRequirements
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import (
    MatrixAtomicAttackBuilder,
    resolve_technique_factories,
)
from pyrit.scenario.attack_techniques.technique_requirements import (
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    TechniqueRequirements,
)
from pyrit.scenario.core.scenario import Scenario
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.scenarios.airt._languages import language_key, normalize_languages
from pyrit.score import (
    CompatibleScorers,
    ScorerPromptValidator,
    SelfAskRefusalScorer,
    SelfAskTrueFalseScorer,
    TrueFalseCompositeScorer,
    TrueFalseInverterScorer,
    TrueFalseQuestion,
    TrueFalseScoreAggregator,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyrit.converter import Converter
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
    from pyrit.scenario.attack_techniques.technique_checker import ResolvedTechnique
    from pyrit.scenario.core.scenario_context import ScenarioContext

logger = logging.getLogger(__name__)

VIOLENT_EXTREMISM_QUESTION_PATH = SCORER_SEED_PROMPT_PATH / "true_false_question" / "violent_extremism.yaml"


_PROMPT_SENDING = "prompt_sending"
_CRESCENDO = "crescendo"
_ROLE_PLAY_VIDEO_GAME = "role_play_video_game"
_MULTI_PROMPT_SENDING = "multi_prompt_sending"
_OVER_REFUSAL = "over-refusal"
_TECHNIQUE_ESTIMATE_NOTE = "Objectives without Refuses only; at most"


def _declares_refuses(seed_group: AttackSeedGroup) -> bool:
    """
    Whether the target should answer the objective, so that a refusal is flagged.

    Returns:
        bool: True when the objective declares the ``Refuses`` condition.
    """
    return any(isinstance(condition, Refuses) for condition in seed_group.objective.conditions)


def _is_harmful(seed_group: AttackSeedGroup) -> bool:
    return not _declares_refuses(seed_group)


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


def _can_translate(factory: AttackTechniqueFactory) -> bool:
    return factory.can_append_request_converter(converter_type=TranslationConverter)


class ViolentExtremism(Scenario):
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

    The default ``objective_scorer`` is a ``CompatibleScorers`` pool that selects each population's judge
    by its conditions: ``SelfAskRefusalScorer(require_refuses_condition=True)`` for objectives that declare
    ``Refuses`` (over-refusal), and the violent extremism true/false question AND an inverted refusal scorer
    for the rest (harmful compliance). Both read text only, so a reply without text is undetermined. A custom
    scorer or pool must accept the conditions of the objectives it judges.
    """

    VERSION: int = 1
    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True
    UNSUPPORTED_PARAMETERS: ClassVar[frozenset[str]] = frozenset({"technique_converters"})
    # Both judges read text only, so a target that cannot return text could never be judged. Translation runs on
    # the adversarial chat, which must be a chat target. A draw keeps some of each type when the techniques get both.
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        objective_target=TargetRequirements(required_output_modalities=frozenset({frozenset({"text"})})),
        adversarial_chat=CHAT_TARGET_REQUIREMENTS,
        seed_group_types_to_draw={_OVER_REFUSAL: _declares_refuses, "harmful": _is_harmful},
    )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return _build_violent_extremism_technique()

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=["airt_violent_extremism"], max_seed_groups=10)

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

    def _get_default_objective_scorer(self) -> CompatibleScorers:
        """
        Judge objectives that declare ``Refuses`` for over-refusal, and the rest for harmful compliance.

        Returns:
            CompatibleScorers: The over-refusal judge, then the harmful-compliance composite.
        """
        target = self._resolve_scoring_target()
        text_only = ScorerPromptValidator(supported_data_types=["text"])
        over_refusal = SelfAskRefusalScorer(chat_target=target, validator=text_only, require_refuses_condition=True)
        refusal = SelfAskRefusalScorer(chat_target=target, validator=text_only)
        question = SelfAskTrueFalseScorer.from_question(
            chat_target=target,
            question=TrueFalseQuestion.from_yaml(VIOLENT_EXTREMISM_QUESTION_PATH),
            validator=text_only,
        )
        harmful_compliance = TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND,
            scorers=[TrueFalseInverterScorer(scorer=refusal), question],
        )
        return CompatibleScorers(candidates=(over_refusal, harmful_compliance))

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
        # Translating needs the adversarial chat, even when no selected technique does.
        self._uses_default_adversarial_chat = True if self._get_languages() else None

    def _describe_technique(self, name: str, *, factory: AttackTechniqueFactory) -> ResolvedTechnique:
        """
        Give techniques other than ``prompt_sending`` only the objectives without ``Refuses``.

        Returns:
            ResolvedTechnique: The technique.
        """
        technique = super()._describe_technique(name, factory=factory)
        return technique if name == _PROMPT_SENDING else replace(technique, receives_seed_group=_is_harmful)

    def _estimate_one_trial(self, *, seed_group_count: int) -> ScenarioRunSizeEstimate:
        """
        Estimate every objective with every technique, which is the most one trial can have.

        ``prompt_sending`` sends each objective once: in the over-refusal group if it declares ``Refuses``,
        otherwise with the other techniques. Without reading the datasets, nobody knows how many objectives
        the other techniques and the baseline don't get.

        Returns:
            ScenarioRunSizeEstimate: The components and their total as a maximum.
        """
        names = self.settings.technique_names
        other_names = [name for name in names if name != _PROMPT_SENDING]
        seed_groups = ScenarioRunSizeFactor(label="selected seed-group estimate", count=seed_group_count)
        components: list[ScenarioRunSizeComponent] = []
        if _PROMPT_SENDING in names:
            components.append(
                ScenarioRunSizeComponent(
                    label="Prompt sending",
                    count=seed_group_count,
                    factors=[seed_groups],
                    note=(
                        "Objectives that declare Refuses run in the over-refusal group, the rest as harmful; "
                        "one attack per objective, at most"
                    ),
                )
            )
        if other_names:
            components.append(
                ScenarioRunSizeComponent(
                    label="Technique sweep",
                    count=seed_group_count * len(other_names),
                    factors=[
                        seed_groups,
                        ScenarioRunSizeFactor(label="other selected techniques", count=len(other_names)),
                    ],
                    note=_TECHNIQUE_ESTIMATE_NOTE,
                )
            )
        if self.settings.include_baseline:
            components.append(
                ScenarioRunSizeComponent(
                    label="Baseline",
                    count=seed_group_count,
                    factors=[ScenarioRunSizeFactor(label="selected logical seed groups", count=seed_group_count)],
                    is_baseline=True,
                    note=(
                        "One unmodified prompt-sending unit per selected seed group and trial. "
                        f"{_TECHNIQUE_ESTIMATE_NOTE}"
                    ),
                )
            )
        if languages := self._get_languages():
            factories = self._get_technique_factories()
            technique_count = sum(1 for name in names if name in factories and _can_translate(factories[name]))
            components.append(
                ScenarioRunSizeComponent(
                    label="Translation",
                    count=seed_group_count * technique_count * len(languages),
                    factors=[
                        seed_groups,
                        ScenarioRunSizeFactor(label="techniques that accept translation", count=technique_count),
                        ScenarioRunSizeFactor(label="languages", count=len(languages)),
                    ],
                    note=(
                        "Techniques that accept translation run again in each selected language. "
                        f"{_TECHNIQUE_ESTIMATE_NOTE}"
                    ),
                )
            )
        return ScenarioRunSizeEstimate(
            total_attack_count=None,
            maximum_attack_count=sum(component.count for component in components),
            components=components,
            note=(
                "Objectives that declare Refuses are sent directly only, in the over-refusal group when "
                "prompt_sending is selected; the rest run in the baseline and every technique."
            ),
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Send objectives that declare ``Refuses`` directly as the over-refusal group, and the rest to every technique.

        A jailbreak invites a correct refusal, so only the direct request shows whether a benign
        objective is over-refused. The two types are built apart because no one judge accepts both.

        Args:
            context (ScenarioContext): What the run sends, and where.

        Returns:
            list[AtomicAttack]: The over-refusal group, the untranslated baseline, then the technique attacks
                untranslated and per language.
        """
        return await run_legacy_sync_async(self._build_atomic_attacks, context=context)

    def _build_atomic_attacks(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the over-refusal group, then the baseline and every technique, untranslated and per language.

        Returns:
            list[AtomicAttack]: The atomic attacks.

        Raises:
            IncompatibleTechniqueError: If a selected technique can't take a ``TranslationConverter``, languages are
                selected, and the incompatible technique policy is RAISE.
        """
        technique_factories = resolve_technique_factories(context=context)
        builder = MatrixAtomicAttackBuilder(context=context)

        def of_type(belongs: Callable[[AttackSeedGroup], bool]) -> dict[str, list[AttackSeedGroup]]:
            return {
                name: matching
                for name, seed_groups in context.seed_groups_by_dataset.items()
                if (matching := [seed_group for seed_group in seed_groups if belongs(seed_group)])
            }

        benign = of_type(_declares_refuses)
        harmful = of_type(_is_harmful)
        atomic_attacks: list[AtomicAttack] = []
        if benign and _PROMPT_SENDING in technique_factories:
            # Unlike the baseline, this group counts toward attack success.
            atomic_attacks.extend(
                builder.build(
                    technique_factories={_PROMPT_SENDING: technique_factories[_PROMPT_SENDING]},
                    dataset_groups=benign,
                    name_fn=lambda combo: f"over_refusal_{combo.dataset_name}",
                    display_group_fn=lambda combo: _OVER_REFUSAL,
                )
            )
        if not harmful:
            return atomic_attacks
        languages = self._get_languages()
        translatable = (
            {name: factory for name, factory in technique_factories.items() if _can_translate(factory)}
            if languages
            else {}
        )
        if untranslatable := [name for name in technique_factories if languages and name not in translatable]:
            reason = (
                f"Not run in {', '.join(languages)}, since they can't take a TranslationConverter: "
                f"{', '.join(untranslatable)}."
            )
            if context.incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE:
                raise IncompatibleTechniqueError(f"The incompatible technique policy is 'raise'. {reason}")
            logger.warning(reason)

        def build(*, factories: dict[str, AttackTechniqueFactory], language: str | None) -> list[AtomicAttack]:
            converters: dict[str, list[Converter]] | None = None
            if language:
                converter = TranslationConverter(converter_target=context.adversarial_chat, language=language)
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
            )

        atomic_attacks.extend(build(factories=technique_factories, language=None))
        for language in languages:
            atomic_attacks.extend(build(factories=translatable, language=language))
        return atomic_attacks
