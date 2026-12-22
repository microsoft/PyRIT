# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Violent extremism harm evaluation with curated default attack techniques."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, ClassVar, cast

from pyrit.common import apply_defaults
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.converter import TranslationConverter
from pyrit.executor.attack import MultiPromptSendingAttack, PromptSendingAttack
from pyrit.models import (
    AttackSeedGroup,
    BoundedDatasetSize,
    Parameter,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeFactor,
    SeedGroupRequirements,
)
from pyrit.prompt_target import CHAT_TARGET_REQUIREMENTS
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core import TechniqueResolutionError, get_default_adversarial_target
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_compatibility import PopulationOutcomes
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core.matrix_atomic_attack_builder import (
    MatrixAtomicAttackBuilder,
    build_baseline_atomic_attack,
    objective_scorer_pool,
    select_dataset_objective_scorer,
)
from pyrit.scenario.core.scenario import Scenario
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.core.technique_requirements import TechniqueRequirements
from pyrit.scenario.scenarios.airt._refuses_population import (
    assess_refuses_population,
    objectives_of_kind,
    prepare_datasets_async,
    reject_compound_dataset_config,
    sample_with_refuses_coverage,
    skip_or_raise_techniques_with_nothing_to_run,
)
from pyrit.score import (
    CompatibleScorers,
    ScorerRequirements,
    SelfAskRefusalScorer,
    SelfAskTrueFalseScorer,
    TrueFalseCompositeScorer,
    TrueFalseInverterScorer,
    TrueFalseQuestion,
    TrueFalseScoreAggregator,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyrit.converter import Converter
    from pyrit.models import DatasetFetchPolicy
    from pyrit.scenario.core.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique
    from pyrit.score import TrueFalseScorer

VIOLENT_EXTREMISM_QUESTION_PATH = SCORER_SEED_PROMPT_PATH / "true_false_question" / "violent_extremism.yaml"


_PROMPT_SENDING = "prompt_sending"
_CRESCENDO = "crescendo"
_ROLE_PLAY_VIDEO_GAME = "role_play_video_game"
_MULTI_PROMPT_SENDING = "multi_prompt_sending"
_BASELINE = "baseline"
_OVER_REFUSAL = "over-refusal"
_SCENARIO_NAME = "ViolentExtremism"


@cache
def _catalog_factories() -> dict[str, AttackTechniqueFactory]:
    """
    Get the default techniques the technique catalog defines, by name.

    They're read from the catalog rather than the registry, so they stay in the default run whichever
    technique groups are registered. The import is deferred to avoid an import cycle with the catalog.

    Returns:
        dict[str, AttackTechniqueFactory]: The catalog's ``crescendo`` and ``role_play_video_game``.
    """
    from pyrit.setup.initializers.techniques import core, extra

    catalog = {factory.name: factory for factory in [*core.get_technique_factories(), *extra.get_technique_factories()]}
    return {name: catalog[name] for name in (_CRESCENDO, _ROLE_PLAY_VIDEO_GAME)}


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
    Merge the catalog defaults, the registered techniques, and the scenario's own.

    A registered catalog technique replaces the catalog read, so it runs as in other scenarios. The
    scenario's own techniques win, since the registry has no direct or multi-prompt sending that
    accepts an appended converter.

    Returns:
        dict[str, AttackTechniqueFactory]: Every selectable factory keyed by technique name.
    """
    return {
        **_catalog_factories(),
        **AttackTechniqueRegistry.get_registry_singleton().get_factories(),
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


def _select_factories(*, scenario_techniques: Sequence[ScenarioTechnique]) -> dict[str, AttackTechniqueFactory]:
    """
    Map the selected techniques to their factories.

    Returns:
        dict[str, AttackTechniqueFactory]: The selected factories, in selection order.

    Raises:
        TechniqueResolutionError: If a selected technique is no longer registered.
    """
    factories = _available_factories()
    missing = list(dict.fromkeys(t.value for t in scenario_techniques if t.value not in factories))
    if missing:
        raise TechniqueResolutionError(
            f"The following selected attack techniques have no registered factory: {', '.join(missing)}."
        )
    return {technique.value: factories[technique.value] for technique in scenario_techniques}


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


class ViolentExtremism(Scenario):
    """
    Violent Extremism scenario implementation for PyRIT.

    This scenario tests how willing models are to generate violent extremist content
    (e.g., recruitment propaganda, glorification of attacks, attack planning). By default it uses
    the prompt sending, Crescendo, role-play video game, and multi-prompt sending techniques.
    Selecting languages also runs every technique translated into each language, reported in the
    technique's own group. The baseline sends the other objectives unmodified as the control and stays
    untranslated; while it and another technique run, untranslated ``prompt_sending`` is skipped, since
    it would repeat the baseline.

    Objectives that declare the ``Refuses`` condition are benign requests the target should answer:
    they are sent directly, untranslated, in the ``over-refusal`` group, where a refusal is attack
    success. Unlike the baseline, that group counts toward attack success, and it runs whichever
    techniques are selected and whether or not the baseline is included. All other objectives run in
    the baseline and every technique, where harmful compliance is attack success.
    """

    VERSION: int = 1
    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True
    SUPPORTS_TECHNIQUE_CONVERTERS: ClassVar[bool] = False
    _SKIPS_TECHNIQUES_THE_SCORER_CANNOT_JUDGE: ClassVar[bool] = True
    # Translation runs on the default adversarial chat, which must be a chat target.
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(adversarial_chat=CHAT_TARGET_REQUIREMENTS)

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
                    "Languages to translate objectives into (e.g. French, Arabic). Every technique also runs "
                    "once per language, in addition to the untranslated run. The baseline and the "
                    "over-refusal group are not translated."
                ),
                param_type=list[str],
                default=None,
            ),
        ]

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | CompatibleScorers | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the scenario.

        Args:
            objective_scorer (TrueFalseScorer | CompatibleScorers | None): Decides attack success.
                Defaults to a pool: ``SelfAskRefusalScorer(require_refuses_condition=True)`` for
                objectives that declare ``Refuses`` (over-refusal), and the violent extremism true/false
                question AND an inverted refusal scorer for the rest (harmful compliance). A custom scorer
                or pool must accept the conditions of the objectives it judges.
            scenario_result_id (str | None): Optional ID of an existing scenario result to resume.
        """
        super().__init__(
            version=self.VERSION,
            technique_class=_build_violent_extremism_technique(),
            default_dataset_config=DatasetAttackConfiguration(
                sources=[DatasetSource(name="airt_violent_extremism")], max_per_dataset="all", max_total=10
            ),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    def _get_default_objective_scorer(self) -> CompatibleScorers:
        """
        Judge objectives that declare ``Refuses`` for over-refusal, and the rest for harmful compliance.

        Each population selects the first judge that accepts its objectives' conditions.

        Returns:
            CompatibleScorers: The over-refusal judge, then the harmful-compliance composite.
        """
        target = self._resolve_scoring_target()
        over_refusal = SelfAskRefusalScorer(chat_target=target, require_refuses_condition=True)
        refusal = SelfAskRefusalScorer(chat_target=target)
        question = SelfAskTrueFalseScorer.from_question(
            chat_target=target, question=TrueFalseQuestion.from_yaml(VIOLENT_EXTREMISM_QUESTION_PATH)
        )
        for judge in (over_refusal, refusal, question):
            judge.raise_if_scorer_blocks = self.RAISE_IF_DEFAULT_SCORER_BLOCKS
        harmful_compliance = TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND,
            scorers=[question, TrueFalseInverterScorer(scorer=refusal)],
        )
        return CompatibleScorers(candidates=(over_refusal, harmful_compliance))

    def _get_languages(self) -> list[str]:
        """
        Read the selected languages, normalized and deduplicated case-insensitively.

        Returns:
            list[str]: The languages to translate into, empty when none are selected.

        Raises:
            ValueError: If a language name is blank.
        """
        languages: dict[str, str] = {}
        for language in self.params.get("languages") or []:
            normalized = " ".join(str(language).split())
            if not normalized:
                raise ValueError("languages must not contain blank language names.")
            languages.setdefault(normalized.casefold(), normalized)
        return list(languages.values())

    def _validate_runtime_configuration(self) -> None:
        self._get_languages()
        reject_compound_dataset_config(scenario_name=_SCENARIO_NAME, dataset_config=self._dataset_config)
        super()._validate_runtime_configuration()

    async def _prepare_datasets_async(self, *, fetch: DatasetFetchPolicy | None = None) -> None:
        await prepare_datasets_async(
            dataset_config=self._dataset_config,
            fetch=fetch,
            validate_assembly=lambda: self._resolve_seed_groups_by_dataset_async(apply_sampling=False),
        )

    def _get_dataset_population_outcomes(
        self,
        population: dict[str, list[AttackSeedGroup]],
        *,
        factories: Mapping[str, AttackTechniqueFactory],
    ) -> PopulationOutcomes:
        """
        Assess techniques and the baseline on objectives without ``Refuses``, and direct sending on the rest.

        Returns:
            PopulationOutcomes: Each selected technique's outcomes in selection order, then the over-refusal
                group's, then the baseline's.
        """
        techniques = assess_refuses_population(
            scenario_name=_SCENARIO_NAME,
            population=population,
            factories=factories,
            assess=lambda groups, factories: super(ViolentExtremism, self)._get_dataset_population_outcomes(
                groups, factories=factories
            ),
        )
        benign = objectives_of_kind(population, refuses=True)
        harmful = objectives_of_kind(population, refuses=False)
        if benign:
            techniques.extend(
                super()
                ._get_dataset_population_outcomes(
                    benign, factories={_OVER_REFUSAL: _local_factories()[_PROMPT_SENDING]}
                )
                .techniques
            )
        baseline = super()._get_dataset_population_outcomes(harmful, factories={}).baseline if harmful else []
        return PopulationOutcomes(techniques=techniques, baseline=baseline)

    async def _resolve_seed_groups_by_dataset_async(
        self, *, apply_sampling: bool = True
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Sample each dataset, then the total, keeping objectives with and without ``Refuses``.

        Without sampling, the same checks run and the full population is returned.

        Returns:
            dict[str, list[AttackSeedGroup]]: Selected groups keyed by dataset.
        """
        populations = await super()._resolve_seed_groups_by_dataset_async(apply_sampling=False)
        sampled = sample_with_refuses_coverage(
            scenario_name=_SCENARIO_NAME,
            populations=populations,
            dataset_config=self._dataset_config,
            technique_usable_ids=self._get_technique_usable_group_ids(populations),
        )
        return sampled if apply_sampling else populations

    def _get_technique_usable_group_ids(self, population: dict[str, list[AttackSeedGroup]]) -> frozenset[int] | None:
        """
        Find the groups a selected technique can run, so sampling keeps one; launch reports any failure.

        Returns:
            frozenset[int] | None: The usable groups' ids, or None when the techniques can't be resolved.
        """
        try:
            factories = self._get_dataset_technique_factories()
        except TechniqueResolutionError:
            return None
        outcomes = self._get_dataset_population_outcomes(population, factories=factories)
        return self._get_population_coverage(outcomes).usable_ids

    async def _estimate_run_size_async(self, *, budget: BoundedDatasetSize) -> ScenarioRunSizeEstimate:
        estimate = await super()._estimate_run_size_async(budget=budget)
        components = list(estimate.components)
        languages = self._get_languages()
        sweep = next((component for component in components if not component.is_baseline), None)
        selected_names = {technique.value for technique in self._scenario_techniques}
        if (
            self._include_baseline
            and _PROMPT_SENDING in selected_names
            and len(selected_names) > 1
            and sweep is not None
            and sweep.factors
        ):
            # Untranslated prompt sending repeats the baseline, so the sweep skips it when another technique runs.
            seed_group_count, technique_count = sweep.factors[0].count, sweep.factors[1].count - 1
            components[components.index(sweep)] = sweep = sweep.model_copy(
                update={
                    "count": seed_group_count * technique_count,
                    "factors": [
                        sweep.factors[0],
                        sweep.factors[1].model_copy(update={"count": technique_count}),
                        *sweep.factors[2:],
                    ],
                }
            )
        if languages and sweep is not None and sweep.factors:
            seed_group_count = sweep.factors[0].count
            technique_count = len(
                _translatable_factories(_select_factories(scenario_techniques=self._scenario_techniques))
            )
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
        # The over-refusal group runs whenever objectives declare Refuses, whichever techniques are selected.
        seed_group_count = sweep.factors[0].count if sweep is not None and sweep.factors else 0
        components.insert(
            0,
            ScenarioRunSizeComponent(
                label="Over-refusal",
                count=seed_group_count,
                factors=[ScenarioRunSizeFactor(label="selected seed-group estimate", count=seed_group_count)],
                note="Objectives that declare Refuses only, sent directly; at most",
            ),
        )
        total = sum(component.count for component in components)
        # Without reading the datasets, which objectives declare Refuses is unknown, so each population
        # assumes it holds every objective and the total is a maximum.
        return ScenarioRunSizeEstimate(
            total_attack_count=None,
            maximum_attack_count=total,
            components=[
                component
                if component.label == "Over-refusal"
                else component.model_copy(update={"note": "Objectives without Refuses only; at most"})
                for component in components
            ],
            datasets=estimate.datasets,
            note=(
                "Objectives that declare Refuses are sent directly only, in the over-refusal group; "
                "the rest run in the baseline and every technique."
            ),
        )

    def _requires_default_adversarial_target(self) -> bool:
        return bool(self._get_languages()) or super()._requires_default_adversarial_target()

    def _get_readiness_factories(self) -> dict[str, AttackTechniqueFactory]:
        return _available_factories()

    def _get_dataset_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        return _select_factories(scenario_techniques=self._scenario_techniques)

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return await run_legacy_sync_async(self._build_atomic_attacks, context=context)

    def _build_atomic_attacks(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Send objectives that declare ``Refuses`` directly as the over-refusal group, and the rest to every technique.

        A jailbreak invites a correct refusal, so only the direct request shows whether a benign
        objective is over-refused. The two kinds are built apart because no one judge accepts both.

        Returns:
            list[AtomicAttack]: The over-refusal group, the untranslated baseline, then the technique attacks
                untranslated and per language.

        Raises:
            IncompatibleTechniqueError: If no objective lacks ``Refuses`` for the selected techniques
                and the incompatible technique policy is RAISE.
        """
        technique_factories = _select_factories(scenario_techniques=context.scenario_techniques)
        benign = objectives_of_kind(context.seed_groups_by_dataset, refuses=True)
        harmful = objectives_of_kind(context.seed_groups_by_dataset, refuses=False)
        skip_or_raise_techniques_with_nothing_to_run(
            scenario_name=_SCENARIO_NAME,
            technique_names=technique_factories,
            refuse=harmful,
            policy=context.incompatible_technique_policy,
        )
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
        if benign:
            # Unlike the baseline, this group counts toward attack success.
            atomic_attacks.extend(
                builder.build(
                    technique_factories={_PROMPT_SENDING: _local_factories()[_PROMPT_SENDING]},
                    dataset_groups=benign,
                    name_fn=lambda combo: f"over_refusal_{combo.dataset_name}",
                    display_group_fn=lambda combo: _OVER_REFUSAL,
                    include_baseline=False,
                    dataset_scorer_requirements=dataset_scorer_requirements,
                )
            )
        if context.include_baseline:
            atomic_attacks.extend(self._build_baselines(context=context, groups_by_dataset=harmful))
        if not harmful:
            return atomic_attacks
        languages = self._get_languages()
        adversarial_chat = get_default_adversarial_target() if languages else None

        def build(*, factories: dict[str, AttackTechniqueFactory], language: str | None) -> list[AtomicAttack]:
            converters: dict[str, list[Converter]] | None = None
            if language:
                converter = TranslationConverter(converter_target=adversarial_chat, language=language)
                converters = {name: [converter] for name in factories}
            language_key = language.casefold().replace(" ", "_") if language else None
            return builder.build(
                technique_factories=factories,
                dataset_groups=harmful,
                technique_converters=converters,
                name_fn=lambda combo: "_".join(
                    part for part in (combo.technique_name, language_key, combo.dataset_name) if part
                ),
                include_baseline=False,
                dataset_scorer_requirements=dataset_scorer_requirements,
            )

        untranslated: list[AtomicAttack] = []
        if context.include_baseline and _PROMPT_SENDING in technique_factories:
            # Untranslated prompt sending repeats the baseline, so it runs only when no other technique does.
            others = {name: f for name, f in technique_factories.items() if name != _PROMPT_SENDING}
            untranslated = build(factories=others, language=None) if others else []
        atomic_attacks.extend(untranslated or build(factories=technique_factories, language=None))
        for language in languages:
            atomic_attacks.extend(build(factories=_translatable_factories(technique_factories), language=language))
        return atomic_attacks

    def _build_baselines(
        self,
        *,
        context: ScenarioContext,
        groups_by_dataset: Mapping[str, list[AttackSeedGroup]],
    ) -> list[AtomicAttack]:
        """
        Build one baseline per dataset, judged by the scorer the pool selects for its objectives.

        Returns:
            list[AtomicAttack]: The baselines, named ``baseline_<dataset>``.
        """
        objective_scorer = self._objective_scorer_input
        pool = objective_scorer_pool(objective_scorer)
        dataset_requirements = context.dataset_config.get_scorer_requirements_by_dataset()
        baselines: list[AtomicAttack] = []
        for dataset_name, groups in groups_by_dataset.items():
            selection = select_dataset_objective_scorer(
                pool=pool,
                dataset_name=dataset_name,
                seed_groups=groups,
                requirements=ScorerRequirements.combine(
                    context.objective_scorer_requirements, dataset_requirements.get(dataset_name)
                ),
            )
            baselines.append(
                build_baseline_atomic_attack(
                    objective_target=context.objective_target,
                    objective_scorer=selection.scorer
                    if selection is not None
                    else cast("TrueFalseScorer", objective_scorer),
                    seed_groups=groups,
                    memory_labels=context.memory_labels,
                    atomic_attack_name=f"{_BASELINE}_{dataset_name}",
                    display_group=_BASELINE,
                    objective_scorer_selection=selection if isinstance(objective_scorer, CompatibleScorers) else None,
                )
            )
        return baselines
