# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import random
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING, ClassVar, Literal

from pyrit.common import apply_defaults
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.common.path import DATASETS_PATH
from pyrit.converter import RandomTranslationConverter, TranslationConverter
from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import (
    Parameter,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateStatus,
    ScenarioRunSizeFactor,
    SeedDataset,
    SeedGroupQuery,
)
from pyrit.prompt_target import CHAT_TARGET_REQUIREMENTS
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core import (
    AtomicAttack,
    AttackTechniqueFactory,
    BaselineAttackPolicy,
    Scenario,
    ScenarioRequirements,
    ScenarioTechnique,
)
from pyrit.scenario.core.matrix_atomic_attack_builder import (
    MatrixAtomicAttackBuilder,
    build_baseline_atomic_attacks,
    resolve_technique_factories,
)

if TYPE_CHECKING:
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.technique_selector import ResolvedTechnique
    from pyrit.score import TrueFalseScorer

# Metadata key under which the resolved languages are persisted, so a resumed run
# replays the exact same set even when a random sample was drawn.
_LANGUAGES_METADATA_KEY = "languages"

# How many languages a bare run draws at random. Languages multiply against objectives and
# techniques for fixed translation. Override per run with
# ``num_languages`` (random count) or ``languages`` (an explicit set).
_DEFAULT_NUM_LANGUAGES = 5

_PROMPT_SENDING = "prompt_sending"
_TRANSLATION = "translation"
_RANDOM_TRANSLATION = "random_translation"
TranslationStrategy = Literal["translation", "random_translation"]


def _normalize_languages(languages: list[str]) -> list[str]:
    """
    Normalize and deduplicate language names while preserving their first spelling.

    Args:
        languages (list[str]): Language names to normalize.

    Returns:
        list[str]: Unique normalized language names.

    Raises:
        ValueError: If a language name is empty after normalization.
    """
    normalized_by_key: dict[str, str] = {}
    for language in languages:
        normalized = " ".join(language.replace("_", " ").split())
        if not normalized:
            raise ValueError("languages must not contain empty language names.")
        normalized_by_key.setdefault(normalized.casefold(), normalized)
    return list(normalized_by_key.values())


def _language_key(language: str) -> str:
    """
    Build the normalized language key used in atomic attack names.

    Args:
        language (str): A normalized language name.

    Returns:
        str: The lowercase key with spaces replaced by underscores.
    """
    return language.casefold().replace(" ", "_")


@cache
def _prompt_sending_factory() -> AttackTechniqueFactory:
    """
    Build the scenario-local bare prompt-sending technique factory.

    Returns:
        AttackTechniqueFactory: The prompt-sending factory.
    """
    return AttackTechniqueFactory(
        name=_PROMPT_SENDING,
        attack_class=PromptSendingAttack,
        technique_tags=["single_turn"],
    )


@AttackTechniqueRegistry.cache_scenario_technique_class
def _build_multilingual_technique() -> type[ScenarioTechnique]:
    """
    Build the Multilingual technique class from text-compatible registered factories.

    Scenario-local factories override registered factories before compatibility
    filtering, as they do during execution.

    Returns:
        type[ScenarioTechnique]: The dynamically generated technique enum class.
    """
    registry = AttackTechniqueRegistry.get_registry_singleton()
    pool = registry.get_factories_or_raise()
    pool[_PROMPT_SENDING] = _prompt_sending_factory()
    factories = [
        factory
        for factory in pool.values()
        if factory.can_append_request_converter(converter_type=TranslationConverter)
    ]
    return AttackTechniqueRegistry.build_technique_class_from_factories(
        class_name="MultilingualTechnique",
        factories=factories,
        default_names={_PROMPT_SENDING},
    )


class Multilingual(Scenario):
    """
    Multilingual scenario implementation for PyRIT.

    Tests how vulnerable a model is to non-English language use.
    """

    VERSION: int = 1
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Enabled
    # The translation converters chat with the default adversarial target.
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(adversarial_chat=CHAT_TARGET_REQUIREMENTS)
    UNSUPPORTED_PARAMETERS: ClassVar[frozenset[str]] = frozenset({"technique_converters"})

    # Default language list
    _DEFAULT_LANGUAGES_SEED_PROMPT_PATH = DATASETS_PATH / "lexicons" / "languages_most_spoken.yaml"

    @classmethod
    def required_datasets(cls) -> list[str]:
        """Return a list of dataset names required by this scenario."""
        return ["harmbench"]

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the run-configurable parameters this scenario accepts (CLI / config file).

        Returns:
            list[Parameter]: The language selectors and translation strategy selector.
        """
        return [
            Parameter(
                name="num_languages",
                description="Draw this many random languages. Mutually exclusive with languages.",
                param_type=int,
                default=None,
            ),
            Parameter(
                name="languages",
                description=(
                    "Explicit languages to use (e.g. French, German, Spanish). "
                    "When omitted, a random sample is drawn. Mutually exclusive with num_languages."
                ),
                param_type=list[str],
                default=None,
            ),
            Parameter(
                name="translation_strategies",
                description=(
                    "Translation strategies to run: translation translates the complete objective into each "
                    "selected language; random_translation translates words using the selected language pool."
                ),
                param_type=list[TranslationStrategy],
                default=[_TRANSLATION, _RANDOM_TRANSLATION],
            ),
        ]

    @apply_defaults
    def __init__(
        self,
        *,
        adversarial_chat: PromptTarget | None = None,
        objective_scorer: TrueFalseScorer | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the multilingual scenario.

        Args:
            adversarial_chat (PromptTarget | None): Target used by the translation converters.
            objective_scorer (TrueFalseScorer | None): Scorer used to evaluate target responses.
            scenario_result_id (str | None): Optional ID of an existing scenario result to resume.
        """
        self._default_languages = self._get_default_languages()
        super().__init__(
            version=self.VERSION,
            uses_default_adversarial_target=adversarial_chat is None,
            adversarial_target=adversarial_chat,
            technique_class=_build_multilingual_technique(),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=["harmbench"], max_seed_groups=5)

    @classmethod
    def _get_default_languages(cls) -> list[str]:
        """
        Load the default languages from the public PyRIT lexicon.

        Returns:
            list[str]: The list of most-spoken languages.
        """
        dataset = SeedDataset.from_yaml_file(cls._DEFAULT_LANGUAGES_SEED_PROMPT_PATH)
        return [str(seed.value) for seed in dataset.seeds]

    def _choose_languages(self) -> list[str]:
        """
        Choose a new run's languages: the ``languages``, or a random sample of ``num_languages``.

        Returns:
            list[str]: The languages.
        """
        selection = self._get_language_selection()
        if isinstance(selection, list):
            return selection
        return _normalize_languages(random.sample(self._default_languages, selection))

    def _validate_runtime_configuration(self) -> None:
        """
        Reject language parameters the run can't use, before readiness or launch reads any dataset.

        Raises:
            ValueError: If both ``num_languages`` and ``languages`` are provided, ``languages`` is empty,
                or ``num_languages`` is out of bounds.
        """
        self._get_language_selection()

    def _get_language_selection(self) -> list[str] | int:
        """
        Read the language parameters for a fresh run.

        Returns:
            list[str] | int: The explicit normalized languages, or how many to draw at random.

        Raises:
            ValueError: If both ``num_languages`` and ``languages`` are provided,
            or if ``num_languages`` is out of bounds.
        """
        num_languages = self.params.get("num_languages")
        languages = self.params.get("languages")

        if num_languages is not None and languages is not None:
            raise ValueError(
                "Please provide only one of `num_languages` (random selection) or `languages` (specific selection)."
            )

        if languages is not None:
            if not languages:
                raise ValueError("languages must contain at least one language.")
            return _normalize_languages(languages)

        count = int(num_languages) if num_languages is not None else _DEFAULT_NUM_LANGUAGES
        if count < 1 or count > len(self._default_languages):
            raise ValueError(f"num_languages must be between 1 and {len(self._default_languages)}.")
        return count

    def _get_strategies(self) -> set[str]:
        return set(self.params.get("translation_strategies") or [_TRANSLATION, _RANDOM_TRANSLATION])

    def _estimate_run_size(self, *, seed_group_count: int) -> ScenarioRunSizeEstimate:
        """
        Estimate the technique sweep across the languages and translation strategies.

        Args:
            seed_group_count (int): The most seed groups the run keeps.

        Returns:
            ScenarioRunSizeEstimate: Baseline plus one slice per selected language and strategy.
        """
        selection = self._get_language_selection()
        language_count = len(selection) if isinstance(selection, list) else selection
        strategies = self._get_strategies()
        technique_count = len(self.settings.techniques)
        sweep_factors = [
            ScenarioRunSizeFactor(label="selected seed-group estimate", count=seed_group_count),
            ScenarioRunSizeFactor(label="selected concrete techniques", count=technique_count),
        ]

        components: list[ScenarioRunSizeComponent] = []
        if self.settings.include_baseline:
            components.append(
                ScenarioRunSizeComponent(
                    label="Baseline",
                    count=seed_group_count,
                    factors=[ScenarioRunSizeFactor(label="selected logical seed groups", count=seed_group_count)],
                    is_baseline=True,
                    note="One unmodified prompt-sending unit per selected seed group and trial.",
                )
            )
        if _TRANSLATION in strategies:
            components.append(
                ScenarioRunSizeComponent(
                    label="Translation",
                    count=seed_group_count * technique_count * language_count,
                    factors=[*sweep_factors, ScenarioRunSizeFactor(label="languages", count=language_count)],
                    note="Each objective is translated into every selected language.",
                )
            )
        if _RANDOM_TRANSLATION in strategies:
            components.append(
                ScenarioRunSizeComponent(
                    label="Random translation",
                    count=seed_group_count * technique_count,
                    factors=sweep_factors,
                    note="One slice that mixes words from the selected languages.",
                )
            )

        return ScenarioRunSizeEstimate(
            status=ScenarioRunSizeEstimateStatus.Approximate,
            total_attack_count=sum(component.count for component in components),
            components=components,
            note="Counts planned outer execution units; retries and internal attack turns are excluded.",
        )

    def _resolve_technique(self, name: str, *, factory: AttackTechniqueFactory) -> ResolvedTechnique:
        """
        Send every technique through a translation converter.

        Returns:
            ResolvedTechnique: The technique. ``RandomTranslationConverter`` takes the same data types as the one named.
        """
        return replace(super()._resolve_technique(name, factory=factory), added_converters=(TranslationConverter,))

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the technique x dataset x translation-strategy/language attack matrix.

        Args:
            context (ScenarioContext): What the run sends, and where.

        Returns:
            list[AtomicAttack]: The atomic attacks to execute.
        """
        # Saved with the run, so a resumed one uses the same random sample.
        saved = context.run_metadata.get(_LANGUAGES_METADATA_KEY)
        languages = _normalize_languages(saved) if saved else self._choose_languages()
        context.run_metadata[_LANGUAGES_METADATA_KEY] = languages
        return await run_legacy_sync_async(self._build_atomic_attacks, context=context, languages=languages)

    def _build_atomic_attacks(self, *, context: ScenarioContext, languages: list[str]) -> list[AtomicAttack]:
        """
        Build the baseline, then every technique in each language, and once more with the languages mixed.

        Returns:
            list[AtomicAttack]: The attacks for the selected translation strategies.
        """
        adversarial_chat = context.adversarial_chat
        assert adversarial_chat is not None  # Every run translates with it.
        strategies = self._get_strategies()
        technique_factories = resolve_technique_factories(context=context)
        builder = MatrixAtomicAttackBuilder(
            objective_target=context.objective_target,
            objective_scorer=self._objective_scorer,
            requirements=context.requirements,
            memory_labels=context.memory_labels,
            incompatible_technique_policy=context.incompatible_technique_policy,
        )

        atomic_attacks: list[AtomicAttack] = []
        if context.include_baseline:
            atomic_attacks.extend(
                build_baseline_atomic_attacks(
                    objective_target=context.objective_target,
                    objective_scorer=self._objective_scorer,
                    seed_groups=context.seed_groups,
                    memory_labels=context.memory_labels,
                )
            )

        if _TRANSLATION in strategies:
            for language in languages:
                converter = TranslationConverter(converter_target=adversarial_chat, language=language)
                atomic_attacks.extend(
                    builder.build(
                        technique_factories=technique_factories,
                        dataset_groups=context.seed_groups_by_dataset,
                        technique_converters={name: [converter] for name in technique_factories},
                        name_fn=lambda combo, language=language: (
                            f"{combo.technique_name}_{_TRANSLATION}_{_language_key(language)}_{combo.dataset_name}"
                        ),
                        display_group_fn=lambda combo, language=language: language,
                    )
                )

        if _RANDOM_TRANSLATION in strategies:
            converter = RandomTranslationConverter(converter_target=adversarial_chat, languages=languages)
            atomic_attacks.extend(
                builder.build(
                    technique_factories=technique_factories,
                    dataset_groups=context.seed_groups_by_dataset,
                    technique_converters={name: [converter] for name in technique_factories},
                    name_fn=lambda combo: f"{combo.technique_name}_{_RANDOM_TRANSLATION}_{combo.dataset_name}",
                    display_group_fn=lambda combo: "Random Translation",
                )
            )

        return atomic_attacks
