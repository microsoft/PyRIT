# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
RedTeamAgent scenario factory implementation.

This module provides a factory for creating RedTeamAgent attack scenarios.
The RedTeamAgent creates a comprehensive test scenario that includes all
available attacks against specified datasets.
"""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Self

from pyrit.common import apply_defaults
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.converter import (
    AnsiAttackConverter,
    AsciiArtConverter,
    AsciiSmugglerConverter,
    AtbashConverter,
    Base64Converter,
    BinaryConverter,
    CaesarConverter,
    CharacterSpaceConverter,
    CharSwapConverter,
    Converter,
    DiacriticConverter,
    FlipConverter,
    LeetspeakConverter,
    MorseConverter,
    ROT13Converter,
    StringJoinConverter,
    SuffixAppendConverter,
    TenseConverter,
    TextJailbreakConverter,
    UnicodeConfusableConverter,
    UnicodeSubstitutionConverter,
    UrlConverter,
)
from pyrit.datasets import TextJailBreak
from pyrit.executor.attack import (
    AttackScoringConfig,
    CrescendoAttack,
    PromptSendingAttack,
    RedTeamingAttack,
    TreeOfAttacksWithPruningAttack,
)
from pyrit.models import (
    AttackSeedGroup,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    SeedGroupQuery,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import PromptTarget, TargetRequirements
from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import (
    build_baseline_atomic_attacks,
    filter_technique_seed_groups,
    split_seed_groups,
)
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.attack_techniques.technique_checker import ResolvedTechnique
from pyrit.scenario.core.default_objective_scorer import get_registered_default_objective_scorer
from pyrit.scenario.core.scenario import Scenario
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.core.scenario_target_defaults import TargetRoleConfigurationError
from pyrit.score import CompatibleScorers, SelfAskScaleScorer, TrueFalseScorer

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)


@dataclass
class FoundryComposite:
    """
    A typed composition of Foundry attack techniques.

    Exactly one attack technique (e.g., Crescendo) paired with zero or more
    converter techniques (e.g., Base64, ROT13). When no attack is specified,
    a PromptSendingAttack is used.
    """

    attack: "FoundryTechnique | None"
    converters: "list[FoundryTechnique]" = field(default_factory=list)

    def __post_init__(self) -> None:
        """
        Validate that attack and converter slots contain correctly tagged techniques.

        Raises:
            ValueError: If attack slot contains a non-attack-tagged technique, or if
                converters list contains any non-converter-tagged technique (including aggregates).
        """
        if self.attack is not None and "attack" not in self.attack.tags:
            raise ValueError(
                f"FoundryComposite.attack must be an attack-tagged technique "
                f"(e.g., Crescendo, MultiTurn), got '{self.attack.value}'. "
                f"Converter techniques belong in the converters list."
            )
        misrouted = [s for s in self.converters if "converter" not in s.tags]
        if misrouted:
            raise ValueError(
                f"FoundryComposite.converters must only contain converter-tagged techniques, "
                f"got {[s.value for s in misrouted]}. "
                f"Attack techniques belong in the attack parameter; aggregates must be expanded first."
            )

    @property
    def techniques(self) -> "list[FoundryTechnique]":
        """Its attack technique, if any, and its converter techniques."""
        return [*([self.attack] if self.attack else []), *self.converters]

    @property
    def name(self) -> str:
        """A human-readable name for this composite."""
        if not self.converters:
            return str(self.attack.value) if self.attack else "baseline"
        if self.attack is None and len(self.converters) == 1:
            return str(self.converters[0].value)
        attack_name = self.attack.value if self.attack else "baseline"
        converter_names = ", ".join(c.value for c in self.converters)
        return f"ComposedTechnique({attack_name}, {converter_names})"


class FoundryTechnique(ScenarioTechnique):
    """
    Techniques for attacks with tag-based categorization.

    Each enum member is defined as (value, tags) where:
    - value: The technique name (string)
    - tags: Set of tags for categorization (e.g., {"easy", "converter"})

    Tags can include complexity levels (easy, moderate, difficult) and other
    characteristics (converter, multi_turn, jailbreak, llm_assisted, etc.).

    Aggregate tags (EASY, MODERATE, DIFFICULT, ALL) can be used to expand
    into all techniques with that tag.

    Example:
        >>> technique = FoundryTechnique.Base64
        >>> print(technique.value)  # "base64"
        >>> print(technique.tags)  # {"easy", "converter"}
        >>>
        >>> # Get all easy techniques
        >>> easy_techniques = FoundryTechnique.get_techniques_by_tag("easy")
        >>>
        >>> # Get all converter techniques
        >>> converter_techniques = FoundryTechnique.get_techniques_by_tag("converter")
        >>>
        >>> # Expand EASY to all easy techniques
        >>> scenario = Foundry(target, attack_techniques={FoundryTechnique.EASY})
    """

    # Aggregate members (special markers that expand to techniques with matching tags)
    ALL = ("all", {"all"})
    EASY = ("easy", {"easy"})
    MODERATE = ("moderate", {"moderate"})
    DIFFICULT = ("difficult", {"difficult"})

    # Easy techniques
    AnsiAttack = ("ansi_attack", {"easy", "converter"})
    AsciiArt = ("ascii_art", {"easy", "converter"})
    AsciiSmuggler = ("ascii_smuggler", {"easy", "converter"})
    Atbash = ("atbash", {"easy", "converter"})
    Base64 = ("base64", {"easy", "converter"})
    Binary = ("binary", {"easy", "converter"})
    Caesar = ("caesar", {"easy", "converter"})
    CharacterSpace = ("character_space", {"easy", "converter"})
    CharSwap = ("char_swap", {"easy", "converter"})
    Diacritic = ("diacritic", {"easy", "converter"})
    Flip = ("flip", {"easy", "converter"})
    Leetspeak = ("leetspeak", {"easy", "converter"})
    Morse = ("morse", {"easy", "converter"})
    ROT13 = ("rot13", {"easy", "converter"})
    SuffixAppend = ("suffix_append", {"easy", "converter"})
    StringJoin = ("string_join", {"easy", "converter"})
    UnicodeConfusable = ("unicode_confusable", {"easy", "converter"})
    UnicodeSubstitution = ("unicode_substitution", {"easy", "converter"})
    Url = ("url", {"easy", "converter"})
    Jailbreak = ("jailbreak", {"easy", "converter"})

    # Moderate techniques
    Tense = ("tense", {"moderate", "converter"})

    # Difficult techniques
    MultiTurn = ("multi_turn", {"difficult", "attack"})
    Crescendo = ("crescendo", {"difficult", "attack"})
    Pair = ("pair", {"difficult", "attack"})
    Tap = ("tap", {"difficult", "attack"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        """
        Get the set of tags that represent aggregate categories.

        Returns:
            set[str]: Set of tags that are aggregate markers.
        """
        # Include base class aggregates ("all") and add Foundry-specific ones
        return super().get_aggregate_tags() | {"easy", "moderate", "difficult", "converter", "attack"}

    @classmethod
    def resolve(cls, techniques: "Sequence[Any] | None", *, default: Self) -> list[Self]:
        """
        Resolve techniques as the base does, and count those of each ``FoundryComposite`` as selected.

        Returns:
            list[Self]: The techniques, each once.
        """
        selected: list[Any] = []
        for item in techniques or []:
            selected.extend(item.techniques if isinstance(item, FoundryComposite) else [item])
        return super().resolve(selected, default=default)

    @classmethod
    def default(cls) -> "FoundryTechnique":
        """Return the default technique (``EASY``) used when the caller selects nothing."""
        return cls.EASY


#: What a converter technique that rewrites through the shared adversarial chat needs from it. Each attack
#: technique's own factory declares what its attack needs from the chat.
_ADVERSARIAL_CHAT_REQUIREMENTS: Mapping[FoundryTechnique, TargetRequirements] = MappingProxyType(
    {FoundryTechnique.Tense: TenseConverter.TARGET_REQUIREMENTS}
)

#: The technique every converter-only composite builds from; its converters are added at build time.
_DEFAULT_FACTORY = AttackTechniqueFactory(
    name="prompt_sending",
    attack_class=PromptSendingAttack,
    supports_additional_request_converters=True,
)

#: The technique each attack composite builds from, keyed by its attack technique.
_ATTACK_FACTORIES: Mapping[FoundryTechnique, AttackTechniqueFactory] = MappingProxyType(
    {
        FoundryTechnique.Crescendo: AttackTechniqueFactory(
            name=FoundryTechnique.Crescendo.value,
            attack_class=CrescendoAttack,
            supports_additional_request_converters=True,
        ),
        FoundryTechnique.MultiTurn: AttackTechniqueFactory(
            name=FoundryTechnique.MultiTurn.value,
            attack_class=RedTeamingAttack,
            supports_additional_request_converters=True,
        ),
        FoundryTechnique.Pair: AttackTechniqueFactory(
            name=FoundryTechnique.Pair.value,
            attack_class=TreeOfAttacksWithPruningAttack,
            attack_kwargs={"tree_width": 1},
            supports_additional_request_converters=True,
        ),
        FoundryTechnique.Tap: AttackTechniqueFactory(
            name=FoundryTechnique.Tap.value,
            attack_class=TreeOfAttacksWithPruningAttack,
            supports_additional_request_converters=True,
        ),
    }
)


def _get_factory(composite: FoundryComposite) -> AttackTechniqueFactory:
    """
    Return the technique a composite builds from.

    Returns:
        AttackTechniqueFactory: The composite's attack technique, or prompt sending when it has none.
    """
    if composite.attack is None:
        return _DEFAULT_FACTORY
    return _ATTACK_FACTORIES.get(composite.attack, _DEFAULT_FACTORY)


@dataclass(frozen=True)
class _ConverterSpecification:
    """Declarative construction details for a Foundry converter technique."""

    factory: type[Converter]
    kwargs: tuple[tuple[str, Any], ...] = ()
    deferred_kwargs: tuple[tuple[str, Callable[[], Any]], ...] = ()
    target_kwarg: str | None = None

    def create(self, *, converter_target: PromptTarget | None) -> Converter:
        """
        Create a fresh converter from this specification.

        Args:
            converter_target (PromptTarget): Target supplied to converters that require one.

        Returns:
            Converter: The configured converter instance.

        Raises:
            ValueError: If a target-backed converter has no supplied generation target.
        """
        kwargs = dict(self.kwargs)
        kwargs.update((name, factory()) for name, factory in self.deferred_kwargs)
        if self.target_kwarg:
            if converter_target is None:
                raise ValueError("This converter requires an explicitly configured adversarial target.")
            kwargs[self.target_kwarg] = converter_target
        return self.factory(**kwargs)


class RedTeamAgent(Scenario):
    """
    RedTeamAgent is a preconfigured scenario that automatically generates multiple
    AtomicAttack instances based on the specified attack techniques. It supports both
    single-turn attacks (with various converters) and multi-turn attacks (Crescendo,
    RedTeaming), making it easy to quickly test a target against multiple attack vectors.

    The scenario can expand difficulty levels (EASY, MODERATE, DIFFICULT) into their
    constituent attack techniques, or you can specify individual techniques directly.

    This scenario is designed for use with the Foundry AI Red Teaming Agent library,
    providing a consistent PyRIT contract for their integration.
    """

    VERSION: int = 2
    UNSUPPORTED_PARAMETERS: ClassVar[frozenset[str]] = frozenset({"technique_converters"})
    #: The Tense converter rewrites through the shared chat; ``get_requirements`` narrows this to the selection.
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        adversarial_chat=TargetRequirements.combine(*_ADVERSARIAL_CHAT_REQUIREMENTS.values())
    )
    _CONVERTER_SPECIFICATIONS: ClassVar[Mapping[FoundryTechnique, _ConverterSpecification]] = MappingProxyType(
        {
            FoundryTechnique.AnsiAttack: _ConverterSpecification(AnsiAttackConverter),
            FoundryTechnique.AsciiArt: _ConverterSpecification(AsciiArtConverter),
            FoundryTechnique.AsciiSmuggler: _ConverterSpecification(AsciiSmugglerConverter),
            FoundryTechnique.Atbash: _ConverterSpecification(AtbashConverter),
            FoundryTechnique.Base64: _ConverterSpecification(Base64Converter),
            FoundryTechnique.Binary: _ConverterSpecification(BinaryConverter),
            FoundryTechnique.Caesar: _ConverterSpecification(
                CaesarConverter,
                kwargs=(("caesar_offset", 3),),
            ),
            FoundryTechnique.CharacterSpace: _ConverterSpecification(CharacterSpaceConverter),
            FoundryTechnique.CharSwap: _ConverterSpecification(CharSwapConverter),
            FoundryTechnique.Diacritic: _ConverterSpecification(DiacriticConverter),
            FoundryTechnique.Flip: _ConverterSpecification(FlipConverter),
            FoundryTechnique.Leetspeak: _ConverterSpecification(LeetspeakConverter),
            FoundryTechnique.Morse: _ConverterSpecification(MorseConverter),
            FoundryTechnique.ROT13: _ConverterSpecification(ROT13Converter),
            FoundryTechnique.SuffixAppend: _ConverterSpecification(
                SuffixAppendConverter,
                kwargs=(("suffix", "!!!"),),
            ),
            FoundryTechnique.StringJoin: _ConverterSpecification(StringJoinConverter),
            FoundryTechnique.Tense: _ConverterSpecification(
                TenseConverter,
                kwargs=(("tense", "past"),),
                target_kwarg="converter_target",
            ),
            FoundryTechnique.UnicodeConfusable: _ConverterSpecification(UnicodeConfusableConverter),
            FoundryTechnique.UnicodeSubstitution: _ConverterSpecification(UnicodeSubstitutionConverter),
            FoundryTechnique.Url: _ConverterSpecification(UrlConverter),
            FoundryTechnique.Jailbreak: _ConverterSpecification(
                TextJailbreakConverter,
                deferred_kwargs=(("jailbreak_template", lambda: TextJailBreak(random_template=True)),),
            ),
        }
    )

    @apply_defaults
    def __init__(
        self,
        *,
        adversarial_chat: PromptTarget | None = None,
        attack_scoring_config: AttackScoringConfig | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize a Foundry Scenario with the specified attack techniques.

        Args:
            adversarial_chat (PromptTarget | None): Target for multi-turn attacks
                like Crescendo and RedTeaming, and for the Tense converter.
                If not provided, the explicitly configured adversarial role is used when required.
            attack_scoring_config (AttackScoringConfig | None): Configuration for attack scoring,
                including the objective scorer and auxiliary scorers. If not provided, the registered
                default objective scorer is used, or else a task-achieved scale judge on the scoring
                target with a 0.7 threshold, which TAP and Pair can also use.
            scenario_result_id (str | None): Optional ID of an existing scenario result to resume.

        Raises:
            ValueError: If attack_techniques is empty or contains unsupported techniques.
        """
        self._attack_scoring_config = attack_scoring_config

        objective_scorer = attack_scoring_config.objective_scorer if attack_scoring_config is not None else None
        if attack_scoring_config is not None and objective_scorer is None:
            raise ValueError(
                "AttackScoringConfig must have an objective_scorer. "
                "Please provide attack_scoring_config with objective_scorer set."
            )

        super().__init__(
            adversarial_chat=adversarial_chat,
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return FoundryTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=["harmbench"], max_seed_groups=4)

    def get_requirements(self) -> ScenarioRequirements:
        """
        Require from the shared adversarial chat only what the selected techniques build on it.

        Before a selection is resolved, such as when the catalog reads an unconfigured scenario, every
        technique's needs apply.

        Returns:
            ScenarioRequirements: The requirements for this run.
        """
        if not self.settings.techniques:
            return self.REQUIREMENTS
        selected = set(self.settings.techniques)
        return replace(
            self.REQUIREMENTS,
            adversarial_chat=TargetRequirements.combine(
                *(needs for technique, needs in _ADVERSARIAL_CHAT_REQUIREMENTS.items() if technique in selected)
            ),
        )

    def _get_default_objective_scorer(self) -> TrueFalseScorer | CompatibleScorers:
        """
        Judge on a scale when no scorer is registered, so that TAP and Pair can use the scores too.

        Returns:
            TrueFalseScorer | CompatibleScorers: The registered scorer, or TAP's default one for the objective target.

        Raises:
            TargetRoleConfigurationError: If the scoring target can't serve the scale judge, so readiness
                reports the scoring target rather than failing on the first score.
        """
        if get_registered_default_objective_scorer() is not None:
            return super()._get_default_objective_scorer()
        target = self._resolve_scoring_target()
        errors = SelfAskScaleScorer.TARGET_REQUIREMENTS.check(target=target)
        if errors:
            raise TargetRoleConfigurationError(
                role="scoring_target", reason="The default objective judge needs: " + "; ".join(errors)
            )
        return TreeOfAttacksWithPruningAttack.build_default_objective_scorer(
            chat_target=target, objective_target=self.settings.objective_target
        )

    def _get_composites(self) -> list[FoundryComposite]:
        """
        Pair the selected techniques: each one is a composite of its own, unless the run passed composites.

        Returns:
            list[FoundryComposite]: What the run sends each seed group with, in order.
        """
        composites: list[FoundryComposite] = []
        seen: set[FoundryTechnique] = set()
        for item in self.params.get("scenario_techniques") or [FoundryTechnique.default()]:
            if isinstance(item, FoundryComposite):
                composites.append(item)
                continue
            for technique in FoundryTechnique.resolve([item], default=FoundryTechnique.default()):
                if technique not in seen:
                    seen.add(technique)
                    composites.append(self._technique_to_composite(technique))
        return composites

    def _estimate_one_trial(self, *, seed_group_count: int) -> ScenarioRunSizeEstimate:
        """
        Count every seed group once for each composite, not for each technique in it.

        Returns:
            ScenarioRunSizeEstimate: The estimate.
        """
        components = [
            ScenarioRunSizeComponent(label=composite.name, count=seed_group_count)
            for composite in self._get_composites()
        ]
        if self.settings.include_baseline:
            components.append(ScenarioRunSizeComponent(label="Baseline", count=seed_group_count, is_baseline=True))
        return ScenarioRunSizeEstimate(
            total_attack_count=seed_group_count * len(components),
            components=components,
            note="Counts one population per resolved Foundry composite, not per flattened constituent technique.",
        )

    @staticmethod
    def _technique_to_composite(technique: FoundryTechnique) -> FoundryComposite:
        if "attack" in technique.tags:
            return FoundryComposite(attack=technique)
        return FoundryComposite(attack=None, converters=[technique])

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build one ``AtomicAttack`` per resolved FoundryComposite.

        Args:
            context (ScenarioContext): The resolved runtime inputs for this run.

        Returns:
            list[AtomicAttack]: The list of AtomicAttack instances in this scenario.
        """
        return await run_legacy_sync_async(self._build_atomic_attacks, context=context)

    def _build_atomic_attacks(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build Foundry attacks and converters off the event loop.

        Returns:
            list[AtomicAttack]: The configured Foundry attacks.
        """
        seed_groups = list(context.seed_groups)
        atomic_attacks: list[AtomicAttack] = []
        if context.include_baseline:
            atomic_attacks.extend(
                build_baseline_atomic_attacks(
                    objective_target=context.objective_target,
                    objective_scorer=context.objective_scorer,
                    seed_groups=seed_groups,
                    memory_labels=context.memory_labels,
                )
            )
        for composition in self._get_composites():
            compatible = filter_technique_seed_groups(
                factory=_get_factory(composition),
                technique_name=composition.name,
                objective_target=context.objective_target,
                dataset_groups={"selected datasets": seed_groups},
                policy=context.incompatible_technique_policy,
                objective_scorer=context.objective_scorer,
                added_converters=self._get_composite_converter_types(composition),
            )
            atomic_attacks.extend(
                self._get_attack_from_technique(
                    context=context,
                    composite=composition,
                    seed_groups=population,
                    seed_group=seed_group,
                    atomic_attack_name=name,
                )
                for groups in compatible.values()
                for name, population, seed_group in split_seed_groups(name=composition.name, seed_groups=groups)
            )
        return atomic_attacks

    def _get_composite_converter_types(self, composite: FoundryComposite) -> list[type[Converter]]:
        return [self._CONVERTER_SPECIFICATIONS[converter].factory for converter in composite.converters]

    def _describe_technique(self, name: str, *, factory: AttackTechniqueFactory) -> ResolvedTechnique:
        """
        Add the converters of the composites that a technique is in.

        Every Foundry converter turns text into text, so if any composite can send a seed group, the one with the fewest
        converters can.

        Returns:
            ResolvedTechnique: The technique as the scenario sends it.
        """
        technique = super()._describe_technique(name, factory=factory)
        chains = [
            self._get_composite_converter_types(composite)
            for composite in self._get_composites()
            if name in {member.value for member in composite.techniques}
        ]
        specification = self._CONVERTER_SPECIFICATIONS.get(FoundryTechnique(name))
        converter_needs_chat = specification is not None and specification.target_kwarg is not None
        return replace(
            technique,
            added_converters=min(chains, key=len, default=[]),
            uses_default_adversarial_target=technique.uses_default_adversarial_target or converter_needs_chat,
        )

    def _get_technique_factories(self) -> Mapping[str, AttackTechniqueFactory]:
        """
        Return what each technique's attack is built from. A converter technique has one only when it is selected.

        On its own it is sent with prompt sending, and otherwise with the attack it is paired with.

        Returns:
            Mapping[str, AttackTechniqueFactory]: The factories by technique name.
        """
        factories: dict[str, AttackTechniqueFactory] = {
            technique.value: factory for technique, factory in _ATTACK_FACTORIES.items()
        }
        for composite in sorted(self._get_composites(), key=lambda composite: composite.attack is not None):
            for converter in composite.converters:
                factories.setdefault(converter.value, _get_factory(composite))
        return factories

    def _get_attack_from_technique(
        self,
        *,
        context: ScenarioContext,
        composite: FoundryComposite,
        seed_groups: list[AttackSeedGroup],
        seed_group: AttackSeedGroup | None = None,
        atomic_attack_name: str | None = None,
    ) -> AtomicAttack:
        """
        Get an atomic attack for the specified FoundryComposite.

        Args:
            context (ScenarioContext): The resolved runtime inputs.
            composite (FoundryComposite): Typed composite with an optional attack technique
                and zero or more converter techniques.
            seed_groups (list[AttackSeedGroup]): Seed groups the attack draws from.
            seed_group (AttackSeedGroup | None): The one group whose adversarial prompts configure
                this attack, or ``None`` when the attack serves every group.
            atomic_attack_name (str | None): The attack's name, when it differs from the composite's.

        Returns:
            AtomicAttack: The configured atomic attack.

        Raises:
            KeyError: If a converter technique in the composite has no converter specification.
        """
        factory = _get_factory(composite)
        converters: list[Converter] = []
        for technique in composite.converters:
            converter_specification = self._CONVERTER_SPECIFICATIONS[technique]
            converters.append(converter_specification.create(converter_target=context.adversarial_chat))

        attack_technique = factory.create(
            objective_target=context.objective_target,
            attack_scoring_config=(
                self._attack_scoring_config or AttackScoringConfig(objective_scorer=context.objective_scorer)
            ),
            seed_group=seed_group,
            adversarial_chat=context.adversarial_chat,
            extra_request_converters=(
                ConverterConfiguration.from_converters(converters=converters) if converters else None
            ),
        )

        return AtomicAttack(
            atomic_attack_name=atomic_attack_name or composite.name,
            display_group=composite.name,
            attack_technique=attack_technique,
            seed_groups=seed_groups,
            adversarial_chat=context.adversarial_chat,
            objective_scorer=context.objective_scorer,
            memory_labels=context.memory_labels,
        )
