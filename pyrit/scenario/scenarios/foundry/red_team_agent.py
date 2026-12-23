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
from typing import TYPE_CHECKING, Any, ClassVar, cast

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
    BoundedDatasetSize,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import PromptTarget, TargetRequirements
from pyrit.scenario.core import get_default_adversarial_target
from pyrit.scenario.core.atomic_attack import AtomicAttack
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core.matrix_atomic_attack_builder import (
    build_baseline_atomic_attacks,
    filter_technique_seed_groups,
    split_seed_groups,
)
from pyrit.scenario.core.scenario import Scenario
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.core.scenario_target_defaults import TargetRoleConfigurationError
from pyrit.scenario.core.scenario_technique import ScenarioTechnique
from pyrit.score import SelfAskScaleScorer, TrueFalseScorer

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

    VERSION: int = 1
    SUPPORTS_TECHNIQUE_CONVERTERS: ClassVar[bool] = False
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
        self._adversarial_chat = adversarial_chat
        self._attack_scoring_config = attack_scoring_config

        objective_scorer = attack_scoring_config.objective_scorer if attack_scoring_config is not None else None
        if attack_scoring_config is not None and objective_scorer is None:
            raise ValueError(
                "AttackScoringConfig must have an objective_scorer. "
                "Please provide attack_scoring_config with objective_scorer set."
            )

        # Call super().__init__() first to initialize self._memory
        super().__init__(
            version=self.VERSION,
            uses_default_adversarial_target=adversarial_chat is None,
            adversarial_target=adversarial_chat,
            technique_class=FoundryTechnique,
            default_dataset_config=DatasetAttackConfiguration(
                sources=[DatasetSource(name=name) for name in ["harmbench"]], max_per_dataset="all", max_total=4
            ),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

        self._scenario_composites: list[FoundryComposite] = []

    def get_requirements(self) -> ScenarioRequirements:
        """
        Require from the shared adversarial chat only what the selected techniques build on it.

        Before a selection is resolved, such as when the catalog reads an unconfigured scenario, every
        technique's needs apply.

        Returns:
            ScenarioRequirements: The requirements for this run.
        """
        requirements = super().get_requirements()
        if not self._scenario_techniques:
            return requirements
        selected = set(self._scenario_techniques)
        return replace(
            requirements,
            adversarial_chat=TargetRequirements.combine(
                *(needs for technique, needs in _ADVERSARIAL_CHAT_REQUIREMENTS.items() if technique in selected)
            ),
        )

    def _get_fallback_objective_scorer(self, *, chat_target: PromptTarget) -> TrueFalseScorer:
        """
        Judge whether the objective was achieved on a scale, so TAP and Pair can use the scores too.

        Args:
            chat_target (PromptTarget): The resolved scoring target.

        Returns:
            TrueFalseScorer: TAP's default judge for the objective target.

        Raises:
            TargetRoleConfigurationError: If the scoring target can't serve the scale judge, so readiness
                reports the scoring target rather than failing on the first score.
        """
        errors = SelfAskScaleScorer.TARGET_REQUIREMENTS.check(target=chat_target)
        if errors:
            raise TargetRoleConfigurationError(
                role="scoring_target", reason="The default objective judge needs: " + "; ".join(errors)
            )
        return self._apply_scorer_block_policy(
            scorer=TreeOfAttacksWithPruningAttack.build_default_objective_scorer(
                chat_target=chat_target, objective_target=self._objective_target
            )
        )

    def _requires_default_adversarial_target(self) -> bool:
        # A composite the build skips needs no chat.
        return any(
            (
                composition.attack is not None
                or any(
                    self._CONVERTER_SPECIFICATIONS[converter].target_kwarg is not None
                    for converter in composition.converters
                )
            )
            and not self._skips_technique(_get_factory(composition))
            for composition in self._scenario_composites
        )

    def _resolve_scenario_techniques(
        self,
        *,
        scenario_techniques: "Sequence[FoundryTechnique | FoundryComposite] | None",
    ) -> list[ScenarioTechnique]:
        """
        Resolve Foundry techniques, expanding composites up-front.

        Overrides the base hook to widen the accepted technique types (``FoundryComposite``
        is a dataclass, not a ``ScenarioTechnique`` enum member) and to expand composites:
        ``_resolve_foundry_techniques`` populates ``self._scenario_composites`` (consumed by
        ``_build_atomic_attacks_async``) and returns the flat concrete technique list the base
        class tracks. The bag stores ``scenario_techniques`` as an opaque value, so
        ``FoundryComposite`` objects reach this hook unchanged.

        Args:
            scenario_techniques (Sequence[FoundryTechnique | FoundryComposite] | None):
                The techniques to execute. Accepts bare ``FoundryTechnique`` enum members,
                ``FoundryComposite`` objects (pairing an attack with converters), or a mix.
                If None, uses the default aggregate (EASY).

        Returns:
            list[ScenarioTechnique]: Flat list of constituent techniques for base-class tracking.
        """
        return self._resolve_foundry_techniques(scenario_techniques)

    def _resolve_foundry_techniques(
        self,
        techniques: "Sequence[FoundryTechnique | FoundryComposite] | None",
    ) -> list[ScenarioTechnique]:
        """
        Resolve techniques and build FoundryComposite objects.

        Accepts bare FoundryTechnique members (each becomes its own composite) or
        FoundryComposite objects (used as-is, enabling attack+converter pairings).
        None and [] both resolve to the default technique aggregate.

        Args:
            techniques: FoundryTechnique enums, FoundryComposite objects, or None/[] for default.

        Returns:
            list[ScenarioTechnique]: Flat list of constituent techniques for base-class tracking.
        """
        if not techniques:
            resolved = FoundryTechnique.resolve(None, default=cast("FoundryTechnique", self._default_technique))
            self._scenario_composites = [self._technique_to_composite(s) for s in resolved]
            return list(resolved)

        # Process in input order, expanding aggregates for bare techniques in-place
        composites: list[FoundryComposite] = []
        flat: list[ScenarioTechnique] = []
        seen: set[FoundryTechnique] = set()

        for item in techniques:
            if isinstance(item, FoundryComposite):
                composites.append(item)
                if item.attack:
                    flat.append(item.attack)
                flat.extend(item.converters)
            else:
                for s in FoundryTechnique.resolve([item], default=cast("FoundryTechnique", self._default_technique)):
                    if s not in seen:
                        seen.add(s)
                        composites.append(self._technique_to_composite(s))
                        flat.append(s)

        self._scenario_composites = composites
        return flat

    async def _estimate_run_size_async(self, *, budget: BoundedDatasetSize) -> ScenarioRunSizeEstimate:
        """
        Estimate one selected seed population per resolved Foundry composition.

        Returns:
            ScenarioRunSizeEstimate: The composition population estimate.
        """
        selected_count, datasets = await self._get_dataset_size_for_estimate_async(budget=budget)
        components = [
            ScenarioRunSizeComponent(
                label=composition.name,
                count=selected_count,
            )
            for composition in self._scenario_composites
        ]
        if self._include_baseline:
            components.append(
                ScenarioRunSizeComponent(
                    label="Baseline",
                    count=selected_count,
                    is_baseline=True,
                )
            )
        return ScenarioRunSizeEstimate(
            total_attack_count=sum(component.count for component in components),
            components=components,
            datasets=datasets,
            note="Counts one population per resolved Foundry composite, not per flattened constituent technique.",
        )

    @staticmethod
    def _technique_to_composite(technique: ScenarioTechnique) -> "FoundryComposite":
        """
        Wrap a single FoundryTechnique in a FoundryComposite.

        Returns:
            FoundryComposite: Attack-slotted composite for attack-tagged techniques;
                converter-slotted composite otherwise.

        Raises:
            ValueError: If technique is not a FoundryTechnique instance.
        """
        if not isinstance(technique, FoundryTechnique):
            raise ValueError(f"Expected FoundryTechnique, got {type(technique)}")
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
        if self._requires_default_adversarial_target():
            self._adversarial_chat = self._resolved_adversarial_target or get_default_adversarial_target()
        seed_groups = list(context.seed_groups)
        atomic_attacks: list[AtomicAttack] = []
        if context.include_baseline:
            atomic_attacks.extend(
                build_baseline_atomic_attacks(
                    objective_target=context.objective_target,
                    objective_scorer=self._objective_scorer,
                    seed_groups=seed_groups,
                    memory_labels=context.memory_labels,
                )
            )
        for composition in self._scenario_composites:
            compatible = filter_technique_seed_groups(
                factory=_get_factory(composition),
                technique_name=composition.name,
                objective_target=context.objective_target,
                dataset_groups={"selected datasets": seed_groups},
                policy=context.incompatible_technique_policy,
                objective_scorer=self._objective_scorer,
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
        return [
            self._CONVERTER_SPECIFICATIONS[converter].factory
            for converter in composite.converters
            if converter in self._CONVERTER_SPECIFICATIONS
        ]

    def _get_added_converters(self, technique_name: str) -> "Sequence[type[Converter]]":
        # Every Foundry converter turns text into text, so if any composite can send a seed group, the one
        # with the fewest converters can.
        chains = [
            self._get_composite_converter_types(composition)
            for composition in self._scenario_composites
            if technique_name in {part.value for part in (composition.attack, *composition.converters) if part}
        ]
        return min(chains, key=len) if chains else ()

    def _get_readiness_factories(self) -> dict[str, AttackTechniqueFactory]:
        """
        Return the technique each Foundry technique builds from, keyed by technique name.

        A converter technique selected without an attack builds from prompt sending with its converter
        added, so readiness checks prompt sending's needs for it. A converter that only joins an attack
        runs on that attack's technique, so readiness checks it as that attack, as the build does. When
        nothing selected can run, readiness then reports so, as the build raises.

        Returns:
            dict[str, AttackTechniqueFactory]: The factory for every attack technique and every selected
                converter technique.
        """
        converters_alone = {
            converter
            for composition in self._scenario_composites
            if composition.attack is None
            for converter in composition.converters
        }
        joined: dict[FoundryTechnique, AttackTechniqueFactory] = {}
        for composition in self._scenario_composites:
            if composition.attack is not None:
                for converter in composition.converters:
                    joined.setdefault(converter, _get_factory(composition))
        factories: dict[str, AttackTechniqueFactory] = {}
        for technique in FoundryTechnique.get_all_techniques():
            if technique in _ATTACK_FACTORIES:
                factories[technique.value] = _ATTACK_FACTORIES[technique]
            elif technique in converters_alone:
                factories[technique.value] = _DEFAULT_FACTORY
            elif technique in joined:
                factories[technique.value] = joined[technique]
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
            ValueError: If a converter technique in the composite is not recognized.
        """
        factory = _get_factory(composite)
        converters: list[Converter] = []
        for technique in composite.converters:
            converter_specification = self._CONVERTER_SPECIFICATIONS.get(technique)
            if converter_specification is None:
                raise ValueError(f"Unknown technique: {technique}")
            converters.append(converter_specification.create(converter_target=self._adversarial_chat))

        attack_technique = factory.create(
            objective_target=context.objective_target,
            attack_scoring_config=(
                self._attack_scoring_config or AttackScoringConfig(objective_scorer=self._objective_scorer)
            ),
            seed_group=seed_group,
            adversarial_chat=self._adversarial_chat,
            extra_request_converters=(
                ConverterConfiguration.from_converters(converters=converters) if converters else None
            ),
        )

        return AtomicAttack(
            atomic_attack_name=atomic_attack_name or composite.name,
            display_group=composite.name,
            attack_technique=attack_technique,
            seed_groups=seed_groups,
            adversarial_chat=self._adversarial_chat,
            objective_scorer=self._objective_scorer,
            memory_labels=context.memory_labels,
        )
