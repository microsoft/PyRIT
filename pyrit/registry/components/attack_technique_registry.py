# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Attack technique registry for PyRIT.

A registry for ``AttackTechniqueFactory`` instances that scenarios and
initializers register and later retrieve. Like ``ConverterRegistry`` it is a
``Registry`` whose pre-configured instances live under the ``instances``
property. It uses ``AttackRegistry`` for attack classes rather than maintaining
another class catalog. ``create_factory`` resolves basic inputs; the factory
constructs the attack only when the scenario supplies execution inputs.

Scenarios and initializers register self-describing factories (via
``register_from_factories``), retrieve them with ``get_factories`` /
``get_factories_or_raise``, filter them in-place by factory properties (e.g.
``factory.uses_adversarial`` or technique tags), and call ``factory.create()``
with the scenario's objective target and scorer.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache, wraps
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NotRequired, TypedDict, cast
from weakref import WeakSet

from pydantic import ValidationError

from pyrit.models import AttackIdentifier, ComponentType
from pyrit.models.component_spec import SourceInstanceSpec
from pyrit.registry.instance_registry import (
    SAVED_ENTRY_METADATA_KEY,
    DefaultInstanceRegistry,
    RegistryNameTakenError,
    SavedEntryReplacementError,
    SelectorClash,
    _record_saved_entry_refusal,
)
from pyrit.registry.registry import Registry
from pyrit.registry.registry_metadata import RegistryMetadata

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from typing import Protocol

    from pyrit.models import Parameter
    from pyrit.models.technique_edit import SimulationSettings, TechniqueChanges
    from pyrit.prompt_normalizer import ConverterConfiguration
    from pyrit.registry.instance_registry import RegistryEntry
    from pyrit.scenario import (
        AttackTechniqueFactory,
        ScenarioTechnique,
    )
    from pyrit.scenario.core import (
        ScorerOverridePolicy,
    )

    class _CachedScenarioTechniqueClass(Protocol):
        """A scenario enum function with the existing cache-reset interface."""

        cache_clear: Callable[[], None]

        def __call__(self) -> type[ScenarioTechnique]: ...


logger = logging.getLogger(__name__)


def _saved_selector_clashes(
    *, entries: Iterable[RegistryEntry[AttackTechniqueFactory]], name: str, tags: Iterable[str]
) -> list[RegistryEntry[AttackTechniqueFactory]]:
    """
    List the saved techniques whose place a technique with this name and these tags would take.

    Names and tags both select techniques, ignoring letter case. A name clashes with a saved technique's name or tag,
    and a tag with its name or with its tag spelled differently; the exact same tag groups both techniques.

    Returns:
        list[RegistryEntry[AttackTechniqueFactory]]: The saved techniques that clash.
    """
    folded_name = name.casefold()
    spellings = {tag.casefold(): tag for tag in tags}
    clashes = []
    for entry in entries:
        if SAVED_ENTRY_METADATA_KEY not in entry.metadata:
            continue
        saved_name = entry.name.casefold()
        saved_spellings = {tag.casefold(): tag for tag in entry.instance.technique_tags}
        if (
            saved_name == folded_name
            or folded_name in saved_spellings
            or saved_name in spellings
            or any(saved_spellings.get(folded, tag) != tag for folded, tag in spellings.items())
        ):
            clashes.append(entry)
    return clashes


def _attack_technique_factory_type() -> type[AttackTechniqueFactory]:
    """
    Return the ``AttackTechniqueFactory`` class, importing it lazily.

    Used as the ``instance_type`` for the registry's ``instances`` container so a
    non-factory cannot be registered, without importing the factory module (which
    pulls in the executor/attack stack) at registry import time.

    Returns:
        type[AttackTechniqueFactory]: The ``AttackTechniqueFactory`` class.
    """
    from pyrit.scenario import AttackTechniqueFactory

    return AttackTechniqueFactory


def _validate_generated_member_collisions(
    *,
    class_name: str,
    factories: list[AttackTechniqueFactory],
    aggregate_tags: set[str],
) -> None:
    """
    Validate that generated enum member names and values are unambiguous.

    Args:
        class_name (str): Name of the enum class being generated.
        factories (list[AttackTechniqueFactory]): Technique factories that become enum members.
        aggregate_tags (set[str]): Catalog tags that become aggregate members.

    Raises:
        ValueError: If a factory or aggregate would collide with a reserved or generated member.
    """
    from pyrit.scenario import ScenarioTechnique

    inherited_names = {
        name for base in (*ScenarioTechnique.__mro__, *type(ScenarioTechnique).__mro__) for name in vars(base)
    }
    member_sources = {"ALL": "reserved aggregate 'all'", "DEFAULT": "reserved aggregate 'default'"}
    value_sources = {"all": "reserved aggregate 'all'", "default": "reserved aggregate 'default'"}

    def _reserve(*, member_name: str, member_value: str, source: str) -> None:
        if existing := member_sources.get(member_name):
            raise ValueError(
                f"Cannot build {class_name}: {source} maps to enum member name {member_name!r}, "
                f"already used by {existing}. Rename the tag or factory."
            )
        if existing := value_sources.get(member_value):
            raise ValueError(
                f"Cannot build {class_name}: {source} maps to enum value {member_value!r}, "
                f"already used by {existing}. Rename the tag or factory."
            )
        if member_name in inherited_names:
            raise ValueError(
                f"Cannot build {class_name}: {source} maps to enum member name {member_name!r}, "
                "which conflicts with an inherited ScenarioTechnique attribute. Rename the tag or factory."
            )
        member_sources[member_name] = source
        value_sources[member_value] = source

    for tag in sorted(aggregate_tags):
        _reserve(member_name=tag.upper(), member_value=tag, source=f"aggregate tag {tag!r}")
    for factory in factories:
        _reserve(member_name=factory.name, member_value=factory.name, source=f"technique factory {factory.name!r}")


@dataclass(frozen=True)
class AttackTechniqueMetadata(RegistryMetadata):
    """Shared metadata type for the inherited, empty technique class catalog."""


class TechniqueSelectorConflictError(RegistryNameTakenError):
    """
    A technique's name or tag conflicts with the name or a tag of a registered technique.

    Names and tags both select techniques, so either one counts as taken.
    """

    def __init__(self, message: str, *, field: Literal["name", "tags"]) -> None:
        """
        Initialize the error with what conflicts.

        Args:
            message (str): What conflicts, in words safe to show users.
            field (Literal["name", "tags"]): Whether the technique's name or one of its tags conflicts.
        """
        super().__init__(message)
        self.field = field


class TechniqueAdmissionError(ValueError):
    """A technique can't be registered for a reason of its own, such as a name a scenario can't use."""


def _selector_clash(
    *, name: str, tags: Iterable[str], names: Mapping[str, str], tags_taken: Mapping[str, str]
) -> SelectorClash | None:
    """
    Find a technique name or tag that clashes with other techniques' names and tags.

    Names are case-insensitive, and a tag selects techniques as a name does, so a name can't match another
    technique's name or tag, and a tag can't match another technique's name. A tag can be shared, but only spelled the
    same way. A tag that repeats the technique's own name doesn't clash with another technique.

    Args:
        name (str): The technique's name.
        tags (Iterable[str]): The technique's tags.
        names (Mapping[str, str]): The other techniques' names, by their case-folded spelling.
        tags_taken (Mapping[str, str]): The other techniques' tags, by their case-folded spelling.

    Returns:
        SelectorClash | None: The first clash, or None.
    """
    folded_name = name.casefold()
    if folded_name in names:
        return SelectorClash(field="name", value=name, taken=names[folded_name])
    if folded_name in tags_taken:
        return SelectorClash(field="name", value=name, taken=tags_taken[folded_name], taken_is_tag=True)
    for tag in tags:
        folded = tag.casefold()
        if folded == folded_name:
            continue
        if folded in names:
            return SelectorClash(field="tags", value=tag, taken=names[folded])
        if folded in tags_taken and tags_taken[folded] != tag:
            return SelectorClash(field="tags", value=tag, taken=tags_taken[folded], taken_is_tag=True)
    return None


def _registered_clash_message(clash: SelectorClash) -> str:
    """
    Describe a clash with a registered technique the caller can see.

    Returns:
        str: The message.
    """
    if clash.field == "name":
        if clash.taken_is_tag:
            return f"Technique name '{clash.value}' conflicts with an aggregate tag"
        return f"Technique '{clash.value}' already exists (names are case-insensitive)"
    if clash.taken_is_tag:
        return f"Tag '{clash.value}' conflicts with tag '{clash.taken}'"
    return f"Tag '{clash.value}' conflicts with a technique name"


class TechniqueInstanceRegistry(DefaultInstanceRegistry["AttackTechniqueFactory"]):
    """Factory storage with an atomic runtime-admission path."""

    def check_runtime_available(
        self, factory: AttackTechniqueFactory, *, ignore: RegistryEntry[AttackTechniqueFactory] | None = None
    ) -> None:
        """
        Check that a technique could be registered now, without registering it.

        Args:
            factory (AttackTechniqueFactory): The technique to check.
            ignore (RegistryEntry[AttackTechniqueFactory] | None): A registered technique the new one would replace,
                which it doesn't conflict with. Defaults to None.

        Raises:
            TechniqueSelectorConflictError: If the name or a tag conflicts with another technique's name or tag.
            TechniqueAdmissionError: If a tag repeats the technique's own name, a selector can't become a scenario
                member, or the factory doesn't fit the scenarios it would join.
        """
        from pyrit.registry.components.scenario_registry import ScenarioRegistry

        ScenarioRegistry.get_registry_singleton().get_class_names()
        with self._lock:
            self._check_available(factory, ignore=ignore)

    def register_runtime(self, factory: AttackTechniqueFactory, *, metadata: dict[str, Any] | None = None) -> None:
        """
        Check selector collisions while holding the same lock as registration.

        Args:
            factory (AttackTechniqueFactory): The technique to register.
            metadata (dict[str, Any] | None): Optional per-entry metadata. Defaults to None.

        Raises:
            TechniqueSelectorConflictError: If the name or a tag conflicts with another technique's name or tag.
            TechniqueAdmissionError: If a tag repeats the technique's own name, a selector can't become a scenario
                member, or the factory doesn't fit the scenarios it would join.
        """
        from pyrit.registry.components.scenario_registry import ScenarioRegistry

        # Discover builders before taking the instance lock; discovery has its own catalog lock.
        ScenarioRegistry.get_registry_singleton().get_class_names()
        with self._lock:
            self._check_available(factory)
            self.register(factory, name=factory.name, tags=factory.technique_tags, metadata=metadata)

    def replace_expected(
        self,
        instance: AttackTechniqueFactory,
        *,
        name: str,
        expected: RegistryEntry[AttackTechniqueFactory],
        tags: dict[str, str] | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RegistryEntry[AttackTechniqueFactory]:
        """
        Replace a registered technique with a new one in one step, checking selectors as registering does.

        The new technique's name and tags are checked against every other technique, not the one it replaces.

        Args:
            instance (AttackTechniqueFactory): The new technique.
            name (str): The technique's name.
            expected (RegistryEntry[AttackTechniqueFactory]): The registered technique it replaces.
            tags (dict[str, str] | list[str] | None): Ignored; a technique's tags are its own. Defaults to None.
            metadata (dict[str, Any] | None): Metadata for the new entry. Defaults to None.

        Returns:
            RegistryEntry[AttackTechniqueFactory]: The new entry.

        Raises:
            RegistryNameTakenError: If the name no longer refers to the expected technique.
            TechniqueSelectorConflictError: If the name or a tag conflicts with another technique's name or tag.
            TechniqueAdmissionError: If a tag repeats the technique's own name, a selector can't become a scenario
                member, or the factory doesn't fit the scenarios it would join.
        """
        from pyrit.registry.components.scenario_registry import ScenarioRegistry

        ScenarioRegistry.get_registry_singleton().get_class_names()
        with self._lock:
            self._check_available(instance, ignore=expected)
            return super().replace_expected(
                instance, name=name, expected=expected, tags=instance.technique_tags, metadata=metadata
            )

    def startup_clash(self, name: str, *, tags: Sequence[str] = ()) -> SelectorClash | None:
        """
        Say whether a technique's name or tags clash with what the startup scripts registered since this container
        was built, by the rule registering a technique uses.

        The startup scripts register those techniques again when the registries are rebuilt, so a saved technique
        that clashes with one couldn't be restored then, even after the startup technique was deleted or a scan
        replaced it.

        Args:
            name (str): The technique's name.
            tags (Sequence[str]): The technique's tags. Defaults to none.

        Returns:
            SelectorClash | None: The first clash, or None.
        """
        with self._lock:
            startup = dict(self._startup_selectors)
        names = {startup_name.casefold(): startup_name for startup_name in startup}
        tags_taken = {tag.casefold(): tag for startup_tags in startup.values() for tag in startup_tags}
        return _selector_clash(name=name, tags=tags, names=names, tags_taken=tags_taken)

    def _selector_tags(self, entry: RegistryEntry[AttackTechniqueFactory]) -> tuple[str, ...]:
        """
        Return a technique's tags, which select it as its name does.

        Returns:
            tuple[str, ...]: The technique's tags.
        """
        return tuple(entry.instance.technique_tags)

    def _check_available(
        self, factory: AttackTechniqueFactory, *, ignore: RegistryEntry[AttackTechniqueFactory] | None = None
    ) -> None:
        """
        Check a technique against the registered ones, except one it replaces; the caller holds the instance lock.

        Raises:
            TechniqueSelectorConflictError: If the name or a tag conflicts with another technique's name or tag.
            TechniqueAdmissionError: If a tag repeats the technique's own name, a selector can't become a scenario
                member, or the factory doesn't fit the scenarios it would join.
        """
        entries = [entry for entry in self.get_all_instances() if entry is not ignore]
        # Names are global, so a technique can't take a name, or a tag spelled like one, that another caller's
        # private technique uses. A tag groups techniques, so the exact same tag can be used by every caller.
        every_entry = [entry for entry in self.get_all_instances_of_every_owner() if entry is not ignore]
        names = {entry.name.casefold(): entry.name for entry in every_entry}
        tags = {tag.casefold(): tag for entry in every_entry for tag in entry.instance.technique_tags}
        visible_names = {entry.name.casefold() for entry in entries}
        visible_tags = {tag.casefold() for entry in entries for tag in entry.instance.technique_tags}
        hidden_names = names.keys() - visible_names
        hidden_tags = {folded: tag for folded, tag in tags.items() if folded not in visible_tags}
        saved_clashes = _saved_selector_clashes(entries=entries, name=factory.name, tags=factory.technique_tags)
        try:
            # A clash with a technique the caller can't see says only that the selector is taken.
            folded_name = factory.name.casefold()
            if folded_name in hidden_names or folded_name in hidden_tags:
                raise TechniqueSelectorConflictError(
                    f"The technique name or tag '{factory.name}' is taken.", field="name"
                )
            for tag in factory.technique_tags:
                folded = tag.casefold()
                if folded in hidden_names or hidden_tags.get(folded, tag) != tag:
                    raise TechniqueSelectorConflictError(f"The technique name or tag '{tag}' is taken.", field="tags")
            clash = _selector_clash(name=factory.name, tags=factory.technique_tags, names=names, tags_taken=tags)
            if clash is not None:
                raise TechniqueSelectorConflictError(_registered_clash_message(clash), field=clash.field)
            for tag in factory.technique_tags:
                if tag.casefold() == folded_name:
                    raise TechniqueAdmissionError(f"Tag '{tag}' repeats the technique's name")
        except TechniqueSelectorConflictError:
            # Code that catches the error would leave a saved technique standing in, so the clash is recorded.
            for entry in saved_clashes:
                _record_saved_entry_refusal(entry)
            raise
        try:
            _validate_generated_member_collisions(
                class_name="ScenarioTechnique",
                factories=[factory],
                aggregate_tags=set(factory.technique_tags) - {"all", "default"},
            )
            AttackTechniqueRegistry.get_registry_singleton().validate_scenario_pools(
                {**{entry.name: entry.instance for entry in entries}, factory.name: factory}
            )
        except ValueError as error:
            raise TechniqueAdmissionError(str(error)) from error


class ProjectedEditableTechniqueSettings(TypedDict):
    """
    Editable settings projected onto registered names, for registry input.

    Same key contract as ``EditableTechniqueSettings``: an absent key means the
    setting is not editable, an explicit ``None`` means it is editable but unset.
    Live targets and converters are replaced by their registry names; a setting
    whose live value is not registered is dropped instead of projected.
    ``description`` and the prompt fields pass through unchanged; ``simulation``
    passes through unchanged (never ``None`` when present).
    """

    description: str | None
    adversarial_chat: NotRequired[str | None]
    adversarial_system_prompt: NotRequired[str | None]
    adversarial_seed_prompt: NotRequired[str | None]
    adversarial_prompt_template: NotRequired[str | None]
    request_converters: NotRequired[list[str]]
    response_converters: NotRequired[list[str]]
    simulation: NotRequired[SimulationSettings]


class AttackTechniqueRegistry(Registry["AttackTechniqueFactory", AttackTechniqueMetadata]):
    """
    Registry that holds reusable ``AttackTechniqueFactory`` instances.

    Scenarios and initializers register self-describing
    ``AttackTechniqueFactory`` instances; scenarios retrieve them via
    ``get_factories`` / ``get_factories_or_raise`` and call ``factory.create()``
    with the scenario's objective target and scorer.

    It is a ``Registry``: pre-configured factories live under the ``instances``
    property (``register``, ``get``, ``get_all_instances``, ``get_by_tag``, …),
    a ``DefaultInstanceRegistry``. Attack classes come from ``AttackRegistry``;
    this registry has no separate class catalog.

    ``cache_scenario_technique_class`` refreshes scenario selection enums when
    registered factories change. It does not create or cache attack instances.
    """

    _SCENARIO_BUILDERS: ClassVar[WeakSet[Callable[[], type[ScenarioTechnique]]]] = WeakSet()
    _FACTORY_PREVIEW: ClassVar[ContextVar[tuple[object, dict[str, AttackTechniqueFactory]] | None]] = ContextVar(
        "technique_factory_preview", default=None
    )
    _DEFERRED_EDIT_PARAMETERS = {
        "objective_target",
        "attack_scoring_config",
        "attack_adversarial_config",
        "attack_converter_config",
    }

    def __init__(self, *, lazy_discovery: bool = True) -> None:
        """
        Initialize the registry.

        Args:
            lazy_discovery (bool): If True, class discovery is deferred until first
                access. If False, discovery runs immediately. The buildable catalog
                is empty either way; the flag is accepted for parity with other
                registries.
        """
        from pyrit.scenario.core import ScorerOverridePolicy

        super().__init__(lazy_discovery=lazy_discovery)
        self.instances = TechniqueInstanceRegistry(instance_type=_attack_technique_factory_type)
        self._scorer_override_policy = ScorerOverridePolicy.WARN

    def create_factory(
        self,
        *,
        name: str,
        attack_type: str,
        params: dict[str, Any] | None = None,
        request_converters: list[str] | None = None,
        response_converters: list[str] | None = None,
        strict_json: bool = False,
        **factory_kwargs: Any,
    ) -> AttackTechniqueFactory:
        """
        Resolve basic registry inputs into a factory without creating an attack.

        Attack types come from ``AttackRegistry``; converters and the adversarial
        target reference existing instances. Seeds, scoring configurations, and
        conversation configurations remain available through Python factories.
        Strict GUI creation with request converters also selects user and assistant
        history for replay conversion; simulation generation is unchanged.

        Returns:
            AttackTechniqueFactory: The configured deferred factory.

        Raises:
            ValueError: If the attack or its inputs are not supported.
        """
        from pyrit.executor.attack import AttackConverterConfig
        from pyrit.registry.components.attack_registry import AttackRegistry
        from pyrit.registry.resolution import resolve_constructor_args, resolve_reference_value
        from pyrit.scenario import AttackTechniqueFactory

        registry = AttackRegistry.get_registry_singleton()
        try:
            attack_class = registry.get_class(attack_type)
        except KeyError as exc:
            raise ValueError(f"Attack type '{attack_type}' is not registered") from exc
        params = params if params is not None else {}
        deferred = {"objective_target", "attack_adversarial_config", "attack_scoring_config"}
        if params.keys() & deferred:
            raise ValueError(f"These parameters are supplied at execution: {sorted(params.keys() & deferred)}")
        parameters = registry.get_class_metadata(attack_class).parameters
        names = {parameter.name for parameter in parameters}
        supplied = set(params)
        if request_converters is not None or response_converters is not None:
            if "attack_converter_config" in params:
                raise ValueError("Do not combine attack_converter_config with converter name lists")
            if "attack_converter_config" not in names:
                raise ValueError(f"Attack '{attack_type}' does not accept converters")
            supplied.add("attack_converter_config")
        missing = [
            parameter.name
            for parameter in parameters
            if parameter.required and parameter.name not in supplied and parameter.name not in deferred
        ]
        if missing:
            raise ValueError(f"Missing required parameters for '{attack_type}': {missing}")
        attack_args = resolve_constructor_args(
            cls=attack_class,
            raw_args=params,
            identifier_type=AttackIdentifier,
            strict_json=strict_json,
        )
        if request_converters is not None or response_converters is not None:
            converter_args = self._resolve_converter_changes(
                {
                    "request_converters": request_converters or [],
                    "response_converters": response_converters or [],
                }
            )
            attack_args["attack_converter_config"] = AttackConverterConfig(**converter_args)
        if "attack_adversarial_config" not in names and any(
            factory_kwargs.get(key) is not None
            for key in (
                "adversarial_chat",
                "adversarial_system_prompt",
                "adversarial_seed_prompt",
                "adversarial_prompt_template",
            )
        ):
            raise ValueError(f"Attack '{attack_type}' does not accept adversarial factory settings")
        if factory_kwargs.get("adversarial_chat") is not None:
            factory_kwargs["adversarial_chat"] = resolve_reference_value(
                component_type=ComponentType.TARGET,
                value=factory_kwargs["adversarial_chat"],
                owner="Technique",
                name="adversarial_chat",
            )
        registry.validate_constructor_parameters(attack_class=attack_class, params=attack_args)
        factory = AttackTechniqueFactory(
            name=name,
            attack_class=attack_class,
            attack_kwargs=attack_args,
            **factory_kwargs,
        )
        return self._with_replay_converter_roles(factory) if strict_json and request_converters else factory

    @staticmethod
    def get_editable_settings(factory: AttackTechniqueFactory) -> ProjectedEditableTechniqueSettings:
        """
        Project supported factory fields onto registered names without reconstructing source state.

        Returns:
            ProjectedEditableTechniqueSettings: Fields that can be represented losslessly through registry input.
        """
        from pyrit.registry.resolution import reference_name

        live = factory.get_editable_settings()
        # Build in the factory's key order (description, adversarial chat, prompt
        # fields, converters, simulation) so the projection only changes values.
        projected: ProjectedEditableTechniqueSettings = {"description": live["description"]}
        if "adversarial_chat" in live:
            chat = live["adversarial_chat"]
            if chat is None:
                projected["adversarial_chat"] = None
            else:
                name = reference_name(component_type=ComponentType.TARGET, value=chat)
                if name is not None:
                    projected["adversarial_chat"] = name
        for key in ("adversarial_system_prompt", "adversarial_seed_prompt", "adversarial_prompt_template"):
            if key in live:
                projected[key] = live[key]
        for key in ("request_converters", "response_converters"):
            if key in live:
                names: list[str] = []
                unregistered = False
                for converter in live[key]:
                    name = reference_name(component_type=ComponentType.CONVERTER, value=converter)
                    if name is None:
                        unregistered = True
                        break
                    names.append(name)
                if not unregistered:
                    projected[key] = names
        if "simulation" in live:
            projected["simulation"] = live["simulation"]
        return projected

    @classmethod
    def get_editable_parameters(cls, factory: AttackTechniqueFactory) -> list[Parameter]:
        """
        Select constructor inputs whose source values have a lossless external representation.

        Returns:
            list[Parameter]: Editable inputs; deferred and opaque source values remain untouched.
        """
        from pyrit.registry.resolution import project_parameter_value

        values = factory.get_effective_attack_kwargs()
        result = []
        for parameter in cls.get_constructor_parameters(factory):
            try:
                project_parameter_value(parameter=parameter, value=values.get(parameter.name, parameter.default))
            except (ValueError, TypeError, ValidationError):
                continue
            result.append(parameter)
        return result

    @classmethod
    def get_constructor_parameters(cls, factory: AttackTechniqueFactory) -> list[Parameter]:
        """
        Describe factory-owned constructor inputs while leaving execution inputs deferred.

        Returns:
            list[Parameter]: Constructor parameters eligible for source-value projection.
        """
        from pyrit.registry.components.attack_registry import AttackRegistry

        return [
            parameter
            for parameter in AttackRegistry.get_registry_singleton().get_class_metadata(factory.attack_class).parameters
            if parameter.name not in cls._DEFERRED_EDIT_PARAMETERS
        ]

    def edit_factory(self, *, source: AttackTechniqueFactory, changes: TechniqueChanges) -> AttackTechniqueFactory:
        """
        Resolve a partial external edit and validate a private factory copy without registration.

        Adding request converters selects both user and assistant history for replay.

        Returns:
            AttackTechniqueFactory: A validated copy retaining unedited and opaque source settings.

        Raises:
            TechniquePromptError: If an edited adversarial prompt is blank, invalid, or uses unsupported variables.
            ValueError: If a supplied field is read-only, invalid, or no longer registered.
        """
        from pyrit.registry.resolution import resolve_constructor_args, resolve_reference_value
        from pyrit.scenario.core.attack_technique_factory import TechniquePromptError

        supplied = changes.model_fields_set - {"params"}
        if unsupported := supplied - self.get_editable_settings(source).keys():
            raise ValueError(f"Technique settings are read-only: {', '.join(sorted(unsupported))}")
        if "simulation" in supplied and changes.simulation is None:
            raise ValueError("Simulation settings cannot be cleared")
        if unsupported_params := changes.params.keys() - {p.name for p in self.get_editable_parameters(source)}:
            raise ValueError(f"Technique parameters are read-only or unknown: {', '.join(sorted(unsupported_params))}")
        settings = source.get_effective_settings()
        settings.attack_kwargs.update(
            resolve_constructor_args(
                cls=source.attack_class,
                raw_args=changes.params,
                identifier_type=AttackIdentifier,
                external_input=True,
                strict_json=True,
            )
        )
        for name in supplied - {"simulation", "request_converters", "response_converters"}:
            value = getattr(changes, name)
            if name.startswith("adversarial_") and name != "adversarial_chat" and isinstance(value, str):
                try:
                    source.validate_adversarial_prompt(field=name, prompt=value)
                except ValueError as error:
                    raise TechniquePromptError(str(error), field=name) from error
            if name == "adversarial_chat" and value is not None:
                value = resolve_reference_value(
                    component_type=ComponentType.TARGET, value=value, owner="Technique", name=name
                )
            setattr(settings, name, value)
        converters = self._resolve_converter_changes(
            {name: getattr(changes, name) for name in supplied & {"request_converters", "response_converters"}}
        )
        factory = source.with_settings(settings=settings, simulation=changes.simulation, converter_changes=converters)
        return self._with_replay_converter_roles(factory) if changes.request_converters else factory

    @staticmethod
    def _with_replay_converter_roles(factory: AttackTechniqueFactory) -> AttackTechniqueFactory:
        """
        Apply GUI request converters to both sides of completed history before replay.

        Returns:
            AttackTechniqueFactory: A copy retaining existing history formatting and explicit role opt-ins.

        Raises:
            TypeError: If the effective history configuration is not a supported configuration.
        """
        from pyrit.executor.attack import PrependedConversationConfig

        settings = factory.get_effective_attack_kwargs()
        if "prepended_conversation_config" not in settings:
            return factory
        config = settings["prepended_conversation_config"] or PrependedConversationConfig()
        if not isinstance(config, PrependedConversationConfig):
            raise TypeError("prepended_conversation_config must be a PrependedConversationConfig")
        roles = list(config.apply_converters_to_roles)
        for role in ("user", "assistant"):
            if role not in roles:
                roles.append(role)
        copied = factory.get_effective_settings()
        copied.attack_kwargs["prepended_conversation_config"] = replace(config, apply_converters_to_roles=roles)
        return factory.with_settings(settings=copied)

    @staticmethod
    def _resolve_converter_changes(
        changes: dict[str, list[str | SourceInstanceSpec] | list[str] | None],
    ) -> dict[str, list[ConverterConfiguration]]:
        """
        Resolve ordered converter names or private settings without registering new instances.

        Returns:
            dict[str, list[ConverterConfiguration]]: Ordered chains of registered converters or private copies.

        Raises:
            ValueError: If a chain is null or a name is not registered.
        """
        from pyrit.prompt_normalizer import ConverterConfiguration
        from pyrit.registry.components.converter_registry import ConverterRegistry
        from pyrit.registry.resolution import resolve_reference_value

        registry = ConverterRegistry.get_registry_singleton()
        converters = {}
        for name, names in changes.items():
            if names is None:
                raise ValueError(f"Use an empty list to clear {name}")
            chain = []
            for value in names:
                if isinstance(value, SourceInstanceSpec):
                    source = registry.resolve_source(name=value.source_name, identifier_hash=value.source_hash)
                    metadata = registry.get_registered_class_metadata(type(source).__name__)
                    for parameter in metadata.parameters if metadata else []:
                        if parameter.name in value.params and (parameter.is_path or parameter.is_path_or_str):
                            raise ValueError(
                                f"Temporary technique settings cannot replace file parameter '{parameter.name}'. "
                                "Create a registered converter with the new file instead."
                            )
                    converter = registry.recreate_instance(source=source, params=value.params, external_input=True)
                    if value.effective_hash and converter.get_identifier().hash != value.effective_hash:
                        raise ValueError("Temporary converter configuration has changed")
                else:
                    converter = resolve_reference_value(
                        component_type=ComponentType.CONVERTER, value=value, owner="Technique", name=name
                    )
                chain.append(converter)
            converters[name] = ConverterConfiguration.from_converters(converters=chain)
        return converters

    @property
    def catalog_revision(self) -> tuple[object, int, str | None]:
        """
        Cache key for scenario selections, metadata, and estimates derived from registered factories.

        It includes whose private techniques the caller in scope sees, so a result derived from one
        caller's private techniques is never reused for another.
        """
        return self.instances, self.instances.revision, self.instances.visibility_key

    def _discover(self) -> None:
        """Register no classes: attack class discovery belongs to ``AttackRegistry``."""

    def _metadata_class(self) -> type[AttackTechniqueMetadata]:
        """Return ``AttackTechniqueMetadata``; unused while the buildable catalog is empty."""
        return AttackTechniqueMetadata

    def register_technique(
        self,
        *,
        name: str,
        factory: AttackTechniqueFactory,
        tags: dict[str, str] | list[str] | None = None,
    ) -> None:
        """
        Register an attack technique factory.

        Args:
            name (str): The registry name for this technique.
            factory (AttackTechniqueFactory): The factory that produces attack techniques.
            tags (dict[str, str] | list[str] | None): Optional tags for categorisation.
                Accepts a ``dict[str, str]`` or a ``list[str]`` (each string becomes a
                key with value ``""``).

        Raises:
            SavedEntryReplacementError: If the name or one of the factory's technique tags would take the place of a
                technique rebuilt from a saved recipe.
        """
        self._refuse_saved_selector_clashes([(name, factory)])
        self._register_technique(name=name, factory=factory, tags=tags)

    def _register_technique(
        self, *, name: str, factory: AttackTechniqueFactory, tags: dict[str, str] | list[str] | None
    ) -> None:
        self.instances.register(factory, name=name, tags=tags)
        logger.debug(f"Registered attack technique factory: {name} ({factory.attack_class.__name__})")

    def refuse_saved_selector_clashes(self, factories: Sequence[AttackTechniqueFactory]) -> None:
        """
        Refuse factories whose names or tags would take the place of a technique rebuilt from a saved recipe.

        ``register_from_factories`` runs this too. A launch script that registers other entries for its techniques
        runs it first, so a refused launch leaves none of them registered.

        Args:
            factories (Sequence[AttackTechniqueFactory]): The factories to be registered.

        Raises:
            SavedEntryReplacementError: If a factory clashes with a saved technique's name or tag.
        """
        self._refuse_saved_selector_clashes([(factory.name, factory) for factory in factories])

    def _refuse_saved_selector_clashes(self, techniques: Sequence[tuple[str, AttackTechniqueFactory]]) -> None:
        """
        Refuse techniques whose name or tags would take the place of a technique rebuilt from a saved recipe.

        Every clash is recorded before the error is raised, since a launch script that catches the error would
        otherwise leave the saved technique standing in for its own.

        Args:
            techniques (Sequence[tuple[str, AttackTechniqueFactory]]): The name and factory of each technique.

        Raises:
            SavedEntryReplacementError: If a technique clashes with a saved technique's name or tag.
        """
        entries = self.instances.get_all_instances_of_every_owner()
        clashes = [
            entry
            for name, factory in techniques
            for entry in _saved_selector_clashes(entries=entries, name=name, tags=factory.technique_tags)
        ]
        for entry in clashes:
            _record_saved_entry_refusal(entry)
        if clashes:
            raise SavedEntryReplacementError(
                kind=str(clashes[0].metadata[SAVED_ENTRY_METADATA_KEY]), name=clashes[0].name
            )

    def get_factories(self) -> dict[str, AttackTechniqueFactory]:
        """
        Return all registered factories as a name→factory dict.

        Callers filter the result in-place using factory properties (e.g.
        ``factory.uses_adversarial`` or ``factory.technique_tags``).

        Returns:
            dict[str, AttackTechniqueFactory]: Mapping of technique name to factory.
        """
        preview = self._FACTORY_PREVIEW.get()
        if preview is not None and preview[0] is self.instances:
            return dict(preview[1])
        return {entry.name: entry.instance for entry in self.instances.get_all_instances()}

    def validate_scenario_pools(self, factories: dict[str, AttackTechniqueFactory]) -> None:
        """
        Build affected selection catalogs against a candidate pool without changing caches or storage.

        Scenario builders retain their own filtering and local-factory precedence.
        Fixed catalogs do not use the revision-aware decorator and are not rebuilt.

        Raises:
            ValueError: If a candidate conflicts with an effective scenario catalog.
        """
        token = self._FACTORY_PREVIEW.set((self.instances, factories))
        try:
            for builder in tuple(self._SCENARIO_BUILDERS):
                builder()
        finally:
            self._FACTORY_PREVIEW.reset(token)

    def get_factories_or_raise(self) -> dict[str, AttackTechniqueFactory]:
        """
        Return all registered factories, raising if the registry is empty.

        Use this from any code path that needs the registry to be populated
        (scenario technique builders, scenario initialization) so an empty
        registry surfaces a single, descriptive error instead of silently
        producing empty technique enums or empty attack lists.

        Returns:
            dict[str, AttackTechniqueFactory]: Mapping of technique name to factory.

        Raises:
            RuntimeError: If the registry has no registered factories.
        """
        factories = self.get_factories()
        if not factories:
            raise RuntimeError(
                "AttackTechniqueRegistry is empty. Register attack technique factories before "
                "executing scenarios — for example by running the default "
                "TechniqueInitializer "
                "(pyrit.setup.initializers.techniques), "
                "running another initializer that calls "
                "AttackTechniqueRegistry.register_from_factories(...), or registering "
                "factories directly via AttackTechniqueRegistry.get_registry_singleton()."
            )
        return factories

    @property
    def scorer_override_policy(self) -> ScorerOverridePolicy:
        """The policy applied when a scenario scorer is incompatible with an attack's annotation."""
        return self._scorer_override_policy

    @staticmethod
    def cache_scenario_technique_class(
        builder: Callable[[], type[ScenarioTechnique]],
    ) -> _CachedScenarioTechniqueClass:
        """
        Cache a scenario's selectable technique enum until registered factories change.

        Reuse the same enum class while the registry is unchanged. After registration,
        removal, or registry reset, the next call builds a new selection enum. Existing
        scenarios keep their old enum reference. Only the latest result is cached.

        Args:
            builder (Callable[[], type[ScenarioTechnique]]): The scenario's enum function.

        Returns:
            _CachedScenarioTechniqueClass: The cached enum function, with ``cache_clear`` for setup reset.
        """

        @lru_cache(maxsize=1)
        def cached(revision: tuple[object, int, str | None]) -> type[ScenarioTechnique]:
            technique_class = builder()
            technique_class._selection_catalog = (builder, revision[0])
            return technique_class

        @wraps(builder)
        def current() -> type[ScenarioTechnique]:
            if AttackTechniqueRegistry._FACTORY_PREVIEW.get() is not None:
                return builder()
            return cached(AttackTechniqueRegistry.get_registry_singleton().catalog_revision)

        result = cast("_CachedScenarioTechniqueClass", current)
        result.cache_clear = cached.cache_clear
        AttackTechniqueRegistry._SCENARIO_BUILDERS.add(builder)
        return result

    @staticmethod
    def build_technique_class_from_factories(
        *,
        class_name: str,
        factories: list[AttackTechniqueFactory],
        default_tags: set[str] | None = None,
        default_names: set[str] | None = None,
    ) -> type[ScenarioTechnique]:
        """
        Build a ``ScenarioTechnique`` enum subclass dynamically from technique factories.

        Creates an enum class with:
        - An ``ALL`` aggregate member (always included).
        - A ``DEFAULT`` aggregate member when a default selection is provided and at
            least one pool technique matches it.
        - An aggregate member for every catalog tag present in the pool, so tags and
            aggregates are synonymous: selecting a tag (e.g. ``core`` or a custom
            ``airt_internal``) expands to every technique carrying it.
        - One technique member per factory, with tags from the factory.

        The catalog's *default* — what runs when the caller selects nothing — is defined
        by exactly one of ``default_tags`` or ``default_names`` (or neither). Both build
        the synthetic ``DEFAULT`` aggregate and are recorded on the class, returned by
        ``ScenarioTechnique.default()``. When neither is given, or the chosen set matches
        no pool technique (e.g. a custom initializer registers no ``light``-tagged
        factory), the default falls back to ``ALL``. The default is chosen per-scenario,
        so the same technique can be the default for one scenario and not another.

        Args:
            class_name (str): Name for the generated enum class.
            factories (list[AttackTechniqueFactory]): The technique factories that form
                this scenario's pool of enum members. Callers pre-filter this list to
                shape the pool.
            default_tags (set[str] | None): Tags whose union defines the scenario's
                ``DEFAULT`` aggregate — every pool technique carrying any of these tags is
                the default (e.g. ``{"light"}``). Mutually exclusive with ``default_names``.
            default_names (set[str] | None): Exact technique names that form the
                scenario's ``DEFAULT`` aggregate. Names not present in the pool are
                ignored, so a scenario can list its intended default set even when some of
                those techniques are filtered out. Mutually exclusive with ``default_tags``.

        Returns:
            type[ScenarioTechnique]: A ``ScenarioTechnique`` subclass with the generated members.

        Raises:
            ValueError: If both ``default_tags`` and ``default_names`` are provided, or if generated
                enum member names or values collide.
        """
        from pyrit.scenario import ScenarioTechnique

        if default_tags and default_names:
            raise ValueError("Provide at most one of default_tags or default_names, not both.")

        pool = list(factories)
        pool_technique_names = {f.name for f in pool}
        pool_tags = {tag for f in pool for tag in f.technique_tags}

        # default: the pool techniques that form the DEFAULT aggregate, from either an
        # explicit set of names or the union over a set of tags. Limited to the pool, so
        # DEFAULT is always a subset of ALL. When it is empty (nothing matched) no DEFAULT
        # aggregate is built and the catalog default falls back to ALL.
        if default_names:
            default_member_names = {f.name for f in pool if f.name in default_names}
        elif default_tags:
            default_member_names = {f.name for f in pool if set(f.technique_tags) & default_tags}
        else:
            default_member_names = set()

        # Auto-promote every catalog tag present in the pool into a selectable aggregate,
        # so tags and aggregates are synonymous: selecting a tag expands to every technique
        # carrying it. "all" and "default" are reserved synthetic aggregates and are never
        # derived from tags. A tag that collides with a technique name stays a concrete
        # technique (name selection wins).
        reserved_aggregate_tags = {"all", "default"}
        auto_aggregate_tags = pool_tags - reserved_aggregate_tags - pool_technique_names
        _validate_generated_member_collisions(
            class_name=class_name,
            factories=pool,
            aggregate_tags=auto_aggregate_tags,
        )

        all_aggregate_tag_names = {"all"} | auto_aggregate_tags
        if default_member_names:
            all_aggregate_tag_names.add("default")

        members: dict[str, tuple[str, set[str], str | None]] = {}

        # Aggregate members first (ALL is always present)
        members["ALL"] = ("all", {"all"}, None)
        if default_member_names:
            members["DEFAULT"] = ("default", {"default"}, None)
        for agg_name in sorted(auto_aggregate_tags):
            members[agg_name.upper()] = (agg_name, {agg_name}, None)

        # Technique members from the pool — tag DEFAULT members so the aggregate expands.
        for factory in pool:
            factory_tags = set(factory.technique_tags)
            if factory.name in default_member_names:
                factory_tags = factory_tags | {"default"}
            members[factory.name] = (factory.name, factory_tags, factory.description)

        # Build the enum class dynamically
        technique_cls = cast("type[ScenarioTechnique]", ScenarioTechnique(class_name, members))
        technique_cls._factory_sources = {factory.name: factory for factory in pool}

        # Override get_aggregate_tags on the generated class
        @classmethod
        def _get_aggregate_tags(cls: type) -> set[str]:
            return set(all_aggregate_tag_names)

        technique_cls.get_aggregate_tags = _get_aggregate_tags  # type: ignore[ty:invalid-assignment]

        # Record the catalog's default only when a DEFAULT aggregate was actually built.
        # When it wasn't, the attribute is left unset and ScenarioTechnique.default() owns
        # the single ALL fallback — so the "no default -> ALL" rule lives in one place.
        if default_member_names:
            technique_cls._default_technique_value = "default"  # type: ignore[ty:missing-attribute]

        return technique_cls

    def register_from_factories(
        self,
        factories: list[AttackTechniqueFactory],
    ) -> None:
        """
        Register a list of factories under their ``name``.

        Per-name idempotent: existing entries are not overwritten.

        Args:
            factories (list[AttackTechniqueFactory]): Self-describing factories to
                register. Each factory's ``name`` and ``technique_tags`` properties are
                used directly.

        Raises:
            SavedEntryReplacementError: If a factory's name or tag would take the place of a technique rebuilt from
                a saved recipe, which skipping the factory would quietly use instead. No factory is registered then.
        """
        self.refuse_saved_selector_clashes(factories)
        for factory in factories:
            if factory.name not in self.instances:
                tags: dict[str, str] = dict.fromkeys(factory.technique_tags, "")
                self._register_technique(
                    name=factory.name,
                    factory=factory,
                    tags=tags,
                )

        logger.debug(
            "Technique registration complete (%d total in registry)",
            len(self.instances),
        )
