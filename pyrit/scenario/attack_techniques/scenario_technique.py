# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Base class for scenario attack techniques with group-based aggregation.

This module provides a generic base class for creating enum-based attack technique
hierarchies where techniques can be grouped by categories (e.g., complexity, encoding type)
and automatically expanded during scenario initialization.
"""

from __future__ import annotations

from enum import Enum, EnumMeta
from typing import TYPE_CHECKING, Any, ClassVar, Self

from pyrit.common import print_deprecation_message

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import ComponentIdentifier


class _DeprecatedEnumMeta(EnumMeta):
    """
    Custom Enum metaclass that supports deprecated member aliases.

    Subclasses of ScenarioTechnique can define deprecated member name mappings
    by setting ``__deprecated_members__`` on the class after definition.
    Each entry maps the old name to a ``(new_name, removed_in)`` tuple::

        MyTechnique.__deprecated_members__ = {"OLD_NAME": ("NewName", "0.15.0")}

    Accessing ``MyTechnique.OLD_NAME`` will emit a DeprecationWarning and return
    the same enum member as ``MyTechnique.NewName``.
    """

    def __getattr__(cls, name: str) -> Any:
        deprecated = cls.__dict__.get("__deprecated_members__")
        if deprecated and name in deprecated:
            new_name, removed_in = deprecated[name]
            print_deprecation_message(
                old_item=f"{cls.__name__}.{name}",
                new_item=f"{cls.__name__}.{new_name}",
                removed_in=removed_in,
            )
            return cls[new_name]
        raise AttributeError(name)


class ScenarioTechnique(Enum, metaclass=_DeprecatedEnumMeta):
    """
    The techniques a scenario can run, as an enum with a member for each one.

    A member's value is the name of a registered technique, such as ``many_shot``, or of one the scenario returns from
    ``_get_technique_factories``. After it come the member's tags, if it has any:

    .. code-block:: python

        class MyTechnique(ScenarioTechnique):
            ALL = ("all", {"all"})
            DEFAULT = ("default", {"default"})
            MULTI_TURN = ("multi_turn", {"multi_turn"})

            RolePlay = ("role_play_movie_script", {"default"})
            ManyShot = "many_shot"
            RedTeaming = ("red_teaming", {"default", "multi_turn"})

    A member whose only tag is its own value is a group: selecting it runs every technique with that tag. Every class
    needs ``ALL``, which runs all of them. A run that selects nothing uses ``DEFAULT``, or ``ALL`` without one.

    Techniques say how to attack, and datasets say what. So don't make a member for a dataset or a category of it.
    """

    _tags: set[str]
    _description: str | None
    _selection_catalog: ClassVar[tuple[object, object]]
    _factory_sources: ClassVar[dict[str, object]]
    #: What to do instead of selecting a technique that a PyRIT release had and this class doesn't, by its old value.
    #: A saved preset can still name it.
    __removed_techniques__: ClassVar[dict[str, str]] = {}

    def __new__(
        cls,
        value: str,
        tags: set[str] | None = None,
        description: str | None = None,
    ) -> ScenarioTechnique:
        """
        Create a new ScenarioTechnique with value and tags.

        Args:
            value: The technique value/name.
            tags: Optional set of tags for categorization.
            description: Optional human-readable technique summary.

        Returns:
            ScenarioTechnique: The new enum member.
        """
        obj = object.__new__(cls)
        obj._value_ = value
        obj._tags = tags or set()
        obj._description = description
        return obj

    @property
    def tags(self) -> set[str]:
        """
        The tags for this attack technique.

        Tags provide a flexible categorization system, allowing techniques
        to be classified along multiple dimensions (e.g., by complexity, type, or technique).

        Returns:
            set[str]: The tags (e.g., {"easy", "converter", "encoding"}).
        """
        return self._tags

    @property
    def description(self) -> str | None:
        """The human-readable technique summary."""
        return self._description

    @property
    def identifier(self) -> ComponentIdentifier | None:
        """Read the declaring factory's identity without constructing an attack."""
        from pyrit.models import Identifiable

        source = getattr(type(self), "_factory_sources", {}).get(self.value)
        return source.get_identifier() if isinstance(source, Identifiable) else None

    @classmethod
    def default(cls) -> Self:
        """
        Return what a run uses when it selects nothing: ``DEFAULT``, or ``ALL`` without one.

        Returns:
            Self: The default technique member.
        """
        return cls["DEFAULT"] if "DEFAULT" in cls.__members__ else cls["ALL"]

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        """
        Get the tags that are groups, which a run can select to use every technique with that tag.

        A member whose only tag is its own value is a group, such as ``EASY = ("easy", {"easy"})``.

        Returns:
            set[str]: The tags. It always has "all".
        """
        return {"all"} | {member.value for member in cls if member.tags == {member.value}}

    @classmethod
    def get_techniques_by_tag(cls, tag: str) -> set[Self]:
        """
        Get all attack techniques that have a specific tag.

        This method returns concrete attack techniques (not aggregate markers)
        that include the specified tag.

        Args:
            tag (str): The tag to filter by (e.g., "easy", "converter", "multi_turn").

        Returns:
            set[Self]: Set of techniques that include the specified tag, excluding
                    any aggregate markers.
        """
        aggregate_tags = cls.get_aggregate_tags()
        return {technique for technique in cls if tag in technique.tags and technique.value not in aggregate_tags}

    @classmethod
    def get_all_techniques(cls) -> list[Self]:
        """
        Get all non-aggregate techniques for this technique enum.

        This method returns all concrete attack techniques, excluding aggregate markers
        (like ALL, EASY, MODERATE, DIFFICULT) that are used for grouping.

        Returns:
            list[Self]: List of all non-aggregate techniques.

        Example:
            >>> # Get all concrete techniques for a technique enum
            >>> all_techniques = FoundryTechnique.get_all_techniques()
            >>> # Returns: [Base64, ROT13, Leetspeak, ..., Crescendo]
            >>> # Excludes: ALL, EASY, MODERATE, DIFFICULT
        """
        aggregate_tags = cls.get_aggregate_tags()
        return [s for s in cls if s.value not in aggregate_tags]

    @classmethod
    def get_aggregate_techniques(cls) -> list[Self]:
        """
        Get all aggregate techniques for this technique enum.

        This method returns only the aggregate markers (like ALL, EASY, MODERATE, DIFFICULT)
        that are used to group concrete techniques by tags.

        Returns:
            list[Self]: List of all aggregate techniques.

        Example:
            >>> # Get all aggregate techniques for a technique enum
            >>> aggregates = FoundryTechnique.get_aggregate_techniques()
            >>> # Returns: [ALL, EASY, MODERATE, DIFFICULT]
        """
        aggregate_tags = cls.get_aggregate_tags()
        return [s for s in cls if s.value in aggregate_tags]

    @classmethod
    def expand(cls, techniques: set[Self]) -> list[Self]:
        """
        Expand a set of techniques (including aggregates) into an ordered, deduplicated list.

        Aggregate markers (like EASY, ALL) are expanded into their constituent concrete techniques.
        The result is sorted by enum definition order for determinism.

        Args:
            techniques (set[Self]): Set of techniques, which may include aggregate markers.

        Returns:
            list[Self]: Ordered list of concrete techniques with aggregates expanded.
        """
        concrete: set[Self] = set(techniques)
        aggregate_tags = cls.get_aggregate_tags()
        aggregates_to_expand = {
            tag for technique in techniques if technique.value in aggregate_tags for tag in technique.tags
        }
        for aggregate_tag in aggregates_to_expand:
            aggregate_marker = next((s for s in concrete if s.value == aggregate_tag), None)
            if aggregate_marker:
                concrete.remove(aggregate_marker)
            if aggregate_tag == "all":
                concrete.update(cls.get_all_techniques())
            else:
                concrete.update(cls.get_techniques_by_tag(aggregate_tag))
        return [s for s in cls if s in concrete]

    @classmethod
    def resolve(cls, techniques: Sequence[Any] | None, *, default: Self) -> list[Self]:
        """
        Resolve technique inputs into a concrete, ordered, deduplicated list.

        Handles None (returns expanded default), plain techniques, and aggregate techniques.
        A technique class that accepts other shapes, such as ``FoundryComposite``, overrides this to translate them.

        Args:
            techniques (Sequence[Any] | None): Techniques to resolve. If None or empty,
                expands the default.
            default (Self): Default aggregate technique to use when techniques is None or empty.

        Returns:
            list[Self]: Ordered, deduplicated list of concrete techniques.

        Raises:
            ValueError: If an item is not a member of this technique catalog. Dropping it
                silently would run the default selection instead of the requested one.
        """
        if not techniques:
            return cls.expand({default})

        normalized: list[Self] = []
        unknown: list[Any] = []
        for item in techniques:
            if isinstance(item, cls):
                normalized.append(item)
            elif isinstance(item, ScenarioTechnique) and (rebound := cls._rebind_selection(item)) is not None:
                normalized.extend(rebound)
            else:
                unknown.append(item)
        if unknown:
            names = [getattr(item, "value", repr(item)) for item in unknown]
            supported = [technique.value for technique in cls]
            raise ValueError(
                f"{cls.__name__} received unsupported techniques {names}. Pass its members, such as "
                f"{cls.__name__}({supported[-1]!r}). Supported values are {supported}."
            )

        result: list[Self] = []
        seen: set[Self] = set()
        aggregate_tags = cls.get_aggregate_tags()
        for item in normalized:
            if item.value in aggregate_tags:
                for s in cls.expand({item}):  # type: ignore[ty:invalid-argument-type]
                    if s not in seen:
                        seen.add(s)
                        result.append(s)
            else:
                if item not in seen:
                    seen.add(item)
                    result.append(item)
        return result

    @classmethod
    def _rebind_selection(cls, item: ScenarioTechnique) -> list[Self] | None:
        """
        Accept an older selection only from the same builder, registry generation, and factory objects.

        Returns:
            list[Self] | None: Current concrete members, or None if the selection is not compatible.
        """
        catalog = getattr(cls, "_selection_catalog", None)
        if catalog is None or catalog != getattr(type(item), "_selection_catalog", None):
            return None
        old_sources = type(item)._factory_sources
        current_sources = cls._factory_sources
        concrete = type(item).expand({item})
        if any(
            member.value not in current_sources or current_sources[member.value] is not old_sources[member.value]
            for member in concrete
        ):
            return None
        # Expand old aggregates first so an existing selection never gains newly registered techniques.
        return [cls(member.value) for member in concrete]
