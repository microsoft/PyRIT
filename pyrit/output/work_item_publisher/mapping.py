# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Where each finding value goes in a work item: a native field, the item's body, or nowhere, on purpose."""

from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from pyrit.models import FindingField, FindingFields, FindingFieldType
from pyrit.models.finding_fields import FindingFieldOption


class WorkItemFieldKind(StrEnum):
    """What a work item field holds, whatever the tracker calls it."""

    CHOICE = "choice"
    """An option key, as stored, so the destination's values must equal the option keys."""
    TEXT = "text"
    """Plain text: an option's label, Other text or a typed value, as written."""
    RICH_TEXT = "rich_text"
    """Text written in the publisher's item format, such as HTML or Markdown."""


@dataclass(frozen=True)
class WorkItemField:
    """A field of the destination's items that a finding value is written to, such as ``Custom.FindingSeverity``."""

    name: str
    kind: WorkItemFieldKind

    def __post_init__(self) -> None:
        """
        Check the name and accept the kind's value as a string.

        Raises:
            ValueError: If the name is blank or the kind isn't a ``WorkItemFieldKind``.
        """
        if not self.name.strip():
            raise ValueError("A work item field needs a name.")
        object.__setattr__(self, "kind", WorkItemFieldKind(self.kind))


@dataclass(frozen=True)
class WorkItemFieldValue:
    """A finished value for one native field: the finding field's key, where it goes and what to write."""

    key: str
    field: WorkItemField
    value: str


@dataclass(frozen=True)
class WorkItemContent:
    """
    What a publisher writes for one finding, rendered by the base class.

    ``values`` holds each mapped value that isn't empty, in field map order: an option key for a ``CHOICE`` field,
    plain text for a ``TEXT`` field and the item format's text for a ``RICH_TEXT`` field. ``body`` is the finding
    rendered in the item format without the mapped and unmapped keys.
    """

    values: tuple[WorkItemFieldValue, ...]
    body: str


@dataclass(frozen=True, kw_only=True)
class WorkItemFieldMap:
    """
    Sends each finding field and level key, including ``severity``, to one of three places.

    - ``fields``: a native field of the destination, with a kind that the finding field must fit.
    - ``body``: the ``RICH_TEXT`` field that takes the rest of the finding, such as a GitHub issue's body. Every key
      that is neither mapped nor in ``unmapped_keys`` goes into it, with the finding's paths, evidence, "Part of" and
      retired values.
    - ``unmapped_keys``: keys that are deliberately not published.

    Every map has a body, so a new finding field without a map change is published in it rather than dropped.
    ``coverage_errors`` lists the keys the map gets wrong. Several keys may share one native field, such as labels; a
    publisher whose destination can't take that says so in ``_destination_field_errors``.
    """

    fields: Mapping[str, WorkItemField]
    body: WorkItemField
    unmapped_keys: Collection[str] = frozenset()
    body_omit: frozenset[str] = field(init=False, repr=False, compare=False)
    """The keys that the body leaves out: the mapped keys and ``unmapped_keys``."""

    def __post_init__(self) -> None:
        """
        Freeze the map and work out what the body leaves out.

        Raises:
            TypeError: If ``unmapped_keys`` is a single string.
            ValueError: If the body isn't a ``RICH_TEXT`` field, or a key maps to the body's field.
        """
        if isinstance(self.unmapped_keys, str):
            raise TypeError("unmapped_keys must be a collection of keys, not one string.")
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))
        object.__setattr__(self, "unmapped_keys", frozenset(self.unmapped_keys))
        if self.body.kind != WorkItemFieldKind.RICH_TEXT:
            raise ValueError(f"The body '{self.body.name}' must be a rich_text field, not {self.body.kind}.")
        for key, target in self.fields.items():
            if target.name == self.body.name:
                raise ValueError(f"'{key}' maps to '{target.name}', which is the body.")
        object.__setattr__(self, "body_omit", frozenset(self.fields) | frozenset(self.unmapped_keys))

    @property
    def identifier_params(self) -> dict[str, Any]:
        """The map as a publisher's identifier records it, in a stable order."""
        return {
            "fields": {key: _field_params(target) for key, target in sorted(self.fields.items())},
            "body": _field_params(self.body),
            "unmapped_keys": sorted(self.unmapped_keys),
        }

    def coverage_errors(self, fields: FindingFields) -> list[str]:
        """
        List every way this map fails to publish the active finding fields.

        Every mapped or unmapped key must be a field or cascade level, including ``severity``, and no key may be both.
        Each mapped key must fit its native field's kind. A ``CHOICE`` field takes a choice field that takes no Other
        text. A ``TEXT`` field takes any field but a multiline one, and a ``RICH_TEXT`` field or the body takes any
        field; both publish the display text, so a choice field that takes Other text fits them.

        Args:
            fields (FindingFields): The active finding fields.

        Returns:
            list[str]: One sentence per problem, or none.
        """
        sources = {key: source for key, source, _ in _field_sources(fields)}
        mapped = set(self.fields)
        unmapped = set(self.unmapped_keys)
        errors = [f"'{key}' is both mapped and in unmapped_keys." for key in sorted(mapped & unmapped)]
        unknown = sorted((mapped | unmapped) - set(sources))
        errors.extend(f"'{key}' in the field map isn't a finding field or level." for key in unknown)
        for key, target in sorted(self.fields.items()):
            source = sources.get(key)
            if source is not None:
                error = _kind_error(key=key, target=target, source=source)
                if error is not None:
                    errors.append(error)
        return errors


def _kind_error(*, key: str, target: WorkItemField, source: FindingField) -> str | None:
    if target.kind == WorkItemFieldKind.CHOICE and not (
        source.type == FindingFieldType.CHOICE and not source.allow_other
    ):
        what = "takes Other text" if source.type == FindingFieldType.CHOICE else f"is a {source.type} field"
        return (
            f"'{key}' {what}, so it can't go to choice field '{target.name}'; map it to a text or rich_text field or "
            "leave it to the body."
        )
    if target.kind == WorkItemFieldKind.TEXT and source.type == FindingFieldType.MULTILINE:
        return (
            f"'{key}' is a multiline field, so it can't go to text field '{target.name}'; map it to a rich_text field "
            "or leave it to the body."
        )
    return None


def _field_sources(fields: FindingFields) -> Iterator[tuple[str, FindingField, int]]:
    """
    Pair every field and level key, including ``severity``, with the field it belongs to and its depth.

    The depth is 0 for the field's own key, then 1 for its first level, 2 for the next, and so on.

    Yields:
        tuple[str, FindingField, int]: Each key, its field and its depth, in dialog order.
    """
    for finding_field in (fields.severity, *fields.fields):
        yield finding_field.key, finding_field, 0
        for depth, (level_key, _) in enumerate(finding_field.levels, start=1):
            yield level_key, finding_field, depth


def _options_at(*, options: list[FindingFieldOption], depth: int) -> list[FindingFieldOption]:
    """
    List every option a choice field offers at one depth of its cascade, whatever the option above it.

    Returns:
        list[FindingFieldOption]: The options at that depth: the top-level options at depth 0.
    """
    level: list[FindingFieldOption] = options
    for _ in range(depth):
        level = [child for option in level for child in option.children]
    return level


def _field_params(target: WorkItemField) -> dict[str, str]:
    return {"name": target.name, "kind": target.kind.value}
