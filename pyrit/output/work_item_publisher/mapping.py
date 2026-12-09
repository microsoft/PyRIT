# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Where each finding value goes in a work item: a native field, the item's body, or nowhere, on purpose."""

from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from pyrit.models import FindingField, FindingFields, FindingFieldType


class FieldKind(StrEnum):
    """What a destination field holds, whatever the tracker calls it."""

    CHOICE = "choice"
    """An option key, as stored, so the destination's values must equal the option keys."""
    TEXT = "text"
    """Plain text: an option's label, Other text or a typed value, as written."""
    RICH_TEXT = "rich_text"
    """Text written in the publisher's item format, such as HTML or Markdown."""


@dataclass(frozen=True)
class DestinationField:
    """A field of the destination's items that a finding value is written to, such as ``Custom.FindingSeverity``."""

    name: str
    kind: FieldKind

    def __post_init__(self) -> None:
        """
        Check the name and accept the kind's value as a string.

        Raises:
            ValueError: If the name is blank or the kind isn't a ``FieldKind``.
        """
        if not self.name.strip():
            raise ValueError("A destination field needs a name.")
        object.__setattr__(self, "kind", FieldKind(self.kind))


@dataclass(frozen=True)
class WorkItemFieldValue:
    """A finished value for one native field: the finding field's key, where it goes and what to write."""

    key: str
    field: DestinationField
    value: str


@dataclass(frozen=True)
class WorkItemContent:
    """
    What a publisher writes for one finding, rendered by the base class.

    ``values`` holds each mapped value that isn't empty, in field map order: an option key for a ``CHOICE`` field,
    plain text for a ``TEXT`` field and the item format's text for a ``RICH_TEXT`` field. ``body`` is the finding
    rendered in the item format without the mapped and unmapped keys, or None when the field map has no body.
    """

    values: tuple[WorkItemFieldValue, ...]
    body: str | None = None


@dataclass(frozen=True, kw_only=True)
class WorkItemFieldMap:
    """
    Sends each finding field and level key, including ``severity``, to one of three places.

    - ``fields``: a native field of the destination, with a kind that the finding field must fit.
    - ``body``: a ``RICH_TEXT`` field that takes the rest of the finding, such as a GitHub issue's body. Every key that
      is neither mapped nor in ``unmapped_keys`` goes into it, with the finding's paths, evidence, "Part of" and
      retired values.
    - ``unmapped_keys``: keys that are deliberately not published.

    ``coverage_errors`` lists every key that reaches none of them, so a new finding field without a map change fails
    a publisher's ``check_fields`` rather than being dropped. Several keys may share one native field, such as labels;
    a publisher whose destination can't take that says so in ``_destination_field_errors``.
    """

    fields: Mapping[str, DestinationField]
    body: DestinationField | None = None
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
        if self.body is not None:
            if self.body.kind != FieldKind.RICH_TEXT:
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
            "body": _field_params(self.body) if self.body is not None else None,
            "unmapped_keys": sorted(self.unmapped_keys),
        }

    def coverage_errors(self, fields: FindingFields) -> list[str]:
        """
        List every way this map fails to publish the active finding fields.

        Every field and cascade level, including ``severity``, must reach a native field, the body or
        ``unmapped_keys``, and each mapped key must fit its native field's kind. A ``CHOICE`` field takes a choice
        field that takes no Other text. A ``TEXT`` field takes any field but a multiline one, and a ``RICH_TEXT`` field
        or the body takes any field; both publish the display text, so a choice field that takes Other text fits them.

        Args:
            fields (FindingFields): The active finding fields.

        Returns:
            list[str]: One sentence per problem, or none.
        """
        sources = dict(_field_sources(fields))
        mapped = set(self.fields)
        unmapped = set(self.unmapped_keys)
        errors = []
        if self.body is None:
            errors.extend(
                f"Map '{key}' to a destination field, or list it in unmapped_keys."
                for key in sorted(set(sources) - mapped - unmapped)
            )
        errors.extend(f"'{key}' is both mapped and in unmapped_keys." for key in sorted(mapped & unmapped))
        unknown = sorted((mapped | unmapped) - set(sources))
        errors.extend(f"'{key}' in the field map isn't a finding field or level." for key in unknown)
        for key, target in sorted(self.fields.items()):
            source = sources.get(key)
            if source is not None:
                error = self._kind_error(key=key, target=target, source=source)
                if error is not None:
                    errors.append(error)
        return errors

    def _kind_error(self, *, key: str, target: DestinationField, source: FindingField) -> str | None:
        rest = " or leave it to the body" if self.body is not None else ""
        if target.kind == FieldKind.CHOICE and not (source.type == FindingFieldType.CHOICE and not source.allow_other):
            what = "takes Other text" if source.type == FindingFieldType.CHOICE else f"is a {source.type} field"
            return (
                f"'{key}' {what}, so it can't go to choice field '{target.name}'; map it to a text or rich_text "
                f"field{rest}."
            )
        if target.kind == FieldKind.TEXT and source.type == FindingFieldType.MULTILINE:
            return (
                f"'{key}' is a multiline field, so it can't go to text field '{target.name}'; map it to a rich_text "
                f"field{rest}."
            )
        return None


def _field_sources(fields: FindingFields) -> Iterator[tuple[str, FindingField]]:
    """
    Pair every field and level key, including ``severity``, with the field it belongs to.

    Yields:
        tuple[str, FindingField]: Each key and its field, in dialog order.
    """
    for finding_field in (fields.severity, *fields.fields):
        yield finding_field.key, finding_field
        for level_key, _ in finding_field.levels:
            yield level_key, finding_field


def _field_params(target: DestinationField) -> dict[str, str]:
    return {"name": target.name, "kind": target.kind.value}
