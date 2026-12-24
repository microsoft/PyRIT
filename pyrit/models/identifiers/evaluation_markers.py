# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Field-level evaluation markers for strongly-typed identifiers.

These markers are attached to identifier fields via ``typing.Annotated``
metadata and declare — on the identifier itself — what feeds the *eval hash*
(behavioral equivalence), as opposed to the full identity hash. The
``evaluation_identifier`` module derives the eval engine's per-child rules from
these markers, so the typed identifier classes are the single source of truth.

Usage::

    class TargetIdentifier(ComponentIdentifier):
        endpoint: Annotated[str | None, Evaluate.Exclude()] = None
        underlying_model_name: Annotated[str | None, Evaluate.Include(fallback="model_name")] = None
        temperature: Annotated[float | None, Evaluate.Include()] = None
        targets: Annotated[list["TargetIdentifier"], Evaluate.Unwrap()] = Field(default_factory=list)

Semantics:

* On a **scalar (param) field**:
  * ``Evaluate.Include()`` — keep this param in the eval hash (the default for an
    unmarked field). ``fallback`` names another param whose value is substituted
    when this one is missing or empty.
  * ``Evaluate.Exclude()`` — drop this param from the eval hash. By default, a type
    with an excluded param keeps only its other declared params (an allow-list, as
    targets use). A type that sets ``eval_keeps_undeclared_params`` also keeps
    params without a declared field and drops only the excluded ones (as scorers do).
* On a **child (identifier) field**:
  * ``Evaluate.Include()`` — include the child, projecting its subtree with the
    child type's own markers (the default for an unmarked field). ``only_params``
    overrides that projection for this slot, restricting the child subtree to the
    named params (propagating downward). ``unordered_when`` names a parent param
    that must be exactly ``True`` to sort the projected child hashes. Duplicates
    are retained; stored child order and the content hash are not changed.
    ``omit_when_equal_to`` names a sibling child slot whose projected hash
    causes this child to be dropped from the eval hash when equal (e.g. a
    secondary target that defaults to ``prompt_target``).
  * ``Evaluate.Exclude()`` — drop the child entirely from the eval hash.
  * ``Evaluate.Unwrap()`` — mark a wrapper passthrough slot. When an identifier of
    the owning type is projected as a behavioral child, the eval hash "looks
    through" this slot and substitutes its first element (e.g. ``RoundRobinTarget``
    → its inner target). Affects the eval hash only; the identity hash keeps the
    wrapper distinct.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalMarker:
    """Base class for all ``Evaluate.*`` field markers."""


@dataclass(frozen=True)
class Include(EvalMarker):
    """
    Include a field in the eval hash.

    Args:
        fallback (str | None): For a param field, the name of another param whose
            value is used when this param is missing or an empty string. ``None``
            means no fallback.
        only_params (frozenset[str] | None): For a child field, restrict the
            child's subtree to these param names (overriding the child type's own
            projection and propagating downward). ``None`` means use the child
            type's own projection.
        unordered_when (str | None): For a child field, the parent boolean param
            that opts this list into order-independent evaluation identity.
            Missing or non-true values keep the list ordered.
        omit_when_equal_to (str | None): For a child field, a sibling child slot
            name. When both are present in the eval dict with the same projected
            hash, this child is omitted from the eval hash.
    """

    fallback: str | None = None
    only_params: frozenset[str] | None = None
    unordered_when: str | None = None
    omit_when_equal_to: str | None = None


@dataclass(frozen=True)
class Exclude(EvalMarker):
    """Drop a field (param or child) from the eval hash."""


@dataclass(frozen=True)
class Unwrap(EvalMarker):
    """
    Mark a wrapper passthrough child slot.

    Declared on the list-valued child field that holds inner components of a
    wrapper (e.g. ``TargetIdentifier.targets``). When an identifier of the owning
    type is projected as a behavioral child — or as an eval root — the eval hash
    substitutes the first element of this slot in place of the wrapper.
    """


class Evaluate:
    """Namespace for the field-level evaluation markers (see module docstring)."""

    Include = Include
    Exclude = Exclude
    Unwrap = Unwrap
