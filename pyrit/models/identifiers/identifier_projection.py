# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Marker-driven projections of component identifiers.

The strongly-typed identifier classes declare, on their own fields, which
parameters describe *behavior* and which are merely *operational* (endpoints,
deployment names, rate limits). This module reads those ``Evaluate.*`` markers
and provides:

* the marker-introspection helpers shared by the eval-hash engine, and
* ``project_behavioral_identity`` — the behavioral view of an identifier tree.

``project_behavioral_identity`` is deliberately **not** the eval-hash
projection. The eval hash may narrow a child further than its own type does
(``AttackIdentifier.objective_target`` restricts the target to ``temperature``
and ``reasoning_effort`` so that two attacks hash alike when only the target's
model differs). That
narrowing is a hashing decision, not a statement that the rest of the child's
configuration is uninteresting. The behavioral projection therefore honors each
component's own markers and each parent's ``Exclude``, but ignores parent-side
``only_params`` narrowing, so every component reports the full behavior it
declares.
"""

from __future__ import annotations

from typing import Any, get_args, get_origin

from pyrit.models.identifiers.component_identifier import ComponentIdentifier
from pyrit.models.identifiers.evaluation_markers import EvalMarker, Exclude, Include, Unwrap
from pyrit.models.identifiers.target_identifier import TargetIdentifier
from pyrit.models.parameter import ComponentType


def resolve_child_type(annotation: Any) -> type[ComponentIdentifier]:
    """
    Resolve the ``ComponentIdentifier`` subclass a child field annotation denotes.

    Args:
        annotation (Any): A resolved child field annotation, e.g.
            ``TargetIdentifier | None`` or ``list[TargetIdentifier]``.

    Returns:
        type[ComponentIdentifier]: The referenced identifier subclass.

    Raises:
        TypeError: If no ``ComponentIdentifier`` subclass can be resolved.
    """
    if get_origin(annotation) is list:
        args = get_args(annotation)
        inner = args[0] if args else None
        if isinstance(inner, type) and issubclass(inner, ComponentIdentifier):
            return inner

    for candidate in get_args(annotation) or (annotation,):
        if isinstance(candidate, type) and issubclass(candidate, ComponentIdentifier):
            return candidate

    raise TypeError(f"Could not resolve a child identifier type from annotation {annotation!r}")


def field_marker(model_cls: type[ComponentIdentifier], field_name: str) -> EvalMarker | None:
    """Return the ``EvalMarker`` attached to a field, or ``None`` if unmarked or not a field."""
    field = model_cls.model_fields.get(field_name)
    for meta in field.metadata if field else ():
        if isinstance(meta, EvalMarker):
            return meta
    return None


def type_param_projection(
    model_cls: type[ComponentIdentifier],
) -> tuple[frozenset[str] | None, frozenset[str] | None, dict[str, str] | None]:
    """
    Project a type's own param-field markers into ``(included_params, excluded_params, fallbacks)``.

    An unmarked or ``Include`` param is kept; ``Exclude`` drops it. When the type has no
    excluded params, every param is kept. Otherwise ``eval_keeps_undeclared_params`` picks
    the projection: by default the kept declared fields become an allow-list
    (``included_params``), and with it set only the excluded fields are dropped
    (``excluded_params``), so params without a declared field are kept.

    Returns:
        tuple[frozenset[str] | None, frozenset[str] | None, dict[str, str] | None]: The
            included param names (``None`` for no allow-list), the excluded param names
            (``None`` for no deny-list), and the per-param fallbacks (``None`` when there
            are none).
    """
    included: list[str] = []
    excluded: list[str] = []
    fallbacks: dict[str, str] = {}
    for name in model_cls._promoted_param_fields():
        marker = field_marker(model_cls, name)
        if isinstance(marker, Exclude):
            excluded.append(name)
            continue
        included.append(name)
        if isinstance(marker, Include) and marker.fallback is not None:
            fallbacks[name] = marker.fallback
    if not excluded:
        return None, None, (fallbacks or None)
    if model_cls.eval_keeps_undeclared_params:
        return None, frozenset(excluded), (fallbacks or None)
    return frozenset(included), None, (fallbacks or None)


def type_unwrap_field(model_cls: type[ComponentIdentifier]) -> str | None:
    """Return the name of the type's ``Evaluate.Unwrap()`` child field, if any."""
    for name in model_cls._promoted_child_fields():
        if isinstance(field_marker(model_cls, name), Unwrap):
            return name
    return None


def child_slot_types(model_cls: type[ComponentIdentifier]) -> dict[str, type[ComponentIdentifier]]:
    """
    Map each child slot a type declares to the identifier type whose markers govern it.

    A slot is a promoted child field or a target in ``constructor_references``. The
    declaration decides the type, so a target is projected as a target even when the
    stored instance was rehydrated as a plain ``ComponentIdentifier``.

    Returns:
        dict[str, type[ComponentIdentifier]]: The governing type of each slot, by name.
    """
    slot_types = {
        name: resolve_child_type(model_cls.model_fields[name].annotation) for name in model_cls._promoted_child_fields()
    }
    for name, component_type in model_cls.constructor_references.items():
        if component_type is ComponentType.TARGET:
            slot_types.setdefault(name, TargetIdentifier)
    return slot_types


def project_behavioral_identity(
    identifier: ComponentIdentifier,
    *,
    identifier_type: type[ComponentIdentifier],
) -> ComponentIdentifier:
    """
    Return the behavioral view of an identifier tree.

    Each component is filtered by its own typed markers, so operational params
    (endpoints, deployment names, rate limits) are dropped and declared
    fallbacks are applied. A parent may drop a child outright with
    ``Evaluate.Exclude``; wrapper slots marked ``Evaluate.Unwrap`` are replaced
    by their first inner component.

    Args:
        identifier: The full component identifier to project.
        identifier_type: The typed identifier schema for the root component.

    Returns:
        ComponentIdentifier: A tree containing only behavior-defining details.
    """
    unwrap_field = type_unwrap_field(identifier_type)
    if unwrap_field:
        inner_identifiers = identifier.get_child_list(unwrap_field)
        if inner_identifiers:
            inner_type = resolve_child_type(identifier_type.model_fields[unwrap_field].annotation)
            return project_behavioral_identity(inner_identifiers[0], identifier_type=inner_type)

    included_params, excluded_params, param_fallbacks = type_param_projection(identifier_type)
    parameters = {
        name: value
        for name, value in identifier.params.items()
        if value is not None
        and (included_params is None or name in included_params)
        and (excluded_params is None or name not in excluded_params)
    }
    for primary_name, fallback_name in (param_fallbacks or {}).items():
        primary_value = parameters.get(primary_name)
        if primary_value is None or primary_value == "":
            fallback_value = identifier.params.get(fallback_name)
            if fallback_value is not None and fallback_value != "":
                parameters[primary_name] = fallback_value

    slot_types = child_slot_types(identifier_type)
    children: dict[str, ComponentIdentifier | list[ComponentIdentifier]] = {}
    for child_name, child_value in identifier.children.items():
        if child_name in slot_types and isinstance(field_marker(identifier_type, child_name), Exclude):
            continue

        child_identifiers = child_value if isinstance(child_value, list) else [child_value]
        projected_children = [
            project_behavioral_identity(child, identifier_type=slot_types.get(child_name, type(child)))
            for child in child_identifiers
        ]
        children[child_name] = projected_children if isinstance(child_value, list) else projected_children[0]

    return ComponentIdentifier(
        class_name=identifier.class_name,
        class_module=identifier.class_module,
        params=parameters,
        children=children,
    )
