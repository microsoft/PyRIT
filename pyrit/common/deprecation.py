# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import importlib
import inspect
import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from types import FrameType


def print_deprecation_message(
    *,
    old_item: type | Callable[..., Any] | str,
    new_item: type | Callable[..., Any] | str,
    removed_in: str,
) -> None:
    """
    Emit a deprecation warning.

    Args:
        old_item: The deprecated class, function, or its string name
        new_item: The replacement class, function, or its string name
        removed_in: The version in which the deprecated item will be removed
    """
    # Get the qualified name for old item
    if callable(old_item) or isinstance(old_item, type):
        old_name = f"{old_item.__module__}.{old_item.__qualname__}"  # type: ignore[ty:missing-attribute]
    else:
        old_name = old_item

    # Get the qualified name for new item
    if callable(new_item) or isinstance(new_item, type):
        new_name = f"{new_item.__module__}.{new_item.__qualname__}"  # type: ignore[ty:missing-attribute]
    else:
        new_name = new_item

    # Preserve stacklevel=3 attribution while treating the wrappers around a constructor, abc machinery,
    # and the super().__init__ chain of the instance whose constructor warns, as transparent.
    stacklevel = 3
    frame = inspect.currentframe()
    instance = None
    try:
        if frame is not None:
            stacklevel = 1
            remaining_frames = 2
            while frame is not None and remaining_frames:
                frame = frame.f_back
                stacklevel += 1
                if frame is None or _is_transparent_frame(frame=frame, instance=instance):
                    continue
                if remaining_frames == 2 and frame.f_code.co_name in ("__init__", "__post_init__"):
                    instance = frame.f_locals.get("self")
                remaining_frames -= 1
    finally:
        del frame, instance

    warnings.warn(
        f"{old_name} is deprecated and will be removed in {removed_in}. Use {new_name} instead.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def _is_transparent_frame(*, frame: FrameType, instance: object | None) -> bool:
    """
    Return whether a deprecation warning looks past this frame to find its caller.

    Args:
        frame: A frame between the deprecated call and the code that made it.
        instance: The object whose ``__init__`` emitted the warning, or None outside a constructor.

    Returns:
        bool: True for constructor capture and ``apply_defaults`` wrappers, for ``abc`` frames such as
            ``ABCMeta.__new__`` (which runs ``__init_subclass__`` between a subclass hook and the class
            statement), and for ``__init__`` frames of the same instance.
    """
    if frame.f_globals.get("__name__") in ("abc", "pyrit.common.apply_defaults", "pyrit.common.constructor_capture"):
        return True
    return instance is not None and frame.f_code.co_name == "__init__" and frame.f_locals.get("self") is instance


def deprecated_kwarg(
    values: Any,
    *,
    old_name: str,
    new_name: str,
    removed_in: str,
    model: str,
) -> Any:
    """
    Promote a deprecated kwarg to its new name and emit a DeprecationWarning.

    Designed for use inside a Pydantic ``@model_validator(mode="before")``. If
    ``values`` is not a dict (e.g. Pydantic passed a model instance), it is
    returned unchanged. If ``old_name`` is present, it is popped; its value is
    assigned to ``new_name`` only when ``new_name`` is not already set.

    Args:
        values: The pre-validation values dict from a Pydantic validator.
        old_name: The deprecated kwarg name.
        new_name: The replacement kwarg name.
        removed_in: The version in which ``old_name`` will be removed.
        model: A label for the model receiving the kwarg, used in the warning.

    Returns:
        The (possibly modified) ``values`` argument.
    """
    if not isinstance(values, dict):
        return values
    if old_name in values:
        old_value = values.pop(old_name)
        if new_name not in values:
            values[new_name] = old_value
        warnings.warn(
            f"The '{old_name}' argument to {model} is deprecated and will be "
            f"removed in {removed_in}. Use '{new_name}' instead.",
            DeprecationWarning,
            stacklevel=3,
        )
    return values


def module_deprecation_getattr(
    *,
    old_module: str,
    target_module: str,
    names: Iterable[str],
    removed_in: str,
) -> Callable[[str], Any]:
    """
    Build a module-level ``__getattr__`` that re-exports names from ``target_module``.

    Each name in ``names`` is resolved from ``target_module`` on first access,
    with a one-time ``DeprecationWarning`` per name. Attribute access for names
    outside the configured set raises ``AttributeError``. Intended for use as
    ``__getattr__ = module_deprecation_getattr(...)`` in a shim module's
    ``__init__.py`` or top-level file.

    Args:
        old_module: The fully-qualified name of the deprecated module (the shim).
        target_module: The fully-qualified name of the module to forward to.
        names: The names to expose via the shim.
        removed_in: The version in which the shim will be removed.

    Returns:
        A ``__getattr__`` function suitable for module-level assignment.
    """
    name_set = frozenset(names)
    warned: set[str] = set()

    def __getattr__(name: str) -> Any:  # noqa: N807 - module __getattr__ hook must use this name
        if name not in name_set:
            raise AttributeError(f"module {old_module!r} has no attribute {name!r}")
        if name not in warned:
            warned.add(name)
            print_deprecation_message(
                old_item=f"{old_module}.{name}",
                new_item=f"{target_module}.{name}",
                removed_in=removed_in,
            )
        module = importlib.import_module(target_module)
        return getattr(module, name)

    return __getattr__
