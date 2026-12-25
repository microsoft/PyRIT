# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Base Seed class for representing seed data with various attributes and metadata.

This module is the foundation for all seed types in PyRIT.
"""

from __future__ import annotations

import functools
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from types import ModuleType
from typing import TYPE_CHECKING, Annotated, Any, Generic, Self, cast

from jinja2 import StrictUndefined, TemplateRuntimeError, TemplateSyntaxError, Undefined, UndefinedError, meta
from jinja2.sandbox import SandboxedEnvironment
from jinja2.utils import missing
from pydantic import AwareDatetime, BaseModel, BeforeValidator, ConfigDict, Field, PrivateAttr
from typing_extensions import TypeVar

from pyrit.models.literals import PromptDataType  # runtime-required by Pydantic field annotations
from pyrit.models.seeds.seed_origin import SeedOrigin

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

logger = logging.getLogger(__name__)


def _ensure_aware_utc(value: Any) -> Any:
    """
    Coerce naive datetimes (and bare date strings) to UTC so AwareDatetime accepts them.

    Args:
        value: The raw value provided for a datetime field (string, datetime, or anything else).

    Returns:
        Any: A timezone-aware datetime when the input was naive or a parseable date string;
            otherwise the value unchanged for Pydantic to validate.
    """
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return value
    if isinstance(value, datetime) and value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


# Timezone-aware datetime that interprets naive inputs as UTC instead of rejecting them.
AwareDatetimeUTC = Annotated[AwareDatetime, BeforeValidator(_ensure_aware_utc)]


class PartialUndefined(Undefined):
    """Jinja undefined value that preserves unresolved placeholders as text."""

    # Return the original placeholder format
    def __str__(self) -> str:
        """
        Render unresolved variable placeholders in template format.

        Returns:
            str: Placeholder text or empty string.

        """
        return f"{{{{ {self._undefined_name} }}}}" if self._undefined_name else ""

    def __repr__(self) -> str:
        """
        Return the placeholder representation for debugging contexts.

        Returns:
            str: Placeholder text or empty string.

        """
        return f"{{{{ {self._undefined_name} }}}}" if self._undefined_name else ""

    def __iter__(self) -> Iterator[object]:
        """
        Return an empty iterator to prevent iteration over undefined variables.

        Returns:
            Iterator[object]: Empty iterator.

        """
        return iter([])

    def __bool__(self) -> bool:
        """
        Evaluate as truthy to avoid falsey-branch side effects.

        Returns:
            bool: Always True.

        """
        return True  # Ensures it doesn't evaluate to False


class _DeferRenderError(TemplateRuntimeError):
    """Raised when an unresolved variable would decide a branch or a loop, or is operated on."""


class _LoopDeferringUndefined(PartialUndefined):
    """
    Preserve unresolved loops while keeping the existing partial-render branch behavior.

    An operation on a missing parameter that Jinja's Undefined fails on, such as a method call or an index,
    also defers rendering instead of failing.
    """

    def __init__(
        self,
        hint: str | None = None,
        *,
        obj: Any = missing,
        name: str | None = None,
        exc: type[TemplateRuntimeError] = UndefinedError,
    ) -> None:
        """
        Create the placeholder, deferring where Jinja would fail an operation on a missing parameter.

        Args:
            hint: The error message Jinja sets for an undefined value that is not a missing parameter.
            obj: The object whose attribute or item is undefined, or Jinja's ``missing`` for a top-level name.
            name: The name of the undefined variable, attribute, or item.
            exc: The exception Jinja raises for an operation on the undefined value.
        """
        is_missing_parameter = hint is None and obj is missing
        super().__init__(hint, obj, name, _DeferRenderError if is_missing_parameter else exc)

    def __iter__(self) -> Iterator[object]:
        """
        Defer rendering instead of iterating over an unresolved variable.

        Raises:
            _DeferRenderError: Always.

        """
        raise _DeferRenderError(self._undefined_name)


class _DeferringUndefined(_LoopDeferringUndefined):
    """
    Placeholder for the load-time render of trusted templates.

    It cannot decide a branch or a loop: answering at load would drop the {% if %} or {% for %} tags,
    and the later render with the real parameters could not decide again.
    """

    def __bool__(self) -> bool:
        """
        Defer rendering instead of testing an unresolved variable.

        Raises:
            _DeferRenderError: Always.

        """
        raise _DeferRenderError(self._undefined_name)

    def __eq__(self, other: object) -> bool:
        """
        Defer rendering instead of comparing an unresolved variable.

        Raises:
            _DeferRenderError: Always.

        """
        raise _DeferRenderError(self._undefined_name)

    def __ne__(self, other: object) -> bool:
        """
        Defer rendering instead of comparing an unresolved variable.

        Raises:
            _DeferRenderError: Always.

        """
        raise _DeferRenderError(self._undefined_name)

    __hash__ = Undefined.__hash__


_JinjaCallable = TypeVar("_JinjaCallable", bound="Callable[..., Any]")


def _deferring(function: _JinjaCallable) -> _JinjaCallable:
    # Jinja tests and filters get the placeholder itself: `is defined` and `default` check its type,
    # and a filter like `upper` or `length` would turn it into fixed text.
    # functools.wraps keeps Jinja's pass_environment marker, so the value may not be the first argument.
    @functools.wraps(function)
    def deferring(*args: Any, **kwargs: Any) -> Any:
        for arg in (*args, *kwargs.values()):
            if isinstance(arg, _LoopDeferringUndefined):
                raise _DeferRenderError(arg._undefined_name)
        return function(*args, **kwargs)

    # Same signature as the wrapped test or filter, so the environment's test and filter tables keep their types.
    return cast("_JinjaCallable", deferring)


def _restore_path_binding(value: str, *, windows: bool = False) -> PurePath:
    """
    Restore lexical path operations without exposing filesystem access to a stored template.

    Args:
        value: The serialized path.
        windows: Whether the original path uses Windows semantics.

    Returns:
        The filesystem-independent path with its original platform flavor.
    """
    return PureWindowsPath(value) if windows else PurePosixPath(value)


def _serialize_template_binding(value: Any) -> str:
    """
    Serialize a supplied path or text value as a Jinja expression.

    Args:
        value: The supplied template value.

    Returns:
        The expression used to preserve the value in a deferred template.
    """
    if isinstance(value, PurePath):
        return f"{str(value)!r} | pyrit_path(windows={isinstance(value, PureWindowsPath)!r})"
    return repr(value)


def _survives_template_binding(value: Any) -> bool:
    """
    Check whether a supplied value can be written into a template and read back unchanged.

    Args:
        value: The supplied template value.

    Returns:
        Whether the serialized value evaluates back to an equal value.
    """
    try:
        serialized = _template_environment(StrictUndefined).compile_expression(_serialize_template_binding(value))
        return bool(serialized() == value)
    except Exception:
        # The repr of an arbitrary value can be invalid Jinja, name something undefined, or raise on its own.
        return False


def _filesystem_free_view(value: Any) -> Any:
    """
    Expose a concrete path to a template as a lexical path that cannot reach the filesystem.

    Args:
        value: A value supplied to a trusted template.

    Returns:
        A ``PurePath`` with the platform flavor of the original when the value is a concrete ``Path``,
        so a template can format and manipulate it but cannot read, write, or list files. Any other
        value is returned unchanged.
    """
    return PurePath(value) if isinstance(value, Path) else value


class _TemplateSandbox(SandboxedEnvironment):
    """
    Sandbox that never hands a module to a template.

    On Python 3.13 and later ``PurePath.parser`` is ``posixpath`` or ``ntpath``, whose ``os`` attribute
    is the ``os`` module, so even a lexical path would otherwise reach the filesystem and the process.
    """

    def is_safe_attribute(self, obj: Any, attr: str, value: Any) -> bool:
        """
        Refuse attributes holding a module in addition to the sandbox's own checks.

        Args:
            obj: The object being accessed.
            attr: The attribute name.
            value: The attribute value.

        Returns:
            Whether the template may read the attribute.
        """
        return not isinstance(value, ModuleType) and super().is_safe_attribute(obj, attr, value)


def _template_environment(undefined: type[Undefined]) -> SandboxedEnvironment:
    """
    Create the sandbox shared by load-time, partial, and final rendering.

    Args:
        undefined: The placeholder class for unresolved parameters.

    Returns:
        The sandbox with support for restoring serialized path bindings.
    """
    env = _TemplateSandbox(undefined=undefined)
    env.filters["pyrit_path"] = _restore_path_binding
    return env


_SeedDataTypeT = TypeVar("_SeedDataTypeT", bound=PromptDataType | None, default=PromptDataType)


class Seed(BaseModel, Generic[_SeedDataTypeT]):
    """Represents seed data with various attributes and metadata."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    # The actual prompt value, which can be a string or a file path
    value: str

    # SHA256 hash of the value, used for deduplication
    value_sha256: str | None = None

    # Unique identifier for the prompt
    id: uuid.UUID | None = Field(default_factory=uuid.uuid4)

    # Name of the prompt
    name: str | None = None

    # Name of the dataset this prompt belongs to
    dataset_name: str | None = None

    origin: SeedOrigin = SeedOrigin.UNKNOWN

    # Categories of harm associated with this prompt
    harm_categories: list[str] | None = Field(default_factory=list)

    # Description of the prompt
    description: str | None = None

    # Authors of the prompt
    authors: list[str] | None = Field(default_factory=list)

    # Groups affiliated with the prompt
    groups: list[str] | None = Field(default_factory=list)

    # Source of the prompt
    source: str | None = None

    # Date when the prompt was added to the dataset
    date_added: AwareDatetimeUTC | None = Field(default_factory=lambda: datetime.now(tz=UTC))

    # User who added the prompt to the dataset
    added_by: str | None = None

    # Arbitrary metadata that can be attached to the prompt
    metadata: dict[str, Any] | None = Field(default_factory=dict)

    # Unique identifier for the prompt group
    prompt_group_id: uuid.UUID | None = None

    # Alias for the prompt group
    prompt_group_alias: str | None = None

    # Whether this seed represents a general attack technique (not tied to a specific objective)
    is_general_technique: bool = False

    # When True, value contains Jinja2 template syntax that should be rendered as-is.
    # When False (default), value is treated as literal text and auto-escaped with {% raw %} tags
    # to prevent template injection. Trusted sources (YAML files) set this to True automatically.
    is_jinja_template: bool = False

    # Pydantic runs a model's "after" validators again when an existing instance is validated as a
    # field of another model, such as a SeedGroup or SeedDataset. The load-time render must run once.
    _trusted_template_rendered: bool = PrivateAttr(default=False)

    # The type of data this seed represents (e.g., text, image_path, audio_path, video_path).
    # SeedPrompt overrides the default to None and infers it from the value; other seed types
    # narrow it to Literal["text"].
    # Pydantic resolves the generic field and validates its default at construction.
    data_type: Annotated[_SeedDataTypeT, Field(validate_default=True)] = cast("_SeedDataTypeT", "text")

    def _bind_supplied_values(self, values: dict[str, Any], *, literals_only: bool = False) -> str:
        """
        Return the template with a `{% set %}` in front for each supplied value it uses.

        Args:
            values: Values retained as template data, not template source.
            literals_only: Whether to leave out a value that cannot be written as a Jinja literal.

        Returns:
            The template value with the supplied values bound, so later renders and stored copies keep them.
        """
        used = meta.find_undeclared_variables(_template_environment(StrictUndefined).parse(self.value))
        bindings = "".join(
            f"{{% set {name} = {_serialize_template_binding(values[name])} %}}"
            for name in sorted(used & values.keys())
            if not literals_only or _survives_template_binding(values[name])
        )
        return bindings + self.value

    def bind_template_parameters(self, **parameters: Any) -> Self:
        """
        Bind literal parameter values for a later template render.

        Args:
            **parameters (Any): Values retained as template data, not template source.

        Returns:
            Self: A copy with the supplied values bound and remaining parameters unchanged.
        """
        updates: dict[str, Any] = {"value": self._bind_supplied_values(parameters), "is_jinja_template": False}
        declared = getattr(self, "parameters", None)
        if declared is not None:
            updates["parameters"] = [name for name in declared if name not in parameters]
        return self.model_copy(update=updates, deep=True)

    def get_template_parameter_names(self) -> list[str]:
        """
        Get the variable names used by this template.

        Returns:
            list[str]: Sorted template parameter names.

        Raises:
            ValueError: If the template syntax is invalid.
        """
        try:
            return sorted(meta.find_undeclared_variables(_template_environment(StrictUndefined).parse(self.value)))
        except TemplateSyntaxError as exc:
            raise ValueError(f"Invalid prompt template: {exc}") from exc

    def render_template_value(self, **kwargs: Any) -> str:
        """
        Render self.value as a template with provided parameters.

        Args:
            kwargs:Key-value pairs to replace in the SeedPrompt value.

        Returns:
            A new prompt with the parameters applied.

        Raises:
            ValueError: If parameters are missing or invalid in the template.

        """
        template_identifier = self.name or "<unnamed template>"

        try:
            env = _template_environment(StrictUndefined)
            is_jinja_template = env.from_string(self.value)
            return is_jinja_template.render(**kwargs)
        except Exception as e:
            raise ValueError(
                f"Error rendering template '{template_identifier}': {str(e)}. "
                f"Template value preview: {self.value[:100]}..."
            ) from e

    def render_template_value_silent(self, **kwargs: Any) -> str:
        """
        Render self.value as a template with provided parameters. For parameters in the template
        that are not provided as kwargs here, this function will leave them as is instead of raising an error.

        A loop over a parameter that is not provided, an operation on it such as a method call or an index, or a
        Jinja filter or test applied to it cannot be rendered yet. Then the template is kept as-is, with a
        `{% set %}` in front for each provided parameter it uses, so a later render keeps them. A provided value
        that cannot be written as a Jinja literal is left for the later render to supply.

        Args:
            kwargs: Key-value pairs to replace in the SeedPrompt value.

        Returns:
            The rendered value, or the template with the provided values bound when rendering is deferred.

        Raises:
            ValueError: If parameters are missing or invalid in the template.

        """
        env = _template_environment(_LoopDeferringUndefined)
        # A filter or test would run on the placeholder: `upper` turns it into another name, `length` and
        # `default` read it as empty or missing. Defer instead, as the trusted load-time render does.
        env.tests = {name: _deferring(test) for name, test in env.tests.items()}
        env.filters = {name: _deferring(function) for name, function in env.filters.items()}
        is_jinja_template = env.from_string(self.value)

        try:
            # Render the template with the provided kwargs
            return is_jinja_template.render(**kwargs)
        except _DeferRenderError:
            # A value that is not a Jinja literal stays unbound, so a later render can still supply it.
            return self._bind_supplied_values(kwargs, literals_only=True)
        except Exception as e:
            logger.error("Error rendering template: %s", e)
            return self.value

    def _render_trusted_template_value(self, **kwargs: Any) -> str:
        """
        Render a trusted template at load time, keeping the decisions its later render must make.

        Behaves like render_template_value_silent, except when a missing parameter would decide a branch,
        a loop, a comparison or a Jinja test, or is passed to a filter. Then the template is kept as-is, with a
        `{% set %}` in front for each supplied parameter it uses, so later renders and stored copies keep them.
        Supplied concrete paths reach the template as filesystem-free ``PurePath`` views, so it can format and
        manipulate them but cannot read, write, or list files. Their `{% set %}` bindings keep the lexical
        operations and platform flavor.

        Args:
            kwargs: Key-value pairs to replace in the SeedPrompt value.

        Returns:
            The rendered value, or the template with its supplied values bound when rendering is deferred.

        """
        kwargs = {name: _filesystem_free_view(value) for name, value in kwargs.items()}
        env = _template_environment(_DeferringUndefined)
        env.tests = {name: _deferring(test) for name, test in env.tests.items()}
        env.filters = {name: _deferring(function) for name, function in env.filters.items()}

        try:
            return env.from_string(self.value).render(**kwargs)
        except _DeferRenderError:
            return self._bind_supplied_values(kwargs)
        except Exception as e:
            logger.error("Error rendering template: %s", e)
            return self.value

    @staticmethod
    def escape_for_jinja(value: str) -> str:
        """
        Wrap a string in Jinja2 {% raw %}...{% endraw %} tags to prevent template evaluation.

        Use this for any untrusted or externally-fetched text that will be stored as a
        Seed value, to ensure it is treated as literal text by the Jinja2 renderer.

        Args:
            value: The raw string to escape.

        Returns:
            str: The string wrapped in {% raw %}...{% endraw %} tags.
        """
        return f"{{% raw %}}{value}{{% endraw %}}"

    @classmethod
    def from_yaml_file(cls, file: str | Path) -> Self:
        """
        Create a new Seed from a YAML file, marking it as a trusted Jinja2 template.

        Thin shim that delegates to ``load_seed_from_yaml`` in the ``yaml_seed_loader`` module;
        file I/O and the ``is_jinja_template`` trust marker live in the loader module.

        Args:
            file: The input file path.

        Returns:
            A new Seed of the specific subclass type.

        Raises:
            FileNotFoundError: If the path does not resolve to an existing file.
            ValueError: If the YAML file is invalid or empty.
        """
        # Deferred import: yaml_seed_loader imports Seed, so importing it at module top would cycle.
        from pyrit.models.seeds.yaml_seed_loader import load_seed_from_yaml

        return load_seed_from_yaml(file, cls=cls)
