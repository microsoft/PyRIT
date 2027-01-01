# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging

import pytest

from pyrit.common import (
    REQUIRED_VALUE,
    DefaultValueScope,
    apply_defaults,
    get_global_default_values,
    reset_default_values,
    set_default_value,
)
from pyrit.common.apply_defaults import (
    GlobalDefaultValues,
    resolve_constructor_defaults,
    set_global_variable,
)


@pytest.fixture(autouse=True)
def _reset_defaults():
    reset_default_values()
    yield
    reset_default_values()


class _Base:
    @apply_defaults
    def __init__(self, *, name: str | None = None, count: int = 5) -> None:
        self.name = name
        self.count = count


class _Child(_Base):
    pass


class _WithRequired:
    @apply_defaults
    def __init__(self, *, target: str = REQUIRED_VALUE) -> None:
        self.target = target


class _Undecorated:
    def __init__(self, *, count: int | None = None) -> None:
        self.count = count


@pytest.mark.parametrize("class_type", [_Base, _Child])
@pytest.mark.parametrize("arguments", [{}, {"name": None}, {"name": "explicit", "count": 0}])
def test_deferred_defaults_match_decorated_constructor(
    *, class_type: type[_Base], arguments: dict[str, object]
) -> None:
    set_default_value(class_type=_Base, parameter_name="name", value="configured")
    set_default_value(class_type=_Base, parameter_name="count", value=42)
    original = arguments.copy()
    resolved = resolve_constructor_defaults(class_type=class_type, arguments=arguments, excluded_parameters=set())
    direct = class_type(**arguments)
    assert resolved == {"name": direct.name, "count": direct.count}
    assert arguments == original


def test_deferred_defaults_skip_execution_inputs() -> None:
    resolved = resolve_constructor_defaults(
        class_type=_WithRequired, arguments={"target": None}, excluded_parameters={"target"}
    )
    assert resolved == {}


def test_deferred_defaults_reject_unresolved_required_placeholder() -> None:
    with pytest.raises(ValueError, match="target is required"):
        resolve_constructor_defaults(class_type=_WithRequired, arguments={}, excluded_parameters=set())


def test_deferred_defaults_do_not_apply_to_undecorated_constructor() -> None:
    set_default_value(class_type=_Base, parameter_name="count", value=42)
    resolved = resolve_constructor_defaults(
        class_type=_Undecorated, arguments={"count": None}, excluded_parameters=set()
    )
    assert resolved == {"count": _Undecorated(count=None).count}


def test_set_default_value_rejects_a_class_without_the_decorator() -> None:
    with pytest.raises(ValueError, match="_Undecorated doesn't accept default values.*Pass 'count' to its constructor"):
        set_default_value(class_type=_Undecorated, parameter_name="count", value=42)
    assert get_global_default_values().all_defaults == {}


def test_set_default_value_accepts_a_subclass_that_inherits_the_constructor() -> None:
    class Inherits(_Base):
        pass

    set_default_value(class_type=Inherits, parameter_name="name", value="inherited")

    assert Inherits().name == "inherited"


# --- _RequiredValueSentinel ---


def test_required_value_sentinel_repr():
    assert repr(REQUIRED_VALUE) == "REQUIRED_VALUE"


def test_required_value_sentinel_is_falsy():
    assert not REQUIRED_VALUE


# --- DefaultValueScope ---


def test_default_value_scope_hash_equal():
    s1 = DefaultValueScope(class_type=_Base, parameter_name="name", include_subclasses=True)
    s2 = DefaultValueScope(class_type=_Base, parameter_name="name", include_subclasses=True)
    assert hash(s1) == hash(s2)


def test_default_value_scope_hash_differs_on_param():
    s1 = DefaultValueScope(class_type=_Base, parameter_name="name")
    s2 = DefaultValueScope(class_type=_Base, parameter_name="count")
    assert hash(s1) != hash(s2)


# --- GlobalDefaultValues ---


def test_global_default_values_set_and_get():
    registry = GlobalDefaultValues()
    registry.set_default_value(class_type=_Base, parameter_name="name", value="hello")
    found, val = registry.get_default_value(class_type=_Base, parameter_name="name")
    assert found is True
    assert val == "hello"


def test_global_default_values_not_found():
    registry = GlobalDefaultValues()
    found, val = registry.get_default_value(class_type=_Base, parameter_name="name")
    assert found is False
    assert val is None


def test_global_default_values_subclass_inheritance():
    registry = GlobalDefaultValues()
    registry.set_default_value(class_type=_Base, parameter_name="name", value="inherited")
    found, val = registry.get_default_value(class_type=_Child, parameter_name="name")
    assert found is True
    assert val == "inherited"


def test_global_default_values_no_subclass_when_disabled():
    registry = GlobalDefaultValues()
    registry.set_default_value(class_type=_Base, parameter_name="name", value="no-inherit", include_subclasses=False)
    found, val = registry.get_default_value(class_type=_Child, parameter_name="name")
    assert found is False


def test_global_default_values_no_subclass_still_applies_to_base():
    registry = GlobalDefaultValues()
    registry.set_default_value(class_type=_Base, parameter_name="name", value="no-inherit", include_subclasses=False)
    found, val = registry.get_default_value(class_type=_Base, parameter_name="name")
    assert found is True
    assert val == "no-inherit"
    child = _Child()
    assert child.name is None


def test_global_default_values_mixed_flags_same_param():
    registry = GlobalDefaultValues()
    registry.set_default_value(class_type=_Base, parameter_name="name", value="base-only", include_subclasses=False)
    registry.set_default_value(class_type=_Child, parameter_name="name", value="child-default")
    found, val = registry.get_default_value(class_type=_Base, parameter_name="name")
    assert found is True and val == "base-only"
    found, val = registry.get_default_value(class_type=_Child, parameter_name="name")
    assert found is True and val == "child-default"


def test_global_default_values_reset():
    registry = GlobalDefaultValues()
    registry.set_default_value(class_type=_Base, parameter_name="name", value="x")
    registry.reset_defaults()
    assert registry.all_defaults == {}


def test_global_default_values_all_defaults_returns_copy():
    registry = GlobalDefaultValues()
    registry.set_default_value(class_type=_Base, parameter_name="name", value="x")
    copy = registry.all_defaults
    copy.clear()
    assert len(registry.all_defaults) == 1


# --- Module-level helpers ---


def test_get_global_default_values_returns_instance():
    assert isinstance(get_global_default_values(), GlobalDefaultValues)


def test_set_default_value_module_function():
    set_default_value(class_type=_Base, parameter_name="name", value="mod")
    found, val = get_global_default_values().get_default_value(class_type=_Base, parameter_name="name")
    assert found is True
    assert val == "mod"


def test_reset_default_values_clears():
    set_default_value(class_type=_Base, parameter_name="name", value="clear")
    reset_default_values()
    found, _ = get_global_default_values().get_default_value(class_type=_Base, parameter_name="name")
    assert found is False


def test_set_global_variable():
    import sys

    set_global_variable(name="_test_sentinel_var", value=42)
    assert sys.modules["__main__"].__dict__["_test_sentinel_var"] == 42
    del sys.modules["__main__"].__dict__["_test_sentinel_var"]


# --- @apply_defaults decorator ---


def test_apply_defaults_uses_explicit_args():
    obj = _Base(name="explicit", count=10)
    assert obj.name == "explicit"
    assert obj.count == 10


def test_apply_defaults_uses_registered_default_when_none():
    set_default_value(class_type=_Base, parameter_name="name", value="default_name")
    obj = _Base()
    assert obj.name == "default_name"


def test_apply_defaults_explicit_overrides_registered():
    set_default_value(class_type=_Base, parameter_name="name", value="default_name")
    obj = _Base(name="explicit")
    assert obj.name == "explicit"


def test_apply_defaults_inherits_to_subclass():
    set_default_value(class_type=_Base, parameter_name="name", value="parent_default")
    obj = _Child()
    assert obj.name == "parent_default"


def test_apply_defaults_required_value_raises_when_missing():
    with pytest.raises(ValueError, match="target is required"):
        _WithRequired()


def test_apply_defaults_required_value_satisfied_by_registered():
    set_default_value(class_type=_WithRequired, parameter_name="target", value="registered")
    obj = _WithRequired()
    assert obj.target == "registered"


def test_apply_defaults_required_value_satisfied_by_explicit():
    obj = _WithRequired(target="explicit")
    assert obj.target == "explicit"


def test_apply_defaults_none_on_required_value_param_raises():
    with pytest.raises(ValueError, match="target is required"):
        _WithRequired(target=None)


# --- Lazy logging regression (microsoft/PyRIT#3903) ---


class _StringifiesOnStr:
    """Value whose __str__ fails loudly, catching any eager stringification."""

    def __init__(self) -> None:
        self.str_calls = 0

    def __str__(self) -> str:
        self.str_calls += 1
        raise AssertionError("default value was stringified while DEBUG was disabled")


class _LazyLogProbe:
    @apply_defaults
    def __init__(self, *, name: str | None = None) -> None:
        self.name = name


def test_lazy_logging_does_not_stringify_value_when_debug_disabled():
    log = logging.getLogger("pyrit.common.apply_defaults")
    previous_level = log.level
    log.setLevel(logging.WARNING)
    try:
        sentinel = _StringifiesOnStr()
        # Registration path must not stringify.
        set_default_value(class_type=_LazyLogProbe, parameter_name="name", value=sentinel)
        assert sentinel.str_calls == 0

        # Deferred resolution path must not stringify.
        resolved = resolve_constructor_defaults(class_type=_LazyLogProbe, arguments={}, excluded_parameters=set())
        assert sentinel.str_calls == 0
        assert resolved["name"] is sentinel

        # Decorated construction path must not stringify, and preserves identity.
        obj = _LazyLogProbe()
        assert sentinel.str_calls == 0
        assert obj.name is sentinel
    finally:
        log.setLevel(previous_level)


def test_debug_messages_name_the_parameter_but_not_its_value(caplog):
    caplog.set_level(logging.DEBUG, logger="pyrit.common.apply_defaults")
    set_default_value(class_type=_LazyLogProbe, parameter_name="name", value="sk-secret")
    _LazyLogProbe()
    messages = [record.getMessage() for record in caplog.records]
    assert "Set default value for _LazyLogProbe.name" in messages
    assert "Applied default value for _LazyLogProbe.name" in messages
    assert "sk-secret" not in caplog.text
