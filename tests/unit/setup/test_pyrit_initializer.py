# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import sys
from typing import Any, Literal, NotRequired, get_type_hints
from unittest.mock import patch

import pytest

from pyrit.common import (
    REQUIRED_VALUE,
    apply_defaults,
    reset_default_values,
    set_default_value,
)
from pyrit.common.apply_defaults import (
    set_global_variable,
)
from pyrit.models import Parameter
from pyrit.setup.initializers import (
    InitializerDefaultsInfo,
    InitializerInfo,
    InitializerParameterInfo,
    PyRITInitializer,
)


class TypedInitializer(PyRITInitializer):
    """An initializer with typed parameters and defaults."""

    @classmethod
    def supported_parameters(cls) -> list[Parameter]:
        return [
            Parameter(name="enabled", description="Enable setup", param_type=bool, default=True),
            Parameter(name="count", description="Item count", param_type=int, default=7),
            Parameter(name="tags", description="Selected tags", param_type=list[str], default=[]),
        ]

    async def initialize_async(self) -> None:
        pass


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ({}, {"enabled": True, "count": 7, "tags": []}),
        ({"enabled": None, "count": None, "tags": None}, {"enabled": True, "count": 7, "tags": []}),
        ({"enabled": ["false"], "count": ["9"], "tags": "one"}, {"enabled": False, "count": 9, "tags": ["one"]}),
        ({"enabled": False, "count": 0, "tags": []}, {"enabled": False, "count": 0, "tags": []}),
    ],
)
def test_initializer_resolves_typed_defaults_and_input_shapes(args: dict[str, Any], expected: dict[str, Any]) -> None:
    initializer = TypedInitializer()
    initializer.set_params_from_args(args=args)
    assert initializer.params == expected


@pytest.mark.parametrize(
    "args",
    [
        {"enabled": "maybe"},
        {"enabled": []},
        {"count": ["1", "2"]},
        {"count": True},
        {"unknown": "value"},
    ],
)
def test_initializer_rejects_invalid_parameters(args: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        TypedInitializer().set_params_from_args(args=args)


@pytest.mark.parametrize(
    "declared",
    [
        [Parameter(name="x", description="One"), Parameter(name="x", description="Two")],
        [Parameter(name="x", description="Invalid default", param_type=int, default="not an integer")],
    ],
)
def test_initializer_rejects_invalid_declarations(declared: list[Parameter]) -> None:
    with patch.object(TypedInitializer, "supported_parameters", return_value=declared):
        with pytest.raises(ValueError):
            TypedInitializer()


def test_initializer_defaults_are_independent_and_validation_does_not_coerce() -> None:
    first = TypedInitializer()
    second = TypedInitializer()
    first.params["tags"].append("first")
    assert second.params["tags"] == []
    second.params["count"] = "9"
    with pytest.raises(ValueError, match="count.*expects int"):
        second.validate_params()
    assert second.params == {"enabled": True, "count": "9", "tags": []}


@pytest.mark.parametrize(
    ("annotation", "raw_value", "expected"),
    [
        (str, ["name"], "name"),
        (int, ["7"], 7),
        (bool, ["false"], False),
        (list[int], ["1", "2"], [1, 2]),
        (list[str], [], []),
        (Literal["fast", "slow"], ["fast"], "fast"),
    ],
)
def test_required_initializer_parameters_can_be_supplied(annotation: Any, raw_value: Any, expected: Any) -> None:
    declaration = Parameter(name="value", description="Required input", param_type=annotation, default=REQUIRED_VALUE)
    with patch.object(TypedInitializer, "supported_parameters", return_value=[declaration]):
        initializer = TypedInitializer()
        assert initializer.params == {"value": None}
        initializer.set_params_from_args(args={"value": raw_value})
        assert initializer.params == {"value": expected}
        initializer.validate_params()


@pytest.mark.parametrize("value", [None, REQUIRED_VALUE])
@pytest.mark.parametrize("annotation", [str, int, bool, list[str]])
def test_required_initializer_parameters_fail_when_configuration_is_complete(value: Any, annotation: Any) -> None:
    declaration = Parameter(name="value", description="Required input", param_type=annotation, default=REQUIRED_VALUE)
    with patch.object(TypedInitializer, "supported_parameters", return_value=[declaration]):
        initializer = TypedInitializer()
        with pytest.raises(ValueError, match="required.*value"):
            initializer.validate_params()
        with pytest.raises(ValueError, match="required.*value"):
            initializer.set_params_from_args(args={"value": value})


def test_initializer_validation_preserves_bag_and_live_values() -> None:
    initializer = TypedInitializer()
    initializer.set_params_from_args(args={"tags": ["one"]})
    params = initializer.params
    tags = params["tags"]
    with patch.object(initializer, "set_params_from_args", side_effect=AssertionError("Configured twice")):
        initializer.validate_params()
        initializer.validate()
    assert initializer.params is params
    assert initializer.params["tags"] is tags


@pytest.mark.parametrize(
    "params",
    [
        {"count": "9"},
        {"enabled": "false"},
        {"enabled": None},
        {"count": None},
        {"tags": None},
        {"count": 0.5},
        {"tags": "one"},
        {"tags": [1]},
        {"extra": None},
    ],
)
def test_initializer_validation_rejects_mutated_bag_without_changing_it(params: dict[str, Any]) -> None:
    initializer = TypedInitializer()
    original_values = {**initializer.params, **params}
    initializer.params = original_values
    with pytest.raises(ValueError):
        initializer.validate_params()
    assert initializer.params is original_values


def test_initializer_validation_rejects_deleted_defaults_without_reconfiguring() -> None:
    initializer = TypedInitializer()
    del initializer.params["count"]
    params = initializer.params
    with pytest.raises(ValueError, match="incomplete parameter bag.*count"):
        initializer.validate_params()
    assert initializer.params is params
    assert "count" not in params


class TestPyRITInitializerBase:
    """Tests for PyRITInitializer base class."""

    def setup_method(self) -> None:
        """Clear default values before each test."""
        reset_default_values()
        # Clean up any test globals
        if hasattr(sys.modules["__main__"], "test_var"):
            del sys.modules["__main__"].test_var

    def teardown_method(self) -> None:
        """Clean up after each test."""
        reset_default_values()
        if hasattr(sys.modules["__main__"], "test_var"):
            del sys.modules["__main__"].test_var

    def test_cannot_instantiate_abstract_class(self):
        """Test that PyRITInitializer cannot be instantiated directly."""
        with pytest.raises(TypeError):
            PyRITInitializer()  # type: ignore[abstract]

    def test_concrete_initializer_can_be_created(self):
        """Test that concrete subclass can be instantiated."""

        class ConcreteInitializer(PyRITInitializer):
            """Concrete initializer"""

            async def initialize_async(self) -> None:
                pass

        init = ConcreteInitializer()
        assert init is not None

    def test_initialize_method_is_abstract(self):
        """Test that initialize method must be implemented."""

        class MissingInitialize(PyRITInitializer):
            """Missing initialize"""

        with pytest.raises(TypeError):
            MissingInitialize()  # type: ignore[abstract]

    def test_default_required_env_vars_is_empty(self):
        """Test that default required_env_vars is empty list."""

        class NoEnvVars(PyRITInitializer):
            """No env vars"""

            async def initialize_async(self) -> None:
                pass

        init = NoEnvVars()
        assert init.required_env_vars == []

    def test_required_env_vars_can_be_overridden(self):
        """Test that required_env_vars can be customized."""

        class WithEnvVars(PyRITInitializer):
            """With env vars"""

            @property
            def required_env_vars(self):
                return ["API_KEY", "ENDPOINT"]

            async def initialize_async(self) -> None:
                pass

        init = WithEnvVars()
        assert init.required_env_vars == ["API_KEY", "ENDPOINT"]

    def test_default_validate_does_nothing(self):
        """Test that default validate method does nothing."""

        class DefaultValidate(PyRITInitializer):
            """Default validation"""

            async def initialize_async(self) -> None:
                pass

        init = DefaultValidate()
        # Should not raise any errors
        init.validate()

    def test_validate_can_be_overridden(self):
        """Test that validate method can be customized."""

        class CustomValidate(PyRITInitializer):
            """Custom validation"""

            def validate(self) -> None:
                raise ValueError("Validation failed")

            async def initialize_async(self) -> None:
                pass

        init = CustomValidate()
        with pytest.raises(ValueError, match="Validation failed"):
            init.validate()


class TestInitializeWithTracking:
    """Tests for initialize_with_tracking_async method."""

    def setup_method(self) -> None:
        """Clear default values before each test."""
        reset_default_values()
        if hasattr(sys.modules["__main__"], "tracked_var"):
            del sys.modules["__main__"].tracked_var

    def teardown_method(self) -> None:
        """Clean up after each test."""
        reset_default_values()
        if hasattr(sys.modules["__main__"], "tracked_var"):
            del sys.modules["__main__"].tracked_var

    async def test_initialize_with_tracking_calls_initialize(self):
        """Test that initialize_with_tracking_async calls initialize method."""
        executed = False

        class TrackableInit(PyRITInitializer):
            """Trackable init"""

            async def initialize_async(self) -> None:
                nonlocal executed
                executed = True

        init = TrackableInit()
        await init.initialize_with_tracking_async()
        assert executed

    async def test_initialize_with_tracking_captures_default_values(self):
        """Test that tracking captures default values."""

        class DummyClass:
            @apply_defaults
            def __init__(self, *, value: str = "default") -> None:
                self.value = value

        class TrackingInit(PyRITInitializer):
            """Tracking defaults"""

            async def initialize_async(self) -> None:
                set_default_value(class_type=DummyClass, parameter_name="value", value="tracked")

        init = TrackingInit()
        await init.initialize_with_tracking_async()

        # Verify the default was actually set
        from pyrit.common import get_global_default_values

        registry = get_global_default_values()
        assert len(registry._default_values) > 0

    async def test_initialize_with_tracking_captures_global_variables(self):
        """Test that tracking captures global variables."""

        class GlobalVarInit(PyRITInitializer):
            """Sets global var"""

            async def initialize_async(self) -> None:
                set_global_variable(name="tracked_var", value="test_value")

        init = GlobalVarInit()
        await init.initialize_with_tracking_async()

        # Verify the global variable was set
        assert hasattr(sys.modules["__main__"], "tracked_var")
        assert sys.modules["__main__"].tracked_var == "test_value"


class TestGetInfo:
    """Tests for get_info class method."""

    def setup_method(self) -> None:
        """Clear default values before each test."""
        reset_default_values()

    def teardown_method(self) -> None:
        """Clean up after each test."""
        reset_default_values()

    async def test_get_info_returns_dict(self):
        """Test that get_info returns a dictionary."""

        class InfoInit(PyRITInitializer):
            """For testing get_info"""

            async def initialize_async(self) -> None:
                pass

        info = await InfoInit.get_info_async()
        assert isinstance(info, dict)

    async def test_get_info_contains_basic_fields(self):
        """Test that get_info contains description and class."""

        class BasicInfoInit(PyRITInitializer):
            """Basic description"""

            async def initialize_async(self) -> None:
                pass

        info = await BasicInfoInit.get_info_async()
        assert "description" in info
        assert "class" in info

        assert info["description"] == "Basic description"
        assert info["class"] == "BasicInfoInit"

    async def test_get_info_includes_required_env_vars_when_present(self):
        """Test that get_info includes required_env_vars when defined."""

        class EnvVarsInit(PyRITInitializer):
            """With env vars"""

            @property
            def required_env_vars(self):
                return ["API_KEY"]

            async def initialize_async(self) -> None:
                pass

        info = await EnvVarsInit.get_info_async()
        assert "required_env_vars" in info
        assert info["required_env_vars"] == ["API_KEY"]

    async def test_get_info_omits_required_env_vars_when_empty(self):
        """Test that get_info omits required_env_vars when empty."""

        class NoEnvVarsInit(PyRITInitializer):
            """No env vars"""

            async def initialize_async(self) -> None:
                pass

        info = await NoEnvVarsInit.get_info_async()
        # Should not have required_env_vars key if empty
        assert "required_env_vars" not in info

    async def test_get_info_is_class_method(self):
        """Test that get_info can be called as a class method."""

        class ClassMethodInit(PyRITInitializer):
            """For class method test"""

            async def initialize_async(self) -> None:
                pass

        # Should work without creating an instance
        info = await ClassMethodInit.get_info_async()
        assert info["class"] == "ClassMethodInit"

    async def test_get_info_includes_default_values_info(self):
        """Test that get_info includes information about default values."""

        class DefaultsInit(PyRITInitializer):
            """Sets defaults"""

            async def initialize_async(self) -> None:
                pass

        info = await DefaultsInit.get_info_async()
        # Should have default_values and global_variables keys
        assert "default_values" in info
        assert "global_variables" in info


@pytest.mark.usefixtures("patch_central_database")
class TestGetInfoTracking:
    """Tests for get_info tracking of default values and global variables."""

    def setup_method(self) -> None:
        """Clear default values and globals before each test."""
        reset_default_values()
        # Clean up test globals
        test_vars = ["test_global_var", "test_converter_target"]
        for var in test_vars:
            if hasattr(sys.modules["__main__"], var):
                delattr(sys.modules["__main__"], var)

    def teardown_method(self) -> None:
        """Clean up after each test."""
        reset_default_values()
        test_vars = ["test_global_var", "test_converter_target"]
        for var in test_vars:
            if hasattr(sys.modules["__main__"], var):
                delattr(sys.modules["__main__"], var)

    async def test_get_info_correctly_tracks_defaults_and_globals(self):
        """Test that get_info correctly tracks both default values and global variables."""

        class DummyTarget:
            @apply_defaults
            def __init__(self, *, endpoint: str = "default") -> None:
                self.endpoint = endpoint

        class DummyConverter:
            @apply_defaults
            def __init__(self, *, target: str = "default") -> None:
                self.target = target

        class CompleteInit(PyRITInitializer):
            """Sets both defaults and globals"""

            async def initialize_async(self) -> None:
                # Set default values
                set_default_value(class_type=DummyTarget, parameter_name="endpoint", value="custom_endpoint")
                set_default_value(class_type=DummyConverter, parameter_name="target", value="custom_target")

                # Set global variables
                set_global_variable(name="test_global_var", value="test_value")
                set_global_variable(name="test_converter_target", value="converter")

        info = await CompleteInit.get_info_async()

        # Verify default_values tracking - should use "ClassName.parameter_name" format
        assert isinstance(info["default_values"], list)
        assert "DummyTarget.endpoint" in info["default_values"]
        assert "DummyConverter.target" in info["default_values"]
        assert len(info["default_values"]) == 2

        # Verify global_variables tracking - should list variable names
        assert isinstance(info["global_variables"], list)
        assert "test_global_var" in info["global_variables"]
        assert "test_converter_target" in info["global_variables"]
        assert len(info["global_variables"]) == 2

    async def test_get_info_empty_when_nothing_set(self):
        """Test that get_info returns empty lists when initializer sets nothing."""

        class EmptyInit(PyRITInitializer):
            """Sets nothing"""

            async def initialize_async(self) -> None:
                pass  # Don't set anything

        info = await EmptyInit.get_info_async()

        # Should have empty lists, not error messages
        assert isinstance(info["default_values"], list)
        assert isinstance(info["global_variables"], list)
        assert len(info["default_values"]) == 0
        assert len(info["global_variables"]) == 0


@pytest.mark.usefixtures("patch_central_database")
class TestGetDynamicDefaultValuesInfo:
    """Tests for get_dynamic_default_values_info_async method."""

    def setup_method(self) -> None:
        """Clear default values before each test."""
        reset_default_values()

    def teardown_method(self) -> None:
        """Clean up after each test."""
        reset_default_values()

    async def test_get_dynamic_info_returns_dict(self):
        """Test that method returns a dictionary."""

        class DynamicInit(PyRITInitializer):
            """Dynamic info"""

            async def initialize_async(self) -> None:
                pass

        init = DynamicInit()
        info = await init.get_dynamic_default_values_info_async()
        assert isinstance(info, dict)

    async def test_get_dynamic_info_has_required_keys(self):
        """Test that returned dict has required keys."""

        class KeysInit(PyRITInitializer):
            """For keys test"""

            async def initialize_async(self) -> None:
                pass

        init = KeysInit()
        info = await init.get_dynamic_default_values_info_async()
        assert "default_values" in info
        assert "global_variables" in info

    async def test_get_dynamic_info_captures_defaults(self):
        """Test that method captures default values set during init."""

        class DummyClass:
            @apply_defaults
            def __init__(self, *, value: str = "default") -> None:
                self.value = value

        class DefaultsInit(PyRITInitializer):
            """Captures defaults"""

            async def initialize_async(self) -> None:
                set_default_value(class_type=DummyClass, parameter_name="value", value="captured")

        init = DefaultsInit()
        info = await init.get_dynamic_default_values_info_async()

        # Should capture that a default was set
        assert isinstance(info["default_values"], list)

    async def test_get_dynamic_info_captures_globals(self):
        """Test that method captures global variables."""

        class GlobalsInit(PyRITInitializer):
            """Captures globals"""

            async def initialize_async(self) -> None:
                set_global_variable(name="dynamic_test_var", value="captured")

        init = GlobalsInit()
        info = await init.get_dynamic_default_values_info_async()

        assert isinstance(info["global_variables"], list)

    async def test_get_dynamic_info_restores_state(self):
        """Test that method restores original state after sandbox run."""

        class DummyClass:
            @apply_defaults
            def __init__(self, *, value: str = "default") -> None:
                self.value = value

        # Set an initial default
        set_default_value(class_type=DummyClass, parameter_name="value", value="original")

        class RestoringInit(PyRITInitializer):
            """Restores state"""

            async def initialize_async(self) -> None:
                set_default_value(class_type=DummyClass, parameter_name="other_value", value="temporary")

        init = RestoringInit()
        await init.get_dynamic_default_values_info_async()

        # Original default should still be there
        from pyrit.common import get_global_default_values

        registry = get_global_default_values()
        # Should only have the original default, not the temporary one
        assert len(registry._default_values) == 1


class TestGetDynamicDefaultValuesInfoWithoutMemory:
    """Tests for get_dynamic_default_values_info_async method without memory."""

    async def test_get_dynamic_info_without_memory_returns_message(self):
        """Test that method returns helpful message when memory not initialized."""
        from pyrit.memory import CentralMemory

        # Ensure memory is not set
        CentralMemory.set_memory_instance(None)  # type: ignore[arg-type]

        class NoMemoryInit(PyRITInitializer):
            """No memory initialized"""

            async def initialize_async(self) -> None:
                pass

        init = NoMemoryInit()
        info = await init.get_dynamic_default_values_info_async()

        # Should return helpful messages
        assert "await initialize_pyrit_async()" in str(info["default_values"])
        assert "await initialize_pyrit_async()" in str(info["global_variables"])


class TestInitializerInfoContracts:
    """The TypedDict contracts of get_info_async and get_dynamic_default_values_info_async."""

    def test_initializer_info_keys(self) -> None:
        """Only supported_parameters and required_env_vars may be absent from InitializerInfo."""
        assert get_type_hints(InitializerInfo, include_extras=True) == {
            "description": str,
            "class": str,
            "supported_parameters": NotRequired[list[InitializerParameterInfo]],
            "required_env_vars": NotRequired[list[str]],
            "default_values": list[str] | str,
            "global_variables": list[str] | str,
        }
        assert InitializerInfo.__required_keys__ == {"description", "class", "default_values", "global_variables"}
        assert InitializerInfo.__optional_keys__ == {"supported_parameters", "required_env_vars"}

    def test_defaults_info_keys(self) -> None:
        """Both InitializerDefaultsInfo keys are always present, as a list or a message string."""
        assert get_type_hints(InitializerDefaultsInfo) == {
            "default_values": list[str] | str,
            "global_variables": list[str] | str,
        }
        assert InitializerDefaultsInfo.__required_keys__ == {"default_values", "global_variables"}
        assert InitializerDefaultsInfo.__optional_keys__ == frozenset()

    def test_parameter_info_keys(self) -> None:
        """Each supported_parameters entry carries exactly name, description and default."""
        assert get_type_hints(InitializerParameterInfo) == {"name": str, "description": str, "default": Any}
        assert InitializerParameterInfo.__required_keys__ == {"name", "description", "default"}

    @pytest.mark.usefixtures("patch_central_database")
    async def test_get_info_reports_every_key_when_declared(self) -> None:
        """An initializer with parameters, env vars, defaults and globals fills every key."""

        class DummyTarget:
            @apply_defaults
            def __init__(self, *, endpoint: str = "default") -> None:
                self.endpoint = endpoint

        class FullInit(TypedInitializer):
            """Full info"""

            @property
            def required_env_vars(self) -> list[str]:
                return ["API_KEY"]

            async def initialize_async(self) -> None:
                set_default_value(class_type=DummyTarget, parameter_name="endpoint", value="custom")
                set_global_variable(name="info_contract_global", value="value")

        reset_default_values()
        try:
            info = await FullInit.get_info_async()
        finally:
            reset_default_values()
            if hasattr(sys.modules["__main__"], "info_contract_global"):
                del sys.modules["__main__"].info_contract_global

        assert info == {
            "description": "Full info",
            "class": "FullInit",
            "supported_parameters": [
                {"name": "enabled", "description": "Enable setup", "default": True},
                {"name": "count", "description": "Item count", "default": 7},
                {"name": "tags", "description": "Selected tags", "default": []},
            ],
            "required_env_vars": ["API_KEY"],
            "default_values": ["DummyTarget.endpoint"],
            "global_variables": ["info_contract_global"],
        }

    @pytest.mark.usefixtures("patch_central_database")
    async def test_get_info_omits_optional_keys_when_none_declared(self) -> None:
        """Without parameters or env vars, only the required keys are present."""

        class BareInit(PyRITInitializer):
            """Bare"""

            async def initialize_async(self) -> None:
                pass

        info = await BareInit.get_info_async()

        assert info.keys() == InitializerInfo.__required_keys__
        assert info["default_values"] == []
        assert info["global_variables"] == []

    async def test_get_info_reports_message_strings_without_memory(self) -> None:
        """Without memory, both sandbox keys hold the same explanatory string."""
        from pyrit.memory import CentralMemory

        class NoMemoryInfoInit(PyRITInitializer):
            """No memory"""

            async def initialize_async(self) -> None:
                pass

        with patch.object(
            CentralMemory,
            "get_memory_instance",
            autospec=True,
            side_effect=ValueError("Central memory instance has not been set."),
        ):
            info = await NoMemoryInfoInit.get_info_async()

        message = "Call await initialize_pyrit_async() first to see what this initializer configures"
        assert info == {
            "description": "No memory",
            "class": "NoMemoryInfoInit",
            "default_values": message,
            "global_variables": message,
        }

    @pytest.mark.usefixtures("patch_central_database")
    async def test_get_dynamic_info_reports_error_strings_when_initialize_raises(self) -> None:
        """A failing sandbox run is reported as message strings, not raised."""

        class RaisingInit(PyRITInitializer):
            """Raises"""

            async def initialize_async(self) -> None:
                raise RuntimeError("boom")

        info = await RaisingInit().get_dynamic_default_values_info_async()

        assert info == {
            "default_values": "Error getting defaults info: boom",
            "global_variables": "Error getting globals info: boom",
        }

    @pytest.mark.usefixtures("patch_central_database")
    async def test_get_info_reports_error_strings_when_dynamic_info_raises(self) -> None:
        """get_info_async turns an exception from the sandbox lookup into message strings."""

        class LookupFailsInit(PyRITInitializer):
            """Lookup fails"""

            async def initialize_async(self) -> None:
                pass

        with patch.object(
            LookupFailsInit,
            "get_dynamic_default_values_info_async",
            autospec=True,
            side_effect=RuntimeError("boom"),
        ):
            info = await LookupFailsInit.get_info_async()

        assert info["default_values"] == "Error getting defaults info: boom"
        assert info["global_variables"] == "Error getting globals info: boom"


class TestSupportedParameters:
    """Tests for the parameter system on PyRITInitializer."""

    def test_default_supported_parameters_is_empty(self) -> None:
        """Test that base class returns empty supported_parameters."""

        class NoParamsInit(PyRITInitializer):
            """No params"""

            async def initialize_async(self) -> None:
                pass

        init = NoParamsInit()
        assert init.supported_parameters() == []

    def test_supported_parameters_declared(self) -> None:
        """Test that subclass can declare supported_parameters."""

        class WithParamsInit(PyRITInitializer):
            """With params"""

            @classmethod
            def supported_parameters(cls) -> list[Parameter]:
                return [
                    Parameter(name="mode", description="Operation mode", default="fast"),
                    Parameter(name="count", description="Item count"),
                ]

            async def initialize_async(self) -> None:
                pass

        init = WithParamsInit()
        assert len(init.supported_parameters()) == 2
        assert init.supported_parameters()[0].name == "mode"
        assert init.supported_parameters()[1].name == "count"

    def test_validate_params_raises_on_unknown(self) -> None:
        """Test that unknown params raise ValueError."""

        class StrictInit(PyRITInitializer):
            """Strict"""

            @classmethod
            def supported_parameters(cls) -> list[Parameter]:
                return [Parameter(name="level", description="Level")]

            async def initialize_async(self) -> None:
                pass

        init = StrictInit()
        init.params = {"bogus": ["value"]}
        with pytest.raises(ValueError, match="unknown parameter"):
            init.validate_params()

    def test_validate_params_accepts_valid(self) -> None:
        """Test that valid params pass validation."""

        class ValidInit(PyRITInitializer):
            """Valid"""

            @classmethod
            def supported_parameters(cls) -> list[Parameter]:
                return [
                    Parameter(name="mode", description="Mode", default="fast"),
                    Parameter(name="key", description="Key"),
                ]

            async def initialize_async(self) -> None:
                pass

        init = ValidInit()
        init.params = {"key": ["abc"], "mode": ["slow"]}
        # Should not raise
        init.validate_params()

    def test_validate_checks_params_on_instance(self) -> None:
        """Test that validate() checks self.params."""

        class ParamInit(PyRITInitializer):
            """Param init"""

            @classmethod
            def supported_parameters(cls) -> list[Parameter]:
                return [Parameter(name="x", description="X")]

            async def initialize_async(self) -> None:
                pass

        init = ParamInit()
        init.params = {"unknown_key": ["val"]}
        with pytest.raises(ValueError, match="unknown parameter"):
            init.validate()

    async def test_params_available_in_initialize_async(self) -> None:
        """Test that self.params is available inside initialize_async."""

        received_params = {}

        class TrackingInit(PyRITInitializer):
            """Tracking"""

            async def initialize_async(self) -> None:
                received_params.update(self.params)

        init = TrackingInit()
        init.params = {"tags": ["default", "scorer"]}
        await init.initialize_with_tracking_async()

        assert received_params == {"tags": ["default", "scorer"]}

    async def test_empty_params_remains_empty_dict(self) -> None:
        """Test that self.params is empty dict when not set."""

        received = {"params": "not_set"}

        class EmptyParamsInit(PyRITInitializer):
            """Empty"""

            async def initialize_async(self) -> None:
                received["params"] = dict(self.params)

        init = EmptyParamsInit()
        await init.initialize_with_tracking_async()

        assert received["params"] == {}
