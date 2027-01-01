# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import sys
import tempfile
import threading
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

from pyrit.cli._cli_args import _parse_initializer_arg
from pyrit.common import REQUIRED_VALUE
from pyrit.models import Parameter
from pyrit.registry import InitializerRegistry, discover_in_directory
from pyrit.registry.components.initializer_registry import PYRIT_PATH
from pyrit.registry.custom_initializer_storage import CustomInitializerStorage
from pyrit.setup import ConfigurationLoader
from pyrit.setup.initialization import _execute_initializers_async
from pyrit.setup.pyrit_initializer import PyRITInitializer


@pytest.fixture
def lazy_registry() -> InitializerRegistry:
    """Create an InitializerRegistry with lazy discovery already marked as complete."""
    registry = InitializerRegistry(lazy_discovery=True)
    registry._discovered = True
    return registry


def test_initializer_registry_default_discovery_path():
    """Test that InitializerRegistry sets the default discovery path when None is passed."""
    registry = InitializerRegistry(lazy_discovery=True)
    expected = Path(PYRIT_PATH) / "setup" / "initializers"
    assert registry._discovery_path == expected


def test_initializer_registry_custom_discovery_path():
    """Test that InitializerRegistry uses a custom discovery path when provided."""
    custom_path = Path(PYRIT_PATH) / "setup" / "initializers" / "components"
    registry = InitializerRegistry(discovery_path=custom_path, lazy_discovery=True)
    assert registry._discovery_path == custom_path


def test_build_metadata_uses_docstring_description():
    """Test that _build_metadata extracts description from class docstring."""

    class FakeInitializer(PyRITInitializer):
        """A fake initializer for testing."""

        async def initialize_async(self) -> None:
            pass

    registry = InitializerRegistry(lazy_discovery=True)
    metadata = registry._build_metadata(name="fake", cls=FakeInitializer)

    assert metadata.class_description == "A fake initializer for testing."
    assert metadata.class_name == "FakeInitializer"
    assert metadata.registry_name == "fake"


# ============================================================================
# register_from_content Tests
# ============================================================================

_VALID_SCRIPT = """
from pyrit.setup.pyrit_initializer import PyRITInitializer

class ScriptTestInitializer(PyRITInitializer):
    \"\"\"A test initializer from script.\"\"\"

    async def initialize_async(self) -> None:
        pass
"""


def test_register_from_content_discovers_class(lazy_registry):
    """Test registering an initializer from uploaded content."""
    with patch.object(InitializerRegistry, "_get_custom_scripts_dir") as mock_dir:
        mock_dir.return_value = Path(tempfile.mkdtemp())
        name = lazy_registry.register_from_content(name="my_custom", script_content=_VALID_SCRIPT)

        assert name == "my_custom"
        assert "my_custom" in lazy_registry


@pytest.mark.parametrize("bad_name", ["../traversal", "UPPER", "has space", "1digit", ""])
def test_register_from_content_rejects_invalid_name(lazy_registry, bad_name):
    """Test that register_from_content rejects names that fail registry name validation."""
    with pytest.raises(ValueError, match="Invalid registry name"):
        lazy_registry.register_from_content(name=bad_name, script_content=_VALID_SCRIPT)


def test_register_from_content_no_classes_raises_value_error(lazy_registry):
    """Test that ValueError is raised when content has no initializer classes."""
    with patch.object(InitializerRegistry, "_get_custom_scripts_dir") as mock_dir:
        mock_dir.return_value = Path(tempfile.mkdtemp())

        with pytest.raises(ValueError, match="does not contain"):
            lazy_registry.register_from_content(name="empty", script_content="x = 1\n")


def test_register_from_content_bad_syntax_raises_value_error(lazy_registry):
    """Test that a script with syntax errors raises ValueError."""
    with patch.object(InitializerRegistry, "_get_custom_scripts_dir") as mock_dir:
        tmp_dir = Path(tempfile.mkdtemp())
        mock_dir.return_value = tmp_dir

        with pytest.raises(ValueError, match="Failed to load"):
            lazy_registry.register_from_content(name="bad", script_content="def bad syntax(:\n")


def test_register_from_content_bad_syntax_cleans_up_file(lazy_registry):
    """Test that a failed import cleans up the script file."""
    with patch.object(InitializerRegistry, "_get_custom_scripts_dir") as mock_dir:
        tmp_dir = Path(tempfile.mkdtemp())
        mock_dir.return_value = tmp_dir

        with pytest.raises(ValueError):
            lazy_registry.register_from_content(name="orphan", script_content="def bad syntax(:\n")

        assert not (tmp_dir / "orphan.py").exists()


def test_register_from_content_no_class_cleans_up_file(lazy_registry):
    """Test that missing initializer class cleans up the script file."""
    with patch.object(InitializerRegistry, "_get_custom_scripts_dir") as mock_dir:
        tmp_dir = Path(tempfile.mkdtemp())
        mock_dir.return_value = tmp_dir

        with pytest.raises(ValueError, match="does not contain"):
            lazy_registry.register_from_content(name="no_class", script_content="x = 1\n")

        assert not (tmp_dir / "no_class.py").exists()


def test_register_from_content_rejects_duplicate_name(lazy_registry):
    """Test that registering over an existing name raises ValueError."""
    with patch.object(InitializerRegistry, "_get_custom_scripts_dir") as mock_dir:
        mock_dir.return_value = Path(tempfile.mkdtemp())
        lazy_registry.register_from_content(name="dup", script_content=_VALID_SCRIPT)

        with pytest.raises(ValueError, match="already registered"):
            lazy_registry.register_from_content(name="dup", script_content=_VALID_SCRIPT)


def test_register_from_content_ignores_imported_classes(lazy_registry):
    """Test that imported base classes are not registered."""
    script = """
from pyrit.setup.initializers.targets import TargetInitializer
from pyrit.setup.pyrit_initializer import PyRITInitializer

class LocalOnlyInitializer(PyRITInitializer):
    \"\"\"Local only.\"\"\"

    async def initialize_async(self) -> None:
        pass
"""

    with patch.object(InitializerRegistry, "_get_custom_scripts_dir") as mock_dir:
        mock_dir.return_value = Path(tempfile.mkdtemp())
        name = lazy_registry.register_from_content(name="local_only", script_content=script)

        assert name == "local_only"
        cls = lazy_registry.get_class("local_only")
        assert cls.__name__ == "LocalOnlyInitializer"


def test_unregister_and_cleanup_removes_entry_and_file(lazy_registry):
    """Test that unregister_and_cleanup removes both registry entry and script file."""
    tmp_dir = Path(tempfile.mkdtemp())
    with patch.object(InitializerRegistry, "_get_custom_scripts_dir", return_value=tmp_dir):
        lazy_registry.register_from_content(name="cleanup_test", script_content=_VALID_SCRIPT)
        assert "cleanup_test" in lazy_registry
        assert (tmp_dir / "cleanup_test.py").exists()

        lazy_registry.unregister_and_cleanup("cleanup_test")
        assert "cleanup_test" not in lazy_registry
        assert not (tmp_dir / "cleanup_test.py").exists()


def test_unregister_and_cleanup_keeps_entry_when_storage_delete_fails(lazy_registry: InitializerRegistry) -> None:
    """Test that failed storage cleanup leaves the runtime registration retryable."""
    storage = MagicMock(spec=CustomInitializerStorage)
    storage.list_script_names.return_value = {"custom"}
    storage.delete_script.side_effect = OSError("storage unavailable")
    lazy_registry._custom_storage = storage
    lazy_registry._classes["custom"] = _ParamInitializer

    with pytest.raises(OSError, match="storage unavailable"):
        lazy_registry.unregister_and_cleanup("custom")

    assert lazy_registry.get_class("custom") is _ParamInitializer


def test_unregister_and_cleanup_removes_invalid_stored_source(lazy_registry: InitializerRegistry) -> None:
    """Test invalid stored scripts can be removed without a runtime registration."""
    storage = MagicMock(spec=CustomInitializerStorage)
    storage.list_script_names.return_value = {"invalid"}
    lazy_registry._custom_storage = storage

    lazy_registry.unregister_and_cleanup("invalid")

    storage.delete_script.assert_called_once_with("invalid")


def test_unregister_and_cleanup_removes_source_shadowed_by_builtin(lazy_registry: InitializerRegistry) -> None:
    """Test deleting stored source preserves a built-in registration with the same name."""
    storage = MagicMock(spec=CustomInitializerStorage)
    storage.list_script_names.return_value = {"builtin"}
    lazy_registry._custom_storage = storage
    lazy_registry._classes["builtin"] = _ParamInitializer
    lazy_registry._builtin_names.add("builtin")

    lazy_registry.unregister_and_cleanup("builtin")

    storage.delete_script.assert_called_once_with("builtin")
    assert lazy_registry.get_class("builtin") is _ParamInitializer


def test_unregister_and_cleanup_removes_a_script_that_cannot_be_read(
    lazy_registry: InitializerRegistry, tmp_path: Path
) -> None:
    """Test that a stored script the listing reports as unreadable, or can't decode, can still be deleted."""
    lazy_registry.configure_custom_scripts_source(str(tmp_path))
    (tmp_path / "not_utf8.py").write_bytes(b"\xff\xfe")
    try:
        (tmp_path / "broken_link.py").symlink_to(tmp_path / "missing_target.py")
    except OSError:
        pytest.skip("Creating symbolic links isn't permitted here")

    lazy_registry.unregister_and_cleanup("not_utf8")
    lazy_registry.unregister_and_cleanup("broken_link")

    assert not (tmp_path / "not_utf8.py").exists()
    assert not (tmp_path / "broken_link.py").is_symlink()


def test_register_from_content_uses_configured_storage(lazy_registry: InitializerRegistry, tmp_path: Path) -> None:
    """Test runtime registration persists source in the configured directory."""
    lazy_registry.configure_custom_scripts_source(str(tmp_path))

    lazy_registry.register_from_content(name="custom", script_content=_VALID_SCRIPT)

    assert (tmp_path / "custom.py").read_text(encoding="utf-8") == _VALID_SCRIPT
    assert lazy_registry.get_class("custom").__name__ == "ScriptTestInitializer"

    lazy_registry.unregister_and_cleanup("custom")

    assert not (tmp_path / "custom.py").exists()


def test_register_stored_initializers_loads_configured_source(
    lazy_registry: InitializerRegistry, tmp_path: Path
) -> None:
    """Test startup registration loads scripts from the configured directory."""
    (tmp_path / "restored.py").write_text(_VALID_SCRIPT, encoding="utf-8")
    lazy_registry.configure_custom_scripts_source(str(tmp_path))

    lazy_registry.register_stored_initializers()

    assert lazy_registry.get_class("restored").__name__ == "ScriptTestInitializer"


def test_register_stored_initializers_skips_duplicate_and_invalid_names(
    lazy_registry: InitializerRegistry,
) -> None:
    """Test that one bad stored script does not prevent startup registration."""
    storage = MagicMock(spec=CustomInitializerStorage)
    storage.list_scripts.return_value = {"duplicate": _VALID_SCRIPT, "INVALID": _VALID_SCRIPT}
    lazy_registry._custom_storage = storage
    lazy_registry._classes["duplicate"] = _ParamInitializer

    lazy_registry.register_stored_initializers()

    assert lazy_registry.get_class_names() == ["duplicate"]


def test_list_stored_initializer_sources_includes_display_paths(lazy_registry: InitializerRegistry) -> None:
    """Test listing stored source content with its display-safe location."""
    storage = MagicMock(spec=CustomInitializerStorage)
    storage.display_source = "C:/custom"
    storage.list_scripts.return_value = {"custom": _VALID_SCRIPT}
    storage.get_script_source.return_value = "C:/custom/custom.py"
    lazy_registry._custom_storage = storage

    assert lazy_registry.list_stored_initializer_sources() == (
        "C:/custom",
        [("custom", _VALID_SCRIPT, "C:/custom/custom.py")],
    )


def test_list_stored_initializer_sources_tolerates_unaddressable_files(
    lazy_registry: InitializerRegistry, tmp_path: Path
) -> None:
    """Test that a stray file in the source directory does not fail the whole listing."""
    (tmp_path / "good_one.py").write_text(_VALID_SCRIPT, encoding="utf-8")
    (tmp_path / "__init__.py").write_text(_VALID_SCRIPT, encoding="utf-8")
    (tmp_path / "My-Script.py").write_text(_VALID_SCRIPT, encoding="utf-8")
    lazy_registry.configure_custom_scripts_source(str(tmp_path))

    source, items = lazy_registry.list_stored_initializer_sources()

    assert source == str(tmp_path)
    assert [name for name, _, _ in items] == ["good_one"]


def test_unregister_and_cleanup_rejects_builtin(lazy_registry):
    """Test that unregister_and_cleanup raises ValueError for built-in initializers."""

    class BuiltinInit(PyRITInitializer):
        async def initialize_async(self) -> None:
            pass

    lazy_registry._classes["builtin_test"] = BuiltinInit
    lazy_registry._builtin_names.add("builtin_test")

    with pytest.raises(ValueError, match="Cannot remove built-in"):
        lazy_registry.unregister_and_cleanup("builtin_test")

    assert "builtin_test" in lazy_registry


def test_is_builtin_returns_true_for_discovered_initializers(lazy_registry):
    """Test that is_builtin correctly identifies built-in entries."""

    class FakeInit(PyRITInitializer):
        async def initialize_async(self) -> None:
            pass

    lazy_registry._classes["fake"] = FakeInit
    lazy_registry._builtin_names.add("fake")

    assert lazy_registry.is_builtin("fake") is True


def test_is_builtin_returns_false_for_custom_initializers(lazy_registry):
    """Test that is_builtin returns False for custom-registered entries."""
    with patch.object(InitializerRegistry, "_get_custom_scripts_dir") as mock_dir:
        mock_dir.return_value = Path(tempfile.mkdtemp())
        lazy_registry.register_from_content(name="custom", script_content=_VALID_SCRIPT)

    assert lazy_registry.is_builtin("custom") is False


# ============================================================================
# create_from_script_paths Tests
# ============================================================================


def _write_initializer_script(directory: Path, filename: str, *class_names: str) -> Path:
    """Write a script defining one or more PyRITInitializer subclasses."""
    body = "from pyrit.setup.pyrit_initializer import PyRITInitializer\n\n"
    for class_name in class_names:
        body += (
            f"class {class_name}(PyRITInitializer):\n    async def initialize_async(self) -> None:\n        pass\n\n"
        )
    script_path = directory / filename
    script_path.write_text(body)
    return script_path


_BROKEN_DECLARED_EXPORT_SCRIPT = """
from pyrit.setup.pyrit_initializer import PyRITInitializer

class GoodInitializer(PyRITInitializer):
    async def initialize_async(self) -> None:
        pass

__all__ = ["GoodInitializer", "BrokenInitializer"]

def __dir__():
    return __all__

def __getattr__(name):
    if name == "BrokenInitializer":
        raise RuntimeError("missing required dependency")
    raise AttributeError(name)
"""


def test_create_from_script_paths_loads_multiple_classes(lazy_registry):
    """Test that all initializer subclasses defined in a file are instantiated."""
    with tempfile.TemporaryDirectory() as temp_dir:
        script_path = _write_initializer_script(Path(temp_dir), "multi.py", "FirstInit", "SecondInit")

        instances = lazy_registry.create_from_script_paths(script_paths=[script_path])

        assert {type(i).__name__ for i in instances} == {"FirstInit", "SecondInit"}
        # Loading does not add the classes to the catalog.
        assert lazy_registry.get_class_names() == []


def test_create_from_script_paths_skips_broken_declared_export_when_not_strict(lazy_registry):
    """Best-effort script loading keeps valid initializers when a declared export is unavailable."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "broken_export.py"
        path.write_text(_BROKEN_DECLARED_EXPORT_SCRIPT)

        instances = lazy_registry.create_from_script_paths(script_paths=[path], strict=False)

        assert [type(instance).__name__ for instance in instances] == ["GoodInitializer"]


def test_create_from_script_paths_preserves_broken_declared_export_error_when_strict(lazy_registry):
    """Strict script loading must not silently accept an incomplete script."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "broken_export.py"
        path.write_text(_BROKEN_DECLARED_EXPORT_SCRIPT)

        with pytest.raises(RuntimeError, match="missing required dependency"):
            lazy_registry.create_from_script_paths(script_paths=[path], strict=True)


def test_register_from_content_preserves_broken_declared_export_error(lazy_registry):
    """Custom-script validation must reject a declared export that cannot be loaded."""
    with pytest.raises(ValueError, match="missing required dependency"):
        lazy_registry.register_from_content(name="broken_export", script_content=_BROKEN_DECLARED_EXPORT_SCRIPT)


def test_create_from_script_paths_rejects_non_python_file(lazy_registry):
    """Test that a non-.py path raises ValueError."""
    with tempfile.TemporaryDirectory() as temp_dir:
        bad_path = Path(temp_dir) / "not_python.txt"
        bad_path.write_text("hello")

        with pytest.raises(ValueError, match="must be a Python file"):
            lazy_registry.create_from_script_paths(script_paths=[bad_path])


def test_create_from_script_paths_no_subclass_raises_value_error(lazy_registry):
    """Test that a file defining no initializer subclass raises ValueError."""
    with tempfile.TemporaryDirectory() as temp_dir:
        empty_path = Path(temp_dir) / "empty.py"
        empty_path.write_text("x = 1\n")

        with pytest.raises(ValueError, match="must contain at least one"):
            lazy_registry.create_from_script_paths(script_paths=[empty_path])


def test_create_from_script_paths_missing_file_raises(lazy_registry):
    """Test that a missing script path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        lazy_registry.create_from_script_paths(script_paths=["definitely_missing_script.py"])


# ============================================================================
# create_and_configure Tests
# ============================================================================


class _ParamInitializer(PyRITInitializer):
    """An initializer that accepts a single declared parameter."""

    @classmethod
    def supported_parameters(cls) -> list[Parameter]:
        return [Parameter(name="mode", description="Operation mode", param_type=str, default="fast")]

    async def initialize_async(self) -> None:
        pass


def test_create_and_configure_builds_and_sets_params(lazy_registry):
    """Test that create_and_configure returns a configured instance with params set."""
    lazy_registry.register_class(_ParamInitializer, name="param_init")

    instance = lazy_registry.create_and_configure("param_init", initializer_params={"mode": "slow"})

    assert isinstance(instance, _ParamInitializer)
    assert instance.params == {"mode": "slow"}


def test_create_and_configure_without_params_resolves_defaults(lazy_registry):
    """Omitted arguments still populate declared defaults."""
    lazy_registry.register_class(_ParamInitializer, name="param_init")

    instance = lazy_registry.create_and_configure("param_init")

    assert isinstance(instance, _ParamInitializer)
    assert instance.params == {"mode": "fast"}


def test_create_and_configure_unknown_param_raises_value_error(lazy_registry):
    """Test that an unknown parameter raises ValueError during configuration."""
    lazy_registry.register_class(_ParamInitializer, name="param_init")

    with pytest.raises(ValueError, match="unknown parameter"):
        lazy_registry.create_and_configure("param_init", initializer_params={"bogus": "x"})


def test_create_and_configure_unknown_name_raises_key_error(lazy_registry):
    """Test that an unregistered name raises KeyError."""
    with pytest.raises(KeyError):
        lazy_registry.create_and_configure("does_not_exist")


@pytest.mark.parametrize("cli", [False, True])
def test_configuration_resolves_real_initializer_without_execution(
    lazy_registry: InitializerRegistry, cli: bool
) -> None:
    class ConfiguredInitializer(PyRITInitializer):
        executed = False

        @classmethod
        def supported_parameters(cls) -> list[Parameter]:
            return [
                Parameter(name="enabled", description="Enable setup", param_type=bool, default=True),
                Parameter(name="count", description="Count", param_type=int, default=7),
                Parameter(name="tags", description="Tags", param_type=list[str], default=[]),
            ]

        @property
        def required_env_vars(self) -> list[str]:
            return ["PYRIT_TEST_UNSET_REQUIRED_VARIABLE"]

        async def initialize_async(self) -> None:
            self.executed = True

    lazy_registry.register_class(ConfiguredInitializer, name="configured")
    selection = (
        _parse_initializer_arg("configured:enabled=false;count=9;tags=one,two")
        if cli
        else {"name": "configured", "args": {"enabled": False, "count": 9, "tags": ["one", "two"]}}
    )
    config = ConfigurationLoader(initializers=[selection])
    [initializer] = config.resolve_initializers(registry=lazy_registry)
    assert isinstance(initializer, ConfiguredInitializer)
    assert initializer.params == {"enabled": False, "count": 9, "tags": ["one", "two"]}
    assert not initializer.executed
    [metadata] = lazy_registry.get_all_registered_class_metadata()
    assert [parameter.name for parameter in metadata.supported_parameters] == ["enabled", "count", "tags"]


class _RequiredInitializer(PyRITInitializer):
    @classmethod
    def supported_parameters(cls) -> list[Parameter]:
        return [Parameter(name="count", description="Required count", param_type=int, default=REQUIRED_VALUE)]

    async def initialize_async(self) -> None:
        self.executed_count = self.params["count"]


def test_required_initializer_metadata_does_not_need_runtime_values(lazy_registry: InitializerRegistry) -> None:
    lazy_registry.register_class(_RequiredInitializer, name="required")
    [metadata] = lazy_registry.get_all_registered_class_metadata()
    [parameter] = metadata.supported_parameters
    assert parameter.required
    assert parameter.default is REQUIRED_VALUE
    assert metadata.class_description != "Error loading initializer metadata"


async def test_required_initializer_configures_once_before_bootstrap(lazy_registry: InitializerRegistry) -> None:
    lazy_registry.register_class(_RequiredInitializer, name="required")
    configure = PyRITInitializer.set_params_from_args
    with patch.object(PyRITInitializer, "set_params_from_args", autospec=True, side_effect=configure) as configured:
        initializer = lazy_registry.create_and_configure("required", initializer_params={"count": ["7"]})
        params = initializer.params
        await _execute_initializers_async(initializers=[initializer], raise_on_initializer_error=True)
    configured.assert_called_once()
    assert isinstance(initializer, _RequiredInitializer)
    assert initializer.executed_count == 7
    assert initializer.params is params


def test_required_initializer_configuration_rejects_missing_value(lazy_registry: InitializerRegistry) -> None:
    lazy_registry.register_class(_RequiredInitializer, name="required")
    with pytest.raises(ValueError, match="required.*count"):
        lazy_registry.create_and_configure("required")


# ============================================================================
# Discovery / registration edge-case Tests
# ============================================================================

_SOLO_SCRIPT = (
    "from pyrit.setup.pyrit_initializer import PyRITInitializer\n\n"
    "class SoloInitializer(PyRITInitializer):\n"
    "    async def initialize_async(self) -> None:\n"
    "        pass\n"
)


def test_discover_directory_registers_and_lists_metadata():
    """Test that a directory discovery path scans, registers, and builds metadata for initializers."""
    with tempfile.TemporaryDirectory() as temp_dir:
        (Path(temp_dir) / "solo.py").write_text(_SOLO_SCRIPT)

        registry = InitializerRegistry(discovery_path=Path(temp_dir), lazy_discovery=False)

        assert "solo" in registry
        metadata = registry.get_all_registered_class_metadata()
        assert any(m.registry_name == "solo" for m in metadata)


def test_single_file_discovery_skips_unrelated_dynamic_attributes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Test that a single-file discovery path ignores unrelated dynamic module attributes."""
    script = _SOLO_SCRIPT + (
        "\ndef __dir__():\n"
        "    return ['SoloInitializer', 'dynamic_attribute']\n\n"
        "def __getattr__(name):\n"
        "    raise RuntimeError(f'dynamic attribute evaluated: {name}')\n"
    )
    script_path = tmp_path / "dynamic.py"
    script_path.write_text(script, encoding="utf-8")

    registry = InitializerRegistry(discovery_path=script_path, lazy_discovery=False)

    assert registry.get_class_names() == ["solo"]
    assert "dynamic attribute evaluated" not in caplog.text


@pytest.mark.parametrize("include_lazy_export_in_dir", [False, True])
def test_single_file_discovery_registers_declared_lazy_exports(
    tmp_path: Path, include_lazy_export_in_dir: bool, caplog: pytest.LogCaptureFixture
) -> None:
    script = _SOLO_SCRIPT + (
        "\n__all__ = ['SoloInitializer', 'LazyInitializer', 'non_class']\n"
        "def __dir__():\n"
        f"    return ['SoloInitializer', 'unrelated'] + "
        f"{['LazyInitializer'] if include_lazy_export_in_dir else []!r}\n"
        "def __getattr__(name):\n"
        "    if name == 'LazyInitializer':\n"
        "        class LazyInitializer(PyRITInitializer):\n"
        "            async def initialize_async(self) -> None:\n"
        "                pass\n"
        "        return LazyInitializer\n"
        "    if name == 'non_class':\n"
        "        return 42\n"
        "    raise RuntimeError(f'unexpected dynamic lookup: {name}')\n"
    )
    script_path = tmp_path / "lazy.py"
    script_path.write_text(script, encoding="utf-8")

    registry = InitializerRegistry(discovery_path=script_path, lazy_discovery=False)

    assert set(registry.get_class_names()) == {"lazy", "solo"}
    assert not caplog.records


def test_discover_directory_does_not_evaluate_dynamic_module_attributes(caplog):
    """Test that discovery inspects ordinary module members without invoking dynamic attributes."""
    script = (
        "from pyrit.setup.pyrit_initializer import PyRITInitializer\n\n"
        "class SafeInitializer(PyRITInitializer):\n"
        "    async def initialize_async(self) -> None:\n"
        "        pass\n\n"
        "def __dir__():\n"
        "    return ['SafeInitializer', 'dynamic_attribute']\n\n"
        "def __getattr__(name):\n"
        "    raise RuntimeError(f'dynamic attribute evaluated: {name}')\n"
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        script_path = Path(temp_dir) / "dynamic.py"
        script_path.write_text(script)

        discovered = list(discover_in_directory(directory=Path(temp_dir), base_class=PyRITInitializer))

    assert [item[2] for item in discovered][0].__name__ == "SafeInitializer"
    assert "Failed to load module" not in caplog.text


@pytest.mark.parametrize("include_lazy_export_in_dir", [False, True])
def test_discover_directory_registers_declared_lazy_exports(
    tmp_path: Path, include_lazy_export_in_dir: bool, caplog: pytest.LogCaptureFixture
) -> None:
    script = _SOLO_SCRIPT + (
        "\n__all__ = ['SoloInitializer', 'TargetInitializer', 'non_class']\n"
        "def __dir__():\n"
        f"    return ['SoloInitializer', 'unrelated'] + "
        f"{['TargetInitializer'] if include_lazy_export_in_dir else []!r}\n"
        "def __getattr__(name):\n"
        "    if name == 'TargetInitializer':\n"
        "        from pyrit.setup.initializers.targets import TargetInitializer\n"
        "        return TargetInitializer\n"
        "    if name == 'non_class':\n"
        "        return 42\n"
        "    raise RuntimeError(f'unexpected dynamic lookup: {name}')\n"
    )
    (tmp_path / "lazy.py").write_text(script, encoding="utf-8")

    registry = InitializerRegistry(discovery_path=tmp_path)

    assert set(registry.get_class_names()) == {"solo", "target"}
    assert registry.get_class("target").__name__ == "TargetInitializer"
    assert registry.is_builtin("target")
    assert not caplog.records


@pytest.mark.parametrize("error_type", ["AttributeError", "RuntimeError"])
def test_discover_directory_logs_failed_lazy_export_and_keeps_other_classes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, error_type: str
) -> None:
    script = _SOLO_SCRIPT + (
        "\n__all__ = ['BrokenInitializer', 'SoloInitializer', 'TargetInitializer']\n"
        "def __getattr__(name):\n"
        "    if name == 'TargetInitializer':\n"
        "        from pyrit.setup.initializers.targets import TargetInitializer\n"
        "        return TargetInitializer\n"
        f"    raise {error_type}('export unavailable')\n"
    )
    (tmp_path / "lazy.py").write_text(script, encoding="utf-8")

    registry = InitializerRegistry(discovery_path=tmp_path)

    assert set(registry.get_class_names()) == {"solo", "target"}
    assert "BrokenInitializer" in caplog.text
    assert "export unavailable" in caplog.text
    assert str(tmp_path / "lazy.py") in caplog.text


def test_discover_directory_resolves_declared_lazy_initializer_export(caplog):
    """Test that discovery resolves an initializer exposed through a module's __all__."""
    script = (
        "from pyrit.setup.pyrit_initializer import PyRITInitializer\n\n"
        "__all__ = ['LazyInitializer']\n\n"
        "def __getattr__(name):\n"
        "    if name != 'LazyInitializer':\n"
        "        raise AttributeError(name)\n\n"
        "    class LazyInitializer(PyRITInitializer):\n"
        "        async def initialize_async(self) -> None:\n"
        "            pass\n\n"
        "    return LazyInitializer\n"
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        script_path = Path(temp_dir) / "lazy.py"
        script_path.write_text(script)

        discovered = list(discover_in_directory(directory=Path(temp_dir), base_class=PyRITInitializer))

    assert [item[2] for item in discovered][0].__name__ == "LazyInitializer"
    assert "Failed to load module" not in caplog.text


def test_discover_single_file_registers_builtin():
    """Test that a discovery path pointing at a single file registers it as built-in."""
    with tempfile.TemporaryDirectory() as temp_dir:
        script = Path(temp_dir) / "solo.py"
        script.write_text(_SOLO_SCRIPT)

        registry = InitializerRegistry(discovery_path=script, lazy_discovery=False)

        assert "solo" in registry
        assert registry.is_builtin("solo") is True
        assert registry.is_builtin("not_registered") is False


def test_discover_missing_path_registers_nothing():
    """Test that a non-existent discovery path logs a warning and registers nothing."""
    missing = Path(tempfile.gettempdir()) / "pyrit_missing_initializers_dir_xyz"
    registry = InitializerRegistry(discovery_path=missing, lazy_discovery=False)

    assert registry.get_class_names() == []


def test_discover_single_file_load_failure_registers_nothing():
    """Test that a file that fails to import is skipped without raising."""
    with tempfile.TemporaryDirectory() as temp_dir:
        bad = Path(temp_dir) / "bad.py"
        bad.write_text("def bad syntax(:\n")

        registry = InitializerRegistry(discovery_path=bad, lazy_discovery=False)

        assert registry.get_class_names() == []


def test_register_initializer_collision_keeps_first(lazy_registry):
    """Test that a registry-name collision keeps the first registration."""

    class DupInitializer(PyRITInitializer):
        async def initialize_async(self) -> None:
            pass

    lazy_registry._register_initializer(initializer_class=DupInitializer, builtin=True)
    lazy_registry._register_initializer(initializer_class=DupInitializer)

    assert lazy_registry.get_class("dup") is DupInitializer


def test_register_initializer_swallows_registration_errors(lazy_registry):
    """Test that a failure inside register_class is logged and swallowed."""

    class BadInitializer(PyRITInitializer):
        async def initialize_async(self) -> None:
            pass

    with patch.object(lazy_registry, "register_class", side_effect=RuntimeError("boom")):
        lazy_registry._register_initializer(initializer_class=BadInitializer)

    assert "bad" not in lazy_registry


def test_build_metadata_instantiation_failure_returns_fallback(lazy_registry):
    """Test that _build_metadata falls back when the initializer cannot be instantiated."""

    class ExplodingInitializer(PyRITInitializer):
        """Exploding."""

        def __init__(self) -> None:
            raise RuntimeError("cannot construct")

        async def initialize_async(self) -> None:
            pass

    metadata = lazy_registry._build_metadata(name="exploding", cls=ExplodingInitializer)

    assert metadata.class_description == "Error loading initializer metadata"
    assert metadata.required_env_vars == ()


def test_load_module_from_path_no_spec_raises():
    """Test that _load_module_from_path raises when an import spec cannot be created."""
    with patch(
        "pyrit.registry.components.initializer_registry.importlib.util.spec_from_file_location",
        return_value=None,
    ):
        with pytest.raises(ValueError, match="Could not load initializer script"):
            InitializerRegistry._load_module_from_path(file_path=Path("nope.py"), module_name="nope")


_DATACLASS_SCRIPT_TEMPLATE = (
    "{future}"
    "import sys\n"
    "from dataclasses import dataclass\n\n"
    "from pyrit.setup.pyrit_initializer import PyRITInitializer\n\n"
    "LOADED_MODULE = sys.modules[__name__]\n\n\n"
    "@dataclass\n"
    "class Settings:\n"
    "    value: int = 1\n\n\n"
    "SETTINGS_ANNOTATION = Settings.__annotations__['value']\n\n\n"
    "class DataclassInitializer(PyRITInitializer):\n"
    "    async def initialize_async(self) -> None:\n"
    "        pass\n"
)


@pytest.mark.parametrize(
    "future_import, expected_annotation",
    [("", int), ("from __future__ import annotations\n\n", "int")],
)
def test_create_from_script_paths_loads_dataclass_script(
    lazy_registry: InitializerRegistry, future_import: str, expected_annotation: object
) -> None:
    """Test that scripts defining dataclasses load with their own future flags and module identity."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "dataclass_script.py"
        path.write_text(_DATACLASS_SCRIPT_TEMPLATE.format(future=future_import))

        instances = lazy_registry.create_from_script_paths(script_paths=[path])

    initializer_class = type(instances[0])
    script_globals = initializer_class.initialize_async.__globals__
    assert initializer_class.__module__ == "init_script_dataclass_script"
    assert script_globals["SETTINGS_ANNOTATION"] == expected_annotation
    assert script_globals["LOADED_MODULE"].__dict__ is script_globals
    assert "init_script_dataclass_script" not in sys.modules


def test_load_module_from_path_restores_existing_sys_modules_entry() -> None:
    """Test that loading a script restores a pre-existing module under the same name."""
    existing_module = ModuleType("existing")
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "script.py"
        path.write_text("import sys\nLOADED_MODULE = sys.modules[__name__]\n")

        with patch.dict(sys.modules, {"restore_test_module": existing_module}):
            module = InitializerRegistry._load_module_from_path(file_path=path, module_name="restore_test_module")

            assert module.LOADED_MODULE is module
            assert sys.modules["restore_test_module"] is existing_module


def test_load_module_from_path_removes_sys_modules_entry_on_failure() -> None:
    """Test that a script that fails during execution does not remain in sys.modules."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "failing.py"
        path.write_text("raise RuntimeError('boom')\n")

        with pytest.raises(RuntimeError, match="boom"):
            InitializerRegistry._load_module_from_path(file_path=path, module_name="failing_test_module")

    assert "failing_test_module" not in sys.modules


def test_load_module_from_path_overlapping_loads_keep_their_own_module() -> None:
    """Test that overlapping same-name loads each see their own module and leave no entry behind."""
    sync = ModuleType("overlap_sync")
    sync.first_installed = threading.Event()
    sync.second_running = threading.Event()
    sync.first_done = threading.Event()
    first_script = (
        "import sys\nimport overlap_sync\n"
        "overlap_sync.first_installed.set()\n"
        "overlap_sync.second_running.wait(timeout=1)\n"
        "VISIBLE_AT_END = sys.modules.get(__name__)\n"
    )
    second_script = (
        "import sys\nimport overlap_sync\n"
        "overlap_sync.second_running.set()\n"
        "overlap_sync.first_done.wait(timeout=5)\n"
        "VISIBLE_AT_END = sys.modules.get(__name__)\n"
    )
    results: dict[str, ModuleType] = {}

    with tempfile.TemporaryDirectory() as temp_dir, patch.dict(sys.modules, {"overlap_sync": sync}):
        first_path = Path(temp_dir) / "first.py"
        first_path.write_text(first_script)
        second_path = Path(temp_dir) / "second.py"
        second_path.write_text(second_script)

        def load_first() -> None:
            try:
                results["first"] = InitializerRegistry._load_module_from_path(
                    file_path=first_path, module_name="overlap_test_module"
                )
            finally:
                sync.first_done.set()

        def load_second() -> None:
            sync.first_installed.wait(timeout=5)
            results["second"] = InitializerRegistry._load_module_from_path(
                file_path=second_path, module_name="overlap_test_module"
            )

        threads = [threading.Thread(target=load_first), threading.Thread(target=load_second)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        assert results["first"].VISIBLE_AT_END is results["first"]
        assert results["second"].VISIBLE_AT_END is results["second"]
        assert "overlap_test_module" not in sys.modules


def test_create_from_script_paths_instantiation_failure_raises(lazy_registry):
    """Test that a script whose only initializer fails to instantiate raises ValueError."""
    script = (
        "from pyrit.setup.pyrit_initializer import PyRITInitializer\n\n"
        "class BoomInitializer(PyRITInitializer):\n"
        "    def __init__(self):\n"
        "        raise RuntimeError('boom')\n"
        "    async def initialize_async(self) -> None:\n"
        "        pass\n"
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "boom.py"
        path.write_text(script)

        with pytest.raises(ValueError, match="must contain at least one"):
            lazy_registry.create_from_script_paths(script_paths=[path])


def test_register_from_content_write_failure_raises(lazy_registry):
    """Test that an OSError while writing the script surfaces as ValueError."""
    with patch.object(InitializerRegistry, "_get_custom_scripts_dir", return_value=Path(tempfile.mkdtemp())):
        with patch("pathlib.Path.write_text", side_effect=OSError("disk full")):
            with pytest.raises(ValueError, match="Failed to write initializer script"):
                lazy_registry.register_from_content(name="write_fail", script_content=_VALID_SCRIPT)


def test_register_from_content_temporary_write_failure_does_not_touch_storage(
    lazy_registry: InitializerRegistry,
) -> None:
    """Test that failure to materialize source does not touch persistent storage."""
    storage = MagicMock(spec=CustomInitializerStorage)
    lazy_registry._custom_storage = storage

    with patch("pathlib.Path.write_text", side_effect=OSError("disk full")):
        with pytest.raises(ValueError, match="Failed to write initializer script"):
            lazy_registry.register_from_content(name="write_fail", script_content=_VALID_SCRIPT)

    storage.save_script.assert_not_called()
    storage.delete_script.assert_not_called()


def test_unregister_and_cleanup_unknown_name_raises(lazy_registry):
    """Test that unregistering an unknown, non-built-in name raises KeyError."""
    with pytest.raises(KeyError, match="not found in registry"):
        lazy_registry.unregister_and_cleanup("nonexistent")


def test_get_custom_scripts_dir_creates_directory():
    """Test that _get_custom_scripts_dir returns and creates the managed directory."""
    with tempfile.TemporaryDirectory() as temp_dir:
        with patch("pyrit.common.path.CONFIGURATION_DIRECTORY_PATH", Path(temp_dir)):
            result = InitializerRegistry._get_custom_scripts_dir()

        assert result == Path(temp_dir) / "custom_initializers"
        assert result.exists()
