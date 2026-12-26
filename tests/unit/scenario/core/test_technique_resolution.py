# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Unit tests for pyrit.scenario.core._technique_resolution."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from pyrit.prompt_target import PromptTarget
from pyrit.scenario import AttackTechniqueFactory, ScenarioContext
from pyrit.scenario.core import (
    TechniqueResolutionError,
    merge_technique_factories,
    resolve_technique_factories,
)
from tests.unit.mocks import make_scenario_context


def _mock_factory(*, name: str) -> MagicMock:
    factory = MagicMock(spec=AttackTechniqueFactory)
    factory.name = name
    return factory


def _technique(value: str) -> SimpleNamespace:
    return SimpleNamespace(value=value)


def _context(*, techniques, factories=None) -> ScenarioContext:
    return make_scenario_context(
        objective_target=MagicMock(spec=PromptTarget),
        scenario_techniques=techniques,
        technique_factories=factories or {},
        memory_labels={"op": "unit"},
        include_baseline=False,
        seed_groups_by_dataset={},
    )


@pytest.mark.usefixtures("patch_central_database")
class TestTechniqueResolutionError:
    """TechniqueResolutionError is a ValueError subclass."""

    def test_subclasses_value_error(self):
        assert issubclass(TechniqueResolutionError, ValueError)
        err = TechniqueResolutionError("missing factory")
        assert isinstance(err, ValueError)


@pytest.mark.usefixtures("patch_central_database")
class TestResolveTechniqueFactories:
    """resolve_technique_factories resolves context scenario techniques."""

    def test_keeps_only_selected_in_order(self):
        factories = {
            "alpha": _mock_factory(name="alpha"),
            "beta": _mock_factory(name="beta"),
            "gamma": _mock_factory(name="gamma"),
        }
        context = _context(techniques=[_technique("beta"), _technique("alpha")], factories=factories)
        resolved = resolve_technique_factories(context=context)
        assert list(resolved.keys()) == ["beta", "alpha"]

    def test_raises_when_any_selected_technique_is_missing(self):
        factories = {"alpha": _mock_factory(name="alpha")}
        context = _context(techniques=[_technique("alpha"), _technique("missing")], factories=factories)
        with pytest.raises(TechniqueResolutionError, match="missing"):
            resolve_technique_factories(context=context)

    def test_raises_when_all_selected_techniques_missing(self):
        factories = {"alpha": _mock_factory(name="alpha")}
        context = _context(techniques=[_technique("missing_a"), _technique("missing_b")], factories=factories)
        with pytest.raises(TechniqueResolutionError, match="missing_a"):
            resolve_technique_factories(context=context)

    def test_empty_selection_resolves_without_error(self):
        context = _context(techniques=[])
        assert resolve_technique_factories(context=context) == {}

    def test_error_lists_each_missing_technique_once_in_selection_order(self):
        factories = {"alpha": _mock_factory(name="alpha")}
        context = _context(
            techniques=[
                _technique("missing_a"),
                _technique("alpha"),
                _technique("missing_b"),
                _technique("missing_a"),
            ],
            factories=factories,
        )
        with pytest.raises(TechniqueResolutionError) as exc_info:
            resolve_technique_factories(context=context)
        message = str(exc_info.value)
        assert message.index("missing_a") < message.index("missing_b")
        assert message.count("missing_a") == 1
        assert "TechniqueInitializer().initialize_async()" in message
        assert "extra_factories" in message

    def test_extra_factories_merged_and_override_registry(self):
        registry_factories = {"alpha": _mock_factory(name="alpha")}
        local_alpha = _mock_factory(name="alpha")
        local_only = _mock_factory(name="local")
        context = _context(techniques=[_technique("alpha"), _technique("local")], factories=registry_factories)
        resolved = resolve_technique_factories(
            context=context,
            extra_factories={"alpha": local_alpha, "local": local_only},
        )
        assert list(resolved.keys()) == ["alpha", "local"]
        assert resolved["alpha"] is local_alpha
        assert resolved["local"] is local_only


def test_technique_class_factories_win_over_registered_namesakes() -> None:
    # A registered technique replaced after the class was built doesn't change what the class's
    # techniques build from, so the build runs the factory readiness checked.
    catalog_alpha = _mock_factory(name="alpha")
    local_beta = _mock_factory(name="beta")
    catalog = {"alpha": catalog_alpha, "beta": _mock_factory(name="beta")}

    merged = merge_technique_factories(
        registered={name: _mock_factory(name=name) for name in ("alpha", "beta")},
        technique_class=type("CatalogTechnique", (), {"_factory_sources": catalog}),
        extra_factories={"beta": local_beta},
    )

    assert merged == {"alpha": catalog_alpha, "beta": local_beta}
