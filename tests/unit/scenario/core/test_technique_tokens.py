# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import Iterator
from typing import assert_type
from unittest.mock import MagicMock, patch

import pytest

from pyrit.models import PresetTechnique
from pyrit.registry import ConverterRegistry
from pyrit.scenario import ScenarioTechnique
from pyrit.scenario.core import (
    TechniqueTokenResolution,
    parse_technique_token,
    resolve_preset_techniques,
    resolve_technique_tokens,
)


class _TypedTechnique(ScenarioTechnique):
    ALL = ("all", {"all"})
    First = ("first", set())
    Second = ("second", set())


@pytest.fixture
def converter_registry() -> Iterator[MagicMock]:
    """Register every converter name a token asks for."""
    singleton = MagicMock()
    singleton.instances.get.side_effect = lambda name: MagicMock(name=name)
    with patch.object(ConverterRegistry, "get_registry_singleton", return_value=singleton):
        yield singleton


def _preset_techniques(tokens: list[str] | None) -> list[PresetTechnique] | None:
    return resolve_preset_techniques(tokens=tokens, technique_class=_TypedTechnique, scenario_name="typed-test")


def test_parse_technique_token_preserves_ordered_modifiers() -> None:
    parsed = parse_technique_token("first:converter.one:converter.two")

    assert parsed.base_name == "first"
    assert parsed.modifiers == ("converter.one", "converter.two")


def test_resolve_technique_tokens_preserves_concrete_technique_type() -> None:
    resolution = resolve_technique_tokens(
        tokens=["first", "second"],
        technique_class=_TypedTechnique,
        scenario_name="typed-test",
    )

    assert_type(resolution, TechniqueTokenResolution[_TypedTechnique])
    assert_type(resolution.techniques, list[_TypedTechnique])
    assert resolution.techniques == [_TypedTechnique.First, _TypedTechnique.Second]
    assert resolution.technique_converters == {}
    assert resolution.issues == []


def test_resolve_technique_tokens_reports_invalid_techniques_without_changing_types() -> None:
    resolution = resolve_technique_tokens(
        tokens=["missing", "first"],
        technique_class=_TypedTechnique,
        scenario_name="typed-test",
    )

    assert_type(resolution.techniques, list[_TypedTechnique])
    assert resolution.techniques == [_TypedTechnique.First]
    assert [issue.kind for issue in resolution.issues] == ["unknown_technique"]
    assert resolution.issues[0].name == "missing"


@pytest.mark.parametrize("tokens", [None, []])
def test_resolve_preset_techniques_without_tokens_lists_the_catalog_default(tokens: list[str] | None) -> None:
    assert _preset_techniques(tokens) == [PresetTechnique(name="first"), PresetTechnique(name="second")]


@pytest.mark.usefixtures("converter_registry")
def test_resolve_preset_techniques_lists_a_technique_a_set_and_a_token_both_select_once() -> None:
    assert _preset_techniques(["second", "all:converter.base64"]) == [
        PresetTechnique(name="second", converters=["base64"]),
        PresetTechnique(name="first", converters=["base64"]),
    ]


@pytest.mark.usefixtures("converter_registry")
def test_resolve_preset_techniques_lists_a_converter_as_often_as_the_run_applies_it() -> None:
    assert _preset_techniques(["first:converter.base64", "all:converter.base64:converter.rot13"]) == [
        PresetTechnique(name="first", converters=["base64", "base64", "rot13"]),
        PresetTechnique(name="second", converters=["base64", "rot13"]),
    ]


@pytest.mark.usefixtures("converter_registry")
@pytest.mark.parametrize(
    "tokens", [["all:converter.base64"], ["second", "all:converter.base64"], ["second:converter.base64"]]
)
def test_the_converters_of_a_set_name_only_techniques_that_the_tokens_select(tokens: list[str]) -> None:
    # A run refuses converters for a technique that it doesn't select.
    resolution = resolve_technique_tokens(tokens=tokens, technique_class=_TypedTechnique, scenario_name="typed-test")
    selected = _TypedTechnique.resolve(resolution.techniques, default=_TypedTechnique.default())
    assert resolution.technique_converters.keys() <= {technique.value for technique in selected}


@pytest.mark.usefixtures("converter_registry")
def test_resolve_preset_techniques_returns_none_when_a_token_does_not_resolve() -> None:
    assert _preset_techniques(["first:converter.base64", "missing"]) is None
    assert _preset_techniques(["first:base64"]) is None
