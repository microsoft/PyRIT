# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Unit tests for the unified Parameter model and its coercion methods."""

import json
from collections.abc import Callable, Collection, Sequence
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any, Literal, Union, assert_type, get_args

import pytest
from pydantic import ValidationError

from pyrit.common import REQUIRED_VALUE
from pyrit.models import (
    ComponentType,
    Parameter,
    RegistryReference,
    SeedPrompt,
    display_choices,
)
from pyrit.models.parameter import (
    _is_scalar_param_type,
)


class _Speed(Enum):
    FAST = "fast"
    SLOW = "slow"


class _Unsupported:
    """Stand-in for an arbitrary (non-scalar, non-registry) constructor type."""


def test_seed_prompt_parameter_uses_a_multiline_text_catalog_with_the_loaded_default() -> None:
    prompt = SeedPrompt(value="Instructions\n{{ objective }}", parameters=["objective"])
    parameter = Parameter(name="system_prompt", description="Instructions", param_type=SeedPrompt, default=prompt)
    parameter.validate()
    assert parameter.is_external_input
    assert parameter.is_string_coercible
    external = parameter.for_external_catalog()
    assert external.type_name == "str"
    assert external.multiline
    assert external.default == prompt.value
    assert parameter.project_json_value(prompt) == prompt.value
    assert parameter.coerce_value(prompt) is prompt
    converted = parameter.coerce_value("New instructions\n{{ objective }}")
    assert isinstance(converted, SeedPrompt)
    assert converted.value == "New instructions\n{{ objective }}"
    assert converted.is_jinja_template
    assert converted.parameters == ["objective"]
    assert parameter.validate_json_value(prompt.value) == prompt.value
    with pytest.raises(ValueError):
        parameter.validate_json_value({"value": "Not a prompt text input"})


def test_optional_seed_prompt_accepts_none_without_a_placeholder_string() -> None:
    parameter = Parameter(name="prompt", description="", param_type=SeedPrompt | None)
    assert parameter.coerce_value(None) is None
    assert parameter.validate_json_value(None) is None
    assert parameter.project_json_value(None) is None
    assert parameter.for_external_catalog().param_type == str | None


@pytest.mark.parametrize(
    ("annotation", "value", "expected"),
    [
        (str, "", ""),
        (int, 0, 0),
        (float, 0.5, 0.5),
        (bool, False, False),
        (list[str], ["a", "a"], ["a", "a"]),
        (list[int], [0, 2], [0, 2]),
        (int | None, None, None),
        (_Speed, "FAST", _Speed.FAST),
        (list[_Speed], ["slow", "FAST"], [_Speed.SLOW, _Speed.FAST]),
        (Literal["a", "b"], "a", "a"),
    ],
)
def test_strict_json_input_preserves_supported_values(annotation: Any, value: Any, expected: Any) -> None:
    parameter = Parameter(name="setting", description="", param_type=annotation)
    assert parameter.is_json_input
    assert parameter.validate_json_value(value) == expected


@pytest.mark.parametrize(
    ("annotation", "value"),
    [
        (int, "1"),
        (int, True),
        (int, 1.5),
        (int, None),
        (bool, "false"),
        (bool, 0),
        (str, 1),
        (str, {}),
        (list[int], ["1"]),
        (list[str], [None]),
        (list[str], "a"),
    ],
)
def test_strict_json_input_rejects_coercible_wrong_types(annotation: Any, value: Any) -> None:
    parameter = Parameter(name="setting", description="", param_type=annotation)
    with pytest.raises(ValidationError):
        parameter.validate_json_value(value)


@pytest.mark.parametrize("annotation", [Path, object, dict[str, str], Sequence[str], str | Callable[[], str]])
def test_strict_json_input_does_not_widen_the_technique_rest_contract(annotation: Any) -> None:
    parameter = Parameter(name="setting", description="", param_type=annotation, default=None)
    assert not parameter.is_json_input
    with pytest.raises(ValueError, match="requires a Python value"):
        parameter.validate_json_value("value")


def test_strict_json_reference_shape_and_nullable_names() -> None:
    parameter = Parameter(
        name="targets",
        description="",
        reference=RegistryReference(component_type=ComponentType.TARGET, annotation=list[object] | None),
    )
    assert parameter.validate_json_value(None) is None
    assert parameter.validate_json_value(["one", "one"]) == ["one", "one"]
    with pytest.raises(ValidationError):
        parameter.validate_json_value([object()])


@pytest.mark.parametrize(
    ("parameter", "type_name"),
    [
        (Parameter(name="offset", description="", param_type=int | None), "int | None"),
        (Parameter(name="values", description="", param_type=list[int] | None), "list[int] | None"),
        (Parameter(name="mode", description="", param_type=Literal["a", "b"] | None), "str | None"),
        (Parameter(name="flag", description="", param_type=bool | None), "bool | None"),
        (Parameter(name="ratio", description="", param_type=float | None), "float | None"),
        (Parameter(name="speed", description="", param_type=_Speed | None), "_Speed | None"),
        (
            Parameter(
                name="target",
                description="",
                reference=RegistryReference(component_type=ComponentType.TARGET, annotation=object | None),
            ),
            "str | None",
        ),
        (
            Parameter(
                name="targets",
                description="",
                reference=RegistryReference(component_type=ComponentType.TARGET, annotation=list[object] | None),
            ),
            "list[str] | None",
        ),
    ],
    ids=["scalar", "list", "choices", "boolean", "float", "enum", "reference", "list-reference"],
)
def test_nullable_parameter_round_trip_keeps_accepting_none(parameter: Parameter, type_name: str) -> None:
    restored = Parameter.model_validate_json(parameter.model_dump_json())

    assert parameter.type_name == type_name
    assert restored.type_name.endswith(" | None")
    assert "nullable" not in parameter.model_dump()
    assert parameter.validate_json_value(None) is None
    assert restored.validate_json_value(None) is None


@pytest.mark.parametrize(
    ("annotation", "type_name", "choices", "values"),
    [
        (Literal[None, "a", "None"], "str | None", ["a", "None"], [None, "a", "None"]),
        (Literal["a", None] | None, "str | None", ["a"], [None, "a"]),
        (Literal[None, 1, 2], "int | None", ["1", "2"], [None, 1, 2]),
        (Literal[None], "None", [], [None]),
        (list[Literal[None, "a"]], "list[str | None]", ["a"], [[None, "a"]]),
        (list[int | None], "list[int | None]", None, [[None, 1]]),
        (list[int | None] | None, "list[int | None] | None", None, [None, [None, 1]]),
    ],
)
def test_nullable_literal_and_list_elements_round_trip(
    annotation: Any, type_name: str, choices: list[str] | None, values: list[Any]
) -> None:
    parameter = Parameter(name="setting", description="", param_type=annotation)
    restored = Parameter.model_validate_json(parameter.model_dump_json())

    for candidate in (parameter, restored):
        candidate.validate()
        assert candidate.type_name == type_name
        assert candidate.choices == choices
        for value in values:
            assert candidate.validate_json_value(value) == value
            assert candidate.coerce_value(value) == value
        with pytest.raises(ValueError):
            candidate.validate_json_value({"invalid": "value"})


@pytest.mark.parametrize(
    ("type_name", "is_list", "value"),
    [("int", False, 7), ("list[int]", True, [7]), ("str", False, "name")],
)
def test_legacy_wire_without_nullable_type_keeps_its_contract(type_name: str, is_list: bool, value: Any) -> None:
    restored = Parameter.model_validate(
        {"name": "setting", "description": "", "type_name": type_name, "is_list": is_list}
    )
    assert restored.type_name == type_name
    assert restored.validate_json_value(value) == value
    with pytest.raises(ValidationError):
        restored.validate_json_value(None)


def test_nullable_types_survive_constructor_derivation_and_catalog_json() -> None:
    from pyrit.backend.models.targets import TargetTypeEntry, TargetTypeResponse
    from pyrit.registry.resolution import derive_parameters

    class Component:
        def __init__(self, *, offset: int | None, values: list[int] | None = None) -> None:
            pass

    parameters = derive_parameters(cls=Component)
    catalog = TargetTypeResponse(items=[TargetTypeEntry(target_type="Component", parameters=parameters)])
    restored = TargetTypeResponse.model_validate_json(catalog.model_dump_json())

    assert parameters[0].required
    assert not parameters[1].required
    for parameter in restored.items[0].parameters:
        assert parameter.validate_json_value(None) is None
    assert restored.items[0].parameters[0].validate_json_value(7) == 7
    assert restored.items[0].parameters[1].validate_json_value([7]) == [7]


@pytest.mark.parametrize(
    "parameter",
    [
        Parameter(name="offset", description="", param_type=int),
        Parameter(name="values", description="", param_type=list[int]),
        Parameter(name="target", description="", reference=RegistryReference(component_type=ComponentType.TARGET)),
    ],
    ids=["scalar", "list", "reference"],
)
def test_non_nullable_parameter_round_trip_keeps_rejecting_none(parameter: Parameter) -> None:
    restored = Parameter.model_validate_json(parameter.model_dump_json())

    assert "nullable" not in restored.model_dump()
    for candidate in (parameter, restored):
        with pytest.raises(ValidationError):
            candidate.validate_json_value(None)


def test_scalar_projection_keeps_enum_values_but_does_not_coerce_source_types() -> None:
    parameter = Parameter(name="speeds", description="", param_type=list[_Speed])
    assert parameter.project_json_value([_Speed.SLOW, _Speed.FAST]) == ["slow", "fast"]
    with pytest.raises(ValueError):
        Parameter(name="opaque", description="", param_type=object).project_json_value(object())


def test_supplied_value_validation_does_not_apply_the_strict_external_support_policy() -> None:
    path = Path("local.txt")
    parameter = Parameter(name="path", description="", param_type=Path)
    parameter.validate_value(path)
    with pytest.raises(ValueError, match="requires a Python value"):
        parameter.validate_json_value(path)
    enum = Parameter(name="speed", description="", param_type=_Speed)
    with pytest.raises(ValueError, match="expects"):
        enum.validate_value("FAST")
    assert enum.validate_json_value("FAST") is _Speed.FAST


class TestParameter:
    """Tests for the five-field pyrit.common.Parameter."""

    def test_minimal_construction(self) -> None:
        p = Parameter(name="x", description="some param")

        assert p.name == "x"
        assert p.description == "some param"
        assert p.default is None
        assert p.param_type is None
        assert p.reference is None

    def test_full_construction(self) -> None:
        p = Parameter(
            name="max_turns",
            description="turn cap",
            default=5,
            param_type=Literal[1, 5, 10],
        )

        assert p.default == 5
        assert p.param_type == Literal[1, 5, 10]

    def test_parameter_is_hashable(self) -> None:
        """Frozen dataclass means Parameters can live in sets and dict keys."""
        p = Parameter(name="x", description="d")

        assert {p} == {p}

    def test_list_param_type_accepted(self) -> None:
        """``param_type=list[str]`` is accepted (GenericAlias, not type)."""
        p = Parameter(name="datasets", description="d", param_type=list[str])

        assert p.param_type == list[str]

    def test_parameter_is_immutable(self) -> None:
        p = Parameter(name="x", description="d")

        with pytest.raises(ValidationError):
            p.name = "y"  # type: ignore[misc]


class TestParameterSerialization:
    """``Parameter.model_dump`` projects the live type into JSON-friendly display fields."""

    def test_scalar_with_default(self) -> None:
        dumped = Parameter(name="n", description="d", default=5, param_type=int).model_dump()

        assert dumped == {
            "name": "n",
            "description": "d",
            "default": "5",
            "type_name": "int",
            "required": False,
            "choices": None,
            "is_list": False,
            "reference_type": None,
            "variants": None,
            "sensitive": False,
            "multiline": False,
            "identity_conflicting": False,
            "copy_locked": False,
        }

    def test_excludes_live_only_fields(self) -> None:
        dumped = Parameter(name="n", description="d", param_type=int).model_dump()

        assert "param_type" not in dumped
        assert "reference" not in dumped
        assert "destination" not in dumped

    def test_reference_type_serializes_component_family(self) -> None:
        parameter = Parameter(
            name="target",
            description="d",
            reference=RegistryReference(component_type=ComponentType.TARGET),
        )
        dumped = parameter.model_dump()
        restored = Parameter.model_validate(dumped)

        assert dumped["reference_type"] == "target"
        assert dumped["type_name"] == "str"
        assert dumped["is_list"] is False
        assert restored.reference == RegistryReference(component_type=ComponentType.TARGET, annotation=str)
        assert restored.reference_type == "target"

    def test_sensitive_round_trips(self) -> None:
        parameter = Parameter(
            name="token",
            description="d",
            param_type=str,
            sensitive=True,
            multiline=True,
            identity_conflicting=True,
        )

        restored = Parameter.model_validate_json(parameter.model_dump_json())

        assert restored.sensitive is True
        assert restored.multiline is True
        assert restored.identity_conflicting is True

    def test_list_reference_shape_round_trips(self) -> None:
        parameter = Parameter(
            name="targets",
            description="d",
            reference=RegistryReference(component_type=ComponentType.TARGET, annotation=list[object]),
        )

        dumped = parameter.model_dump()
        restored = Parameter.model_validate(dumped)

        assert dumped["type_name"] == "list[str]"
        assert dumped["is_list"] is True
        assert restored.reference == RegistryReference(component_type=ComponentType.TARGET, annotation=list[str])

    def test_required_default_serializes_to_none(self) -> None:
        p = Parameter(name="mode", description="d", default=REQUIRED_VALUE, param_type=Literal["a", "b"])
        dumped = p.model_dump()

        assert dumped["required"] is True
        assert dumped["default"] is None
        assert dumped["type_name"] == "str"
        assert dumped["choices"] == ["a", "b"]

    @pytest.mark.parametrize("default", [REQUIRED_VALUE, None])
    def test_required_status_round_trips(self, default: object) -> None:
        original = Parameter(name="count", description="d", param_type=int, default=default)

        restored = Parameter.model_validate_json(original.model_dump_json())

        assert restored.required is original.required
        assert restored.default is default
        assert restored.coerce_value("5") == 5

    def test_enum_default_serializes_to_member_value(self) -> None:
        dumped = Parameter(name="speed", description="d", default=_Speed.FAST, param_type=_Speed).model_dump()

        assert dumped["default"] == "fast"
        assert dumped["choices"] == ["fast", "slow"]

    def test_list_type_is_flagged(self) -> None:
        dumped = Parameter(name="tags", description="d", default=["x"], param_type=list[str]).model_dump()

        assert dumped["type_name"] == "list[str]"
        assert dumped["is_list"] is True
        assert dumped["default"] == ["x"]

    def test_constrained_list_surfaces_element_choices(self) -> None:
        dumped = Parameter(name="tags", description="d", default=["fast"], param_type=list[_Speed]).model_dump()

        assert dumped["type_name"] == "list[str]"
        assert dumped["is_list"] is True
        assert dumped["choices"] == ["fast", "slow"]

    def test_list_default_serializes_elementwise(self) -> None:
        """A list default is preserved as a list of display strings, not flattened to ``"['1', '2']"``."""
        dumped = Parameter(name="nums", description="d", default=[1, 2], param_type=list[int]).model_dump()

        assert dumped["default"] == ["1", "2"]

    def test_optional_scalar_unwraps_to_base_name(self) -> None:
        """``Optional[int]`` renders the base scalar name, matching choices/coercion."""
        dumped = Parameter(name="n", description="d", param_type=int | None).model_dump()

        assert dumped["type_name"] == "int | None"

    def test_optional_list_preserves_display_and_coercion(self) -> None:
        parameter = Parameter(name="values", description="", param_type=list[int] | None)
        parameter.validate()
        assert parameter.type_name == "list[int] | None"
        assert parameter.is_list
        assert parameter.coerce_value(None) is None
        assert parameter.coerce_value(["1"]) == [1]

    def test_path_round_trip_preserves_coercion(self) -> None:
        dumped = Parameter(name="input_path", description="d", param_type=Path).model_dump()

        restored = Parameter.model_validate(dumped)

        assert dumped["type_name"] == "Path"
        assert restored.param_type is Path
        assert restored.coerce_value("images/input.jpg") == Path("images/input.jpg")

    def test_optional_path_is_path(self) -> None:
        parameter = Parameter(name="input_path", description="d", param_type=Path | None)

        assert parameter.is_path is True


@pytest.mark.parametrize(
    "annotation",
    [Path | str, str | Path, Path | str | None, str | Path | None, Union[str, Path]],  # noqa: UP007
)
def test_path_or_str_contract_round_trip(annotation: object) -> None:
    parameter = Parameter(name="source", description="d", param_type=annotation)
    restored = Parameter.model_validate_json(parameter.model_dump_json())
    url = "https://account.blob.core.windows.net/container/input.png?versionid=123"
    path = Path("input.png")

    for candidate in (parameter, restored):
        candidate.validate()
        assert candidate.is_path is False
        assert candidate.is_path_or_str is True
        assert candidate.is_string_coercible is True
        assert candidate.type_name == ("Path | str | None" if type(None) in get_args(annotation) else "Path | str")
        assert candidate.is_list is False
        assert candidate.coerce_value(url) == url
        assert candidate.coerce_value(path) is path
        assert candidate.coerce_value("input.png") == "input.png"
        with pytest.raises(ValueError, match="expects a Path or str"):
            candidate.coerce_value(123)


@pytest.mark.parametrize("annotation", [str, Path, Path | int, str | int, Path | str | int, list[Path | str]])
def test_path_or_str_does_not_match_other_types(annotation: object) -> None:
    parameter = Parameter(name="source", description="d", param_type=annotation)
    assert parameter.is_path_or_str is False


def test_optional_path_or_str_accepts_none() -> None:
    parameter = Parameter(name="source", description="d", param_type=Path | str | None)
    assert parameter.coerce_value(None) is None


def test_list_path_or_str_contract_round_trip() -> None:
    parameter = Parameter(name="sources", description="d", param_type=list[Path | str])
    restored = Parameter.model_validate_json(parameter.model_dump_json())
    values = [Path("input.png"), "https://account.blob.core.windows.net/container/input.png"]

    for candidate in (parameter, restored):
        candidate.validate()
        assert candidate.type_name == "list[Path | str]"
        assert candidate.is_list is True
        assert candidate.is_string_coercible is False
        assert candidate.coerce_value(values) == values


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (Path, True),
        (Path | None, True),
        (Path | str, True),
        (str | Path | None, True),
        (Path | int, True),
        (list[Path | str], True),
        (Sequence[Path], True),
        (str, False),
        (str | None, False),
        (list[str], False),
        (int, False),
    ],
)
def test_mentions_path(annotation: object, expected: bool) -> None:
    assert Parameter(name="source", description="d", param_type=annotation).mentions_path is expected


@pytest.mark.parametrize(
    ("annotation", "allowed_path_params", "expected"),
    [
        (str, frozenset(), True),
        (Path | str, frozenset(), False),
        (Path | str, frozenset({"source"}), True),
        (Path, frozenset({"other"}), False),
        (_Unsupported, frozenset({"source"}), False),
    ],
)
def test_is_allowed_external_input(annotation: object, allowed_path_params: frozenset[str], expected: bool) -> None:
    parameter = Parameter(name="source", description="d", param_type=annotation)

    assert parameter.is_allowed_external_input(allowed_path_params=allowed_path_params) is expected


class TestIsScalarParamType:
    """``_is_scalar_param_type`` recognizes plain and constrained scalars."""

    @pytest.mark.parametrize("annotation", [str, int, float, bool, Path, Literal["a", "b"], _Speed])
    def test_scalar_forms(self, annotation: object) -> None:
        assert _is_scalar_param_type(annotation) is True

    @pytest.mark.parametrize("annotation", [None, list[str], list[int], _Unsupported])
    def test_non_scalar_forms(self, annotation: object) -> None:
        assert _is_scalar_param_type(annotation) is False


class TestDisplayChoices:
    """``display_choices`` derives the allowed set from a constrained-scalar type."""

    def test_literal_returns_args(self) -> None:
        assert display_choices(Literal["fast", "slow"]) == ("fast", "slow")

    def test_optional_literal_unwrapped(self) -> None:
        assert display_choices(Literal["a", "b"] | None) == ("a", "b")

    def test_enum_returns_member_values(self) -> None:
        assert display_choices(_Speed) == ("fast", "slow")

    @pytest.mark.parametrize("annotation", [None, str, int, list[str]])
    def test_unconstrained_returns_none(self, annotation: object) -> None:
        assert display_choices(annotation) is None

    def test_constrained_list_unwraps_to_element_choices(self) -> None:
        assert display_choices(list[Literal["a", "b"]]) == ("a", "b")
        assert display_choices(list[_Speed]) == ("fast", "slow")


class TestIsStringCoercible:
    """``Parameter.is_string_coercible`` reflects whether a string token can supply the value."""

    @pytest.mark.parametrize(
        "param_type",
        [str, int, float, bool, Path, Literal["a", "b"], _Speed, int | None, _Speed | None],
    )
    def test_coercible_value_types(self, param_type: object) -> None:
        p = Parameter(name="x", description="d", param_type=param_type)
        assert p.is_string_coercible is True

    @pytest.mark.parametrize("param_type", [None, list[str], _Unsupported])
    def test_non_coercible_value_types(self, param_type: object) -> None:
        p = Parameter(name="x", description="d", param_type=param_type)
        assert p.is_string_coercible is False

    def test_reference_is_never_coercible(self) -> None:
        p = Parameter(
            name="target",
            description="d",
            reference=RegistryReference(component_type=ComponentType.TARGET),
        )
        assert p.is_string_coercible is False

    def test_opaque_is_never_coercible(self) -> None:
        p = Parameter(name="value", description="d", param_type=str, opaque=True)
        assert p.is_string_coercible is False


class TestIsReferenceTo:
    """``Parameter.is_reference_to`` is the single predicate for "points at this component family"."""

    def test_matching_component_type_is_true(self) -> None:
        p = Parameter(
            name="converter_target",
            description="d",
            reference=RegistryReference(component_type=ComponentType.TARGET),
        )
        assert p.is_reference_to(ComponentType.TARGET) is True

    def test_other_component_type_is_false(self) -> None:
        p = Parameter(
            name="converter_target",
            description="d",
            reference=RegistryReference(component_type=ComponentType.TARGET),
        )
        assert p.is_reference_to(ComponentType.SCORER) is False

    def test_non_reference_is_false(self) -> None:
        p = Parameter(name="x", description="d", param_type=int)
        assert p.is_reference_to(ComponentType.TARGET) is False


class TestValidateValue:
    @pytest.mark.parametrize(
        ("annotation", "value"),
        [(int, "7"), (int, 0.5), (bool, "false"), (str, 7), (list[str], [7]), (_Speed, "fast")],
    )
    def test_rejects_values_that_still_need_coercion(self, annotation: Any, value: Any) -> None:
        parameter = Parameter(name="value", description="Input", param_type=annotation)
        with pytest.raises(ValueError, match="expects"):
            parameter.validate_value(value)

    def test_preserves_resolved_list_and_enum_identity(self) -> None:
        parameter = Parameter(name="speeds", description="Speeds", param_type=list[_Speed])
        values = [_Speed.FAST]
        parameter.validate_value(values)
        assert values == [_Speed.FAST]
        assert values[0] is _Speed.FAST

    @pytest.mark.parametrize("reference", [False, True])
    def test_live_values_are_not_coerced(self, reference: bool) -> None:
        parameter = Parameter(
            name="value",
            description="Live object",
            reference=RegistryReference(component_type=ComponentType.TARGET) if reference else None,
            opaque=not reference,
        )
        parameter.validate_value(object())


class TestCoerceValueScalars:
    """``Parameter.coerce_value`` coerces plain scalars."""

    def test_int(self) -> None:
        p = Parameter(name="n", description="d", param_type=int)
        assert p.coerce_value("5") == 5

    @pytest.mark.parametrize("value", [0.5, -0.5, 3.5, float("inf"), float("-inf"), float("nan")])
    def test_int_rejects_non_integral_numbers(self, value: float) -> None:
        parameter = Parameter(name="count", description="Count", param_type=int)
        with pytest.raises(ValueError):
            parameter.coerce_value(value)

    @pytest.mark.parametrize("value", [0, 7, 7.0, "7"])
    def test_int_preserves_integral_inputs(self, value: int | float | str) -> None:
        parameter = Parameter(name="count", description="Count", param_type=int)
        result = parameter.coerce_value(value)
        assert result == int(value)
        assert type(result) is int

    def test_int_list_rejects_fractional_elements(self) -> None:
        parameter = Parameter(name="counts", description="Counts", param_type=list[int])
        with pytest.raises(ValueError):
            parameter.coerce_value([1, 0.5])

    def test_int_rejects_fractional_decimal_and_fraction(self) -> None:
        from decimal import Decimal
        from fractions import Fraction

        parameter = Parameter(name="count", description="Count", param_type=int)
        for value in (Decimal("0.5"), Fraction(-1, 2)):
            with pytest.raises(ValueError, match="fractional part"):
                parameter.coerce_value(value)
        assert parameter.coerce_value(Decimal("7")) == 7
        assert parameter.coerce_value(Fraction(7, 1)) == 7

    def test_float(self) -> None:
        p = Parameter(name="r", description="d", param_type=float)
        assert p.coerce_value("0.25") == 0.25

    def test_bool(self) -> None:
        p = Parameter(name="flag", description="d", param_type=bool)
        assert p.coerce_value("yes") is True

    def test_str_passthrough(self) -> None:
        p = Parameter(name="s", description="d", param_type=str)
        assert p.coerce_value("hello") == "hello"

    def test_path(self) -> None:
        p = Parameter(name="path", description="d", param_type=Path)
        assert p.coerce_value("images/input.jpg") == Path("images/input.jpg")

    def test_int_invalid_raises(self) -> None:
        p = Parameter(name="n", description="d", param_type=int)
        with pytest.raises(ValueError, match="could not be coerced to int"):
            p.coerce_value("not-a-number")

    def test_bool_invalid_raises(self) -> None:
        p = Parameter(name="flag", description="d", param_type=bool)
        with pytest.raises(ValueError, match="boolean"):
            p.coerce_value("maybe")


class TestCoerceValueConstrainedScalars:
    """``Parameter.coerce_value`` validates membership for Literal / Enum."""

    def test_literal_member(self) -> None:
        p = Parameter(name="speed", description="d", param_type=Literal["fast", "slow"])
        assert p.coerce_value("fast") == "fast"

    def test_literal_coerces_to_member_type(self) -> None:
        p = Parameter(name="n", description="d", param_type=Literal[1, 5, 10])
        result = p.coerce_value("5")
        assert result == 5
        assert isinstance(result, int)

    def test_literal_invalid_raises(self) -> None:
        p = Parameter(name="speed", description="d", param_type=Literal["fast", "slow"])
        with pytest.raises(ValueError, match="one of"):
            p.coerce_value("medium")

    def test_enum_by_value(self) -> None:
        p = Parameter(name="speed", description="d", param_type=_Speed)
        assert p.coerce_value("fast") is _Speed.FAST

    def test_enum_by_member(self) -> None:
        p = Parameter(name="speed", description="d", param_type=_Speed)
        assert p.coerce_value(_Speed.SLOW) is _Speed.SLOW

    def test_optional_enum_by_value(self) -> None:
        p = Parameter(name="speed", description="d", param_type=_Speed | None)
        assert p.coerce_value("slow") is _Speed.SLOW

    def test_enum_invalid_raises(self) -> None:
        p = Parameter(name="speed", description="d", param_type=_Speed)
        with pytest.raises(ValueError, match="one of"):
            p.coerce_value("medium")


class TestCoerceValueLists:
    """``Parameter.coerce_value`` coerces each element of a ``list[...]`` param."""

    def test_list_str(self) -> None:
        p = Parameter(name="ds", description="d", param_type=list[str])
        assert p.coerce_value(["a", "b"]) == ["a", "b"]

    def test_list_int(self) -> None:
        p = Parameter(name="ns", description="d", param_type=list[int])
        assert p.coerce_value(["1", "2", "3"]) == [1, 2, 3]

    def test_list_literal_membership(self) -> None:
        p = Parameter(name="modes", description="d", param_type=list[Literal["a", "b"]])
        assert p.coerce_value(["a", "b", "a"]) == ["a", "b", "a"]

    def test_list_literal_invalid_raises(self) -> None:
        p = Parameter(name="modes", description="d", param_type=list[Literal["a", "b"]])
        with pytest.raises(ValueError, match="one of"):
            p.coerce_value(["a", "z"])

    def test_non_list_value_raises(self) -> None:
        p = Parameter(name="ds", description="d", param_type=list[str])
        with pytest.raises(ValueError, match="expects a list"):
            p.coerce_value("not-a-list")


class TestCoerceValuePassthrough:
    """Reference / arbitrary / None param_types pass through unchanged."""

    @pytest.mark.parametrize("param_type", [int | None, _Speed | None, list[str] | None])
    def test_optional_type_accepts_none(self, param_type: object) -> None:
        p = Parameter(name="value", description="d", param_type=param_type)
        assert p.coerce_value(None) is None

    def test_param_type_none_returns_distinct_object(self) -> None:
        raw = ["a", "b"]
        coerced = Parameter(name="opts", description="d").coerce_value(raw)

        assert coerced == raw
        assert coerced is not raw

        raw.append("c")
        assert coerced == ["a", "b"]

    def test_unsupported_type_with_value_passes_through(self) -> None:
        sentinel = _Unsupported()
        p = Parameter(name="obj", description="d", param_type=_Unsupported)
        assert p.coerce_value(sentinel) is sentinel

    def test_reference_param_passes_value_through(self) -> None:
        """A reference parameter never coerces — the registry resolves it by name."""
        p = Parameter(
            name="converter_target",
            description="d",
            reference=RegistryReference(component_type=ComponentType.TARGET),
        )
        assert p.coerce_value("my_target") == "my_target"

    def test_opaque_param_passes_value_through_by_identity(self) -> None:
        """An opaque parameter returns the live object unchanged — never coerced or copied."""
        live = {"converter": object()}
        p = Parameter(name="technique_converters", description="d", opaque=True)
        assert p.coerce_value(live) is live

    def test_opaque_param_does_not_deepcopy_none(self) -> None:
        """Opaque takes precedence over the ``param_type=None`` deep-copy passthrough."""
        raw = ["a", "b"]
        coerced = Parameter(name="cfg", description="d", opaque=True).coerce_value(raw)
        assert coerced is raw


class TestValidate:
    """``Parameter.validate`` accepts supported forms and tolerates defaulted others."""

    @pytest.mark.parametrize(
        "param_type",
        [None, str, int, float, bool, Path, Literal["a", "b"], _Speed, list[str], list[int], list[Literal["a", "b"]]],
    )
    def test_supported_forms_ok(self, param_type: object) -> None:
        Parameter(name="x", description="d", param_type=param_type).validate()

    def test_unsupported_without_default_raises(self) -> None:
        p = Parameter(name="x", description="d", param_type=_Unsupported)
        with pytest.raises(ValueError, match="unsupported param_type"):
            p.validate()

    def test_unsupported_with_default_tolerated(self) -> None:
        p = Parameter(name="x", description="d", param_type=_Unsupported, default=_Unsupported())
        p.validate()

    def test_reference_param_is_valid(self) -> None:
        p = Parameter(
            name="target",
            description="d",
            reference=RegistryReference(component_type=ComponentType.TARGET),
        )
        p.validate()

    def test_opaque_param_is_valid_without_param_type_or_default(self) -> None:
        """An opaque parameter needs neither a ``param_type`` nor a default to validate."""
        Parameter(name="technique_converters", description="d", opaque=True).validate()


class TestCoercionParity:
    """Derived annotations use the same coercion as declared parameters."""

    @pytest.mark.parametrize(
        "annotation, raw, expected",
        [
            (int, "7", 7),
            (float, "1.5", 1.5),
            (bool, "true", True),
            (Literal["a", "b"], "b", "b"),
            (Literal[1, 2], "2", 2),
            (int | None, "9", 9),
        ],
    )
    def test_derived_param_coerces(self, annotation: object, raw: str, expected: object) -> None:
        from pyrit.registry.resolution import derive_parameters

        class _Holder:
            def __init__(self, *, value=None) -> None:
                self.value = value

        _Holder.__init__.__annotations__["value"] = annotation
        param = next(p for p in derive_parameters(cls=_Holder) if p.name == "value")

        assert param.coerce_value(raw) == expected


class TestIsExternalInput:
    """``is_external_input`` marks the parameters REST, CLI, and GUI callers may supply."""

    @pytest.mark.parametrize(
        "param_type",
        [
            str,
            int | None,
            Path,
            Path | str,
            Literal["a", "b"],
            _Speed,
            list[str],
            list[_Speed] | None,
            Sequence[str],
            Collection[str] | None,
            Sequence[_Speed],
            str | list[str],
            str | Callable[[], str] | None,
            _Speed | str,
            int | tuple[int, int],
            int | Literal["4", "8"],
            str | dict[str, str],
            str | _Unsupported,
            Collection[str] | _Unsupported,
        ],
    )
    def test_supported_external_types(self, param_type: object) -> None:
        assert Parameter(name="p", description="d", param_type=param_type).is_external_input

    @pytest.mark.parametrize(
        "param_type",
        [
            None,
            Any,
            "SeedPrompt | None",
            _Unsupported,
            Callable[[], str],
            tuple[int, int],
            dict[str, str],
            set[str],
            list[Path],
            list[Path | str],
            Collection[Path],
            Sequence[Path | str] | None,
            _Speed | Path,
            str | Path | int,
            str | list[Path],
            _Unsupported | Path,
            list[list[str]],
            Sequence[list[str]],
            tuple[int, int] | _Unsupported,
        ],
    )
    def test_other_types_take_python_objects_only(self, param_type: object) -> None:
        assert not Parameter(name="p", description="d", param_type=param_type).is_external_input

    def test_references_and_structured_inputs_are_external(self) -> None:
        reference = Parameter(
            name="t", description="d", reference=RegistryReference(component_type=ComponentType.TARGET)
        )
        structured = Parameter(name="s", description="d", param_type=_Unsupported, variants={"one": []})

        assert reference.is_external_input
        assert structured.is_external_input

    def test_opaque_parameter_is_not_external(self) -> None:
        assert not Parameter(name="o", description="d", param_type=str, opaque=True).is_external_input


class TestForExternalCatalog:
    """``for_external_catalog`` describes a parameter in the form external callers send it."""

    @pytest.mark.parametrize(
        ("param_type", "type_name", "is_list", "choices"),
        [
            (Collection[str], "list[str]", True, None),
            (Sequence[int] | None, "list[int] | None", True, None),
            (Collection[_Speed], "list[str]", True, ["fast", "slow"]),
            (int | tuple[int, int], "int", False, None),
            (int | Literal["4", "8", "12"], "int", False, None),
            (str | list[str], "str", False, None),
            (Sequence[str] | str, "list[str]", True, None),
            (_Speed | str, "_Speed", False, ["fast", "slow"]),
            (str | Callable[[], str] | None, "str | None", False, None),
        ],
    )
    def test_describes_the_external_form(
        self, param_type: object, type_name: str, is_list: bool, choices: list[str] | None
    ) -> None:
        parameter = Parameter(name="p", description="d", param_type=param_type, default=None)

        described = parameter.for_external_catalog().model_dump(mode="json")

        assert (described["type_name"], described["is_list"], described["choices"]) == (type_name, is_list, choices)
        assert parameter.param_type == param_type

    def test_flat_enum_collection_matches_the_enum_list_contract(self) -> None:
        listed = Parameter(name="p", description="d", param_type=list[_Speed]).model_dump(mode="json")
        collected = Parameter(name="p", description="d", param_type=Collection[_Speed]).for_external_catalog()

        assert collected.model_dump(mode="json") == listed

    @pytest.mark.parametrize("param_type", [str, int | None, Path | str, list[str], Literal["a", "b"], _Speed])
    def test_external_forms_are_returned_unchanged(self, param_type: object) -> None:
        parameter = Parameter(name="p", description="d", param_type=param_type)

        assert parameter.for_external_catalog() is parameter

    def test_references_and_structured_inputs_are_returned_unchanged(self) -> None:
        reference = Parameter(
            name="t",
            description="d",
            param_type=Collection[str],
            reference=RegistryReference(component_type=ComponentType.TARGET),
        )
        structured = Parameter(name="s", description="d", param_type=_Unsupported, variants={"one": []})

        assert reference.for_external_catalog() is reference
        assert structured.for_external_catalog() is structured

    def test_keeps_defaults_the_external_form_can_hold(self) -> None:
        parameter = Parameter(name="font_size", description="d", param_type=int | tuple[int, int], default=15)

        assert parameter.for_external_catalog().model_dump(mode="json")["default"] == "15"

    def test_leaves_out_defaults_the_external_form_cannot_hold(self) -> None:
        parameter = Parameter(name="font_size", description="d", param_type=int | tuple[int, int], default=(8, 20))

        described = parameter.for_external_catalog()

        assert described.model_dump(mode="json")["default"] is None
        assert not described.required
        assert parameter.default == (8, 20)

    def test_coercion_keeps_every_alternative(self) -> None:
        parameter = Parameter(name="replace", description="d", param_type=str | list[str], default=REQUIRED_VALUE)

        assert parameter.for_external_catalog().required
        assert parameter.coerce_value(["a", "b"]) == ["a", "b"]


@pytest.mark.parametrize("component_type", list(ComponentType))
def test_component_type_formats_as_its_value(component_type: ComponentType) -> None:
    value = component_type.value
    assert isinstance(component_type, StrEnum)
    assert str(component_type) == value
    assert f"{component_type}" == value
    assert format(component_type) == value
    assert component_type == value
    assert hash(component_type) == hash(value)
    assert ComponentType(value) is component_type
    assert json.dumps(component_type) == json.dumps(value)


class _DerivedParameter(Parameter):
    pass


class TestForExternalCatalogReturnsCallingClass:
    @pytest.mark.parametrize("parameter_cls", [Parameter, _DerivedParameter])
    def test_for_external_catalog_returns_calling_class(self, parameter_cls: type[Parameter]) -> None:
        prompt = SeedPrompt(value="Instructions", data_type="text")
        parameter = parameter_cls(
            name="system_prompt", description="Instructions", param_type=SeedPrompt, default=prompt
        )

        external = parameter.for_external_catalog()

        assert type(external) is parameter_cls
        assert external is not parameter

    def test_for_external_catalog_preserves_subclass_type(self) -> None:
        parameter = _DerivedParameter(name="count", description="Count", param_type=int, default=1)

        assert_type(parameter.for_external_catalog(), _DerivedParameter)
