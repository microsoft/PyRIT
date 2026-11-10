# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from dataclasses import FrozenInstanceError

import pytest
from pydantic import ValidationError

from pyrit._code_execution import ExecutionCapabilities, ExecutionInputError, ExecutionRequirements, RuntimeProfile
from pyrit.models.code_execution import _ProgramInvocation

_WINDOWS = ExecutionCapabilities(
    runtime_profiles=(RuntimeProfile(name="powershell"),),
    features=frozenset({"input.keyboard", "observe.http"}),
    attributes={"os": "windows"},
)


def test_requirements_a_profile_meets_report_nothing() -> None:
    requirements = ExecutionRequirements(
        runtime_profile_names=frozenset({"powershell"}),
        features=frozenset({"input.keyboard"}),
        attributes={"os": "windows"},
    )

    assert requirements.check(capabilities=_WINDOWS) == []
    requirements.validate(capabilities=_WINDOWS)


def test_requirements_name_everything_a_profile_lacks() -> None:
    requirements = ExecutionRequirements(
        runtime_profile_names=frozenset({"python", "powershell"}),
        features=frozenset({"input.keyboard", "seed.vss"}),
        attributes={"os": "linux", "defender": "passive"},
    )

    assert requirements.check(capabilities=_WINDOWS) == [
        "runtime 'python'",
        "feature 'seed.vss'",
        "attribute defender='passive', where the backend has None",
        "attribute os='linux', where the backend has 'windows'",
    ]
    with pytest.raises(ValueError, match=r"lacks 4 requirement\(s\): runtime 'python'; feature 'seed.vss'"):
        requirements.validate(capabilities=_WINDOWS)


def test_empty_requirements_fit_any_profile() -> None:
    assert ExecutionRequirements().check(capabilities=_WINDOWS) == []


@pytest.mark.parametrize("name", ["", " input", "input keyboard", "x" * 65])
def test_capability_names_must_be_plain(name: str) -> None:
    with pytest.raises(ValidationError):
        ExecutionCapabilities(runtime_profiles=(RuntimeProfile(name="python"),), features=frozenset({name}))
    with pytest.raises(ValidationError):
        ExecutionCapabilities(runtime_profiles=(RuntimeProfile(name="python"),), attributes={name: "value"})


def test_requirements_accept_plain_collections_and_compare_by_value() -> None:
    attributes = {"os": "windows"}
    requirements = ExecutionRequirements(features={"input.keyboard"}, attributes=attributes)
    attributes["os"] = "linux"

    assert requirements.features == frozenset({"input.keyboard"})
    assert requirements.attributes == {"os": "windows"}
    assert requirements == ExecutionRequirements(features=frozenset({"input.keyboard"}), attributes={"os": "windows"})
    assert len({requirements, ExecutionRequirements(features={"input.keyboard"}, attributes={"os": "windows"})}) == 1


def test_profiles_and_requirements_are_immutable() -> None:
    requirements = ExecutionRequirements(attributes={"os": "windows"})
    with pytest.raises(ValidationError):
        _WINDOWS.features = frozenset()  # type: ignore[misc]
    with pytest.raises(TypeError):
        _WINDOWS.attributes["os"] = "linux"  # type: ignore[index]
    assert _WINDOWS.model_dump(mode="json")["attributes"] == {"os": "windows"}
    with pytest.raises(FrozenInstanceError):
        requirements.features = frozenset({"input.keyboard"})  # type: ignore[misc]
    with pytest.raises(TypeError):
        requirements.attributes["os"] = "linux"  # type: ignore[index]


@pytest.mark.parametrize(
    ("timeout_seconds", "accepted"), [(None, True), (5.0, True), (20.0, True), (4.9, False), (20.1, False)]
)
def test_a_minimum_timeout_rejects_shorter_requests(timeout_seconds: float | None, accepted: bool) -> None:
    capabilities = ExecutionCapabilities(
        runtime_profiles=(RuntimeProfile(name="python"),),
        min_timeout_seconds=5.0,
        default_timeout_seconds=10.0,
        max_timeout_seconds=20.0,
    )
    request = {"program": "print(1)", "runtime_profile_name": "python", "invocations": (_ProgramInvocation(),)}

    if accepted:
        assert capabilities.validate_request(**request, timeout_seconds=timeout_seconds) == (timeout_seconds or 10.0)
    else:
        with pytest.raises(ExecutionInputError, match="at least 5 and at most 20"):
            capabilities.validate_request(**request, timeout_seconds=timeout_seconds)


def test_the_minimum_timeout_cannot_exceed_the_default() -> None:
    with pytest.raises(ValidationError, match="min_timeout_seconds"):
        ExecutionCapabilities(runtime_profiles=(RuntimeProfile(name="python"),), min_timeout_seconds=31.0)
