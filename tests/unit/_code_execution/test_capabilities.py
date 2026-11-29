# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest
from pydantic import ValidationError

from pyrit._code_execution import ExecutionCapabilities, ExecutionInputError, RuntimeProfile
from pyrit.models.code_execution import _ProgramInvocation


def test_profiles_are_immutable() -> None:
    capabilities = ExecutionCapabilities(runtime_profiles=(RuntimeProfile(name="python"),))
    with pytest.raises(ValidationError):
        capabilities.max_input_bytes = 1  # type: ignore[misc]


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
