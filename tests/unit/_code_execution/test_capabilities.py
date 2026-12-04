# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest
from pydantic import ValidationError

from pyrit._code_execution import ExecutionCapabilities, ExecutionInputError, RuntimeProfile
from pyrit.models.code_execution import _ProgramInvocation


def test_every_backend_declares_whether_invocations_run_fresh() -> None:
    with pytest.raises(ValidationError, match="fresh_per_invocation"):
        ExecutionCapabilities(runtime_profiles=(RuntimeProfile(name="python"),))  # type: ignore[call-arg]

    reused = ExecutionCapabilities(runtime_profiles=(RuntimeProfile(name="python"),), fresh_per_invocation=False)
    assert reused.fresh_per_invocation is False


def test_profiles_are_immutable() -> None:
    capabilities = ExecutionCapabilities(runtime_profiles=(RuntimeProfile(name="python"),), fresh_per_invocation=True)
    with pytest.raises(ValidationError):
        capabilities.max_input_bytes = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    ("timeout_seconds", "accepted"), [(None, True), (5.0, True), (20.0, True), (4.9, False), (20.1, False)]
)
def test_a_minimum_timeout_rejects_shorter_requests(timeout_seconds: float | None, accepted: bool) -> None:
    capabilities = ExecutionCapabilities(
        runtime_profiles=(RuntimeProfile(name="python"),),
        fresh_per_invocation=True,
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
        ExecutionCapabilities(
            runtime_profiles=(RuntimeProfile(name="python"),), fresh_per_invocation=True, min_timeout_seconds=31.0
        )


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"runtime_profiles": (RuntimeProfile(name="python"),) * 2, "fresh_per_invocation": True}, "unique"),
        (
            {
                "runtime_profiles": (RuntimeProfile(name="python"),),
                "fresh_per_invocation": True,
                "default_timeout_seconds": 121.0,
            },
            "cannot exceed",
        ),
    ],
)
def test_contradictory_capabilities_are_rejected(settings: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ExecutionCapabilities(**settings)  # type: ignore[arg-type]


@pytest.mark.parametrize(("stdin", "accepted"), [("x" * 90, True), ("x" * 91, False)])
def test_the_program_input_and_arguments_together_fit_the_input_limit(stdin: str, accepted: bool) -> None:
    capabilities = ExecutionCapabilities(
        runtime_profiles=(RuntimeProfile(name="python"),), fresh_per_invocation=True, max_input_bytes=100
    )
    request = {
        "program": "print(1)",
        "runtime_profile_name": "python",
        "invocations": (_ProgramInvocation(arguments=("a", "b"), stdin=stdin),),
    }

    if accepted:
        capabilities.validate_request(**request)
    else:
        with pytest.raises(ExecutionInputError, match="at most 100"):
            capabilities.validate_request(**request)


@pytest.mark.parametrize(("arguments", "accepted"), [(("", ""), True), (("", "", ""), False)])
def test_an_argument_limit_counts_every_argument_even_empty_ones(arguments: tuple[str, ...], accepted: bool) -> None:
    capabilities = ExecutionCapabilities(
        runtime_profiles=(RuntimeProfile(name="python"),), fresh_per_invocation=True, max_arguments=2
    )
    request = {
        "program": "print(1)",
        "runtime_profile_name": "python",
        "invocations": (_ProgramInvocation(arguments=arguments),),
    }

    if accepted:
        capabilities.validate_request(**request)
    else:
        with pytest.raises(ExecutionInputError, match="has 3 arguments; this backend accepts at most 2"):
            capabilities.validate_request(**request)


@pytest.mark.parametrize("timeout_seconds", [True, float("nan"), "30"])
def test_timeouts_that_are_not_numbers_of_seconds_are_rejected(timeout_seconds: float) -> None:
    capabilities = ExecutionCapabilities(runtime_profiles=(RuntimeProfile(name="python"),), fresh_per_invocation=True)

    with pytest.raises(ExecutionInputError, match="timeout_seconds"):
        capabilities.validate_request(
            program="print(1)",
            runtime_profile_name="python",
            invocations=(_ProgramInvocation(),),
            timeout_seconds=timeout_seconds,
        )
