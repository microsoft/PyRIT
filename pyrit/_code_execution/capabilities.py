# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
What an execution backend offers (its profile), and the checks that run before anything does.

``ExecutionCapabilities.validate_request`` checks one request against the backend's limits, and
``ExecutionRequirements`` checks what a consumer, such as a test, needs against the whole profile.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PlainSerializer, model_validator

from pyrit._code_execution.client import ExecutionInputError
from pyrit.models.code_execution import _RuntimeProfileName  # noqa: TC001 - pydantic field type

if TYPE_CHECKING:
    from collections.abc import Sequence
    from collections.abc import Set as AbstractSet

    from pyrit.models.code_execution import _ProgramInvocation

#: A capability or attribute name, such as ``input.keyboard`` or ``os``.
_ProfileName = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]

#: Profile attributes, read-only once validated, so a shared profile can't be changed in place.
_Attributes = Annotated[
    Mapping[_ProfileName, str],
    AfterValidator(lambda value: MappingProxyType(dict(value))),
    PlainSerializer(dict, return_type=dict[str, str]),
]


class RuntimeProfile(BaseModel):
    """
    One trusted way a backend runs program text, such as Python or PowerShell.

    ``name`` is what callers pass; the client maps it to its own configuration. ``tool_name``
    optionally names the runtime for model tools (``run_<tool_name>``), such as ``powershell`` for a
    profile named ``windows-powershell``. ``description`` tells a model what the runtime is, such as
    "Python 3.12".
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: _RuntimeProfileName
    tool_name: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_]{1,60}$")
    description: str = Field(default="", max_length=200)


class ExecutionCapabilities(BaseModel):
    """
    What an execution backend offers, and its limits: its profile. It stays the same for the client's lifetime.

    ``runtime_profiles`` are the runtimes programs can run in. ``features`` name the other capabilities
    the environment offers, such as ``input.keyboard`` or ``observe.http``, so that a consumer can
    require them; the backend chooses the names, conventionally ``<area>.<capability>``.
    ``attributes`` are facts about the environment a consumer may depend on, such as ``{"os": "windows"}``.

    Limits apply to each call. ``max_input_bytes`` bounds the UTF-8 size of the program text, its
    standard input and its arguments together; ``max_arguments_bytes``, when set, also bounds the
    arguments alone, for backends that pass them on a command line. ``max_output_bytes`` is the most
    output of each stream the backend returns before marking it truncated. Timeouts are in seconds;
    ``min_timeout_seconds``, when set, is the shortest per-call timeout the backend can honor, for
    backends whose deadline also covers starting an environment. ``description`` tells a model where
    its code runs.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    runtime_profiles: tuple[RuntimeProfile, ...] = Field(min_length=1)
    description: str = Field(default="an execution backend", min_length=1, max_length=500)
    features: frozenset[_ProfileName] = frozenset()
    attributes: _Attributes = Field(default_factory=lambda: MappingProxyType({}))
    max_input_bytes: int = Field(default=65_536, ge=1)
    max_arguments_bytes: int | None = Field(default=None, ge=1)
    max_output_bytes: int = Field(default=32_768, ge=1)
    max_timeout_seconds: float = Field(default=120.0, gt=0)
    default_timeout_seconds: float = Field(default=30.0, gt=0)
    min_timeout_seconds: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _validate_consistency(self) -> ExecutionCapabilities:
        """
        Reject capabilities that contradict each other.

        Returns:
            ExecutionCapabilities: The validated capabilities.

        Raises:
            ValueError: If profile names repeat, or the default timeout falls outside the limits.
        """
        names = [profile.name for profile in self.runtime_profiles]
        if len(set(names)) != len(names):
            raise ValueError("Runtime profile names must be unique.")
        if self.default_timeout_seconds > self.max_timeout_seconds:
            raise ValueError("default_timeout_seconds cannot exceed max_timeout_seconds.")
        if self.min_timeout_seconds is not None and self.min_timeout_seconds > self.default_timeout_seconds:
            raise ValueError("min_timeout_seconds cannot exceed default_timeout_seconds.")
        return self

    def get_runtime_profile_names(self) -> frozenset[_RuntimeProfileName]:
        """
        Return the names that select the backend's runtimes.

        Returns:
            frozenset[_RuntimeProfileName]: The runtime profile names.
        """
        return frozenset(profile.name for profile in self.runtime_profiles)

    def validate_request(
        self,
        *,
        program: str,
        runtime_profile_name: str,
        invocations: Sequence[_ProgramInvocation],
        timeout_seconds: float | None = None,
    ) -> float:
        """
        Check a request against these runtimes and limits, without running anything.

        Args:
            program (str): The program text.
            runtime_profile_name (str): The runtime to run it in.
            invocations (Sequence[_ProgramInvocation]): The arguments and input of each run.
            timeout_seconds (float | None): The time limit of each run. Defaults to ``default_timeout_seconds``.

        Returns:
            float: The time limit each run gets.

        Raises:
            ExecutionInputError: If the request does not fit; the message says what to change.
        """
        if runtime_profile_name not in self.get_runtime_profile_names():
            available = sorted(self.get_runtime_profile_names())
            raise ExecutionInputError(
                f"Runtime profile {runtime_profile_name!r} is not offered by this backend; available: {available}."
            )
        if not invocations:
            raise ExecutionInputError("At least one program invocation is required.")
        program_bytes = _utf8_size(program, field="program")
        for invocation in invocations:
            arguments_bytes = sum(_utf8_size(argument, field="argument") for argument in invocation.arguments)
            if self.max_arguments_bytes is not None and arguments_bytes > self.max_arguments_bytes:
                raise ExecutionInputError(
                    f"The arguments take {arguments_bytes} bytes; this backend accepts at most "
                    f"{self.max_arguments_bytes}. Pass long data through standard input instead."
                )
            size = program_bytes + arguments_bytes + _utf8_size(invocation.stdin or "", field="stdin")
            if size > self.max_input_bytes:
                raise ExecutionInputError(
                    f"The program, its input and its arguments take {size} bytes; "
                    f"this backend accepts at most {self.max_input_bytes}."
                )
        timeout = self.default_timeout_seconds if timeout_seconds is None else timeout_seconds
        lowest = "more than 0" if self.min_timeout_seconds is None else f"at least {self.min_timeout_seconds:g}"
        if (
            isinstance(timeout, bool)
            or not 0 < timeout <= self.max_timeout_seconds
            or (self.min_timeout_seconds is not None and timeout < self.min_timeout_seconds)
        ):
            raise ExecutionInputError(f"timeout_seconds must be {lowest} and at most {self.max_timeout_seconds:g}.")
        return float(timeout)


@dataclass(frozen=True)
class ExecutionRequirements:
    """
    What a consumer, such as a test or a scorer, needs from an execution backend.

    A test declares its requirements once, and any backend whose profile meets them can run it.
    ``check`` names everything a profile lacks, so a run can be refused before anything starts,
    and ``validate`` raises with all of it.
    """

    runtime_profile_names: AbstractSet[str] = frozenset()
    features: AbstractSet[str] = frozenset()
    attributes: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Keep the requirements immutable, whatever collections the caller passed."""
        object.__setattr__(self, "runtime_profile_names", frozenset(self.runtime_profile_names))
        object.__setattr__(self, "features", frozenset(self.features))
        object.__setattr__(self, "attributes", MappingProxyType(dict(self.attributes)))

    def __hash__(self) -> int:
        """
        Hash by value, like the frozensets the requirements hold.

        Returns:
            int: The hash.
        """
        return hash((self.runtime_profile_names, self.features, frozenset(self.attributes.items())))

    def check(self, *, capabilities: ExecutionCapabilities) -> list[str]:
        """
        Return what the capabilities lack, without raising.

        Args:
            capabilities (ExecutionCapabilities): The backend's profile.

        Returns:
            list[str]: One message per unmet requirement, or an empty list when the backend can run it.
        """
        missing = [
            f"runtime {name!r}"
            for name in sorted(self.runtime_profile_names - capabilities.get_runtime_profile_names())
        ]
        missing += [f"feature {name!r}" for name in sorted(self.features - capabilities.features)]
        missing += [
            f"attribute {key}={value!r}, where the backend has {capabilities.attributes.get(key)!r}"
            for key, value in sorted(self.attributes.items())
            if capabilities.attributes.get(key) != value
        ]
        return missing

    def validate(self, *, capabilities: ExecutionCapabilities) -> None:
        """
        Require the capabilities to meet every requirement.

        Args:
            capabilities (ExecutionCapabilities): The backend's profile.

        Raises:
            ValueError: If anything is missing; the message names all of it.
        """
        missing = self.check(capabilities=capabilities)
        if missing:
            raise ValueError(f"The execution backend lacks {len(missing)} requirement(s): {'; '.join(missing)}.")


def _utf8_size(text: str, *, field: str) -> int:
    """
    Return the UTF-8 size of text.

    Returns:
        int: The size in bytes.

    Raises:
        ExecutionInputError: If the text can't be encoded, for example because it holds a lone surrogate.
    """
    try:
        return len(text.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise ExecutionInputError(f"The {field} is not valid UTF-8 text.") from error
