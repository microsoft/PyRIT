# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Generate the execution-host contract and check structural plan compatibility."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

    from google.protobuf.descriptor import Descriptor


class _TypedPayload(Protocol):
    """The type identifier of a generated Any request."""

    type_url: str


class _PlanStep(Protocol):
    """Structural view of a generated step without importing generated bindings."""

    step_id: str
    request: _TypedPayload
    required_measurement_type_urls: Sequence[str]


class _Capability(Protocol):
    """The advertised type relationship consumed by the development check."""

    request_type_url: str
    measurement_type_urls: Sequence[str]
    required_measurement_type_urls: Sequence[str]


class _ExecutionPlan(Protocol):
    """Generated plan fields read by the side-effect-free compatibility check."""

    DESCRIPTOR: Descriptor
    steps: Sequence[_PlanStep]
    required_features: Sequence[str]


class _HostDescription(Protocol):
    """The host's one advertised operation catalog, read without generated imports."""

    DESCRIPTOR: Descriptor
    capabilities: Sequence[_Capability]
    features: Sequence[str]


def generate_bindings(*, schema_root: Path, output_directory: Path) -> Path:
    """
    Compile every capability schema, not just the host service's imports.

    Args:
        schema_root (Path): Import root containing the ``code_execution`` tree.
        output_directory (Path): Development output outside the schema source tree.

    Returns:
        Path: Descriptor set including all schemas and well-known imports. Python
        messages, type stubs and gRPC bindings are written beside it.

    Raises:
        ValueError: If no schemas exist or output would modify the source tree.
        RuntimeError: If the compiler rejects a schema.
        ImportError: If the development compiler is not installed.
        OSError: If source/output files cannot be accessed.
    """
    import grpc_tools
    from grpc_tools import protoc

    root = schema_root.resolve()
    output = output_directory.resolve()
    if output.is_relative_to(root):
        raise ValueError("Generate bindings outside the schema source tree.")
    sources = sorted(root.rglob("*.proto"))
    if not sources:
        raise ValueError(f"No Protobuf schemas found under {root}.")
    output.mkdir(parents=True, exist_ok=True)
    descriptor = output / "code_execution.pb"
    includes = Path(grpc_tools.__file__).parent / "_proto"
    arguments = [
        "protoc",
        f"--proto_path={root}",
        f"--proto_path={includes}",
        f"--python_out={output}",
        f"--pyi_out={output}",
        f"--grpc_python_out={output}",
        "--include_imports",
        f"--descriptor_set_out={descriptor}",
        *(source.relative_to(root).as_posix() for source in sources),
    ]
    if protoc.main(arguments) != 0:
        raise RuntimeError("Execution-host Protobuf compilation failed; see compiler diagnostics.")
    return descriptor


def _unique(values: Sequence[str], *, description: str) -> set[str]:
    """
    Reject empty or duplicate identifiers at the structural contract boundary.

    Args:
        values (Sequence[str]): Identifiers in source order.
        description (str): Field description included in an actionable error.

    Returns:
        set[str]: The validated unique values.

    Raises:
        ValueError: If a value is blank or repeated.
    """
    if any(not value or value.isspace() for value in values) or len(set(values)) != len(values):
        raise ValueError(f"{description} must be nonempty and unique.")
    return set(values)


def _type_urls(values: Sequence[str], *, description: str) -> set[str]:
    """
    Check exact canonical type identifiers without resolving their descriptors.

    Args:
        values (Sequence[str]): Versioned Protobuf message type URLs.
        description (str): Field description used in validation errors.

    Returns:
        set[str]: Validated unique identifiers.

    Raises:
        ValueError: If a URL is not canonical or lacks a versioned package.
    """
    unique = _unique(values, description=description)
    pattern = (
        r"type\.googleapis\.com/(?:[A-Za-z_]\w*\.)+v[1-9]\d*(?:alpha\d+|beta\d+)?\.(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*"
    )
    if any(re.fullmatch(pattern, value, flags=re.ASCII) is None for value in unique):
        raise ValueError(f"{description} must use canonical type.googleapis.com/versioned.package.v1.Message URLs.")
    return unique


def check_plan_compatibility(*, plan: _ExecutionPlan, host: _HostDescription) -> None:
    """
    Compare a generated plan's request types, measurement types and features with a host's catalog.

    This side-effect-free development check does not interpret capability bodies,
    validate resource references, authorize requests or implement host admission.
    Structural types describe only the generated fields this check reads;
    generated bindings deliberately are not a checked-in Python API.

    Args:
        plan (_ExecutionPlan): A generated ``code_execution.v1.ExecutionPlan``.
        host (_HostDescription): The selected generated ``code_execution.v1.HostDescription``.

    Raises:
        ValueError: If identifiers, requested features, request types or required
            measurement types are structurally incompatible.
        TypeError: If either argument has a different Protobuf message type.
    """
    if plan.DESCRIPTOR.full_name != "code_execution.v1.ExecutionPlan":
        raise TypeError("plan must be code_execution.v1.ExecutionPlan.")
    if host.DESCRIPTOR.full_name != "code_execution.v1.HostDescription":
        raise TypeError("host must be code_execution.v1.HostDescription.")
    steps = plan.steps
    if not steps:
        raise ValueError("An execution plan requires at least one step.")
    _unique([step.step_id for step in steps], description="Plan step IDs")
    available_features = _unique(list(host.features), description="Host features")
    required_features = _unique(list(plan.required_features), description="Plan features")
    if missing := required_features - available_features:
        raise ValueError(f"Host does not offer required features: {sorted(missing)}.")
    capabilities = host.capabilities
    _type_urls([item.request_type_url for item in capabilities], description="Host request types")
    supported: dict[str, tuple[set[str], set[str]]] = {}
    for capability in capabilities:
        offered = _type_urls(list(capability.measurement_type_urls), description="Host measurement types")
        mandatory = _type_urls(
            list(capability.required_measurement_type_urls), description="Mandatory measurement types"
        )
        if not mandatory <= offered:
            raise ValueError(f"Capability {capability.request_type_url} requires recordings it does not offer.")
        supported[capability.request_type_url] = offered, mandatory
    for step in steps:
        request_type = step.request.type_url
        _type_urls([request_type], description=f"Step {step.step_id} request")
        if request_type not in supported:
            raise ValueError(f"Step {step.step_id} requests unsupported capability {request_type}.")
        required = _type_urls(list(step.required_measurement_type_urls), description=f"Step {step.step_id} recordings")
        offered, mandatory = supported[request_type]
        if not mandatory <= required or not required <= offered:
            raise ValueError(f"Step {step.step_id} recordings must include mandatory types and use only offered types.")


def main() -> None:
    """Generate development bindings from the checked-in or extracted schema tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schema-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "contracts" / "code_execution" / "proto",
    )
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    descriptor = generate_bindings(schema_root=arguments.schema_root, output_directory=arguments.output_directory)
    print(f"Generated execution-host bindings and descriptor: {descriptor}")


if __name__ == "__main__":
    main()
