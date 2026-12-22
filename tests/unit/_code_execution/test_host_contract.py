# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Check the execution-host wire contract and generated bindings."""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING

import pytest
from google.protobuf import any_pb2, descriptor_pb2
from google.protobuf.message import Message
from unit.async_utils import TEST_WATCHDOG_SECONDS

from build_scripts.code_execution_contract import generate_bindings

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType


@dataclass(frozen=True)
class _Bindings:
    """Keep generated core and optional example modules under one fixture lifetime."""

    directory: Path
    common: ModuleType
    plan: ModuleType
    host: ModuleType
    example: ModuleType


@pytest.fixture(scope="module")
def schema_root() -> Path:
    """Return the public schema import root (Path), independently of runtime imports."""
    return Path(__file__).resolve().parents[3] / "contracts" / "code_execution" / "proto"


@pytest.fixture(scope="module")
def bindings(*, schema_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Bindings]:
    """Generate public bindings and remove this fixture's module imports afterward.

    Args:
        schema_root (Path): Public contract and harmless example import root.
        tmp_path_factory (pytest.TempPathFactory): Owner of generated output.

    Yields:
        _Bindings: Generated modules available during this module's tests.
    """
    directory = tmp_path_factory.mktemp("public-host-contract")
    generate_bindings(schema_root=schema_root, output_directory=directory)
    original_modules = set(sys.modules)
    sys.path.insert(0, str(directory))
    try:
        yield _Bindings(
            directory=directory,
            common=importlib.import_module("pyrit_contracts.code_execution.v1.common_pb2"),
            plan=importlib.import_module("pyrit_contracts.code_execution.v1.plan_pb2"),
            host=importlib.import_module("pyrit_contracts.code_execution.v1.host_pb2"),
            example=importlib.import_module("pyrit_contracts.example_execution.v1.process_pb2"),
        )
    finally:
        sys.path.remove(str(directory))
        for name in set(sys.modules) - original_modules:
            if name.split(".")[0] == "pyrit_contracts":
                del sys.modules[name]


def _url(message_type: type[Message]) -> str:
    """Return the canonical type URL (str) for ``message_type`` (type[Message])."""
    return f"type.googleapis.com/{message_type.DESCRIPTOR.full_name}"


def _pack(message: Message) -> Message:
    """Pack ``message`` (Message) into a typed envelope (Message), without changing its schema."""
    payload = any_pb2.Any()
    assert isinstance(payload, Message)
    payload.Pack(message)
    return payload


def test_generation_keeps_core_independent_of_example(*, schema_root: Path, bindings: _Bindings) -> None:
    """Compile the public tree without making the core depend on an operation schema.

    Args:
        schema_root (Path): Public import root.
        bindings (_Bindings): Actual compiler output.
    """
    descriptor = descriptor_pb2.FileDescriptorSet.FromString((bindings.directory / "code_execution.pb").read_bytes())
    files = {file.name: file for file in descriptor.file}
    sources = {path.relative_to(schema_root).as_posix() for path in schema_root.rglob("*.proto")}
    assert sources <= files.keys()
    for source in sources:
        assert source.startswith("pyrit_contracts/")
        if source.startswith("pyrit_contracts/code_execution/"):
            assert all(
                name.startswith(("pyrit_contracts/code_execution/", "google/protobuf/"))
                for name in files[source].dependency
            )
        path = Path(source)
        assert (bindings.directory / path.parent / f"{path.stem}_pb2.pyi").is_file()
    assert callable(importlib.import_module("pyrit_contracts.code_execution.v1.host_pb2_grpc").CodeExecutionHostStub)


def test_state_changes_keep_their_retry_key(bindings: _Bindings) -> None:
    """Require a retry key on every method unless explicitly classified as read-only.

    Args:
        bindings (_Bindings): Compiled service contract.
    """
    read_only = {
        "DescribeHost",
        "GetWorkspace",
        "ListFiles",
        "ReadFile",
        "GetCommand",
        "GetSubmission",
        "GetRun",
        "ReadArtifact",
    }
    service = bindings.host.DESCRIPTOR.services_by_name["CodeExecutionHost"]
    for method in service.methods:
        if method.name in read_only:
            continue
        request = method.input_type
        if method.name == "WriteFile":
            header = request.fields_by_name["header"]
            assert header.number == 1
            request = header.message_type
        key = request.fields_by_name.get("request_id")
        assert key is not None, method.full_name
        assert key.number == 1 and key.type == key.TYPE_STRING and not key.is_repeated, method.full_name


def test_operation_wire_identity(bindings: _Bindings) -> None:
    """Protect RPC routing and the typed payload fields used to read saved plans and evidence.

    Args:
        bindings (_Bindings): Compiled service, plan and measurement types.
    """
    service = bindings.host.DESCRIPTOR.services_by_name["CodeExecutionHost"]
    assert service.full_name == "pyrit.code_execution.v1.CodeExecutionHost"
    assert {
        "CreateWorkspace",
        "RenewWorkspace",
        "DeleteWorkspace",
        "WriteFile",
        "DeleteFile",
        "StartCommand",
        "CancelCommand",
        "CreateSubmission",
        "StartRun",
        "CancelRun",
    } <= set(service.methods_by_name)
    request = bindings.plan.PlanStep.DESCRIPTOR.fields_by_name["request"]
    payload = bindings.common.Measurement.DESCRIPTOR.fields_by_name["payload"]
    assert request.number == 2 and payload.number == 4
    assert request.message_type.full_name == payload.message_type.full_name == "google.protobuf.Any"


def test_process_operations_share_the_core_envelope(bindings: _Bindings) -> None:
    """Keep both launch options distinct and process feedback readable with just the core schemas.

    Args:
        bindings (_Bindings): Compiled command, operation and evidence definitions.
    """
    command = bindings.host.WorkspaceCommand.DESCRIPTOR.fields_by_name["result"]
    measurements = bindings.host.RunResult.DESCRIPTOR.fields_by_name["measurements"]
    assert command.message_type == measurements.message_type == bindings.common.Measurement.DESCRIPTOR
    assert _url(bindings.common.ProcessMeasurement) == "type.googleapis.com/pyrit.code_execution.v1.ProcessMeasurement"
    launch = bindings.example.RunProgram.DESCRIPTOR.oneofs_by_name["launch"]
    assert {"command", "submission_entrypoint"} <= {field.name for field in launch.fields}


def test_enum_defaults_are_unspecified(bindings: _Bindings) -> None:
    """Ensure an omitted enum cannot silently imply success or a known outcome.

    Args:
        bindings (_Bindings): Generated modules for the shared and example schemas.
    """
    for module in (bindings.common, bindings.plan, bindings.host, bindings.example):
        for enum in module.DESCRIPTOR.enum_types_by_name.values():
            default = enum.values[0]
            assert default.number == 0 and default.name.endswith("_UNSPECIFIED"), enum.full_name


@pytest.mark.parametrize(
    ("message", "field"),
    [
        ("ProcessMeasurement", "exit_code"),
        ("ArtifactRef", "size_bytes"),
        ("ArtifactCapture", "artifact_id"),
        ("RunIdentity", "environment_instance_id"),
        ("Measurement", "boot_id"),
        ("WorkspaceCommand", "output_revision"),
        ("FileMetadata", "size_bytes"),
    ],
)
def test_evidence_distinguishes_absent_scalars_from_defaults(*, bindings: _Bindings, message: str, field: str) -> None:
    """Require explicit presence where zero or empty values differ from missing evidence.

    Args:
        bindings (_Bindings): Generated evidence definitions.
        message (str): Message containing the optional scalar.
        field (str): Field whose absence the reader must be able to detect.
    """
    descriptor = bindings.host.DESCRIPTOR.pool.FindMessageTypeByName(f"pyrit.code_execution.v1.{message}")
    assert descriptor.fields_by_name[field].has_presence


@pytest.mark.parametrize(
    ("message", "number", "name"),
    [
        ("HostDescription", 4, None),
        ("HostDescription", 5, None),
        ("Workspace", 3, None),
        ("CreateWorkspaceRequest", 2, None),
        ("Submission", 11, None),
        ("RunSpec", 1, None),
        ("Run", 13, "required_evidence"),
    ],
)
def test_retired_fields_stay_reserved(*, bindings: _Bindings, message: str, number: int, name: str | None) -> None:
    """Prevent an old field number or reserved name from acquiring a new meaning.

    Args:
        bindings (_Bindings): Compiled host definitions.
        message (str): Message that retired the field.
        number (int): Retired wire tag.
        name (str | None): Retired field name when reserved for text formats.
    """
    descriptor = descriptor_pb2.DescriptorProto()
    bindings.host.DESCRIPTOR.message_types_by_name[message].CopyToProto(descriptor)
    assert any(span.start <= number < span.end for span in descriptor.reserved_range)
    if name is not None:
        assert name in descriptor.reserved_name


def test_generation_cli_resolves_source_from_another_directory(tmp_path: Path) -> None:
    """Generate from an independent working directory without importing PyRIT.

    Args:
        tmp_path (Path): Isolated working directory and output owner.
    """
    script = Path(__file__).resolve().parents[3] / "build_scripts" / "code_execution_contract.py"
    output = tmp_path / "generated"
    completed = subprocess.run(
        [sys.executable, "-I", str(script), "--output-directory", str(output)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=TEST_WATCHDOG_SECONDS,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert (output / "pyrit_contracts" / "code_execution" / "v1" / "host_pb2.py").is_file()
    assert (output / "pyrit_contracts" / "example_execution" / "v1" / "process_pb2.py").is_file()


@pytest.mark.parametrize(
    ("nested_output", "diagnostic"),
    [(True, "outside the schema source tree"), (False, "No Protobuf schemas found")],
)
def test_generation_rejects_invalid_directories(*, tmp_path: Path, nested_output: bool, diagnostic: str) -> None:
    """Reject unsafe output placement and missing inputs before creating any output.

    Args:
        tmp_path (Path): Isolated source and output locations.
        nested_output (bool): Use a valid schema but request output inside its source tree.
        diagnostic (str): Explanation expected for this invalid directory choice.
    """
    root = tmp_path / "schemas"
    root.mkdir()
    if nested_output:
        (root / "example.proto").write_text('syntax = "proto3"; message Example {}\n', encoding="utf-8")
    output = (root if nested_output else tmp_path) / "output"
    with pytest.raises(ValueError, match=diagnostic):
        generate_bindings(schema_root=root, output_directory=output)
    assert not output.exists()


def test_generation_reports_compiler_failure(tmp_path: Path) -> None:
    """Surface actual compiler rejection for invalid input in ``tmp_path`` (Path)."""
    root = tmp_path / "inputs"
    root.mkdir()
    (root / "broken.proto").write_text(
        'syntax = "proto3"; package example.v1; message Broken { string value = ; }\n', encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="Protobuf compilation failed"):
        generate_bindings(schema_root=root, output_directory=tmp_path / "output")


def test_process_evidence_matches_the_accepted_plan(bindings: _Bindings) -> None:
    """Distinguish two requests for the same process facts when only the first step ran.

    Args:
        bindings (_Bindings): Generated core and example operation types.
    """
    common, host = bindings.common, bindings.host
    measurement_type = _url(common.ProcessMeasurement)
    request = _pack(bindings.example.RunProgram(submission_entrypoint={}, timeout={"seconds": 5}))
    run = host.Run(identity={"run_id": "run-1"})
    for step_id in ("first", "second"):
        run.effective_spec.plan.steps.add(
            step_id=step_id, request=request, required_measurement_type_urls=[measurement_type]
        )
    complete = common.CaptureCoverage(
        acquisition=common.ACQUISITION_STATE_COMPLETE, observed_from={"seconds": 1}, observed_until={"seconds": 2}
    )
    process = common.ProcessMeasurement(
        termination=common.PROCESS_TERMINATION_EXITED,
        exit_code=0,
        stdout={"artifact_id": "out", "coverage": complete},
        stderr={"artifact_id": "err", "coverage": complete},
    )
    result = host.RunResult(run_id=run.identity.run_id, acquisition=common.ACQUISITION_STATE_PARTIAL)
    result.steps.add(step_id="first", state=bindings.plan.STEP_STATE_COMPLETED)
    result.steps.add(step_id="second", state=bindings.plan.STEP_STATE_SKIPPED)
    result.measurements.add(
        measurement_id="missing",
        slot={"step_id": "second", "payload_type_url": measurement_type},
        coverage={"acquisition": common.ACQUISITION_STATE_UNAVAILABLE, "issues": [{"reason": "SKIPPED"}]},
    )
    recorded = result.measurements.add(
        measurement_id="recorded",
        slot={"step_id": "first", "payload_type_url": measurement_type},
        payload=_pack(process),
        coverage=complete,
    )
    for artifact_id, data in (("out", b"hello"), ("err", b"")):
        recorded.artifacts.add(
            artifact_id=artifact_id,
            size_bytes=len(data),
            sha256=sha256(data).digest(),
            retained_until={"seconds": 2_000_000_000},
        )

    saved = host.RunResult.FromString(result.SerializeToString())
    required = [
        (step.step_id, url) for step in run.effective_spec.plan.steps for url in step.required_measurement_type_urls
    ]
    by_slot = {(item.slot.step_id, item.slot.payload_type_url): item for item in saved.measurements}
    assert len(saved.measurements) == len(by_slot) == len(required)
    first, second = (by_slot[slot] for slot in required)
    restored = common.ProcessMeasurement()
    assert first.payload.Unpack(restored)
    assert {restored.stdout.artifact_id, restored.stderr.artifact_id} == {file.artifact_id for file in first.artifacts}
    assert second.coverage.acquisition == common.ACQUISITION_STATE_UNAVAILABLE and not second.HasField("payload")


def _compile_text_extension(tmp_path: Path) -> ModuleType:
    """Build an extension independently of the public schemas.

    Args:
        tmp_path (Path): Owner of the test-only schema and generated files.

    Returns:
        ModuleType: The caller's request and measurement payload types.
    """
    extension_root = tmp_path / "extension"
    extension_root.mkdir()
    (extension_root / "statistics.proto").write_text(
        dedent("""
        syntax = "proto3";
        package example_statistics.v2;
        message CountText { string text = 1; }
        message TextCount { uint64 count = 1; bytes sample = 2; string artifact_id = 3; }
        """),
        encoding="utf-8",
    )
    output = tmp_path / "generated"
    generate_bindings(schema_root=extension_root, output_directory=output)
    spec = importlib.util.spec_from_file_location("example_statistics_pb2", output / "statistics_pb2.py")
    assert spec is not None and spec.loader is not None
    extension = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extension)
    return extension


def test_unknown_extension_survives_without_its_decoder(*, bindings: _Bindings, tmp_path: Path) -> None:
    """Keep a typed request, its matching measurement and its artifacts through a core-only reader.

    Args:
        bindings (_Bindings): Public schemas, with no extension dependency.
        tmp_path (Path): Owner of synthetic extension schemas and transferred files.
    """
    extension = _compile_text_extension(tmp_path)
    configuration_revision = "text-setup-2"
    request = bindings.host.StartRunRequest(
        request_id="request-1",
        submission_id="submission-1",
        spec={"host_configuration_revision": configuration_revision},
    )
    plan = request.spec.plan
    plan.timeout.seconds = 20
    step = plan.steps.add(
        step_id="count",
        request=_pack(extension.CountText(text="hello")),
        required_measurement_type_urls=[_url(extension.TextCount)],
    )
    expected = extension.TextCount(count=5, sample=b"\xff\x00", artifact_id="report")
    original_bytes = (
        extension.TextCount(artifact_id="report").SerializeToString()
        + extension.TextCount(count=5, sample=b"\xff\x00").SerializeToString()
    )
    assert original_bytes != expected.SerializeToString()
    artifacts = {"report": b"\xffreport\x00", "dependency": b"\x80dependency"}
    result = bindings.host.RunResult(
        run_id="run-1",
        acquisition=bindings.common.ACQUISITION_STATE_COMPLETE,
        steps=[{"step_id": "count", "state": bindings.plan.STEP_STATE_COMPLETED}],
    )
    measurement = result.measurements.add(
        measurement_id="extension",
        slot={"step_id": "count", "payload_type_url": _url(extension.TextCount)},
        payload={"type_url": _url(extension.TextCount), "value": original_bytes},
        coverage={"acquisition": bindings.common.ACQUISITION_STATE_COMPLETE},
        artifacts=[
            {
                "artifact_id": name,
                "size_bytes": len(data),
                "sha256": sha256(data).digest(),
                "retained_until": {"seconds": 2_000_000_000},
            }
            for name, data in artifacts.items()
        ],
    )
    inputs, outputs = tmp_path / "inputs", tmp_path / "outputs"
    inputs.mkdir()
    outputs.mkdir()
    (inputs / "request.pb").write_bytes(request.SerializeToString())
    (inputs / "result.pb").write_bytes(result.SerializeToString())
    for name, data in artifacts.items():
        (inputs / f"{name}.bin").write_bytes(data)
    _copy_with_core_only(bindings=bindings, inputs=inputs, outputs=outputs)

    saved_request = bindings.host.StartRunRequest.FromString((outputs / "request.pb").read_bytes())
    saved_result = bindings.host.RunResult.FromString((outputs / "result.pb").read_bytes())
    (saved_step,) = saved_request.spec.plan.steps
    (retained,) = saved_result.measurements
    assert saved_request.spec.host_configuration_revision == configuration_revision
    assert saved_step.request.type_url == step.request.type_url
    assert saved_step.request.value == step.request.value
    decoded = extension.CountText()
    assert saved_step.request.Unpack(decoded) and decoded.text == "hello"
    assert saved_step.step_id == saved_result.steps[0].step_id == retained.slot.step_id == "count"
    assert list(saved_step.required_measurement_type_urls) == [retained.slot.payload_type_url]
    assert retained.payload.type_url == retained.slot.payload_type_url == measurement.payload.type_url
    assert retained.payload.value == original_bytes
    restored = extension.TextCount()
    assert retained.payload.Unpack(restored) and restored == expected
    assert list(retained.artifacts) == list(measurement.artifacts)
    assert all((outputs / f"{name}.bin").read_bytes() == data for name, data in artifacts.items())


def _copy_with_core_only(*, bindings: _Bindings, inputs: Path, outputs: Path) -> None:
    """Re-serialize both public envelopes in a process without the extension's descriptors.

    Args:
        bindings (_Bindings): Generated public bindings available to the isolated process.
        inputs (Path): Original request, result and referenced artifacts.
        outputs (Path): Destination for the retained messages and verified copies.
    """
    reader = dedent("""
        import sys
        from hashlib import sha256
        from pathlib import Path
        sys.path.insert(0, sys.argv[1])
        from google.protobuf import descriptor_pool
        from pyrit_contracts.code_execution.v1 import host_pb2
        for name in ("CountText", "TextCount"):
            try:
                descriptor_pool.Default().FindMessageTypeByName(f"example_statistics.v2.{name}")
            except KeyError:
                continue
            raise AssertionError(f"Reader unexpectedly knows {name}")
        source, destination = Path(sys.argv[2]), Path(sys.argv[3])
        request = host_pb2.StartRunRequest.FromString((source / "request.pb").read_bytes())
        result = host_pb2.RunResult.FromString((source / "result.pb").read_bytes())
        (record,) = result.measurements
        filenames = {"report": "report.bin", "dependency": "dependency.bin"}
        for artifact in record.artifacts:
            filename = filenames[artifact.artifact_id]
            data = (source / filename).read_bytes()
            assert artifact.HasField("size_bytes") and artifact.size_bytes == len(data)
            assert artifact.sha256 == sha256(data).digest()
            (destination / filename).write_bytes(data)
        (destination / "request.pb").write_bytes(request.SerializeToString())
        (destination / "result.pb").write_bytes(result.SerializeToString())
        assert not any(name.startswith("example_statistics") for name in sys.modules)
        assert not any(name.startswith("pyrit_contracts.example_execution") for name in sys.modules)
        """)
    completed = subprocess.run(
        [sys.executable, "-I", "-c", reader, str(bindings.directory), str(inputs), str(outputs)],
        cwd=inputs,
        capture_output=True,
        text=True,
        timeout=TEST_WATCHDOG_SECONDS,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
