# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Check the generic wire contract without depending on an evaluator catalog."""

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

from build_scripts.code_execution_contract import check_plan_compatibility, generate_bindings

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
            common=importlib.import_module("code_execution.v1.common_pb2"),
            plan=importlib.import_module("code_execution.v1.plan_pb2"),
            host=importlib.import_module("code_execution.v1.host_pb2"),
            example=importlib.import_module("example_execution.v1.process_pb2"),
        )
    finally:
        sys.path.remove(str(directory))
        for name in set(sys.modules) - original_modules:
            if name.split(".")[0] in {"code_execution", "example_execution"}:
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


def _plan(bindings: _Bindings) -> Message:
    """Return a harmless two-step example plan (Message) using generated ``bindings`` (_Bindings)."""
    plan = bindings.plan.ExecutionPlan(
        timeout={"seconds": 20},
        required_features=["example.process"],
        steps=[
            {
                "step_id": name,
                "request": _pack(
                    bindings.example.RunProgram(command={"argv": ["example-program", "hello"]}, timeout={"seconds": 5})
                ),
                "required_measurement_type_urls": [_url(bindings.example.ProgramMeasurement)],
            }
            for name in ("first", "second")
        ],
    )
    assert isinstance(plan, Message)
    return plan


def _host_description(bindings: _Bindings) -> Message:
    """Return one host's operation catalog (Message) from ``bindings`` (_Bindings)."""
    host = bindings.host.HostDescription(
        host_id="example-host",
        configuration_revision="example-setup-1",
        features=["example.process"],
        capabilities=[
            {
                "request_type_url": _url(bindings.example.RunProgram),
                "measurement_type_urls": [_url(bindings.example.ProgramMeasurement)],
                "required_measurement_type_urls": [_url(bindings.example.ProgramMeasurement)],
            }
        ],
    )
    assert isinstance(host, Message)
    return host


def test_generation_keeps_core_independent_of_example(*, schema_root: Path, bindings: _Bindings) -> None:
    """Compile the public tree without making the core depend on an operation schema.

    Args:
        schema_root (Path): Public import root.
        bindings (_Bindings): Actual compiler output.
    """
    descriptor = descriptor_pb2.FileDescriptorSet.FromString((bindings.directory / "code_execution.pb").read_bytes())
    files = {file.name: file for file in descriptor.file}
    sources = {path.relative_to(schema_root).as_posix() for path in schema_root.rglob("*.proto")}
    core = {f"code_execution/v1/{name}.proto" for name in ("common", "plan", "host")}
    well_known = {f"google/protobuf/{name}.proto" for name in ("any", "duration", "timestamp")}
    assert sources == core | {"example_execution/v1/process.proto"}
    assert sources <= files.keys() <= sources | well_known
    assert all(set(files[name].dependency) <= core | well_known for name in core)
    host_messages = {message.name for message in files["code_execution/v1/host.proto"].message_type}
    assert not {"BuildProfile", "RuntimeProfile"} & host_messages
    assert "ProfileRef" not in {message.name for message in files["code_execution/v1/common.proto"].message_type}
    description = bindings.host.HostDescription.DESCRIPTOR
    assert description.fields_by_name["capabilities"].message_type.full_name == "code_execution.v1.Capability"
    assert not {"build_profiles", "runtime_profiles"} & set(description.fields_by_name.keys())
    for source in sources:
        path = Path(source)
        assert (bindings.directory / path.parent / f"{path.stem}_pb2.pyi").is_file()
    assert callable(importlib.import_module("code_execution.v1.host_pb2_grpc").CodeExecutionHostStub)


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
    assert (output / "code_execution" / "v1" / "host_pb2.py").is_file()
    assert (output / "example_execution" / "v1" / "process_pb2.py").is_file()


def test_generation_reports_compiler_failure(tmp_path: Path) -> None:
    """Surface actual compiler rejection for invalid input in ``tmp_path`` (Path)."""
    root = tmp_path / "inputs"
    root.mkdir()
    (root / "broken.proto").write_text(
        'syntax = "proto3"; package example.v1; message Broken { string value = ; }\n', encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="Protobuf compilation failed"):
        generate_bindings(schema_root=root, output_directory=tmp_path / "output")


def test_capability_matching_uses_one_host(bindings: _Bindings) -> None:
    """Check task requirements against one host's catalog using ``bindings`` (_Bindings)."""
    plan, host = _plan(bindings), _host_description(bindings)
    check_plan_compatibility(plan=plan, host=host)
    host.features.clear()
    with pytest.raises(ValueError, match="required features"):
        check_plan_compatibility(plan=plan, host=host)
    host.features.append("example.process")
    host.capabilities.clear()
    with pytest.raises(ValueError, match="unsupported capability"):
        check_plan_compatibility(plan=plan, host=host)


@pytest.mark.parametrize(
    ("defect", "diagnostic"),
    [
        ("unsupported-final", "Step second requests unsupported capability"),
        ("url-prefix", "Step second request must use canonical"),
        ("duplicate-step", "Plan step IDs must be nonempty and unique"),
        ("empty-step", "Plan step IDs must be nonempty and unique"),
        ("missing-recording", "Step second recordings must include mandatory types"),
        ("unsupported-recording", "Step second recordings must include mandatory types"),
        ("duplicate-capability", "Host request types must be nonempty and unique"),
    ],
)
def test_checker_rejects_structural_incompatibility(*, bindings: _Bindings, defect: str, diagnostic: str) -> None:
    """Reject the complete plan even when a supported step precedes its defect.

    Args:
        bindings (_Bindings): Generated core and example modules.
        defect (str): Structural incompatibility introduced into the example.
        diagnostic (str): Specific error expected from the documented checker.
    """
    plan, host = _plan(bindings), _host_description(bindings)
    final = plan.steps[-1]
    if defect == "unsupported-final":
        final.request.type_url = "type.googleapis.com/other_example.v1.Request"
    elif defect == "url-prefix":
        final.request.type_url = f"https://{final.request.type_url}"
    elif defect == "duplicate-step":
        final.step_id = plan.steps[0].step_id
    elif defect == "empty-step":
        final.step_id = ""
    elif defect == "missing-recording":
        final.required_measurement_type_urls.clear()
    elif defect == "unsupported-recording":
        final.required_measurement_type_urls.append(_url(bindings.common.CleanupResult))
    elif defect == "duplicate-capability":
        host.capabilities.add().CopyFrom(host.capabilities[0])
    else:
        pytest.fail(f"Unknown test defect: {defect}")
    with pytest.raises(ValueError, match=diagnostic):
        check_plan_compatibility(plan=plan, host=host)


@pytest.mark.parametrize("argument", ["plan", "host"])
def test_checker_rejects_wrong_message_type(*, bindings: _Bindings, argument: str) -> None:
    """Reject an unrelated generated message at either checker boundary.

    Args:
        bindings (_Bindings): Generated modules.
        argument (str): Argument replaced by the unrelated message.
    """
    plan, host = _plan(bindings), _host_description(bindings)
    if argument == "plan":
        plan = bindings.common.ImplementationInfo()
    else:
        host = bindings.common.ImplementationInfo()
    with pytest.raises(TypeError, match=rf"{argument} must be code_execution\.v1\."):
        check_plan_compatibility(plan=plan, host=host)


def test_program_measurements_preserve_coverage_and_presence(bindings: _Bindings) -> None:
    """Round-trip zero/empty, incomplete and unavailable results without inventing success.

    Args:
        bindings (_Bindings): Generated core and optional example modules.
    """
    common, example = bindings.common, bindings.example
    output = b""
    result = example.ProgramMeasurement(
        termination=example.PROGRAM_TERMINATION_EXITED,
        exit_code=0,
        stdout={"artifact_id": "output", "coverage": {"acquisition": common.ACQUISITION_STATE_COMPLETE}},
    )
    measurements = [
        common.Measurement(
            measurement_id=f"measurement-{index}",
            slot={"step_id": f"step-{index}", "payload_type_url": _url(example.ProgramMeasurement)},
            payload=_pack(result),
            coverage={"acquisition": common.ACQUISITION_STATE_COMPLETE},
            artifacts=[
                {
                    "artifact_id": "output",
                    "size_bytes": len(output),
                    "sha256": sha256(output).digest(),
                    "retained_until": {"seconds": 2_000_000_000},
                }
            ],
        )
        for index in (1, 2)
    ]
    measurements.append(
        common.Measurement(
            measurement_id="missing",
            slot={"step_id": "missing", "payload_type_url": _url(example.ProgramMeasurement)},
            coverage={"acquisition": common.ACQUISITION_STATE_UNAVAILABLE, "issues": [{"reason": "NOT_RECORDED"}]},
        )
    )
    snapshot = bindings.host.RunResult.FromString(
        bindings.host.RunResult(
            run_id="run-1", acquisition=common.ACQUISITION_STATE_PARTIAL, measurements=measurements
        ).SerializeToString()
    )
    restored = example.ProgramMeasurement()
    assert snapshot.measurements[0].payload.Unpack(restored)
    assert restored.HasField("exit_code") and restored.exit_code == 0
    artifact = snapshot.measurements[0].artifacts[0]
    assert artifact.HasField("size_bytes") and artifact.size_bytes == len(output)
    assert artifact.sha256 == sha256(output).digest()
    assert not restored.HasField("stderr") and not example.ProgramMeasurement().HasField("exit_code")
    assert snapshot.measurements[0].slot.payload_type_url == snapshot.measurements[1].slot.payload_type_url
    assert snapshot.measurements[0].slot.step_id != snapshot.measurements[1].slot.step_id
    assert not snapshot.measurements[-1].HasField("payload")
    assert snapshot.acquisition == common.ACQUISITION_STATE_PARTIAL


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
    host = bindings.host.HostDescription(host_id="text-host", configuration_revision="text-setup-2")
    host.capabilities.add(
        request_type_url=_url(extension.CountText),
        measurement_type_urls=[_url(extension.TextCount)],
        required_measurement_type_urls=[_url(extension.TextCount)],
    )
    request = bindings.host.StartRunRequest(
        request_id="request-1",
        submission_id="submission-1",
        spec={"host_configuration_revision": host.configuration_revision},
    )
    plan = request.spec.plan
    plan.timeout.seconds = 20
    step = plan.steps.add(
        step_id="count",
        request=_pack(extension.CountText(text="hello")),
        required_measurement_type_urls=[_url(extension.TextCount)],
    )
    with pytest.raises(ValueError, match="Step count requests unsupported capability"):
        check_plan_compatibility(plan=plan, host=_host_description(bindings))
    check_plan_compatibility(plan=plan, host=host)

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
    assert saved_request.spec.host_configuration_revision == host.configuration_revision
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
        from code_execution.v1 import host_pb2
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
        assert not any(name.startswith("example_execution") for name in sys.modules)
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
