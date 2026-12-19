# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Offline contract tests for per-workflow PR required-check gate jobs."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml
from unit.async_utils import TEST_WATCHDOG_SECONDS

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"

GATES = [
    ("build_and_test.yml", "build-and-test-gate", "Build and Test Gate", ["pre-commit", "main-job"]),
    ("docker_build.yml", "docker-build-gate", "Docker Build Gate", ["build-and-test-local"]),
    ("frontend_tests.yml", "frontend-tests-gate", "Frontend Tests Gate", ["unit-tests", "lint", "e2e-tests"]),
]


def _load_workflow(workflow_name: str) -> dict[str, Any]:
    data = yaml.load((WORKFLOWS_DIR / workflow_name).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert isinstance(data, dict)
    return data


def _run_gate_script(*, script: str, needs_json: str) -> subprocess.CompletedProcess[str]:
    with patch.dict(os.environ, {"NEEDS_JSON": needs_json}, clear=False):
        return subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
            timeout=TEST_WATCHDOG_SECONDS,
        )


@pytest.mark.parametrize(("workflow_name", "job_id", "display_name", "expected_needs"), GATES)
def test_gate_job_contract(*, workflow_name: str, job_id: str, display_name: str, expected_needs: list[str]) -> None:
    workflow = _load_workflow(workflow_name)
    gate = workflow["jobs"][job_id]

    assert gate["name"] == display_name
    assert gate["needs"] == expected_needs
    assert gate["if"] == "${{ always() }}"
    assert gate["permissions"] == {}
    assert "continue-on-error" not in gate
    assert len(gate["steps"]) == 2

    verify_step, cancel_step = gate["steps"]
    assert verify_step["if"] == "${{ always() }}"
    assert verify_step["shell"] == "python3 {0}"
    assert verify_step["env"] == {"NEEDS_JSON": "${{ toJSON(needs) }}"}
    assert "${{" not in verify_step["run"]

    assert cancel_step["if"] == "${{ cancelled() }}"
    assert cancel_step["shell"] == "bash"
    assert "exit 1" in cancel_step["run"]
    assert "${{" not in cancel_step["run"]


def test_macos_unit_tests_are_split_out_as_non_blocking() -> None:
    workflow = _load_workflow("build_and_test.yml")
    main_job = workflow["jobs"]["main-job"]
    macos_job = workflow["jobs"]["main-job-macos"]
    gate = workflow["jobs"]["build-and-test-gate"]

    assert main_job["strategy"]["matrix"]["os"] == ["ubuntu-latest", "windows-latest"]
    assert macos_job["runs-on"] == "macos-latest"
    assert macos_job["if"] == "github.event_name != 'merge_group'"
    assert macos_job["strategy"]["matrix"]["python"] == main_job["strategy"]["matrix"]["python"]
    assert macos_job["strategy"]["matrix"]["package_extras"] == main_job["strategy"]["matrix"]["package_extras"]
    assert "main-job-macos" not in gate["needs"]


@pytest.mark.parametrize(("workflow_name", "job_id", "_display_name", "expected_needs"), GATES)
@pytest.mark.parametrize(
    ("status", "should_pass"),
    [
        ("success", True),
        ("failure", False),
        ("cancelled", False),
        ("skipped", False),
        ("", False),
        (None, False),
    ],
)
def test_gate_script_fails_closed(
    *,
    workflow_name: str,
    job_id: str,
    _display_name: str,
    expected_needs: list[str],
    status: str | None,
    should_pass: bool,
) -> None:
    workflow = _load_workflow(workflow_name)
    script = workflow["jobs"][job_id]["steps"][0]["run"]

    # Exercise partial failures by setting the last required job to the tested status.
    payload = {name: {"result": "success"} for name in expected_needs}
    payload[expected_needs[-1]] = {"result": status}

    proc = _run_gate_script(script=script, needs_json=json.dumps(payload))
    assert (proc.returncode == 0) == should_pass, proc.stderr
    if not should_pass:
        assert "::error::" in proc.stdout


@pytest.mark.parametrize(("workflow_name", "job_id", "_display_name", "_expected_needs"), GATES)
@pytest.mark.parametrize("bad_payload", ["{}", "[]", "null", "not-json"])
def test_gate_script_rejects_empty_or_invalid_needs(
    *, workflow_name: str, job_id: str, _display_name: str, _expected_needs: list[str], bad_payload: str
) -> None:
    workflow = _load_workflow(workflow_name)
    script = workflow["jobs"][job_id]["steps"][0]["run"]

    proc = _run_gate_script(script=script, needs_json=bad_payload)
    assert proc.returncode != 0
