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
    (
        "build_and_test.yml",
        "build-and-test-gate",
        "Build and Test Gate",
        ["pre-commit", "main-job", "coverage", "sqlserver-migrations"],
        "${{ always() && github.event_name != 'push' }}",
    ),
    (
        "docker_build.yml",
        "docker-build-gate",
        "Docker Build Gate",
        ["build-and-test-local", "validate-compose-bindings"],
        "${{ always() }}",
    ),
    (
        "frontend_tests.yml",
        "frontend-tests-gate",
        "Frontend Tests Gate",
        ["changes", "unit-tests", "lint", "e2e-tests"],
        "${{ always() }}",
    ),
]

GATE_NEEDS_CASES = [
    (workflow_name, job_id, expected_needs, target_need)
    for workflow_name, job_id, _display_name, expected_needs, _expected_if in GATES
    for target_need in expected_needs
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


@pytest.mark.parametrize(("workflow_name", "job_id", "display_name", "expected_needs", "expected_if"), GATES)
def test_gate_job_contract(
    *,
    workflow_name: str,
    job_id: str,
    display_name: str,
    expected_needs: list[str],
    expected_if: str,
) -> None:
    workflow = _load_workflow(workflow_name)
    gate = workflow["jobs"][job_id]

    assert gate["name"] == display_name
    assert gate["needs"] == expected_needs
    assert gate["if"] == expected_if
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


@pytest.mark.parametrize(("workflow_name", "job_id", "expected_needs", "target_need"), GATE_NEEDS_CASES)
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
    expected_needs: list[str],
    target_need: str,
    status: str | None,
    should_pass: bool,
) -> None:
    workflow = _load_workflow(workflow_name)
    script = workflow["jobs"][job_id]["steps"][0]["run"]

    payload: dict[str, dict[str, Any]] = {name: {"result": "success", "outputs": {}} for name in expected_needs}
    payload[target_need] = {"result": status, "outputs": {}}

    proc = _run_gate_script(script=script, needs_json=json.dumps(payload))
    assert (proc.returncode == 0) == should_pass, proc.stderr
    if not should_pass:
        assert "::error::" in proc.stdout


@pytest.mark.parametrize(
    ("changes_result", "changes_outputs", "unit_tests_result", "should_pass"),
    [
        ("success", {"frontend": "false"}, "skipped", True),
        ("success", {"frontend": "false"}, "success", True),
        ("success", {"frontend": "false"}, "failure", False),
        ("success", {"frontend": "false"}, "cancelled", False),
        ("success", {"frontend": ""}, "skipped", False),
        ("success", {"frontend": "true"}, "skipped", False),
        ("success", {}, "skipped", False),
        ("success", None, "skipped", False),
        ("failure", {"frontend": "false"}, "skipped", False),
        ("cancelled", {"frontend": "false"}, "skipped", False),
    ],
)
def test_frontend_gate_allows_unit_tests_skip_only_when_changes_reports_false(
    *,
    changes_result: str,
    changes_outputs: dict[str, str] | None,
    unit_tests_result: str,
    should_pass: bool,
) -> None:
    workflow = _load_workflow("frontend_tests.yml")
    script = workflow["jobs"]["frontend-tests-gate"]["steps"][0]["run"]

    payload: dict[str, Any] = {
        "changes": {"result": changes_result, "outputs": changes_outputs},
        "unit-tests": {"result": unit_tests_result, "outputs": {}},
        "lint": {"result": "success", "outputs": {}},
        "e2e-tests": {"result": "success", "outputs": {}},
    }

    proc = _run_gate_script(script=script, needs_json=json.dumps(payload))
    assert (proc.returncode == 0) == should_pass, proc.stderr
    if not should_pass:
        assert "::error::" in proc.stdout


@pytest.mark.parametrize(("workflow_name", "job_id", "_display_name", "_expected_needs", "_expected_if"), GATES)
@pytest.mark.parametrize("bad_payload", ["{}", "[]", "null", "not-json"])
def test_gate_script_rejects_empty_or_invalid_needs(
    *,
    workflow_name: str,
    job_id: str,
    _display_name: str,
    _expected_needs: list[str],
    _expected_if: str,
    bad_payload: str,
) -> None:
    workflow = _load_workflow(workflow_name)
    script = workflow["jobs"][job_id]["steps"][0]["run"]

    proc = _run_gate_script(script=script, needs_json=bad_payload)
    assert proc.returncode != 0
