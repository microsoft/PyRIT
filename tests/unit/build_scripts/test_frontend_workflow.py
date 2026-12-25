# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Frontend unit tests are skipped only when a clean comparison finds no change they read."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from unit.async_utils import TEST_WATCHDOG_SECONDS

REPO_ROOT = Path(__file__).resolve().parents[3]


def _find_bash() -> str | None:
    if os.name != "nt":
        return shutil.which("bash")
    # On Windows, PATH can find the WSL launcher first.
    git_bash = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Git" / "bin" / "bash.exe"
    return str(git_bash) if git_bash.is_file() else None


BASH = _find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="bash is required to run the workflow step")


def _git(*, repo: Path, args: list[str]) -> None:
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True, timeout=TEST_WATCHDOG_SECONDS)


def _commit(*, repo: Path, path: str) -> None:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("changed", encoding="utf-8")
    _git(repo=repo, args=["add", path])
    _git(repo=repo, args=["commit", "-m", path])


def _compare(*, repo: Path, event: str, merge_group_base_ref: str = "") -> tuple[int, str]:
    """
    Run the workflow's comparison step in a repository.

    Returns:
        tuple[int, str]: The step's exit code and the outputs it wrote.
    """
    assert BASH is not None
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/frontend_tests.yml").read_text(encoding="utf-8"))
    script = next(step for step in workflow["jobs"]["changes"]["steps"] if step.get("id") == "compare")["run"]
    output = repo.parent / "github_output"
    output.touch()
    result = subprocess.run(
        # GitHub runs a step without an explicit shell as "bash -e".
        [BASH, "--noprofile", "--norc", "-e", "-c", script],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=TEST_WATCHDOG_SECONDS,
        env={
            **os.environ,
            "GITHUB_EVENT_NAME": event,
            "GITHUB_OUTPUT": output.as_posix(),
            "MERGE_GROUP_BASE_REF": merge_group_base_ref,
        },
    )
    return result.returncode, output.read_text(encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    _git(repo=path, args=["init", "-b", "main"])
    _git(repo=path, args=["remote", "add", "origin", path.as_uri()])
    _commit(repo=path, path="base.txt")
    return path


def test_pull_request_ignores_changes_already_on_its_base(repo: Path) -> None:
    _git(repo=repo, args=["checkout", "-b", "pr"])
    _commit(repo=repo, path="pyrit/module.py")
    _git(repo=repo, args=["checkout", "main"])
    _commit(repo=repo, path="frontend/changed_on_main.ts")
    _git(repo=repo, args=["merge", "--no-ff", "pr", "-m", "merge"])

    assert _compare(repo=repo, event="pull_request") == (0, "frontend=false\n")


@pytest.mark.parametrize(
    ("changed_path", "expected_output"),
    [
        ("pyrit/module.py", "frontend=false\n"),
        ("frontend/src/App.tsx", ""),
        (".github/workflows/frontend_tests.yml", ""),
    ],
)
def test_merge_group_compares_every_queued_commit(*, repo: Path, changed_path: str, expected_output: str) -> None:
    _git(repo=repo, args=["checkout", "-b", "queue"])
    _commit(repo=repo, path=changed_path)
    _commit(repo=repo, path="pyrit/second_commit.py")

    assert _compare(repo=repo, event="merge_group", merge_group_base_ref="refs/heads/main") == (0, expected_output)


def test_push_always_runs_the_unit_tests(repo: Path) -> None:
    _commit(repo=repo, path="pyrit/module.py")

    assert _compare(repo=repo, event="push") == (0, "")


@pytest.mark.parametrize(("event", "base_ref"), [("pull_request", ""), ("merge_group", "refs/heads/missing")])
def test_failed_comparison_does_not_skip_the_unit_tests(*, repo: Path, event: str, base_ref: str) -> None:
    # The only commit has no parent, and the merge group's base does not exist.
    _, output = _compare(repo=repo, event=event, merge_group_base_ref=base_ref)

    assert output == ""
