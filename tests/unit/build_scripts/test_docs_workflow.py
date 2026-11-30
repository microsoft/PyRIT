# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Regression contracts for documentation validation and publication."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from unit.async_utils import TEST_WATCHDOG_SECONDS

from build_scripts import compose_docs_dist, inject_version_picker, resolve_docs_matrix

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG = REPO_ROOT / ".github" / "docs-versions.yml"
SCRIPT = REPO_ROOT / "build_scripts" / "resolve_docs_matrix.py"
TESTED_SHA = "a" * 40
PUBLISH_IF = (
    "${{ github.ref == 'refs/heads/main' && "
    "(github.event_name == 'push' || github.event_name == 'workflow_dispatch') }}"
)


def _workflow() -> dict[str, Any]:
    return yaml.load(
        (REPO_ROOT / ".github" / "workflows" / "docs.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )


def _step(*, job: str, name: str) -> dict[str, Any]:
    return next(step for step in _workflow()["jobs"][job]["steps"] if step.get("name") == name)


def _checkout(job: str) -> dict[str, Any]:
    return next(
        step for step in _workflow()["jobs"][job]["steps"] if step.get("uses", "").startswith("actions/checkout@")
    )


def _git(*, repo: Path, args: list[str]) -> str:
    result = subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True, timeout=30, env=dict(os.environ)
    )
    return result.stdout.strip()


def _commit(*, repo: Path, path: str, content: str) -> None:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _git(repo=repo, args=["add", path])
    _git(repo=repo, args=["-c", "commit.gpgsign=false", "commit", "-m", path])


def _run_resolver(*, repo: Path, sha: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--config",
            str(CONFIG),
            "--event-name",
            "pull_request",
            "--ref",
            "refs/pull/42/merge",
            "--sha",
            sha,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=30,
        env=dict(os.environ),
    )


@pytest.mark.parametrize("base_branch", ["main", "releases/v1.1.0"])
def test_pr_diff_and_checkout_stay_on_tested_merge(*, tmp_path: Path, base_branch: str) -> None:
    changed_path = "doc/page.md"
    _git(repo=tmp_path, args=["init", "-b", base_branch])
    _git(repo=tmp_path, args=["config", "user.email", "docs-test@example.com"])
    _git(repo=tmp_path, args=["config", "user.name", "Docs test"])
    _commit(repo=tmp_path, path="base.txt", content="original")
    _git(repo=tmp_path, args=["checkout", "-b", "pr"])
    _commit(repo=tmp_path, path=changed_path, content="PR change")
    _git(repo=tmp_path, args=["checkout", base_branch])
    _commit(repo=tmp_path, path=".github/workflows/docs.yml", content="base-only workflow change")
    _git(repo=tmp_path, args=["checkout", "--detach"])
    _git(repo=tmp_path, args=["-c", "commit.gpgsign=false", "merge", "--no-ff", "pr", "-m", "tested merge"])
    tested_sha = _git(repo=tmp_path, args=["rev-parse", "HEAD"])
    _git(repo=tmp_path, args=["checkout", base_branch])
    _commit(repo=tmp_path, path=".github/docs-versions.yml", content="newer base-only config change")
    _git(repo=tmp_path, args=["update-ref", "refs/pull/42/merge", "HEAD"])

    result = _run_resolver(repo=tmp_path, sha=tested_sha)

    assert result.returncode == 0, result.stderr
    outputs = dict(line.split("=", 1) for line in result.stdout.splitlines())
    matrix = json.loads(outputs["matrix"])["include"]
    assert next(entry["ref"] for entry in matrix if entry["slug"] == "latest") == tested_sha
    assert outputs["compose"] == "false"
    assert len(matrix) == 1
    moving_sha = _git(repo=tmp_path, args=["rev-parse", "refs/pull/42/merge"])
    assert tested_sha != moving_sha
    tested_ref = next(entry["ref"] for entry in matrix if entry["slug"] == "latest")
    _git(repo=tmp_path, args=["checkout", "--detach", tested_ref])
    actual_sha = _git(repo=tmp_path, args=["rev-parse", "HEAD"])
    assert actual_sha == tested_sha
    assert (tmp_path / changed_path).read_text(encoding="utf-8") == "PR change"
    key = _step(job="build", name="Restore built site from cache")["with"]["key"]
    assert key.replace("${{ steps.sha.outputs.sha }}", actual_sha) != key.replace(
        "${{ steps.sha.outputs.sha }}", moving_sha
    )


def test_pr_diff_failure_cannot_silently_skip_release_validation(tmp_path: Path) -> None:
    _git(repo=tmp_path, args=["init", "-b", "main"])
    _git(repo=tmp_path, args=["config", "user.email", "docs-test@example.com"])
    _git(repo=tmp_path, args=["config", "user.name", "Docs test"])
    _commit(repo=tmp_path, path="first.txt", content="no first parent available")
    sha = _git(repo=tmp_path, args=["rev-parse", "HEAD"])

    result = _run_resolver(repo=tmp_path, sha=sha)

    assert result.returncode == 1
    assert "cannot compare the tested PR merge with its first parent" in result.stderr
    assert "matrix=" not in result.stdout


def test_workflow_has_isolated_pr_and_serialized_publication_queues() -> None:
    workflow = _workflow()
    assert " ".join(workflow["concurrency"]["group"].split()) == (
        "${{ github.event_name == 'pull_request' && format('docs-pr-{0}', github.event.pull_request.number) || "
        "github.ref == 'refs/heads/main' && 'pages' || format('docs-validation-{0}', github.ref) }}"
    )
    assert workflow["concurrency"]["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
    assert all("concurrency" not in job for job in workflow["jobs"].values())


def test_workflow_checks_out_immutable_tested_ref_and_its_parent() -> None:
    assert _checkout("versions")["with"]["ref"] == "${{ github.sha }}"
    assert _checkout("versions")["with"]["fetch-depth"] == "2"
    assert _checkout("compose")["with"]["ref"] == "${{ github.sha }}"
    assert _checkout("build")["with"]["ref"] == "${{ matrix.ref }}"
    command = _step(job="versions", name="Compute matrix")["run"]
    for arg in ['--event-name "$GITHUB_EVENT_NAME"', '--ref "$GITHUB_REF"', '--sha "$GITHUB_SHA"']:
        assert arg in command


def test_rendered_cache_uses_tested_workflow_and_exact_source_commit() -> None:
    workflow = _workflow()
    matrix_step = _step(job="versions", name="Compute matrix")
    assert " ".join(matrix_step["env"]["WORKFLOW_HASH"].split()) == (
        "${{ hashFiles('.github/workflows/docs.yml', '.github/docs-versions.yml', 'build_scripts/pin_docs_theme.py') }}"
    )
    assert ".github/workflows/docs.yml" in _checkout("versions")["with"]["sparse-checkout"].splitlines()
    assert 'echo "workflow_hash=$WORKFLOW_HASH" >> "$GITHUB_OUTPUT"' in matrix_step["run"]
    assert workflow["jobs"]["versions"]["outputs"]["workflow_hash"] == "${{ steps.matrix.outputs.workflow_hash }}"
    sha_step = _step(job="build", name="Resolve commit SHA")
    assert sha_step["id"] == "sha"
    assert sha_step["run"] == 'echo "sha=$(git rev-parse HEAD)" >> "$GITHUB_OUTPUT"'
    cache = _step(job="build", name="Restore built site from cache")["with"]
    assert cache["key"] == (
        "docs-${{ needs.versions.outputs.workflow_hash }}-${{ matrix.slug }}-${{ steps.sha.outputs.sha }}"
    )
    assert "restore-keys" not in cache


def test_workflow_pins_immutable_theme_from_current_config() -> None:
    helper_checkout = _step(job="build", name="Checkout docs build helper")
    assert helper_checkout["if"] == "steps.cache.outputs.cache-hit != 'true'"
    assert helper_checkout["with"] == {
        "ref": "${{ github.sha }}",
        "path": ".docs-workflow",
        "sparse-checkout": "build_scripts/pin_docs_theme.py",
        "sparse-checkout-cone-mode": "false",
    }
    pin = _step(job="build", name="Pin MyST theme")
    assert pin["if"] == "steps.cache.outputs.cache-hit != 'true'"
    assert "python .docs-workflow/build_scripts/pin_docs_theme.py" in pin["run"]
    assert "--config doc/myst.yml" in pin["run"]
    assert '--template "${{ matrix.template }}"' in pin["run"]

    config = resolve_docs_matrix.load_config(CONFIG)
    for entry in config["versions"]:
        assert entry["template"].startswith("https://github.com/myst-templates/book-theme/archive/")
        assert entry["template"].endswith(".zip")
        assert len(entry["template"].removesuffix(".zip").rsplit("/", 1)[-1]) == 40


def test_only_main_push_or_dispatch_can_publish_with_write_permissions() -> None:
    workflow = _workflow()
    assert set(workflow["on"]) == {"push", "pull_request", "workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["cache-mode"] == "read"
    jobs = workflow["jobs"]
    for name in ("versions", "build", "seed-cache", "compose"):
        assert jobs[name].get("permissions", workflow["permissions"]) == {"contents": "read"}
        assert "environment" not in jobs[name]
    cache_seed = jobs["seed-cache"]
    assert cache_seed["if"] == "github.event_name == 'push'"
    assert cache_seed["cache-mode"] == "write-only"
    assert cache_seed["needs"] == ["versions", "build"]
    assert cache_seed["strategy"]["matrix"] == "${{ fromJson(needs.versions.outputs.matrix) }}"
    assert _step(job="seed-cache", name="Download built site")["with"] == {
        "name": "site-${{ matrix.slug }}",
        "path": "doc/_build/html",
    }
    cache_save = _step(job="seed-cache", name="Save built site to cache")
    assert cache_save["uses"].startswith("actions/cache/save@")
    assert cache_save["with"]["key"] == (
        "docs-${{ needs.versions.outputs.workflow_hash }}-${{ matrix.slug }}-${{ steps.sha.outputs.sha }}"
    )
    deploy = jobs["deploy"]
    assert deploy["permissions"] == {"actions": "read", "contents": "read", "pages": "write", "id-token": "write"}
    assert deploy["needs"] == "compose"
    assert " ".join(deploy["if"].split()) == PUBLISH_IF
    upload = _step(job="compose", name="Upload Pages artifact")
    assert " ".join(upload["if"].split()) == PUBLISH_IF
    assert jobs["compose"]["needs"] == ["versions", "build"]
    assert jobs["compose"]["if"] == "needs.versions.outputs.compose == 'true'"
    assert _step(job="deploy", name="Deploy to GitHub Pages")["uses"].startswith("actions/deploy-pages@")


def test_pages_recovery_reuses_composed_artifact_and_fails_closed() -> None:
    steps = _workflow()["jobs"]["deploy"]["steps"]
    check = _step(job="deploy", name="Check deployment recovery safety")
    deploy = _step(job="deploy", name="Deploy to GitHub Pages")
    diagnose = _step(job="diagnose", name="Diagnose failed Pages deployment")
    assert _checkout("deploy")["with"] == {
        "ref": "${{ github.sha }}",
        "persist-credentials": "false",
        "sparse-checkout": "build_scripts",
    }
    assert steps.index(check) < steps.index(deploy)
    assert "if" not in check
    diagnosis = _workflow()["jobs"]["diagnose"]
    assert diagnosis["needs"] == "deploy"
    assert diagnosis["if"] == "failure() && needs.deploy.result == 'failure'"
    assert diagnosis["permissions"] == {"actions": "read", "contents": "read", "pages": "read"}
    assert _checkout("diagnose")["with"] == _checkout("deploy")["with"]
    for step, mode in [(check, "preflight"), (diagnose, "diagnose")]:
        assert step["uses"] == "actions/github-script@3a2844b7e9c422d3c10d287c895573f7108da1b3"
        assert step["with"]["retries"] == "0"
        assert f"mode: '{mode}'" in step["with"]["script"]
        assert "docs_deployment.cjs" in step["with"]["script"]
        assert "Number(process.env.GITHUB_RUN_ATTEMPT)" in step["with"]["script"]
    assert "with" not in deploy
    assert _step(job="compose", name="Upload Pages artifact")["with"] == {"path": "dist", "retention-days": "7"}
    assert all("download-artifact" not in step.get("uses", "") for step in steps)
    assert all("continue-on-error" not in step for step in steps)


def test_workflow_preserves_full_build_and_frozen_release_dependencies() -> None:
    jobs = _workflow()["jobs"]
    assert jobs["versions"]["name"] == "Resolve version matrix"
    assert jobs["build"]["name"] == "Build ${{ matrix.slug }}"
    assert jobs["deploy"]["name"] == "Deploy"
    assert jobs["build"]["strategy"]["fail-fast"] == "false"
    assert jobs["build"]["strategy"]["matrix"] == "${{ fromJson(needs.versions.outputs.matrix) }}"
    install = _step(job="build", name="Install PyRIT with dev dependencies")["run"]
    assert "uv sync --frozen $choice" in install
    assert "dependency-groups" in install
    assert "--group dev" in install and "--extra dev" in install
    build = _step(job="build", name="Build the static HTML site")
    assert build["run"] == "uv run --frozen --no-sync jupyter-book build --html"
    upload = _step(job="build", name="Upload built site")
    assert upload["with"]["name"] == "site-${{ matrix.slug }}"
    assert upload["with"]["if-no-files-found"] == "error"
    assert all("continue-on-error" not in step for job in jobs.values() for step in job["steps"])


def test_pages_build_never_selects_pdf_exports() -> None:
    commands = [
        shlex.split(line)
        for step in _workflow()["jobs"]["build"]["steps"]
        for line in step.get("run", "").splitlines()
        if "jupyter-book build" in line
    ]
    assert commands
    for command in commands:
        assert "--html" in command or "--site" in command
        assert "--all" not in command
        assert "--pdf" not in command
    upload = _step(job="build", name="Upload built site")
    assert upload["with"]["path"] == "doc/_build/html"
    cache = _step(job="build", name="Restore built site from cache")
    assert cache["with"]["path"] == "doc/_build/html"


def test_workflow_checks_current_docs_links_before_rendering() -> None:
    steps = _workflow()["jobs"]["build"]["steps"]
    check = _step(job="build", name="Check documentation links")
    assert check["if"] == "steps.cache.outputs.cache-hit != 'true' && matrix.slug == 'latest'"
    assert check["working-directory"] == "doc"
    assert "uv run --frozen --no-sync jupyter-book build --site --strict --check-links" in check["run"]
    assert steps.index(_step(job="build", name="Generate API reference (pydoc2json + gen_api_md)")) < steps.index(check)
    assert steps.index(check) < steps.index(_step(job="build", name="Build the static HTML site"))


_BUSY_LINK = '  - ⛔ Link for "https://github.com/example/busy/blob/main/a.py" did not resolve. (503, Busy)\n'
_DEAD_LINK = '  - ⛔ Link for "https://github.com/example/dead/blob/main/b.py" did not resolve. (404, Not Found)\n'


@pytest.mark.parametrize(
    ("first_status", "retry_status", "retry_output", "expected_status", "attempts"),
    [
        (0, 9, "", 0, 1),
        (7, 0, "", 0, 2),
        (7, 9, "", 9, 2),
        (7, 9, _BUSY_LINK + "Site has 1 error and 3 warnings, stopping build.\n", 0, 2),
        (7, 9, _BUSY_LINK + _DEAD_LINK + "Site has 2 errors and 3 warnings, stopping build.\n", 9, 2),
    ],
    ids=["initial-success", "retry-success", "persistent-failure", "only-busy-links", "busy-and-dead-links"],
)
def test_workflow_link_check_retries_once_and_fails_unless_every_error_is_a_busy_link(
    *, tmp_path: Path, first_status: int, retry_status: int, retry_output: str, expected_status: int, attempts: int
) -> None:
    if os.name == "nt":
        candidates = [
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Git" / "bin" / "bash.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Git" / "bin" / "bash.exe",
        ]
        bash = next((str(candidate) for candidate in candidates if candidate.is_file()), None)
    else:
        bash = shutil.which("bash")
    assert bash is not None, "Bash is required to exercise the documentation workflow"
    command = _step(job="build", name="Check documentation links")["run"]
    (tmp_path / "retry_output").write_bytes(retry_output.encode("utf-8"))
    # The workflow pipes uv into tee, so uv runs in a subshell and has to count its calls in a file.
    stubs = f"""
uv() {{
    printf 'uv:%s\\n' "$*"
    echo call >> calls
    if [ "$(wc -l < calls)" -eq 1 ]; then return {first_status}; fi
    cat retry_output
    return {retry_status}
}}
sleep() {{ printf 'sleep:%s\\n' "$*"; }}
"""
    result = subprocess.run(
        [bash, "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", stubs + command],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=TEST_WATCHDOG_SECONDS,
        env=dict(os.environ),
    )

    assert result.returncode == expected_status, result.stderr
    invocation = "uv:run --frozen --no-sync jupyter-book build --site --strict --check-links"
    events = [line for line in result.stdout.splitlines() if line.startswith(("uv:", "sleep:"))]
    assert events == ([invocation] if attempts == 1 else [invocation, "sleep:30", invocation])


def test_nightly_link_check_has_no_busy_link_tolerance_and_alone_can_file_issues() -> None:
    nightly = yaml.load(
        (REPO_ROOT / ".github" / "workflows" / "docs_links.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    assert set(nightly["on"]) == {"schedule", "workflow_dispatch"}
    assert nightly["permissions"] == {"contents": "read"}
    job = nightly["jobs"]["check"]
    assert job["if"] == "github.repository == 'microsoft/PyRIT'"
    assert job["permissions"] == {"contents": "read", "issues": "write"}
    steps = {step.get("name"): step for step in job["steps"]}
    check = steps["Check documentation links"]
    assert "uv run --frozen --no-sync jupyter-book build --site --strict --check-links" in check["run"]
    assert "429" not in check["run"]
    assert steps["Report unresolved links"]["if"] == f"failure() && steps.{check['id']}.outcome == 'failure'"


def test_docs_and_dependency_inputs_trigger_pr_validation_and_main_publication() -> None:
    events = _workflow()["on"]
    assert events["push"]["branches"] == ["main", "releases/v*"]
    assert events["pull_request"]["branches"] == ["main", "releases/**"]
    assert events["push"]["paths"] == events["pull_request"]["paths"]
    assert set(events["pull_request"]["paths"]) >= {
        ".github/workflows/docs.yml",
        ".github/docs-versions.yml",
        "build_scripts/**",
        "doc/**",
        "pyrit/**",
        "assets/**",
        "tests/unit/build_scripts/**",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        "README.md",
        "LICENSE",
        "MANIFEST.in",
    }
    assert "paths-ignore" not in events["push"]


@pytest.mark.parametrize("event_name", ["pull_request", "push", "workflow_dispatch"])
def test_full_matrix_composes_every_version_redirect_and_picker(*, tmp_path: Path, event_name: str) -> None:
    cfg = resolve_docs_matrix.load_config(CONFIG)
    outputs = resolve_docs_matrix.build_outputs(
        cfg=cfg,
        event_name=event_name,
        ref="refs/pull/42/merge" if event_name == "pull_request" else "refs/heads/main",
        sha=TESTED_SHA,
        changed_files=[".github/docs-versions.yml"],
    )
    assert outputs["compose"] == "true"
    artifacts = tmp_path / "artifacts"
    for entry in json.loads(outputs["matrix"])["include"]:
        site = artifacts / f"site-{entry['slug']}"
        site.mkdir(parents=True)
        (site / "index.html").write_text(f"<html><head></head><body>{entry['slug']}</body></html>", encoding="utf-8")
    dist = tmp_path / "dist"

    assert (
        compose_docs_dist.main(
            ["--artifacts-dir", str(artifacts), "--dist-dir", str(dist), "--config", str(CONFIG), "--base", "/PyRIT"]
        )
        == 0
    )
    assert inject_version_picker.main(["--site-dir", str(dist), "--base", "/PyRIT"]) == 0

    assert json.loads((dist / "versions.json").read_text(encoding="utf-8")) == cfg
    for entry in cfg["versions"]:
        html = (dist / entry["slug"] / "index.html").read_text(encoding="utf-8")
        assert f"<body>{entry['slug']}</body>" in html
        assert inject_version_picker.INJECT_MARKER in html
        assert json.loads((dist / entry["slug"] / "pages.json").read_text(encoding="utf-8")) == [""]
    assert f"url=/PyRIT/{cfg['default']}/" in (dist / "index.html").read_text(encoding="utf-8")
    assert f"url=/PyRIT/{cfg['stable']}/" in (dist / "stable" / "index.html").read_text(encoding="utf-8")
    assert "function findClosestPage" in (dist / "404.html").read_text(encoding="utf-8")
