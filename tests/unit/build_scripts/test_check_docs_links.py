# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS

from build_scripts import check_docs_links

BUSY = '  - ⛔ Link for "https://github.com/example/busy/blob/main/a.py" did not resolve. (503, Service Unavailable)\n'
LIMITED = '  - ⛔ Link for "https://example.com/limited" did not resolve. (429, Too Many Requests)\n'
DEAD = '  - ⛔ Link for "https://github.com/example/dead/blob/main/b.py" did not resolve. (404, Not Found)\n'
SILENT = '  - ⛔ Link for "http://127.0.0.1:1/x" did not resolve.\n'
LOCAL = '  - ⛔ Link for "./missing.py" did not resolve.\n'
WARNING = "  - ⚠️  Cross reference target was not found: some-target\n"


def _output(*lines: str, errors: int) -> str:
    # MyST prints each error as it finds it and again in the per-page summary; only the summary counts.
    found = "".join(f"⛔️ code/page.md:3 {line.removeprefix('  - ⛔ ')}" for line in lines if line.startswith("  - ⛔ "))
    plural = "" if errors == 1 else "s"
    summary = "code/page.md\n" + "".join(lines)
    return f"{found}\n{summary}\nSite has {errors} error{plural} and 3 warnings, stopping build.\n"


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (_output(BUSY, errors=1), 1),
        (_output(BUSY, LIMITED, WARNING, errors=2), 2),
        (_output(BUSY, DEAD, errors=2), 0),
        (_output(BUSY, SILENT, errors=2), 0),
        (_output(BUSY, LOCAL, errors=2), 0),
        (_output(BUSY, errors=2), 0),
        (BUSY, 0),
        ("Traceback (most recent call last):\n", 0),
    ],
    ids=["busy", "busy-and-limited", "dead", "no-response", "local", "other-error", "no-summary", "crash"],
)
def test_count_busy_links_is_zero_unless_every_error_is_a_busy_link(output: str, expected: int) -> None:
    assert check_docs_links.count_busy_links(output) == expected


def test_unresolved_links_lists_each_link_once_with_its_status() -> None:
    output = _output(BUSY, SILENT, WARNING, errors=2) + _output(BUSY, DEAD, errors=2)

    assert check_docs_links.unresolved_links(output) == [
        "http://127.0.0.1:1/x",
        "https://github.com/example/busy/blob/main/a.py (503, Service Unavailable)",
        "https://github.com/example/dead/blob/main/b.py (404, Not Found)",
    ]


def test_run_build_echoes_output_and_returns_status(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    command = [sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"]

    status, output = check_docs_links.run_build(command=command, cwd=tmp_path, build_log=tmp_path / "build.json")

    assert status == 3
    assert output.split() == ["out", "err"] or output.split() == ["err", "out"]
    assert "out" in capfd.readouterr().out


def test_run_build_echoes_each_line_before_the_build_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    released = tmp_path / "released"
    script = (
        "import pathlib, sys, time\n"
        "print('first', flush=True)\n"
        "deadline = time.monotonic() + float(sys.argv[2])\n"
        "while not pathlib.Path(sys.argv[1]).exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.01)\n"
        "print('released' if pathlib.Path(sys.argv[1]).exists() else 'timed out')\n"
    )

    class _Echo:
        def write(self, data: bytes) -> None:
            if data.startswith(b"first"):
                released.touch()

        def flush(self) -> None:
            pass

    monkeypatch.setattr(check_docs_links.sys, "stdout", SimpleNamespace(buffer=_Echo()))

    # The child's deadline only guards against a hang; the handshake above is what proves streaming.
    command = [sys.executable, "-c", script, str(released), str(TEST_WATCHDOG_SECONDS)]
    status, output = check_docs_links.run_build(command=command, cwd=tmp_path, build_log=tmp_path / "build.json")

    assert status == 0
    assert output.split() == ["first", "released"]


def test_run_build_stops_a_passed_build_that_keeps_running(tmp_path: Path) -> None:
    build_log = tmp_path / "build.json"
    script = (
        "import pathlib, subprocess, sys, time\n"
        "watchdog = float(sys.argv[2])\n"
        # Like the node process jupyter-book starts, a child holds the output pipe open.
        "subprocess.Popen([sys.executable, '-c', f'import time; time.sleep({watchdog})'], stdout=sys.stdout)\n"
        "print('built', flush=True)\n"
        "pathlib.Path(sys.argv[1]).write_text('{}')\n"
        "time.sleep(watchdog)\n"
    )
    command = [sys.executable, "-c", script, str(build_log), str(TEST_WATCHDOG_SECONDS)]

    started = time.monotonic()
    status, output = check_docs_links.run_build(
        command=command, cwd=tmp_path, build_log=build_log, exit_grace=0.1, timeout=TEST_WATCHDOG_SECONDS
    )

    assert status == 0
    assert output.split() == ["built"]
    # Returning before the child's sleep ends shows the whole process tree was stopped.
    assert time.monotonic() - started < TEST_WATCHDOG_SECONDS


def test_run_build_stops_an_attempt_that_does_not_finish(tmp_path: Path) -> None:
    build_log = tmp_path / "build.json"
    build_log.write_text("{}")  # Left by an earlier attempt; it must not count for this one.
    command = [sys.executable, "-c", f"import time; time.sleep({TEST_WATCHDOG_SECONDS})"]

    status, _ = check_docs_links.run_build(command=command, cwd=tmp_path, build_log=build_log, exit_grace=0, timeout=1)

    assert status == check_docs_links.TIMED_OUT


@pytest.mark.parametrize(
    ("argv", "builds", "expected_status", "expected_builds", "expected_sleeps"),
    [
        ([], [(0, "")], 0, 1, []),
        ([], [(7, _output(DEAD, errors=1)), (0, "")], 0, 2, [30]),
        ([], [(7, ""), (9, _output(BUSY, errors=1))], 9, 2, [30]),
        (["--tolerate-busy"], [(7, ""), (9, _output(BUSY, errors=1))], 0, 2, [30]),
        (["--tolerate-busy"], [(7, ""), (9, _output(BUSY, DEAD, errors=2))], 9, 2, [30]),
        (["--attempts", "4", "--delay", "900"], [(7, "")] * 3 + [(0, "")], 0, 4, [900, 900, 900]),
        (["--attempts", "1"], [(7, "")], 7, 1, []),
    ],
    ids=["passes", "retry-passes", "busy-fails", "busy-tolerated", "dead-not-tolerated", "patient", "single"],
)
def test_main_retries_then_fails_unless_busy_links_are_tolerated(
    *,
    argv: list[str],
    builds: list[tuple[int, str]],
    expected_status: int,
    expected_builds: int,
    expected_sleeps: list[float],
) -> None:
    with (
        patch.object(check_docs_links, "run_build", side_effect=builds) as run_build,
        patch.object(check_docs_links.time, "sleep") as sleep,
        patch.object(check_docs_links, "file_issue") as file_issue,
    ):
        assert check_docs_links.main(argv) == expected_status

    assert run_build.call_count == expected_builds
    assert [call.args[0] for call in sleep.call_args_list] == expected_sleeps
    file_issue.assert_not_called()


@pytest.mark.parametrize(
    ("output", "expected_links"),
    [
        (_output(BUSY, errors=1), ["https://github.com/example/busy/blob/main/a.py (503, Service Unavailable)"]),
        ("", None),
    ],
    ids=["unresolved-links", "other-failure"],
)
def test_main_files_issue_only_for_unresolved_links(
    monkeypatch: pytest.MonkeyPatch, output: str, expected_links: list[str] | None
) -> None:
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "microsoft/PyRIT")
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    with (
        patch.object(check_docs_links, "run_build", return_value=(1, output)),
        patch.object(check_docs_links, "file_issue") as file_issue,
    ):
        assert check_docs_links.main(["--attempts", "1", "--file-issue"]) == 1

    if expected_links is None:
        file_issue.assert_not_called()
    else:
        file_issue.assert_called_once_with(
            links=expected_links, run_url="https://github.com/microsoft/PyRIT/actions/runs/42"
        )


@pytest.mark.parametrize(("existing", "expected"), [("", "create"), ("77\n", "comment")], ids=["new", "existing"])
def test_file_issue_comments_on_the_open_issue_or_creates_it(existing: str, expected: str) -> None:
    with patch.object(check_docs_links, "_gh", side_effect=[existing, ""]) as gh:
        check_docs_links.file_issue(links=["https://example.com/a (503, Busy)"], run_url="https://example.com/run")

    search, report = (call.args[0] for call in gh.call_args_list)
    assert search[:2] == ["issue", "list"]
    assert search[search.index("--app") + 1] == "github-actions"
    assert report[:2] == ["issue", expected]
    assert ("77" in report) == (expected == "comment")
    assert "https://example.com/a (503, Busy)" in report[-1]
    assert "https://example.com/run" in report[-1]


def test_gh_leaves_stderr_uncaptured_so_its_error_message_reaches_the_job_log() -> None:
    with patch.object(check_docs_links.subprocess, "run") as run:
        run.return_value.stdout = "77\n"
        assert check_docs_links._gh(["issue", "list"]) == "77\n"

    run.assert_called_once_with(["gh", "issue", "list"], check=True, stdout=subprocess.PIPE, text=True)
