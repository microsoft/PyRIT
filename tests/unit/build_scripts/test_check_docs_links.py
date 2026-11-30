# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from build_scripts import check_docs_links

BUSY = '  - ⛔ Link for "https://github.com/example/busy/blob/main/a.py" did not resolve. (503, Service Unavailable)\n'
LIMITED = '  - ⛔ Link for "https://example.com/limited" did not resolve. (429, Too Many Requests)\n'
DEAD = '  - ⛔ Link for "https://github.com/example/dead/blob/main/b.py" did not resolve. (404, Not Found)\n'
SILENT = '  - ⛔ Link for "http://127.0.0.1:1/x" did not resolve.\n'
LOCAL = '  - ⛔ Link for "./missing.py" did not resolve.\n'
WARNING = "  - ⚠️  Cross reference target was not found: some-target\n"


def _output(*lines: str, errors: int) -> str:
    plural = "" if errors == 1 else "s"
    return "code/page.md\n" + "".join(lines) + f"\nSite has {errors} error{plural} and 3 warnings, stopping build.\n"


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

    status, output = check_docs_links.run_build(command=command, cwd=tmp_path)

    assert status == 3
    assert output.split() == ["out", "err"] or output.split() == ["err", "out"]
    assert "out" in capfd.readouterr().out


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
    assert report[:2] == ["issue", expected]
    assert ("77" in report) == (expected == "comment")
    assert "https://example.com/a (503, Busy)" in report[-1]
    assert "https://example.com/run" in report[-1]
