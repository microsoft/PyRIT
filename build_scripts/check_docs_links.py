# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Run the strict documentation link check, retrying before it reports failure.

External sites such as github.com answer link checks with 503 in bursts. MyST
caches links that resolved, so a retry re-checks only the failures.

With ``--tolerate-busy`` the check passes when every remaining error is a link
that answered 429 or 5xx: the server was busy, the link is not known to be
broken. A 404, a link with no response, or a broken local reference still fails.

With ``--file-issue`` the links that are still unresolved are reported in one
GitHub issue, which is created or commented on through the ``gh`` CLI.

MyST reads only the status of each external link, never the body, so every
checked link leaves a connection open, and MyST does not exit after a build that
passed until each of those servers closes it; on CI that has run into the
six-hour job limit. MyST writes ``_build/logs/myst.build.json`` only
once a build has passed, so a build that wrote it and is still running after a
short grace is stopped and counts as passed. An attempt that does not finish in
time is stopped and fails.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import IO

BUILD_COMMAND = ["jupyter-book", "build", "--site", "--strict", "--check-links"]
DOC_ROOT = Path(__file__).resolve().parent.parent / "doc"
BUILD_LOG = DOC_ROOT / "_build" / "logs" / "myst.build.json"
ISSUE_TITLE = "Docs link check: unresolved external links"
EXIT_GRACE_SECONDS = 30.0
ATTEMPT_TIMEOUT_SECONDS = 180.0
TIMED_OUT = 124  # The status coreutils `timeout` reports.

_ERROR_COUNT = re.compile(r"^Site has (\d+) errors? ", re.MULTILINE)
_UNRESOLVED_LINK = re.compile(r'^  - .*Link for "([^"]+)" did not resolve\.(?: \((\d{3}), ([^)]*)\))?', re.MULTILINE)


def run_build(
    *,
    command: list[str] = BUILD_COMMAND,
    cwd: Path = DOC_ROOT,
    build_log: Path = BUILD_LOG,
    exit_grace: float = EXIT_GRACE_SECONDS,
    timeout: float = ATTEMPT_TIMEOUT_SECONDS,
) -> tuple[int, str]:
    """
    Run the build, echo each output line as it arrives, and return its exit status and output.

    A build that wrote ``build_log`` and is still running ``exit_grace`` seconds later
    is stopped and returns 0. One still running after ``timeout`` seconds is stopped
    and returns ``TIMED_OUT``.
    """
    build_log.unlink(missing_ok=True)
    lines: list[bytes] = []
    # A new session lets _stop end the node process jupyter-book starts along with it.
    with subprocess.Popen(
        command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
    ) as process:
        echo = threading.Thread(target=_echo, args=(process.stdout, lines), daemon=True)
        echo.start()
        try:
            status = _wait(process, build_log=build_log, exit_grace=exit_grace, timeout=timeout)
        finally:
            if process.poll() is None:
                _stop(process)
        echo.join()
    return status, b"".join(lines).decode("utf-8", errors="replace")


def _echo(stream: IO[bytes] | None, lines: list[bytes]) -> None:
    for line in stream or []:
        sys.stdout.buffer.write(line)
        sys.stdout.buffer.flush()
        lines.append(line)


def _wait(process: subprocess.Popen[bytes], *, build_log: Path, exit_grace: float, timeout: float) -> int:
    deadline = time.monotonic() + timeout
    passed_at = None
    while (status := process.poll()) is None:
        now = time.monotonic()
        if passed_at is None and build_log.exists():
            passed_at = now
        if passed_at is not None and now >= passed_at + exit_grace:
            print(f"::notice::The build passed but did not exit after {exit_grace:g} seconds; stopping it.", flush=True)
            return 0
        if now >= deadline:
            print(f"::warning::The build did not finish within {timeout:g} seconds; stopping it.", flush=True)
            return TIMED_OUT
        time.sleep(0.5)
    return status


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Stop the build and every process it started."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], check=False, capture_output=True)
    else:
        # The build may exit between the caller's check and this call.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def unresolved_links(output: str) -> list[str]:
    """List each link the build could not resolve, with the status it answered if any."""
    links = {
        f"{url} ({status}, {reason})" if status else url for url, status, reason in _UNRESOLVED_LINK.findall(output)
    }
    return sorted(links)


def count_busy_links(output: str) -> int:
    """Count the unresolved links that answered 429 or 5xx, or 0 if the build had any other error."""
    errors = _ERROR_COUNT.search(output)
    busy = [status for _, status, _ in _UNRESOLVED_LINK.findall(output) if status == "429" or status.startswith("5")]
    return len(busy) if errors and int(errors.group(1)) == len(busy) else 0


def file_issue(*, links: list[str], run_url: str) -> None:
    """Report the unresolved links in the open tracking issue, creating it if there is none."""
    listing = "\n".join(links)
    body = (
        "The nightly docs link check could not resolve these links:\n\n"
        f"```\n{listing}\n```\n\n"
        "Fix or replace each link, or exempt it in `doc/myst.yml` if CI cannot verify it.\n\n"
        f"Run: {run_url}\n"
    )
    # Only issues this workflow filed: anyone can open an issue with the same title.
    number = _gh(
        ["issue", "list", "--state", "open", "--app", "github-actions"]
        + ["--search", f'"{ISSUE_TITLE}" in:title', "--json", "number,title"]
        + ["--jq", f'map(select(.title == "{ISSUE_TITLE}"))[0].number // empty']
    ).strip()
    if number:
        _gh(["issue", "comment", number, "--body", body])
    else:
        _gh(["issue", "create", "--title", ISSUE_TITLE, "--label", "documentation", "--body", body])


def _gh(args: list[str]) -> str:
    # Only stdout is captured, so gh's own error message reaches the job log.
    return subprocess.run(["gh", *args], check=True, stdout=subprocess.PIPE, text=True).stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attempts", type=int, default=2, help="How many times to run the check.")
    parser.add_argument("--delay", type=float, default=30, help="Seconds to wait between attempts.")
    parser.add_argument("--tolerate-busy", action="store_true", help="Pass if only 429 or 5xx links remain.")
    parser.add_argument("--file-issue", action="store_true", help="Report unresolved links in a GitHub issue.")
    args = parser.parse_args(argv)
    if args.attempts < 1:
        parser.error("--attempts must be at least 1")

    for attempt in range(1, args.attempts + 1):
        status, output = run_build()
        if status == 0:
            return 0
        if attempt < args.attempts:
            print(f"::warning::Link check failed; retrying in {args.delay:g} seconds.", flush=True)
            time.sleep(args.delay)

    busy = count_busy_links(output)
    if args.tolerate_busy and busy:
        print(f"::warning::Link check passed although {busy} link(s) answered 429 or 5xx and were not verified.")
        return 0
    links = unresolved_links(output)
    if args.file_issue and links:
        run_url = "{GITHUB_SERVER_URL}/{GITHUB_REPOSITORY}/actions/runs/{GITHUB_RUN_ID}".format_map(os.environ)
        file_issue(links=links, run_url=run_url)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
