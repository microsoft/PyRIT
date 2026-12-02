# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Run the strict documentation link check, retrying before it reports failure.

External sites such as github.com answer link checks with 503 in bursts. MyST
caches links that resolved, so a retry re-checks only the failures.

With ``--tolerate-unverified`` the check passes when every remaining error is a
link that answered 403, 429 or 5xx: the server refused the checker or was busy,
so the link is unverified, not known to be broken. A 404, a link with no
response, or a broken local reference still fails.

With ``--file-issue`` the links that are still unresolved are reported in one
GitHub issue, which is created or commented on through the ``gh`` CLI.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

BUILD_COMMAND = ["jupyter-book", "build", "--site", "--strict", "--check-links"]
DOC_ROOT = Path(__file__).resolve().parent.parent / "doc"
ISSUE_TITLE = "Docs link check: unresolved external links"

_ERROR_COUNT = re.compile(r"^Site has (\d+) errors? ", re.MULTILINE)
_UNRESOLVED_LINK = re.compile(r'^  - .*Link for "([^"]+)" did not resolve\.(?: \((\d{3}), ([^)]*)\))?', re.MULTILINE)


def run_build(*, command: list[str] = BUILD_COMMAND, cwd: Path = DOC_ROOT) -> tuple[int, str]:
    """Run the build, echo each output line as it arrives, and return its exit status and output."""
    lines = []
    with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        for line in process.stdout or []:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
            lines.append(line)
    return process.returncode, b"".join(lines).decode("utf-8", errors="replace")


def unresolved_links(output: str) -> list[str]:
    """List each link the build could not resolve, with the status it answered if any."""
    links = {
        f"{url} ({status}, {reason})" if status else url for url, status, reason in _UNRESOLVED_LINK.findall(output)
    }
    return sorted(links)


def count_unverified_links(output: str) -> int:
    """Count the unresolved links that answered 403, 429 or 5xx, or 0 if the build had any other error."""
    errors = _ERROR_COUNT.search(output)
    unverified = [
        status
        for _, status, _ in _UNRESOLVED_LINK.findall(output)
        if status in ("403", "429") or status.startswith("5")
    ]
    return len(unverified) if errors and int(errors.group(1)) == len(unverified) else 0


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
    parser.add_argument("--tolerate-unverified", action="store_true", help="Pass if only 403, 429 or 5xx links remain.")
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

    unverified = count_unverified_links(output)
    if args.tolerate_unverified and unverified:
        print(
            f"::warning::Link check passed although {unverified} link(s) answered 403, 429 or 5xx "
            "and were not verified."
        )
        return 0
    links = unresolved_links(output)
    if args.file_issue and links:
        run_url = "{GITHUB_SERVER_URL}/{GITHUB_REPOSITORY}/actions/runs/{GITHUB_RUN_ID}".format_map(os.environ)
        file_issue(links=links, run_url=run_url)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
