# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
List the quarter of the unit-test files that one build_and_test job runs.

The workflow has one job for each OS, Python version, and extras set. Each runs a quarter of the
files, rotated so that every file runs on:

- every Python version, and each OS with and without the optional extras, in every run;
- every Python version on each OS, and with and without the extras, between a PR's checks and its
  merge-queue run.

The rotation needs at least four consecutive Python versions. unit_tests_full.yml runs the whole
suite in every combination on main.
"""

import argparse
import hashlib
from pathlib import Path

SHARD_COUNT = 4


def choose_shard(*, os_name: str, python_version: str, extras: str, merge_queue: bool) -> int:
    """Get the job's shard, from 0."""
    minor = int(python_version.split(".")[1])
    offset = 2 * (os_name == "windows-latest") + (extras == "dev_all")
    # Reversing the offsets gives each Python version's jobs the shards that the PR checks left out.
    return (minor + (SHARD_COUNT - 1 - offset if merge_queue else offset)) % SHARD_COUNT


def shard_files(*, shard: int, root: Path) -> list[str]:
    """
    Get the shard's test files, relative to the repository root.

    A file's shard depends only on its path. New files need no registration, and adding one doesn't
    move the others to a different shard between a PR's checks and its merge-queue run.
    """
    paths = sorted(path.relative_to(root).as_posix() for path in (root / "tests" / "unit").rglob("test_*.py"))
    return [path for path in paths if _file_shard(path) == shard]


def _file_shard(path: str) -> int:
    return int(hashlib.md5(path.encode(), usedforsecurity=False).hexdigest(), 16) % SHARD_COUNT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--os", choices=["ubuntu-latest", "windows-latest"], required=True)
    parser.add_argument("--python", required=True, help="For example 3.12.")
    parser.add_argument("--extras", choices=["dev", "dev_all"], required=True)
    parser.add_argument(
        "--event",
        choices=["pull_request", "merge_group", "workflow_dispatch"],
        required=True,
        help="The GitHub event that started the run.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Where to write the file list, for pytest @file.")
    args = parser.parse_args()
    shard = choose_shard(
        os_name=args.os, python_version=args.python, extras=args.extras, merge_queue=args.event == "merge_group"
    )
    files = shard_files(shard=shard, root=Path())
    args.output.write_text("\n".join(files) + "\n", encoding="utf-8")
    print(f"Shard {shard + 1} of {SHARD_COUNT}: {len(files)} test files")


if __name__ == "__main__":
    main()
