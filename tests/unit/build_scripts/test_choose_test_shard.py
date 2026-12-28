# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Contract tests for splitting the unit tests between the build_and_test jobs."""

import sys
from itertools import product
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from build_scripts.choose_test_shard import SHARD_COUNT, choose_shard, main, shard_files

REPO_ROOT = Path(__file__).resolve().parents[3]
ALL_SHARDS = set(range(SHARD_COUNT))


def _jobs(workflow: str) -> dict:
    text = (REPO_ROOT / ".github" / "workflows" / workflow).read_text(encoding="utf-8")
    return yaml.load(text, Loader=yaml.BaseLoader)["jobs"]


JOBS = _jobs("build_and_test.yml")
MATRIX = JOBS["main-job"]["strategy"]["matrix"]
OPERATING_SYSTEMS, PYTHONS, EXTRAS = MATRIX["os"], MATRIX["python"], MATRIX["package_extras"]


def _shards(*, os_names: list[str], pythons: list[str], extras: list[str], merge_queue: tuple[bool, ...]) -> set[int]:
    return {
        choose_shard(os_name=os_name, python_version=python, extras=extra, merge_queue=queued)
        for os_name, python, extra, queued in product(os_names, pythons, extras, merge_queue)
    }


def test_shards_split_every_test_file_without_overlap() -> None:
    files = [path for shard in ALL_SHARDS for path in shard_files(shard=shard, root=REPO_ROOT)]
    assert len(files) == len(set(files))
    assert {REPO_ROOT / path for path in files} == set((REPO_ROOT / "tests" / "unit").rglob("test_*.py"))


def test_adding_a_test_file_does_not_move_the_others(tmp_path: Path) -> None:
    folder = tmp_path / "tests" / "unit"
    folder.mkdir(parents=True)
    for index in range(20):
        (folder / f"test_{index}.py").touch()
    before = {shard: set(shard_files(shard=shard, root=tmp_path)) for shard in ALL_SHARDS}
    (folder / "test_0_new.py").touch()
    after = {shard: set(shard_files(shard=shard, root=tmp_path)) for shard in ALL_SHARDS}
    assert set().union(*after.values()) - set().union(*before.values()) == {"tests/unit/test_0_new.py"}
    assert all(before[shard] <= after[shard] for shard in ALL_SHARDS)


@pytest.mark.parametrize("merge_queue", [False, True])
def test_each_run_covers_every_python_and_every_os_with_each_extras(*, merge_queue: bool) -> None:
    for python in PYTHONS:
        shards = _shards(os_names=OPERATING_SYSTEMS, pythons=[python], extras=EXTRAS, merge_queue=(merge_queue,))
        assert shards == ALL_SHARDS
    for os_name, extra in product(OPERATING_SYSTEMS, EXTRAS):
        shards = _shards(os_names=[os_name], pythons=PYTHONS, extras=[extra], merge_queue=(merge_queue,))
        assert shards == ALL_SHARDS


def test_pr_and_merge_queue_together_cover_every_python_on_every_os_and_with_each_extras() -> None:
    for os_name, python in product(OPERATING_SYSTEMS, PYTHONS):
        shards = _shards(os_names=[os_name], pythons=[python], extras=EXTRAS, merge_queue=(False, True))
        assert shards == ALL_SHARDS
    # Tests of optional features skip without the extras, so each needs a dev_all job on every Python version.
    for extra, python in product(EXTRAS, PYTHONS):
        shards = _shards(os_names=OPERATING_SYSTEMS, pythons=[python], extras=[extra], merge_queue=(False, True))
        assert shards == ALL_SHARDS


def test_full_run_has_every_combination_and_macos() -> None:
    matrix = _jobs("unit_tests_full.yml")["unit-tests"]["strategy"]["matrix"]
    assert matrix == {"os": [*OPERATING_SYSTEMS, "macos-latest"], "python": PYTHONS, "package_extras": EXTRAS}


@pytest.mark.parametrize("merge_queue", [False, True])
def test_jobs_that_measure_coverage_run_every_shard(*, merge_queue: bool) -> None:
    assert JOBS["main-job"]["env"]["MEASURE_COVERAGE"] == (
        "${{ matrix.os == 'ubuntu-latest' && matrix.package_extras == 'dev_all' && matrix.python != '3.11' }}"
    )
    pythons = [python for python in PYTHONS if python != "3.11"]
    shards = _shards(os_names=["ubuntu-latest"], pythons=pythons, extras=["dev_all"], merge_queue=(merge_queue,))
    assert shards == ALL_SHARDS


def test_coverage_is_reported_on_the_newest_python_that_measures_it() -> None:
    setup = next(step for step in JOBS["coverage"]["steps"] if step.get("uses", "").startswith("actions/setup-python@"))
    assert setup["with"]["python-version"] == PYTHONS[-1]


def test_coverage_check_fails_instead_of_being_skipped() -> None:
    coverage = JOBS["coverage"]
    assert coverage["needs"] == "main-job"
    assert coverage["if"] == "always() && github.event_name != 'push'"
    assert coverage["steps"][0]["if"] == "needs.main-job.result != 'success'"
    assert "exit 1" in coverage["steps"][0]["run"]


def test_main_writes_a_pytest_argument_file(*, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    output = tmp_path / "shard.txt"
    args = ["--os", "windows-latest", "--python", "3.12", "--extras", "dev", "--event", "merge_group"]
    with patch.object(sys, "argv", ["choose_test_shard", *args, "--output", str(output)]):
        main()
    expected = choose_shard(os_name="windows-latest", python_version="3.12", extras="dev", merge_queue=True)
    assert output.read_text(encoding="utf-8").splitlines() == shard_files(shard=expected, root=REPO_ROOT)
