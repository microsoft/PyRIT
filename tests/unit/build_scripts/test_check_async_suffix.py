# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path

import pytest

from build_scripts import check_async_suffix


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(check_async_suffix, "_REPO_ROOT", tmp_path)
    (tmp_path / "pyrit").mkdir()
    (tmp_path / "pyrit" / "good.py").write_text("async def run_async(): ...\n", encoding="utf-8")
    (tmp_path / "pyrit" / "bad.py").write_text("async def run(): ...\n", encoding="utf-8")
    return tmp_path


def test_main_checks_the_whole_package_without_arguments(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert check_async_suffix.main([]) == 1
    assert "pyrit/bad.py:1: async def run(...)" in capsys.readouterr().out


def test_main_checks_only_the_given_files(repo: Path) -> None:
    assert check_async_suffix.main(["pyrit/good.py"]) == 0
    assert check_async_suffix.main(["pyrit/good.py", "pyrit/bad.py"]) == 1


def test_main_honours_exemptions(repo: Path) -> None:
    (repo / "pyrit" / "bad.py").write_text(
        "async def run(  # pyrit-async-suffix-exempt\n    *, a: int\n): ...\nasync def lifespan(): ...\n",
        encoding="utf-8",
    )
    assert check_async_suffix.main(["pyrit/bad.py"]) == 0
