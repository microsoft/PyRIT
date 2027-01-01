# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import re
import shutil
import tomllib
from pathlib import Path

import pytest

from build_scripts.set_version import _LOCATIONS, REPOSITORY_ROOT, set_version


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Copy the real version files, so the test fails when one of them changes shape."""
    for name in _LOCATIONS:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPOSITORY_ROOT / name, tmp_path / name)
    return tmp_path


def _read(root: Path) -> dict[str, str]:
    return {name: (root / name).read_text(encoding="utf-8") for name in _LOCATIONS}


@pytest.mark.parametrize(
    ("version", "npm_version"),
    [("98.7.6", "98.7.6"), ("98.7.6.dev0", "98.7.6-dev.0")],
)
def test_set_version_changes_only_the_project_version(repository: Path, version: str, npm_version: str) -> None:
    before = _read(repository)

    set_version(version=version, root=repository)

    after = _read(repository)
    assert f'__version__ = "{version}"' in after["pyrit/_version.py"]
    assert tomllib.loads(after["pyproject.toml"])["project"]["version"] == version
    packages = tomllib.loads(after["uv.lock"])["package"]
    assert [package["version"] for package in packages if package["name"] == "pyrit"] == [version]
    assert json.loads(after["frontend/package.json"])["version"] == npm_version
    lock = json.loads(after["frontend/package-lock.json"])
    assert (lock["version"], lock["packages"][""]["version"]) == (npm_version, npm_version)

    for name, (_, expected) in _LOCATIONS.items():
        lines = zip(before[name].splitlines(), after[name].splitlines(), strict=True)
        assert sum(old != new for old, new in lines) == expected, name


@pytest.mark.parametrize("version", ["1.3", "v1.3.0", "1.3.0-dev.0", "1.3.0rc1", "01.3.0", ""])
def test_set_version_rejects_other_version_forms(repository: Path, version: str) -> None:
    before = _read(repository)

    with pytest.raises(ValueError, match="Invalid version"):
        set_version(version=version, root=repository)

    assert _read(repository) == before


def test_set_version_changes_nothing_when_a_file_does_not_match(repository: Path) -> None:
    lock = repository / "frontend/package-lock.json"
    lock.write_text(lock.read_text(encoding="utf-8").replace("pyrit-frontend", "renamed", 1), encoding="utf-8")
    before = _read(repository)

    with pytest.raises(ValueError, match=re.escape("frontend/package-lock.json: expected PyRIT's version 2 time(s)")):
        set_version(version="98.7.6", root=repository)

    assert _read(repository) == before


def test_readme_links_are_absolute() -> None:
    """PyPI shows the README, and relative links don't work there."""
    readme = (REPOSITORY_ROOT / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)\s]+)", readme) + re.findall(r'(?:src|href)="([^"]+)"', readme)

    assert links
    assert [link for link in links if not link.startswith(("https://", "http://", "mailto:", "#"))] == []
