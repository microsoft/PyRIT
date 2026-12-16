# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Guard that files PyRIT writes through the dev container's ~/.pyrit mount stay out of git.

Compose expands "~" from HOME. Where HOME is not set, as when GitHub Codespaces runs
Compose, it warns ("cannot expand '~', because the environment lacks HOME") and resolves
"~/.pyrit" relative to .devcontainer/, so the mounted folder sits inside the working tree.
"""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEVCONTAINER_COMPOSE = REPO_ROOT / ".devcontainer" / "docker-compose.yml"


def test_devcontainer_mounts_pyrit_folder_from_home() -> None:
    compose = yaml.safe_load(DEVCONTAINER_COMPOSE.read_text(encoding="utf-8"))
    assert "~/.pyrit:/home/vscode/.pyrit:cached" in compose["services"]["devcontainer"]["volumes"]


@pytest.mark.parametrize("name", [".env", ".pyrit_conf", "pyrit.db"])
def test_devcontainer_home_fallback_folder_is_git_ignored(name: str) -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is required to check .gitignore")
    path = f".devcontainer/~/.pyrit/{name}"
    result = subprocess.run(
        [git, "check-ignore", "--no-index", "--quiet", path], cwd=REPO_ROOT, capture_output=True, check=False
    )
    assert result.returncode == 0, f"{path} is not ignored by git"
