# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The Docker launcher asks for the files that the container needs."""

import runpy
from pathlib import Path
from unittest.mock import patch

import pytest

_LAUNCHER = Path(__file__).resolve().parents[3] / "docker" / "run_pyrit_docker.py"


@pytest.mark.parametrize(
    ("mode", "expected"), [("jupyter", ".pyrit_conf file not found"), ("gui", "Docker image 'pyrit:latest' not found")]
)
def test_only_jupyter_needs_the_configuration_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mode: str, expected: str
) -> None:
    """Notebooks load .env only when the file exists. The GUI container starts with its own configuration file."""
    (tmp_path / ".pyrit").mkdir()
    (tmp_path / ".pyrit" / ".env").touch()
    launcher = runpy.run_path(str(_LAUNCHER))

    with (
        patch.object(Path, "home", return_value=tmp_path),
        patch.dict(launcher["run_container"].__globals__, {"check_image_exists": lambda tag: False}),
        pytest.raises(SystemExit),
    ):
        launcher["run_container"](mode)

    assert expected in capsys.readouterr().out
