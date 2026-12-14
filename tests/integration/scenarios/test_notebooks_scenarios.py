# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os
import pathlib

import nbformat
import pytest
from integration.notebook_kernel import NOTEBOOK_KERNEL_ARGUMENTS
from nbconvert.preprocessors import ExecutePreprocessor

from pyrit.common import path

nb_directory_path = pathlib.Path(path.DOCS_CODE_PATH, "scenarios").resolve()

skipped_files: list[str] = []

# Default per-cell execution timeout (seconds) for scenario notebooks.
DEFAULT_CELL_TIMEOUT = 600

# Some scenario notebooks run many objectives across several attempts within a single
# cell and need a longer per-cell timeout than the default.
NOTEBOOK_CELL_TIMEOUTS = {
    "3_adaptive_scenarios.ipynb": 1800,
}


@pytest.mark.parametrize(
    "file_name",
    [file for file in os.listdir(nb_directory_path) if file.endswith(".ipynb") and file not in skipped_files],
)
def test_execute_notebooks(file_name):
    nb_path = pathlib.Path(nb_directory_path, file_name).resolve()
    with open(nb_path, encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    ep = ExecutePreprocessor(
        timeout=NOTEBOOK_CELL_TIMEOUTS.get(file_name, DEFAULT_CELL_TIMEOUT), extra_arguments=NOTEBOOK_KERNEL_ARGUMENTS
    )

    # Execute notebook, test will throw exception if any cell fails
    ep.preprocess(nb, {"metadata": {"path": nb_path.parent}})
