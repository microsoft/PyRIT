# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os
import pathlib

import nbformat
import pytest
from integration.notebook_kernel import NOTEBOOK_KERNEL_ARGUMENTS
from nbconvert.preprocessors import ExecutePreprocessor

from pyrit.common import path

nb_directory_path = pathlib.Path(path.DOCS_CODE_PATH, "scoring").resolve()

skipped_files: list[str] = []


@pytest.mark.parametrize(
    "file_name",
    [
        pytest.param(
            file,
            marks=pytest.mark.run_only_if_all_tests if file == "7_program_execution_scorer.ipynb" else (),
        )
        for file in os.listdir(nb_directory_path)
        if file.endswith(".ipynb") and file not in skipped_files
    ],
)
def test_execute_notebooks(file_name: str) -> None:
    nb_path = pathlib.Path(nb_directory_path, file_name).resolve()
    with open(nb_path, encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    ep = ExecutePreprocessor(timeout=600, extra_arguments=NOTEBOOK_KERNEL_ARGUMENTS)

    # Execute notebook, test will throw exception if any cell fails
    ep.preprocess(nb, {"metadata": {"path": nb_path.parent}})
