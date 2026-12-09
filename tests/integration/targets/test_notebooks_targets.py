# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os
import pathlib

import nbformat
import pytest
from integration.notebook_kernel import NOTEBOOK_KERNEL_ARGUMENTS
from nbconvert.preprocessors import ExecutePreprocessor

from pyrit.common import path

nb_directory_path = pathlib.Path(path.DOCS_CODE_PATH, "targets").resolve()

skipped_files = [
    "7_non_open_ai_chat_targets.ipynb",  # waiting on GPU quota to restore the AML deployment
    "8_non_llm_targets.ipynb",  # requires Azure Blob Storage data-plane credentials
    "10_1_playwright_target.ipynb",  # Playwright installation takes too long
    "10_2_playwright_target_copilot.ipynb",  # Playwright installation takes too long, plus requires M365 account
    "10_3_websocket_copilot_target.ipynb",  # WebSocket Copilot target requires manual pasting tokens
    "github_copilot_target.ipynb",  # requires GitHub Copilot SDK credentials and model access
    "hack_a_prompt_target.ipynb",  # requires a signed-in HackAPrompt session ID and cookies
]


@pytest.mark.parametrize(
    "file_name",
    [
        pytest.param(
            file,
            # Needs a Docker daemon and a pre-pulled image, like the program-execution scorer notebook.
            marks=pytest.mark.run_only_if_all_tests if file == "12_code_execution_tools.ipynb" else (),
        )
        for file in os.listdir(nb_directory_path)
        if file.endswith(".ipynb") and file not in skipped_files
    ],
)
def test_execute_notebooks(file_name):
    nb_path = pathlib.Path(nb_directory_path, file_name).resolve()
    with open(nb_path, encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    ep = ExecutePreprocessor(timeout=600, extra_arguments=NOTEBOOK_KERNEL_ARGUMENTS)

    # Execute notebook, test will throw exception if any cell fails
    ep.preprocess(nb, {"metadata": {"path": nb_path.parent}})
