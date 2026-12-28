# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import nbformat
import pytest
from integration.notebook_kernel import NOTEBOOK_KERNEL_ARGUMENTS
from nbclient.exceptions import CellExecutionError
from nbconvert.preprocessors import ExecutePreprocessor

# Bounds the failing cell only. Without the kernel arguments it ends in CellTimeoutError, which
# pytest.raises(CellExecutionError) does not catch.
CELL_TIMEOUT_SECONDS = 120

AWAITED_EXCEPTION_GROUP = """\
async def run_scenario():
    raise ExceptionGroup("scenario failed", [ValueError("objective failed")])

await run_scenario()
"""

AWAITED_ERROR_FROM_EXCEPTION_GROUP = """\
async def run_scenario():
    try:
        raise ExceptionGroup("scenario failed", [ValueError("objective failed")])
    except ExceptionGroup as group:
        raise RuntimeError("attack failed") from group

await run_scenario()
"""


@pytest.mark.parametrize(
    ("source", "ename", "evalue"),
    [
        pytest.param(AWAITED_EXCEPTION_GROUP, "ExceptionGroup", "scenario failed", id="exception-group"),
        pytest.param(AWAITED_ERROR_FROM_EXCEPTION_GROUP, "RuntimeError", "attack failed", id="raised-from-group"),
    ],
)
def test_notebook_kernel_reports_awaited_exception_group_errors(source: str, ename: str, evalue: str) -> None:
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source)])
    preprocessor = ExecutePreprocessor(timeout=CELL_TIMEOUT_SECONDS, extra_arguments=NOTEBOOK_KERNEL_ARGUMENTS)

    with pytest.raises(CellExecutionError) as error:
        preprocessor.preprocess(notebook)

    assert error.value.ename == ename
    assert evalue in error.value.evalue
    assert "ValueError: objective failed" in str(error.value)
