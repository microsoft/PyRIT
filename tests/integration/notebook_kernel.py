# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Kernel settings for the integration tests that execute documentation notebooks."""

from pathlib import Path

CONFIG_FILE = Path(__file__).parent / "pyrit_conf.yaml"

# A cell whose top-level ``await`` raises an ExceptionGroup, or an error raised while handling one,
# gets no reply from the kernel when every earlier cell also used top-level ``await``, as in
# notebooks that start with ``await initialize_pyrit_async(...)``. The notebook test then fails as
# a cell timeout and hides the real error. IPython prints such errors without calling
# ``_showtraceback``, and ipykernel only creates ``shell._last_traceback`` in ``_showtraceback``
# and its synchronous ``run_cell``; awaiting cells use ``run_cell_async``, so building the error
# reply raises AttributeError. Every ipykernel (6.29.5-7.4.0) and IPython (8.39.0, 9.9.0-9.19.1)
# release checked behaves this way. One statement at kernel startup runs through ``run_cell`` and
# creates the attribute before any cell runs.
#
# The same statement makes the notebooks read CONFIG_FILE instead of the developer's ~/.pyrit/.pyrit_conf.
# It defines no names, because a name defined here would hide a missing import in a notebook.
_USE_CONFIG_FILE = (
    "__import__('pyrit.setup.configuration_loader', fromlist=['_']).DEFAULT_CONFIG_PATH = "
    f"__import__('pathlib').Path({CONFIG_FILE.as_posix()!r})"
)
NOTEBOOK_KERNEL_ARGUMENTS = [f"--IPKernelApp.exec_lines={_USE_CONFIG_FILE}"]
