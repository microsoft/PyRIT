# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Kernel settings for the integration tests that execute documentation notebooks."""

# A cell whose top-level ``await`` raises an ExceptionGroup, or an error raised while handling one,
# never gets a reply from the kernel, so the notebook test fails as a cell timeout and hides the
# real error. IPython prints such errors without calling ``_showtraceback``, and ipykernel only
# creates ``shell._last_traceback`` in ``_showtraceback`` and its synchronous ``run_cell``; awaiting
# cells use ``run_cell_async``, so building the error reply raises AttributeError. Every
# ipykernel (6.29.5-7.4.0) and IPython (8.39.0, 9.9.0-9.19.1) release checked behaves this way.
# One statement at kernel startup runs through ``run_cell`` and creates the attribute first.
NOTEBOOK_KERNEL_ARGUMENTS = ["--IPKernelApp.exec_lines=pass"]
