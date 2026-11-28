# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

import pyrit._code_execution as code_execution
from pyrit._code_execution import DockerExecutionClient, ExecutionClient, ExecutionInfrastructureError


@pytest.mark.parametrize(
    ("old_name", "new_class"),
    [
        ("SandboxClient", ExecutionClient),
        ("SandboxExecutionError", ExecutionInfrastructureError),
        ("DockerSandboxClient", DockerExecutionClient),
    ],
)
def test_renamed_exports_still_resolve_with_a_deprecation_warning(old_name: str, new_class: type) -> None:
    with pytest.warns(DeprecationWarning, match=f"pyrit._code_execution.{new_class.__name__}"):
        resolved = getattr(code_execution, old_name)

    assert resolved is new_class


def test_renamed_exports_are_not_advertised() -> None:
    assert not {"SandboxClient", "SandboxExecutionError", "DockerSandboxClient"} & set(dir(code_execution))
