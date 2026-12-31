# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Every attack needs an objective target from its caller."""

import inspect
from typing import Any
from unittest.mock import MagicMock

import pytest

import pyrit.executor.attack as attack_package
from pyrit.executor.attack import AttackStrategy

ATTACK_CLASSES = [
    value
    for value in (getattr(attack_package, name) for name in attack_package.__all__)
    if inspect.isclass(value) and issubclass(value, AttackStrategy) and not inspect.isabstract(value)
]


def _other_required_arguments(attack_class: type[AttackStrategy]) -> dict[str, Any]:
    return {
        name: MagicMock()
        for name, parameter in inspect.signature(attack_class.__init__).parameters.items()
        if name not in ("self", "objective_target") and parameter.default is inspect.Parameter.empty
    }


@pytest.mark.parametrize("attack_class", ATTACK_CLASSES)
def test_leaving_out_the_objective_target_raises_type_error(attack_class: type[AttackStrategy]) -> None:
    with pytest.raises(TypeError, match="missing 1 required keyword-only argument: 'objective_target'"):
        attack_class(**_other_required_arguments(attack_class))


@pytest.mark.parametrize("attack_class", ATTACK_CLASSES)
def test_none_is_rejected_as_the_objective_target(
    attack_class: type[AttackStrategy], patch_central_database: object
) -> None:
    with pytest.raises(ValueError, match=f"objective_target is required for {attack_class.__name__}"):
        attack_class(objective_target=None, **_other_required_arguments(attack_class))
