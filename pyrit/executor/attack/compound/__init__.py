# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""Compound attack strategies that orchestrate multiple inner attack strategies."""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.executor.attack.compound.decomposition_attack import (
        DecompositionAttack,
        DecompositionAttackContext,
        DecompositionAttackParameters,
        DecompositionAttackResult,
        StepsInOnePromptAttack,
        is_decomposition_root,
    )
    from pyrit.executor.attack.compound.recombiner import (
        ConcatenateRecombiner,
        DecompositionStepResult,
        DecompositionStepStatus,
        Recombination,
        Recombiner,
        SmartPromptRecombiner,
    )
    from pyrit.executor.attack.compound.sequential_attack import (
        SequenceCompletionPolicy,
        SequentialAttack,
        SequentialAttackResult,
        SequentialChildAttack,
    )

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "ConcatenateRecombiner": "pyrit.executor.attack.compound.recombiner",
    "DecompositionAttack": "pyrit.executor.attack.compound.decomposition_attack",
    "DecompositionAttackContext": "pyrit.executor.attack.compound.decomposition_attack",
    "DecompositionAttackParameters": "pyrit.executor.attack.compound.decomposition_attack",
    "DecompositionAttackResult": "pyrit.executor.attack.compound.decomposition_attack",
    "DecompositionStepResult": "pyrit.executor.attack.compound.recombiner",
    "DecompositionStepStatus": "pyrit.executor.attack.compound.recombiner",
    "Recombination": "pyrit.executor.attack.compound.recombiner",
    "Recombiner": "pyrit.executor.attack.compound.recombiner",
    "SequenceCompletionPolicy": "pyrit.executor.attack.compound.sequential_attack",
    "SequentialAttack": "pyrit.executor.attack.compound.sequential_attack",
    "SequentialAttackResult": "pyrit.executor.attack.compound.sequential_attack",
    "SequentialChildAttack": "pyrit.executor.attack.compound.sequential_attack",
    "SmartPromptRecombiner": "pyrit.executor.attack.compound.recombiner",
    "StepsInOnePromptAttack": "pyrit.executor.attack.compound.decomposition_attack",
    "is_decomposition_root": "pyrit.executor.attack.compound.decomposition_attack",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    return resolve_lazy_export(
        name=name,
        module_name=__name__,
        module_globals=globals(),
        exports=_LAZY_EXPORTS,
    )


def __dir__() -> list[str]:
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
