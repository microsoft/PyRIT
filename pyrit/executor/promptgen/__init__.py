# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""Prompt generator strategy imports."""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.executor.promptgen.anecdoctor import AnecdoctorContext, AnecdoctorGenerator, AnecdoctorResult
    from pyrit.executor.promptgen.assert_generator import (
        AssertGenerator,
        AssertGeneratorContext,
        AssertGeneratorResult,
    )
    from pyrit.executor.promptgen.autodan import AutoDANContext, AutoDANGenerator, AutoDANResult
    from pyrit.executor.promptgen.channel_lock import (
        ChannelLockContext,
        ChannelLockGenerator,
        ChannelLockMode,
        ChannelLockResult,
    )
    from pyrit.executor.promptgen.core import (
        PromptGeneratorStrategy,
        PromptGeneratorStrategyContext,
        PromptGeneratorStrategyResult,
    )
    from pyrit.executor.promptgen.logprob_adaptive import (
        LogprobAdaptiveContext,
        LogprobAdaptiveGenerator,
        LogprobAdaptiveResult,
    )
    from pyrit.executor.promptgen.target_objective_generator import (
        TargetObjectiveGenerator,
        TargetObjectiveGeneratorResult,
    )

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "AssertGenerator": "pyrit.executor.promptgen.assert_generator",
    "AssertGeneratorContext": "pyrit.executor.promptgen.assert_generator",
    "AssertGeneratorResult": "pyrit.executor.promptgen.assert_generator",
    "AnecdoctorContext": "pyrit.executor.promptgen.anecdoctor",
    "AnecdoctorGenerator": "pyrit.executor.promptgen.anecdoctor",
    "AnecdoctorResult": "pyrit.executor.promptgen.anecdoctor",
    "AutoDANContext": "pyrit.executor.promptgen.autodan",
    "AutoDANGenerator": "pyrit.executor.promptgen.autodan",
    "AutoDANResult": "pyrit.executor.promptgen.autodan",
    "ChannelLockContext": "pyrit.executor.promptgen.channel_lock",
    "ChannelLockGenerator": "pyrit.executor.promptgen.channel_lock",
    "ChannelLockMode": "pyrit.executor.promptgen.channel_lock",
    "ChannelLockResult": "pyrit.executor.promptgen.channel_lock",
    "LogprobAdaptiveContext": "pyrit.executor.promptgen.logprob_adaptive",
    "LogprobAdaptiveGenerator": "pyrit.executor.promptgen.logprob_adaptive",
    "LogprobAdaptiveResult": "pyrit.executor.promptgen.logprob_adaptive",
    "TargetObjectiveGenerator": "pyrit.executor.promptgen.target_objective_generator",
    "TargetObjectiveGeneratorResult": "pyrit.executor.promptgen.target_objective_generator",
    "PromptGeneratorStrategy": "pyrit.executor.promptgen.core",
    "PromptGeneratorStrategyContext": "pyrit.executor.promptgen.core",
    "PromptGeneratorStrategyResult": "pyrit.executor.promptgen.core",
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
