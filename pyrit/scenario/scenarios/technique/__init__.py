# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""Run one catalog technique toward a free-text objective, or sweep techniques across supplied objectives."""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

DISPLAY_NAME = "Technique"

if TYPE_CHECKING:
    from pyrit.scenario.scenarios._dynamic_techniques import ExecuteTechnique, SweepTechnique
    from pyrit.scenario.scenarios.technique.execute import Execute
    from pyrit.scenario.scenarios.technique.sweep import Sweep

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "Execute": "pyrit.scenario.scenarios.technique.execute",
    "ExecuteTechnique": "pyrit.scenario.scenarios._dynamic_techniques",
    "Sweep": "pyrit.scenario.scenarios.technique.sweep",
    "SweepTechnique": "pyrit.scenario.scenarios._dynamic_techniques",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    if _LAZY_EXPORTS.get(name) == "pyrit.scenario.scenarios._dynamic_techniques":
        from pyrit.scenario.scenarios import _dynamic_techniques

        return getattr(_dynamic_techniques, name)
    return resolve_lazy_export(name=name, module_name=__name__, module_globals=globals(), exports=_LAZY_EXPORTS)


def __dir__() -> list[str]:
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
