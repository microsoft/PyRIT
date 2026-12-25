# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""A scenario written for an earlier PyRIT version says what to change, instead of running without its overrides."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from pyrit.models import SeedGroupQuery
from pyrit.scenario import Scenario, ScenarioContext, ScenarioTechnique
from pyrit.scenario.core.scenario_compatibility import _MOVED_TO_RUNNER, _REPLACED_MEMBERS

if TYPE_CHECKING:
    from pyrit.scenario import AtomicAttack


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    Direct = ("direct", {"default"})

    @classmethod
    def default(cls) -> _Technique:
        return cls.DEFAULT


class _Current(Scenario):
    """What a scenario needs now. The tests add what an earlier version had."""

    def __init__(self, **scenario: Any) -> None:
        super().__init__(version=1, technique_class=_Technique, objective_scorer=None, **scenario)

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery(dataset_names=["harmbench"], max_seed_groups=4)

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return []


@pytest.mark.parametrize("name", sorted(_REPLACED_MEMBERS))
def test_an_override_that_was_replaced_names_its_replacement(name: str) -> None:
    with pytest.raises(TypeError, match=rf"_Old\.{name} is no longer used\. Write .+ instead\.") as raised:
        type("_Old", (_Current,), {name: None})
    assert _REPLACED_MEMBERS[name] in str(raised.value)


@pytest.mark.parametrize("name", sorted(_MOVED_TO_RUNNER))
def test_an_override_of_how_a_scenario_runs_is_refused(name: str) -> None:
    with pytest.raises(TypeError, match=rf"_Old\.{name} is no longer used: ScenarioRunner runs every scenario"):
        type("_Old", (_Current,), {name: None})


def test_a_required_objective_check_is_not_lost_silently() -> None:
    with pytest.raises(TypeError, match="every_dataset or seed_group_types"):

        class _Old(_Current):
            def _get_required_objective_keys(self) -> set[str]:
                return {"kept", "deleted"}


def test_a_scenario_without_default_seed_groups_says_what_to_define(sqlite_instance) -> None:
    # A scenario written for PyRIT 1.2 passed its default to the constructor instead.
    class _Old(Scenario):
        def __init__(self) -> None:
            super().__init__(
                version=1, technique_class=_Technique, objective_scorer=None, default_dataset_config=object()
            )

        async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
            return []

    with pytest.raises(TypeError, match=r"_Old has no default seed groups\. Define get_default_seed_groups\(\)"):
        _Old()


def test_default_dataset_config_says_what_to_define(sqlite_instance) -> None:
    with pytest.raises(TypeError, match=r"_Current passes default_dataset_config\. Define get_default_seed_groups\(\)"):
        _Current(default_dataset_config=object())


def test_a_current_scenario_is_accepted(sqlite_instance) -> None:
    assert _Current().get_default_dataset_settings().dataset_names == ["harmbench"]
