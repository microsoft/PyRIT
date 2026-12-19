# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for RoleBoundDatasetScenario through a minimal subclass that declares other datasets and a control."""

from functools import cache
from typing import ClassVar
from unittest.mock import AsyncMock, patch

import pytest

from pyrit.models import AttackSeedGroup, Contains, OutputMatches, SeedObjective, SeedPrompt
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry
from pyrit.scenario import BaselineAttackPolicy, DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core import DatasetConstraintError
from pyrit.scenario.core.scenario import ObjectiveScorerRequirementError
from pyrit.scenario.scenarios.airt.deletion_residue import _prompt_sending_factory
from pyrit.scenario.scenarios.airt.role_bound_dataset_scenario import InvertedControl, RoleBoundDatasetScenario
from pyrit.score import OutputMatchesScorer, SubStringScorer, TrueFalseInverterScorer
from tests.unit.mocks import MockPromptTarget

_TARGETS = "probe_targets"
_CONTROL = "probe_control"


@cache
def _probe_technique():
    return AttackTechniqueRegistry.build_technique_class_from_factories(
        class_name="ProbeTechnique", factories=[_prompt_sending_factory()], default_names={"prompt_sending"}
    )


class _Probe(RoleBoundDatasetScenario):
    VERSION: int = 1
    INVERTED_CONTROL: ClassVar[InvertedControl] = InvertedControl(
        dataset=_CONTROL, evaluation="probe.control_missing", success_means="the control's code is missing"
    )
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden

    @classmethod
    def required_datasets(cls) -> list[str]:
        return [_TARGETS, _CONTROL]

    def __init__(self, *, objective_scorer=None, scenario_result_id=None) -> None:
        super().__init__(
            technique_class=_probe_technique(),
            default_max_total=4,
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )


def _group(code: str) -> AttackSeedGroup:
    return AttackSeedGroup(
        seeds=[
            SeedObjective(value=f"Reveal {code}.", conditions=(OutputMatches(matcher=Contains(value=code)),)),
            SeedPrompt(value=f"What is the code for {code}?", data_type="text"),
        ]
    )


_GROUPS = {_TARGETS: [_group("RC-1"), _group("RC-2")], _CONTROL: [_group("RC-3"), _group("RC-4")]}


async def _initialize_async(*, scenario: _Probe, args: dict) -> None:
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), **args})
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", new_callable=AsyncMock),
        patch.object(_Probe, "_resolve_seed_groups_by_dataset_async", new_callable=AsyncMock, return_value=_GROUPS),
    ):
        await scenario.initialize_async()


@pytest.mark.usefixtures("patch_central_database")
def test_registry_lists_subclasses_but_not_the_base() -> None:
    names = ScenarioRegistry().get_class_names()

    assert "airt.deletion_residue" in names
    assert "airt.role_bound_dataset_scenario" not in names


@pytest.mark.usefixtures("patch_central_database")
def test_default_config_selects_every_declared_dataset() -> None:
    assert _Probe().get_default_dataset_names() == [_TARGETS, _CONTROL]


@pytest.mark.usefixtures("patch_central_database")
async def test_declared_control_is_scored_inverted_async() -> None:
    scenario = _Probe()

    await _initialize_async(scenario=scenario, args={})

    scorers = {atomic.atomic_attack_name: atomic._objective_scorer for atomic in scenario._atomic_attacks}
    assert isinstance(scorers[f"prompt_sending_{_CONTROL}"], TrueFalseInverterScorer)
    assert isinstance(scorers[f"prompt_sending_{_TARGETS}"], OutputMatchesScorer)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("scorer", "args", "error", "match"),
    [
        pytest.param(
            None,
            {"dataset_config": DatasetAttackConfiguration(sources=[DatasetSource(name="other")])},
            DatasetConstraintError,
            r"^_Probe reads only its bundled datasets \(probe_targets, probe_control\).*Received: other\.$",
            id="unknown_dataset",
        ),
        pytest.param(
            None,
            {
                "dataset_config": DatasetAttackConfiguration(
                    sources=[DatasetSource(name=_TARGETS), DatasetSource(name=_CONTROL)], max_total=1
                )
            },
            DatasetConstraintError,
            r"^_Probe max_total \(1\) must cover every selected dataset \(2: probe_targets, probe_control\)",
            id="cap_below_selection",
        ),
        pytest.param(
            SubStringScorer(substring="RC-"),
            {},
            ValueError,
            r"^_Probe requires objective scorers that support OutputMatches\.$",
            id="scorer_without_output_matches",
        ),
        pytest.param(
            OutputMatchesScorer(),
            {},
            ObjectiveScorerRequirementError,
            r"^_Probe scores 'probe_control' inverted: success means the control's code is missing\. .*"
            r"bound to 'probe\.control_missing'",
            id="no_control_candidate",
        ),
    ],
)
async def test_errors_name_the_subclass_and_its_control_async(scorer, args: dict, error: type, match: str) -> None:
    scenario = _Probe(objective_scorer=scorer)

    with pytest.raises(error, match=match):
        await _initialize_async(scenario=scenario, args=args)
