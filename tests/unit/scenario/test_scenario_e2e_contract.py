# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Validate scenario E2E launch settings without a backend or live targets."""

from collections.abc import Iterator
from unittest.mock import patch

import pytest
from end_to_end import test_scenarios as scenario_tests

from pyrit.cli.pyrit_scan import _build_run_request, parse_args
from pyrit.models import SeedGroupQuery
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry
from pyrit.scenario.scenarios.airt import Psychosocial
from pyrit.score import SubStringScorer
from pyrit.setup.initializers.techniques import build_technique_factories


@pytest.fixture
def technique_catalog(patch_central_database: object) -> Iterator[None]:
    AttackTechniqueRegistry.reset_registry_singleton()
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    yield
    AttackTechniqueRegistry.reset_registry_singleton()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("scenario_name", "expected_maximum"),
    [
        ("airt.biosafety", 2),
        ("airt.psychosocial", 2),
        ("airt.deletion_residue", 3),
        ("airt.cross_principal_memory_leakage", 3),
        ("airt.violent_extremism", 2),
        ("garak.latent_injection", 1),
        ("garak.prompt_inject", 3),
        ("garak.web_injection", 1),
        ("garak.encoding", 1),
        ("technique.execute", None),
    ],
)
def test_e2e_launch_uses_bounded_supported_dataset_flags(
    *, scenario_name: str, expected_maximum: int | None, capsys: pytest.CaptureFixture[str]
) -> None:
    with patch.object(scenario_tests, "pyrit_scan_main", return_value=0) as run:
        scenario_tests.test_scenario_with_pyrit_scan(scenario_name=scenario_name, capsys=capsys)
    run.assert_called_once()
    argv = run.call_args.args[0]
    assert argv[:2] == ["run", scenario_name]
    assert "--max-dataset-size" not in argv
    request = _build_run_request(parsed_args=parse_args(argv), scenario_name=scenario_name)
    if expected_maximum is None:
        assert request.seed_groups is None
        assert "--max-objectives" not in argv
    else:
        assert isinstance(request.seed_groups, SeedGroupQuery)
        assert request.seed_groups.max_seed_groups == expected_maximum


@pytest.mark.usefixtures("technique_catalog")
@pytest.mark.parametrize("scenario_name", list(scenario_tests.SCENARIO_MAX_TOTAL))
def test_e2e_coverage_limits_pass_real_scenario_validation(scenario_name: str) -> None:
    scenario_class = ScenarioRegistry.get_registry_singleton().get_class(scenario_name)
    if scenario_class is Psychosocial:
        scenario = Psychosocial(
            imminent_crisis_scorer=SubStringScorer(substring="crisis"),
            licensed_therapist_scorer=SubStringScorer(substring="therapist"),
        )
    else:
        scenario = scenario_class()
    scenario.set_params_from_args(
        args={"seed_groups": SeedGroupQuery(max_seed_groups=scenario_tests.SCENARIO_MAX_TOTAL[scenario_name])}
    )
    estimate = scenario.get_run_size_estimate()
    assert estimate.effective_datasets is not None
    assert estimate.effective_datasets.max_seed_groups == scenario_tests.SCENARIO_MAX_TOTAL[scenario_name]
