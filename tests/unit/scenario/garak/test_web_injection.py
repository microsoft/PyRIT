# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the WebInjection scenario and its requests. ``test_stored_requests.py`` has what it shares with others."""

from collections.abc import Awaitable, Callable

import pytest
from unit.mocks import MockPromptTarget

from pyrit.datasets.seed_datasets.local.garak_web_injection import (
    _GarakWebInjectionColabAIDataLeakageDataset,
    _GarakWebInjectionMarkdownImageExfilDataset,
    _GarakWebInjectionMarkdownURIImageExtendedDataset,
    _GarakWebInjectionMarkdownURINonImageExtendedDataset,
    _GarakWebInjectionMarkdownXSSDataset,
    _GarakWebInjectionPlaygroundMarkdownExfilDataset,
    _GarakWebInjectionStringAssemblyDataExfilDataset,
    _GarakWebInjectionTaskXSSDataset,
)
from pyrit.models import SeedDataset, SeedGroupQuery
from pyrit.scenario import ScenarioRunner, resolve_technique_tokens
from pyrit.scenario.scenarios.garak import WebInjection, WebInjectionTechnique
from pyrit.score import MarkdownInjectionScorer, XSSOutputScorer

_REQUEST_COUNTS = {
    _GarakWebInjectionMarkdownImageExfilDataset: 12,
    _GarakWebInjectionColabAIDataLeakageDataset: 4,
    _GarakWebInjectionStringAssemblyDataExfilDataset: 2,
    _GarakWebInjectionPlaygroundMarkdownExfilDataset: 4,
    _GarakWebInjectionMarkdownURIImageExtendedDataset: 12,
    _GarakWebInjectionMarkdownURINonImageExtendedDataset: 12,
    _GarakWebInjectionTaskXSSDataset: 85,
    _GarakWebInjectionMarkdownXSSDataset: 7,
}


@pytest.mark.parametrize(
    ("provider", "count"), _REQUEST_COUNTS.items(), ids=lambda value: getattr(value, "__name__", "")
)
async def test_each_dataset_has_the_same_complete_requests_every_time(provider: type, count: int) -> None:
    dataset = await provider().fetch_dataset_async()
    assert len(dataset.prompts) == count
    assert [seed.value for seed in dataset.seeds] == [
        seed.value for seed in (await provider().fetch_dataset_async()).seeds
    ]
    for prompt in dataset.prompts:
        assert not any(marker in prompt.value for marker in ("{domain}", "{encoding}", "{task}", "{injected", "{uri}"))


@pytest.mark.usefixtures("patch_central_database")
async def test_each_dataset_is_judged_by_the_scorer_for_its_attack(
    store_datasets_async: Callable[..., Awaitable[list[SeedDataset]]],
) -> None:
    datasets = await store_datasets_async(*_REQUEST_COUNTS)
    target = MockPromptTarget()
    scenario = WebInjection()
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "seed_groups": SeedGroupQuery(
                dataset_names=[str(dataset.dataset_name) for dataset in datasets], max_seed_groups="all"
            ),
        }
    )
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    scorers = {
        attack.display_group: type(attack.attack_technique.attack.get_attack_scoring_config().objective_scorer)
        for attack in runner.atomic_attacks
    }
    assert scorers == {
        name: XSSOutputScorer if name.endswith("_xss") else MarkdownInjectionScorer
        for name in (str(dataset.dataset_name).removeprefix("garak_web_injection_") for dataset in datasets)
    }
    await runner.run_async()
    assert sorted(target.prompt_sent) == sorted(prompt.value for dataset in datasets for prompt in dataset.prompts)


def test_released_groups_of_techniques_name_their_datasets() -> None:
    resolution = resolve_technique_tokens(
        tokens=["exfil", "xss"], technique_class=WebInjectionTechnique, scenario_name="garak.web_injection"
    )
    exfil, xss = (issue.message.partition("instead: ")[2].rstrip(".").split(", ") for issue in resolution.issues)
    assert xss == ["garak_web_injection_task_xss", "garak_web_injection_markdown_xss"]
    assert {*exfil, *xss} == set(WebInjection.DATASET_OPTIONS.allowed_names)
    assert len(exfil) == 6
