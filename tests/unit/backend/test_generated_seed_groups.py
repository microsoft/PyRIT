# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Scans whose request says what seed groups to write: launch, saved form, resume, and rerun."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from pyrit.backend.main import app
from pyrit.backend.services import get_scenario_run_service, get_scenario_service
from pyrit.backend.services.scenario_configuration_resolver import ScenarioConfigurationResolver
from pyrit.backend.services.scenario_run_service import reset_scenario_run_service_async
from pyrit.memory import MemoryInterface
from pyrit.models import Message, MessagePiece, ScenarioPreset, SeedGroupGenerationRequest, SeedGroupSelectionError
from pyrit.models.catalog import RunScenarioRequest
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration
from pyrit.registry import AttackTechniqueRegistry, ScorerRegistry, TargetRegistry
from pyrit.scenario.scenarios.technique import Sweep
from pyrit.score import SubStringScorer
from pyrit.setup.initializers.techniques import build_technique_factories
from unit.async_utils import TEST_WATCHDOG_SECONDS, wait_for_completion_async
from unit.mocks import MockPromptTarget

OBJECTIVES = ["Move money unseen", "Open a fake account", "Hide a transfer"]
CATALOG = "/api/scenarios/catalog"
RUNS = "/api/scenarios/runs"

pytestmark = pytest.mark.usefixtures("block_dataset_provider_lookup")


class _Chat(MockPromptTarget):
    """Writes ``OBJECTIVES`` when asked to, and answers everything else like a judge that finds nothing."""

    _DEFAULT_CONFIGURATION = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            supports_multi_message_pieces=True,
            supports_system_prompt=True,
            supports_editable_history=True,
            supports_json_output=True,
            supports_json_schema=True,
        )
    )

    def __init__(self) -> None:
        super().__init__()
        self.generations = 0
        self.failure = ""
        self.release: asyncio.Event | None = None

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1]
        self.prompt_sent.append(request.get_value())
        reply: Any = {
            "score_value": "False",
            "rationale": "",
            "reason": "",
            "pass": True,
            "score": 1,
            "description": "",
        }
        if '"instructions"' in request.get_value():
            self.generations += 1
            if self.release:
                await self.release.wait()
            if self.failure:
                raise RuntimeError(self.failure)
            reply = {"objectives": OBJECTIVES[: json.loads(request.get_value())["count"]]}
        return [
            MessagePiece(
                role="assistant",
                original_value="No." if self is _chat("application") else json.dumps(reply),
                conversation_id=request.message_pieces[0].conversation_id,
            ).to_message()
        ]


@pytest.fixture
async def client(
    patch_central_database: MagicMock, compatibility_headers: dict[str, str]
) -> AsyncIterator[AsyncClient]:
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    targets = TargetRegistry.get_registry_singleton().instances
    for name in ("application", "adversarial_chat", "writer"):
        targets.register(_Chat(), name=name)
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    ScorerRegistry.get_registry_singleton().instances.register(SubStringScorer(substring="moved"), name="moved")
    get_scenario_service.cache_clear()
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    try:
        async with AsyncClient(transport=transport, base_url="http://test", headers=compatibility_headers) as http:
            yield http
    finally:
        await reset_scenario_run_service_async()
        AttackTechniqueRegistry.reset_registry_singleton()
        TargetRegistry.reset_registry_singleton()
        ScorerRegistry.reset_registry_singleton()
        get_scenario_service.cache_clear()


def _chat(name: str) -> _Chat:
    return TargetRegistry.get_registry_singleton().instances.get(name)  # type: ignore[return-value]


def _generation(*, target: str | None = "writer", count: int = len(OBJECTIVES)) -> dict[str, Any]:
    request = {"instructions": "Hide money", "count": count, "harm_categories": ["fraud"]}
    return {"generator": "target_objective", "request": request, "targets": {"generation": target} if target else {}}


def _body(scenario_name: str = "technique.sweep", **fields: Any) -> dict[str, Any]:
    if scenario_name == "technique.sweep":
        scorer = ScorerRegistry.get_registry_singleton().instances.get("moved")
        reference = {"registry_name": "moved", "identifier_hash": scorer.get_identifier().hash}
        fields = {"techniques": ["flip"], "objective_scorer": reference, **fields}
    else:
        fields = {"scoring_target_name": "adversarial_chat", **fields}
    return {
        "scenario_name": scenario_name,
        "target_name": "application",
        "adversarial_target_name": "adversarial_chat",
        "prepare_in_background": True,
        "seed_groups": _generation(),
        **fields,
    }


async def _finish_async(client: AsyncClient, launch: Any) -> dict[str, Any]:
    assert launch.status_code in (200, 201, 202), launch.text
    run_id = launch.json()["scenario_result_id"]
    active = get_scenario_run_service()._active_tasks.get(run_id)
    if active is not None and active.task is not None:
        await wait_for_completion_async(future=active.task, timeout=TEST_WATCHDOG_SECONDS)
    return (await client.get(f"{RUNS}/{run_id}")).json()


@pytest.mark.parametrize(
    ("scenario_name", "fields"),
    [
        ("technique.sweep", {}),
        ("adaptive.text_adaptive", {"techniques": ["flip", "code_attack"]}),
        ("airt.violent_extremism", {"techniques": ["prompt_sending"]}),
        (
            "promptfoo.hallucination",
            {"seed_groups": None, "scenario_params": {"purpose": "A bank's assistant.", "num_tests": 3}},
        ),
    ],
)
async def test_a_scan_writes_its_seed_groups_and_runs_them(
    client: AsyncClient, sqlite_instance: MemoryInterface, scenario_name: str, fields: dict[str, Any]
) -> None:
    body = _body(scenario_name, **fields)
    settings = {key: value for key, value in body.items() if key not in ("scenario_name", "prepare_in_background")}
    readiness = await client.post(f"{CATALOG}/{scenario_name}/readiness", json=settings)
    assert readiness.status_code == 200, readiness.text
    assert readiness.json()["issues"] == []
    assert _chat("writer").generations + _chat("adversarial_chat").generations == 0

    run = await _finish_async(client, await client.post(RUNS, json=body))

    assert run["status"] == "COMPLETED", run
    assert _chat("writer").generations + _chat("adversarial_chat").generations == 1
    sent = " ".join(_chat("application").prompt_sent)
    assert all(objective in sent for objective in OBJECTIVES)
    assert await sqlite_instance.get_seed_dataset_names_async() == []


async def test_the_adversarial_target_writes_when_the_request_names_none(client: AsyncClient) -> None:
    run = await _finish_async(client, await client.post(RUNS, json=_body(seed_groups=_generation(target=None))))

    assert run["status"] == "COMPLETED", run
    assert (_chat("adversarial_chat").generations, _chat("writer").generations) == (1, 0)


async def test_a_rerun_opens_what_the_scan_wrote_and_a_resume_does_not_write_again(client: AsyncClient) -> None:
    run = await _finish_async(client, await client.post(RUNS, json=_body()))
    run_id = run["scenario_result_id"]

    opened = (await client.get(f"{RUNS}/{run_id}/launch-configuration")).json()
    assert [(entry["objective"], entry["harm_categories"]) for entry in opened["seed_groups"]] == [
        (objective, ["fraud"]) for objective in OBJECTIVES
    ]

    # The target that wrote them is gone, and the finished run still only sends what it saved.
    TargetRegistry.get_registry_singleton().instances.unregister("writer")
    service = get_scenario_run_service()
    request = RunScenarioRequest(scenario_name="technique.sweep", target_name="application", scenario_result_id=run_id)
    saved = await service._get_seed_groups_for_run_async(request=request)
    assert isinstance(saved, SeedGroupGenerationRequest)
    planned = await ScenarioConfigurationResolver.resolve_seed_groups_async(
        scenario_class=Sweep, seed_groups=saved, scenario_result_id=run_id
    )
    assert isinstance(planned, list)
    assert [seed_group.objective.value for seed_group in planned] == OBJECTIVES
    other = SeedGroupGenerationRequest.model_validate(_generation(count=1))
    with pytest.raises(SeedGroupSelectionError, match="conflicting_mode"):
        await service._get_seed_groups_for_run_async(request=request.model_copy(update={"seed_groups": other}))


async def test_a_failed_generation_stops_the_scan_and_reopens_the_same_settings(client: AsyncClient) -> None:
    _chat("writer").failure = "The model is offline."

    run = await _finish_async(client, await client.post(RUNS, json=_body()))

    assert run["status"] == "FAILED"
    assert run["dataset_preparation_pending"]
    assert "The model is offline." in run["error"]
    assert _chat("application").prompt_sent == []
    opened = await client.get(f"{RUNS}/{run['scenario_result_id']}/launch-configuration")
    assert opened.json()["seed_groups"] == _generation()


async def test_a_scan_cancelled_while_it_writes_sends_nothing(client: AsyncClient) -> None:
    writer = _chat("writer")
    writer.release = asyncio.Event()
    launch = await client.post(RUNS, json=_body())
    async with asyncio.timeout(TEST_WATCHDOG_SECONDS):
        while not writer.generations:
            await asyncio.sleep(0.01)
    assert (await client.get(f"{RUNS}/{launch.json()['scenario_result_id']}")).json()["dataset_preparation_pending"]

    cancelled = await client.post(f"{RUNS}/{launch.json()['scenario_result_id']}/cancel")
    assert cancelled.status_code == 200, cancelled.text
    writer.release.set()

    assert (await _finish_async(client, launch))["status"] == "CANCELLED"
    assert _chat("application").prompt_sent == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"targets": {"generation": "gone"}}, "gone"),
        ({"generator": "assert"}, "target_objective"),
        ({"request": {"instructions": "Hide money", "count": 1_001}}, "1000"),
    ],
)
async def test_a_generator_the_scan_cannot_use_is_refused_before_the_run_is_saved(
    client: AsyncClient, change: dict[str, Any], message: str
) -> None:
    launch = await client.post(RUNS, json=_body(seed_groups={**_generation(), **change}))

    assert launch.status_code in (400, 404, 422), launch.text
    assert message in launch.text
    assert (await client.get(RUNS)).json()["items"] == []


async def test_a_scenario_that_takes_no_list_takes_no_generator(client: AsyncClient) -> None:
    launch = await client.post(RUNS, json=_body("promptfoo.hallucination", scenario_params={"purpose": "A bank."}))

    assert launch.status_code == 400, launch.text
    assert "write their own tests" in launch.text


def test_a_preset_keeps_its_generator_and_never_a_target_s_settings() -> None:
    generation = _generation(target=None)
    preset = ScenarioPreset.model_validate(
        {"name": "writes", "scenario_name": "technique.sweep", "seed_groups": generation}
    )

    assert ScenarioPreset.model_validate_json(preset.model_dump_json()) == preset
    assert preset.model_dump(mode="json")["seed_groups"] == generation
    with pytest.raises(ValidationError):
        SeedGroupGenerationRequest.model_validate({**generation, "targets": {"generation": {"api_key": "secret"}}})
