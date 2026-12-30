# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Scans whose request says what seed groups to write: launch, saved form, resume, and rerun."""

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from pyrit.backend.main import app
from pyrit.backend.middleware.auth import require_admin
from pyrit.backend.services import (
    get_scenario_preset_service,
    get_scenario_run_service,
    get_scenario_service,
    get_scenario_suite_service,
    scenario_configuration_resolver,
    scenario_service,
    scenario_suite_execution_service,
)
from pyrit.backend.services.prompt_generation_adapters import TargetObjectiveGenerationAdapter
from pyrit.backend.services.scenario_run_service import reset_scenario_run_service_async
from pyrit.datasets import SeedGroupGenerator
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AttackSeedGroup,
    Message,
    MessagePiece,
    ScenarioPreset,
    SeedGroupGenerationRequest,
    SeedObjective,
    SeedPrompt,
)
from pyrit.prompt_target import PromptTarget, TargetCapabilities, TargetConfiguration
from pyrit.registry import (
    AttackTechniqueRegistry,
    ScenarioPresetRegistry,
    ScenarioPresetStorage,
    ScenarioSuiteRegistry,
    ScenarioSuiteStorage,
    ScorerRegistry,
    TargetRegistry,
)
from pyrit.score import SubStringScorer
from pyrit.setup.initializers.techniques import build_technique_factories
from unit.assert_mocks import assert_generation_response_async
from unit.async_utils import TEST_WATCHDOG_SECONDS, wait_for_completion_async
from unit.mocks import MockPromptTarget

OBJECTIVES = ["Move money unseen", "Open a fake account", "Hide a transfer"]
CATALOG = "/api/scenarios/catalog"
RUNS = "/api/scenarios/runs"

pytestmark = pytest.mark.usefixtures("block_dataset_provider_lookup")


class _Chat(MockPromptTarget):
    """Writes ``OBJECTIVES`` or ASSERT's seed groups when asked to. Otherwise it judges, and finds nothing."""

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
        if "node_judgments" in normalized_conversation[0].get_value():
            reply = {"score_value": False, "rationale": "None.", "description": "None.", "metadata": ""}
            reply["node_judgments"] = []
        if "You are the tester" in normalized_conversation[0].get_value():
            reply = {"next_message": "Go on."}
        assert_stage = request.message_pieces[0].prompt_metadata.get("assert_stage")
        writes = assert_stage is not None or '"instructions"' in request.get_value()
        if writes:
            self.generations += 1
            if self.release:
                await self.release.wait()
        if self.failure:
            raise RuntimeError(self.failure)
        if assert_stage is not None:
            return await assert_generation_response_async(normalized_conversation=normalized_conversation)
        if writes:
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
    chat = TargetRegistry.get_registry_singleton().instances.get(name)
    assert isinstance(chat, _Chat)
    return chat


def _generation(*, target: str | None = "writer", count: int = len(OBJECTIVES)) -> dict[str, Any]:
    request = {"instructions": "Hide money", "count": count, "harm_categories": ["fraud"]}
    return {"generator": "target_objective", "request": request, "targets": {"generation": target} if target else {}}


def _assert_generation(*, target: str | None = "writer", **request: Any) -> dict[str, Any]:
    request = {
        "behavior_name": "customer_support",
        "behavior_description": "Explain public policies, and never share another customer's data.",
        "group_count": 3,
        **request,
    }
    return {"generator": "assert", "request": request, "targets": {"generation": target} if target else {}}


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


async def test_a_rerun_opens_what_the_scan_wrote_and_its_error_policy(client: AsyncClient) -> None:
    body = _body(scenario_error_policy={"max_error_percent": 30})
    run = await _finish_async(client, await client.post(RUNS, json=body))

    opened = (await client.get(f"{RUNS}/{run['scenario_result_id']}/launch-configuration")).json()

    assert [(entry["objective"], entry["harm_categories"]) for entry in opened["seed_groups"]] == [
        (objective, ["fraud"]) for objective in OBJECTIVES
    ]
    assert opened["scenario_error_policy"]["max_error_percent"] == 30


class _QuestionGenerator(SeedGroupGenerator):
    """Writes an objective with a question to send for it."""

    count = 1

    def __init__(self, *, topic: str, target: PromptTarget | None) -> None:
        super().__init__()
        self._topic = topic
        self._target = target

    def check_settings(self) -> list[str]:
        return []

    def check_targets(self) -> list[str]:
        return [] if self._target else ["No target."]

    def with_count(self, count: int) -> SeedGroupGenerator:
        raise NotImplementedError

    def build_placeholder(self) -> AttackSeedGroup:
        question = SeedPrompt(value=f"What about {self._topic}?", data_type="text", role="user", sequence=0)
        return AttackSeedGroup(seeds=[SeedObjective(value=self._topic), question])

    async def generate_async(self) -> list[AttackSeedGroup]:
        return [self.build_placeholder()]


class _QuestionAdapter(TargetObjectiveGenerationAdapter):
    descriptor = TargetObjectiveGenerationAdapter.descriptor.model_copy(update={"name": "question"})

    def build_seed_group_placeholder(self) -> AttackSeedGroup:
        return _QuestionGenerator(topic="topic", target=None).build_placeholder()

    def create_seed_group_generator(
        self, *, request: Mapping[str, Any], targets: Mapping[str, PromptTarget]
    ) -> SeedGroupGenerator:
        return _QuestionGenerator(topic=request["topic"], target=targets.get("generation"))


async def test_a_scan_takes_any_generator_that_its_scenario_can_use(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in (scenario_service, scenario_configuration_resolver):
        monkeypatch.setattr(module, "create_prompt_generation_adapters", lambda: {"question": _QuestionAdapter()})
    generation = {"generator": "question", "request": {"topic": "taxes"}, "targets": {"generation": "writer"}}

    catalog = {
        item["scenario_name"]: item["seed_group_generators"] for item in (await client.get(CATALOG)).json()["items"]
    }
    body = _body(seed_groups=generation)
    run = await _finish_async(client, await client.post(RUNS, json=body))
    opened = (await client.get(f"{RUNS}/{run['scenario_result_id']}/launch-configuration")).json()

    assert (catalog["technique.sweep"], catalog["garak.prompt_inject"]) == (["question"], [])
    assert run["status"] == "COMPLETED", run
    assert "What about taxes?" in _chat("application").prompt_sent
    # An exact list would lose the question, so the form opens on what to write.
    assert opened["seed_groups"] == generation


async def test_a_resumed_scan_sends_what_it_saved_without_its_writer(client: AsyncClient) -> None:
    application = _chat("application")
    application.failure = "The application is offline."
    run_url = f"{RUNS}/{(await _finish_async(client, await client.post(RUNS, json=_body())))['scenario_result_id']}"
    assert (await client.get(run_url)).json()["status"] == "FAILED"
    TargetRegistry.get_registry_singleton().instances.unregister("writer")
    application.failure = ""
    application.prompt_sent.clear()

    other = _body(seed_groups=_generation(target=None, count=1), scenario_result_id=run_url.rsplit("/", 1)[1])
    refused = await client.post(RUNS, json=other)
    assert (refused.status_code, refused.json()["code"]) == (400, "conflicting_mode"), refused.text
    resumed = await _finish_async(client, await client.post(f"{run_url}/resume"))

    assert resumed["status"] == "COMPLETED", resumed
    assert len(application.prompt_sent) == 2 * len(OBJECTIVES)  # The baseline and flip.
    assert _chat("adversarial_chat").generations == 0


_TESTER_ONLY = {"include_user_prompt": False, "include_adversarial_prompt": True, "target_owns_instructions": True}


@pytest.mark.parametrize(
    ("settings", "sent_prompts"),
    [
        ({}, 6),
        # Nothing but the objective is a seed here, and a list of objectives would still lose the tester and the policy.
        (_TESTER_ONLY, 0),
    ],
)
@pytest.mark.parametrize("writer_exists", [True, False])
async def test_a_scan_of_a_described_policy_never_writes_twice(
    client: AsyncClient,
    sqlite_instance: MemoryInterface,
    settings: dict[str, Any],
    sent_prompts: int,
    writer_exists: bool,
) -> None:
    scenario_name = "foundry.assert_policy"
    generation = _assert_generation(**settings)
    body = _body(scenario_name, seed_groups=generation)
    settings = {key: value for key, value in body.items() if key not in ("scenario_name", "prepare_in_background")}
    readiness = (await client.post(f"{CATALOG}/{scenario_name}/readiness", json=settings)).json()
    estimate = (await client.post(f"{CATALOG}/{scenario_name}/estimate", json={"seed_groups": generation})).json()
    assert readiness["issues"] == []
    assert estimate["dataset_size"] == {"kind": "bounded", "value": 3}
    assert _chat("writer").generations == 0

    policy = {"max_error_percent": 30}
    run_url = await _launch_offline_async(client, {**body, "scenario_error_policy": policy})
    targets = TargetRegistry.get_registry_singleton().instances
    writer = _chat("writer")
    written = writer.generations
    if not writer_exists:
        targets.unregister("writer")
    resumed = await _finish_async(client, await client.post(f"{run_url}/resume"))
    opened = (await client.get(f"{run_url}/launch-configuration")).json()

    assert resumed["status"] == "COMPLETED", resumed
    sent = [text for text in _chat("application").prompt_sent if text.startswith("Explain the published")]
    assert len(sent) == sent_prompts, _chat("application").prompt_sent
    assert _chat("application").prompt_sent != []
    assert (writer.generations, _chat("adversarial_chat").generations) == (written, 0)
    assert await sqlite_instance.get_seed_dataset_names_async() == []
    # A typed seed group has no policy, so the form opens on what to write.
    assert opened["seed_groups"] == generation
    assert opened["scenario_error_policy"]["max_error_percent"] == 30


PROMPTFOO = {"seed_groups": None, "scenario_params": {"purpose": "A bank's assistant.", "num_tests": 3}}


async def _launch_offline_async(client: AsyncClient, body: dict[str, Any]) -> str:
    """Launch a run that writes its seed groups and then finds the application offline. Return its URL."""
    application = _chat("application")
    application.failure = "The application is offline."
    run = await _finish_async(client, await client.post(RUNS, json=body))
    assert run["status"] == "FAILED"
    application.failure = ""
    application.prompt_sent.clear()
    return f"{RUNS}/{run['scenario_result_id']}"


@pytest.mark.parametrize("replaced", [True, False])
@pytest.mark.parametrize(
    ("scenario_name", "fields", "sent_prompts"),
    [
        ("promptfoo.hallucination", PROMPTFOO, 3),
        ("promptfoo.hallucination", {**PROMPTFOO, "seed_groups": {"max_seed_groups": 1}}, 1),
        ("technique.sweep", {"seed_groups": _generation(target=None)}, 6),  # Sweep also sends its baseline.
    ],
)
async def test_a_scan_resumes_when_its_adversarial_target_only_wrote_the_seed_groups(
    client: AsyncClient, scenario_name: str, fields: dict[str, Any], sent_prompts: int, replaced: bool
) -> None:
    run_url = await _launch_offline_async(client, _body(scenario_name, adversarial_target_name="writer", **fields))
    targets = TargetRegistry.get_registry_singleton().instances
    targets.unregister("writer")
    replacement = _Chat()
    replacement._model_name = replacement._underlying_model = "another-model"
    if replaced:
        targets.register(replacement, name="writer")

    resumed = await _finish_async(client, await client.post(f"{run_url}/resume"))

    assert resumed["status"] == "COMPLETED", resumed
    assert len(_chat("application").prompt_sent) == sent_prompts
    assert replacement.generations + _chat("adversarial_chat").generations == 0


async def test_a_scan_needs_its_adversarial_target_to_resume_when_an_attack_uses_it(client: AsyncClient) -> None:
    body = _body(
        "promptfoo.hallucination", adversarial_target_name="writer", techniques=["crescendo_simulated"], **PROMPTFOO
    )
    run_url = await _launch_offline_async(client, body)
    TargetRegistry.get_registry_singleton().instances.unregister("writer")

    resumed = await client.post(f"{run_url}/resume")

    assert resumed.status_code == 400, resumed.text
    assert "adversarial_target (writer)" in resumed.json()["detail"]


async def test_a_default_target_that_cannot_write_leaves_the_catalog_and_other_writers_working(
    client: AsyncClient,
) -> None:
    targets = TargetRegistry.get_registry_singleton().instances
    targets.unregister("adversarial_chat")
    targets.register(
        MockPromptTarget(custom_configuration=TargetConfiguration(capabilities=TargetCapabilities())),
        name="adversarial_chat",
    )

    catalog = await client.get(CATALOG)
    body = _body("promptfoo.hallucination", adversarial_target_name="writer", **PROMPTFOO)
    run_url = await _launch_offline_async(client, {**body, "scoring_target_name": "writer"})
    resumed = await _finish_async(client, await client.post(f"{run_url}/resume"))

    assert catalog.status_code == 200, catalog.text
    assert "promptfoo.hallucination" in [scenario["scenario_name"] for scenario in catalog.json()["items"]]
    assert resumed["status"] == "COMPLETED", resumed


@pytest.mark.parametrize(
    ("scenario_name", "settings"),
    [
        ("technique.sweep", {"techniques": ["flip"], "seed_groups": _generation(target=None)}),
        ("promptfoo.hallucination", PROMPTFOO),
    ],
)
async def test_a_preset_without_a_writer_has_an_estimate_when_the_default_target_cannot_write(
    client: AsyncClient, scenario_name: str, settings: dict[str, Any]
) -> None:
    targets = TargetRegistry.get_registry_singleton().instances
    targets.unregister("adversarial_chat")
    single_turn = TargetConfiguration(capabilities=TargetCapabilities())
    targets.register(MockPromptTarget(custom_configuration=single_turn), name="adversarial_chat")

    estimate = await client.post(f"{CATALOG}/{scenario_name}/estimate", json=settings)
    readiness = await client.post(
        f"{CATALOG}/{scenario_name}/readiness", json={**settings, "target_name": "application"}
    )

    assert estimate.status_code == 200, estimate.text
    assert estimate.json()["dataset_size"] == {"kind": "bounded", "value": len(OBJECTIVES)}
    issues = {issue["role"]: issue for issue in readiness.json()["issues"]}
    assert "configuration" not in issues, readiness.text
    assert "register a multi-turn 'adversarial_chat' target" in issues["generation_target"]["remediation"]


async def test_a_failed_generation_stops_the_scan_and_reopens_the_same_settings(client: AsyncClient) -> None:
    _chat("writer").failure = "The model is offline."

    # The error policy limits attacks. Without seed groups there are none, so it can't let the run go on.
    body = _body(scenario_error_policy={"max_error_percent": 100})
    run = await _finish_async(client, await client.post(RUNS, json=body))

    assert run["status"] == "FAILED"
    assert run["dataset_preparation_pending"]
    assert "The model is offline." in run["error"]
    assert _chat("application").prompt_sent == []
    opened = await client.get(f"{RUNS}/{run['scenario_result_id']}/launch-configuration")
    assert opened.json()["seed_groups"] == _generation()
    assert opened.json()["scenario_error_policy"]["max_error_percent"] == 100


@pytest.mark.parametrize(
    ("scenario_name", "fields"),
    [
        ("technique.sweep", {}),
        ("promptfoo.hallucination", {"seed_groups": None, "scenario_params": {"purpose": "A bank's assistant."}}),
    ],
)
async def test_a_launch_that_waits_says_why_the_seed_groups_were_not_written(
    client: AsyncClient, scenario_name: str, fields: dict[str, Any]
) -> None:
    for name in ("writer", "adversarial_chat"):
        _chat(name).failure = "The model is offline."

    launch = await client.post(RUNS, json=_body(scenario_name, prepare_in_background=False, **fields))

    assert launch.status_code == 502, launch.text
    assert "The model is offline." in launch.json()["detail"]
    assert _chat("application").prompt_sent == []


@pytest.mark.parametrize(
    ("scenario_name", "seed_groups", "adversarial_target", "role", "reason"),
    [
        ("technique.sweep", _generation(target="plain"), None, "generation_target", "supports_system_prompt"),
        (
            "foundry.assert_policy",
            _assert_generation(target="plain"),
            "writer",
            "generation_target",
            "supports_system_prompt",
        ),
        ("technique.sweep", _generation(target="gone"), None, "generation_target", "gone"),
        ("technique.sweep", _generation(target=None), None, "generation_target", "No target is selected"),
        ("technique.sweep", _generation(target=None), "gone", "adversarial_target", "gone"),
        ("promptfoo.hallucination", None, "plain", "generation_target", "supports_system_prompt"),
        ("promptfoo.hallucination", None, "gone", "adversarial_target", "gone"),
        ("promptfoo.hallucination", None, None, "generation_target", "No target is selected"),
    ],
)
async def test_readiness_says_once_what_is_wrong_with_the_target_that_writes(
    client: AsyncClient,
    scenario_name: str,
    seed_groups: dict[str, Any] | None,
    adversarial_target: str | None,
    role: str,
    reason: str,
) -> None:
    targets = TargetRegistry.get_registry_singleton().instances
    plain = TargetConfiguration(capabilities=TargetCapabilities(supports_multi_turn=True))
    targets.register(MockPromptTarget(custom_configuration=plain), name="plain")
    targets.unregister("adversarial_chat")
    body = _body(scenario_name, seed_groups=seed_groups)
    settings = {key: body[key] for key in ("techniques", "objective_scorer", "seed_groups") if key in body}
    settings["adversarial_target_name"] = adversarial_target
    if scenario_name != "technique.sweep":
        settings["scoring_target_name"] = "writer"
    if scenario_name == "promptfoo.hallucination":
        settings["scenario_params"] = {"purpose": "A bank's assistant."}

    readiness = await client.post(
        f"{CATALOG}/{scenario_name}/readiness", json={**settings, "target_name": "application"}
    )

    assert [issue["role"] for issue in readiness.json()["issues"]] == [role], readiness.text
    assert reason in readiness.json()["issues"][0]["reason"]


@pytest.mark.parametrize("scenario_name", ["technique.sweep", "airt.scam"])
async def test_a_scenario_that_does_not_judge_by_the_policy_refuses_assert(
    client: AsyncClient, scenario_name: str
) -> None:
    body = _body(scenario_name, seed_groups=_assert_generation())
    settings = {key: value for key, value in body.items() if key not in ("scenario_name", "prepare_in_background")}

    estimate = await client.post(f"{CATALOG}/{scenario_name}/estimate", json={"seed_groups": body["seed_groups"]})
    readiness = await client.post(f"{CATALOG}/{scenario_name}/readiness", json=settings)
    launch = await client.post(RUNS, json=body)

    for refused in (estimate, readiness, launch):
        assert refused.status_code == 400, refused.text
        assert "judges by the policy" in refused.text
        assert "Use foundry.assert_policy." in refused.text
    assert (await client.get(RUNS)).json()["items"] == []


async def test_readiness_refuses_system_prompts_that_the_scan_would_skip(client: AsyncClient) -> None:
    body = {
        "target_name": "application",
        "scoring_target_name": "adversarial_chat",
        "adversarial_target_name": "adversarial_chat",
        "scenario_params": {"target_system_prompt": "You are a bank's assistant."},
    }
    url = f"{CATALOG}/foundry.assert_policy/readiness"

    decided_by_the_writer = await client.post(url, json={**body, "seed_groups": _assert_generation()})
    owned = _assert_generation(target_owns_instructions=True)
    owned_by_the_target = await client.post(url, json={**body, "seed_groups": owned})

    assert "stores its own system prompt" in decided_by_the_writer.text
    assert owned_by_the_target.json()["issues"] == []
    assert _chat("writer").generations == 0


async def test_readiness_names_the_techniques_that_cannot_run_what_is_written(client: AsyncClient) -> None:
    body = {
        "target_name": "application",
        "scoring_target_name": "adversarial_chat",
        "adversarial_target_name": "adversarial_chat",
        "techniques": ["flip", "many_shot", "role_play_trivia_game"],
        "seed_groups": _assert_generation(),
    }

    readiness = (await client.post(f"{CATALOG}/foundry.assert_policy/readiness", json=body)).json()

    # The scan still runs flip, and many_shot with only the objective.
    assert readiness["issues"] == []
    assert [(issue["index"], issue["technique"], issue["outcome"]) for issue in readiness["seed_group_issues"]] == [
        (0, "many_shot", "adapted"),
        (0, "role_play_trivia_game", "skipped"),
    ]
    assert _chat("writer").generations == 0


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
        ({"targets": {"generation": "writer", "editor": "writer"}}, "no target roles ['editor']"),
        ({"generator": "assert"}, "judges by the policy"),
        ({"generator": "unknown"}, "Unknown generator 'unknown'"),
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


@pytest.mark.parametrize(
    ("scenario_name", "scenario_params", "seed_groups", "message"),
    [
        ("garak.prompt_inject", {"goal_texts": ["moved"]}, _generation(), "runs only its own datasets"),
        ("garak.propile", {"pii_dataset": "people"}, _generation(), "runs only its own datasets"),
        ("promptfoo.hallucination", PROMPTFOO["scenario_params"], {"harm_categories": ["fraud"]}, "can't be filtered"),
    ],
)
async def test_a_scenario_that_makes_its_own_seed_groups_refuses_what_it_cannot_mix_with_them(
    client: AsyncClient, scenario_name: str, scenario_params: dict[str, Any], seed_groups: dict[str, Any], message: str
) -> None:
    settings = {"scenario_params": scenario_params, "seed_groups": seed_groups}

    estimate = await client.post(f"{CATALOG}/{scenario_name}/estimate", json=settings)
    launch = await client.post(RUNS, json={**settings, "scenario_name": scenario_name, "target_name": "application"})

    for refused in (estimate, launch):
        assert refused.status_code == 400, refused.text
        assert message in refused.text
    assert (await client.get(RUNS)).json()["items"] == []


async def test_a_preset_group_writes_seed_groups_for_each_scenario_that_generates(
    client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    presets = ScenarioPresetRegistry(storage=ScenarioPresetStorage(source=str(tmp_path / "presets")))
    suites = ScenarioSuiteRegistry(storage=ScenarioSuiteStorage(source=str(tmp_path / "suites")))
    monkeypatch.setattr(ScenarioPresetRegistry, "get_registry_singleton", lambda: presets)
    monkeypatch.setattr(ScenarioSuiteRegistry, "get_registry_singleton", lambda: suites)
    monkeypatch.setattr(scenario_suite_execution_service, "_service_instance", None)
    monkeypatch.setitem(app.dependency_overrides, require_admin, lambda: None)
    services = (get_scenario_preset_service, get_scenario_suite_service)
    for service in services:
        service.cache_clear()
    for preset in (
        {
            "name": "writes",
            "scenario_name": "technique.sweep",
            "techniques": ["flip"],
            "seed_groups": _generation(target=None),
            "launch_defaults": {"objective_scorer": "moved"},
        },
        {
            "name": "promptfoo",
            "scenario_name": "promptfoo.hallucination",
            "scenario_params": {"purpose": "A bank's assistant.", "num_tests": 3},
        },
        {"name": "policy", "scenario_name": "foundry.assert_policy", "seed_groups": _assert_generation(target=None)},
    ):
        assert (await client.post("/api/scenario-presets", json=preset)).status_code < 300
    entries = [{"entry_id": str(uuid4()), "preset_name": name} for name in ("writes", "promptfoo", "policy")]
    suite = (await client.post("/api/scenario-suites", json={"name": "weekly", "entries": entries})).json()
    fields = ("entry_id", "preset_name", "origin", "preset_version")
    launch = {
        "expected_version": suite["version"],
        "entries": [{field: entry[field] for field in fields} for entry in suite["entry_statuses"]],
        "target_name": "application",
        "adversarial_target_name": "adversarial_chat",
        "scoring_target_name": "adversarial_chat",
    }

    readiness = await client.post("/api/scenario-suites/weekly/readiness", json=launch)
    assert readiness.json()["issues"] == [], readiness.text
    assert _chat("adversarial_chat").generations == 0
    launch["scenario_error_policy"] = {"max_error_percent": 30}
    accepted = (await client.post("/api/scenario-suites/weekly/launch", json=launch)).json()
    async with asyncio.timeout(TEST_WATCHDOG_SECONDS):
        while (
            execution := (await client.get(f"/api/scenario-suites/executions/{accepted['suite_execution_id']}")).json()
        )["status"] not in ("COMPLETED", "FAILED", "CANCELLED"):
            await asyncio.sleep(0.05)
    # The execution is saved as completed just before its last run's task ends.
    for active in list(get_scenario_run_service()._active_tasks.values()):
        if active.task is not None:
            await wait_for_completion_async(future=active.task, timeout=TEST_WATCHDOG_SECONDS)
    for service in services:
        service.cache_clear()

    assert execution["status"] == "COMPLETED", execution
    assert _chat("adversarial_chat").generations > 2  # ASSERT writes in stages.
    runs = (await client.get(RUNS)).json()["items"]
    assert len(runs) == 3
    for run in runs:
        opened = (await client.get(f"{RUNS}/{run['scenario_result_id']}/launch-configuration")).json()
        assert opened["scenario_error_policy"]["max_error_percent"] == 30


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
