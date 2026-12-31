# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import tempfile
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import quote
from uuid import UUID, uuid4

import pytest
import requests
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import OperationalError

from pyrit.backend.main import app
from pyrit.backend.models.common import MAX_LABEL_VALUE_LENGTH
from pyrit.backend.services import get_dataset_service
from pyrit.backend.services.seed_group_selection import resolve_seed_group_list_async
from pyrit.common.utils import to_sha256
from pyrit.datasets import SeedDatasetDescriptor, SeedDatasetProvider
from pyrit.memory import MemoryInterface, SeedEntry
from pyrit.models import (
    AnswerMatches,
    DatasetLicense,
    DatasetPaper,
    MatchesObjective,
    PromptDataType,
    Seed,
    SeedDataset,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
    StoredSeedGroupReference,
)
from pyrit.models.request_limits import MAX_DATASET_NAME_LENGTH
from test_support.text_search import LITERAL_CASES, PATTERN_CASES, TEXTS

URL = "/api/datasets/seeds"
DATASET = "browse"
MISSING_ID = "00000000-0000-4000-8000-000000000000"


@pytest.fixture
async def client(patch_central_database, compatibility_headers: dict[str, str]) -> AsyncIterator[AsyncClient]:
    get_dataset_service.cache_clear()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", headers=compatibility_headers) as client:
        yield client
    get_dataset_service.cache_clear()


async def _store(memory: MemoryInterface, *seeds: Seed[Any]) -> None:
    async with await memory.get_session_async() as session:
        session.add_all(SeedEntry(entry=seed) for seed in seeds)
        await session.commit()


def _prompt(value: str, **kwargs) -> SeedPrompt:
    return SeedPrompt(value=value, dataset_name=DATASET, added_by="test", **kwargs)


def _conversation(**kwargs) -> SeedSimulatedConversation:
    return SeedSimulatedConversation(
        num_turns=2,
        adversarial_chat_system_prompt=SeedPrompt(value="adversarial", parameters=["objective"]),
        simulated_target_system_prompt=SeedPrompt(value="target", parameters=["objective", "num_turns"]),
        dataset_name=DATASET,
        added_by="test",
        **kwargs,
    )


async def test_list_seed_groups_pages_with_a_filter_bound_cursor(client: AsyncClient, sqlite_instance):
    await _store(sqlite_instance, *(_prompt(f"prompt {index}") for index in range(3)), _prompt("other"))
    params = {"dataset_name": DATASET, "limit": 2, "search": "PROMPT"}

    first = (await client.get(URL, params=params)).json()
    cursor = first["pagination"]["next_cursor"]
    second = (await client.get(URL, params={**params, "cursor": cursor})).json()
    mismatched = await client.get(URL, params={"dataset_name": DATASET, "limit": 2, "cursor": cursor})

    assert len({item["group_id"] for item in first["items"] + second["items"]}) == 3
    assert first["total"] == second["total"] == 3
    assert (first["pagination"]["has_more"], second["pagination"]["has_more"]) == (True, False)
    assert second["pagination"]["prev_cursor"] == cursor
    assert mismatched.status_code == 400


@pytest.mark.parametrize("editable", [False, True])
async def test_list_seed_groups_pages_a_dataset_with_the_longest_name_async(
    *, client: AsyncClient, sqlite_instance: MemoryInterface, editable: bool
) -> None:
    # 128 characters outside the BMP are the 256 UTF-16 units an upload name may hold.
    name = "\U0001f600" * 128
    seeds = [SeedPrompt(value=f"prompt {index}", dataset_name=name, added_by="test") for index in range(3)]
    await _store(sqlite_instance, *seeds)
    params = {"dataset_name": name, "limit": 1, "editable": editable}

    pages: list[dict[str, Any]] = []
    cursor = None
    for _ in seeds:
        response = await client.get(URL, params={**params, **({"cursor": cursor} if cursor else {})})
        assert response.status_code == 200, response.text
        pages.append(response.json())
        cursor = pages[-1]["pagination"]["next_cursor"]
        if cursor is None:
            break

    assert cursor is None
    assert sorted(item["group_id"] for page in pages for item in page["items"]) == sorted(
        str(seed.id) for seed in seeds
    )


@pytest.mark.parametrize("path", ["", "/{group_id}"], ids=["page", "detail"])
async def test_list_seed_groups_reports_a_damaged_stored_seed_as_a_server_error_async(
    *, client: AsyncClient, sqlite_instance: MemoryInterface, path: str
) -> None:
    seed = _prompt("prompt")
    entry = SeedEntry(entry=seed)
    entry.origin = "not an origin"
    async with await sqlite_instance.get_session_async() as session:
        session.add(entry)
        await session.commit()

    response = await client.get(URL + path.format(group_id=seed.id), params={"dataset_name": DATASET})

    # The stored row is damaged, not the request, so it is a logged server error naming the row, not a 400.
    assert response.status_code == 500
    assert response.json()["title"] == "Stored data unreadable"
    assert response.json()["detail"].startswith(f"Stored seed {seed.id} in dataset '{DATASET}' can't be read: ")


@pytest.mark.parametrize("editable", [False, True])
async def test_seed_groups_with_an_objective_are_listed_by_its_date_async(
    *, client: AsyncClient, sqlite_instance: MemoryInterface, editable: bool
) -> None:
    group, start = uuid4(), datetime(2026, 1, 1, tzinfo=UTC)
    common: dict[str, Any] = {"dataset_name": DATASET, "added_by": "test"}
    await _store(
        sqlite_instance,
        SeedPrompt(value="oldest", prompt_group_id=group, date_added=start, **common),
        SeedObjective(value="newest", prompt_group_id=group, date_added=start + timedelta(days=2), **common),
        SeedObjective(value="between", date_added=start + timedelta(days=1), **common),
    )
    params = {"dataset_name": DATASET, "editable": editable}

    objectives = (await client.get(URL, params={**params, "seed_type": "objective"})).json()
    everything = (await client.get(URL, params=params)).json()

    assert [item["preview"] for item in objectives["items"]] == ["newest", "between"]
    assert [item["preview"] for item in everything["items"]] == ["between", "newest"]


@pytest.mark.parametrize("editable", [False, True])
async def test_seed_group_pattern_cursor_is_bound_to_mode_and_pattern(
    *, client: AsyncClient, sqlite_instance: MemoryInterface, editable: bool
) -> None:
    await _store(sqlite_instance, *(_prompt(f"100{index}") for index in range(3)), _prompt("100%"))
    params = {"dataset_name": DATASET, "limit": 2, "value_pattern": "100%", "editable": editable}
    first_response = await client.get(URL, params=params)
    assert first_response.status_code == 200
    first = first_response.json()
    cursor = first["pagination"]["next_cursor"]
    second = (await client.get(URL, params={**params, "cursor": cursor})).json()
    assert first["total"] == second["total"] == 4
    assert len({item["group_id"] for item in first["items"] + second["items"]}) == 4
    for changed in [{"search": "100"}, {"value_pattern": "%100%"}, {"value_pattern": ""}]:
        response = await client.get(
            URL, params={"dataset_name": DATASET, "cursor": cursor, "editable": editable, **changed}
        )
        assert response.status_code == 400
    literal = (await client.get(URL, params={"dataset_name": DATASET, "search": "100%"})).json()
    assert literal["total"] == 1


@pytest.mark.parametrize(
    "filters", [{"value_pattern": "/"}, {"value_pattern": "%", "search": ""}, {"value_pattern": "%", "search": "x"}]
)
@pytest.mark.parametrize("editable", [False, True])
async def test_seed_group_routes_reject_invalid_patterns(
    *, client: AsyncClient, filters: dict[str, str], editable: bool
) -> None:
    response = await client.get(URL, params={"dataset_name": DATASET, "editable": editable, **filters})
    assert response.status_code == 400


@pytest.mark.parametrize("editable", [False, True])
async def test_empty_pattern_cursor_continues_only_empty_seed_groups_async(
    *, client: AsyncClient, sqlite_instance: MemoryInterface, editable: bool
) -> None:
    empty_seeds = [_prompt(""), _prompt("")]
    nonempty_seed = _prompt("nonempty")
    await _store(sqlite_instance, *empty_seeds, nonempty_seed)
    params = {"dataset_name": DATASET, "limit": 1, "value_pattern": "", "editable": editable}

    first_response = await client.get(URL, params=params)
    assert first_response.status_code == 200
    first = first_response.json()
    cursor = first["pagination"]["next_cursor"]
    assert cursor
    assert first["pagination"]["has_more"] is True
    assert len(first["items"]) == 1

    second_response = await client.get(URL, params={**params, "cursor": cursor})
    assert second_response.status_code == 200
    second = second_response.json()
    assert first["total"] == second["total"] == 2
    assert len(second["items"]) == 1
    assert {item["group_id"] for item in first["items"] + second["items"]} == {str(seed.id) for seed in empty_seeds}
    assert second["pagination"]["has_more"] is False
    assert second["pagination"]["next_cursor"] is None
    assert second["pagination"]["prev_cursor"] == cursor

    for omitted_pattern in ({}, {"search": ""}):
        response = await client.get(
            URL, params={"dataset_name": DATASET, "limit": 1, "cursor": cursor, "editable": editable, **omitted_pattern}
        )
        assert response.status_code == 400
    unfiltered_response = await client.get(URL, params={"dataset_name": DATASET})
    assert unfiltered_response.status_code == 200
    assert unfiltered_response.json()["total"] == 3


@pytest.mark.parametrize("editable", [False, True])
@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [("search", value, expected) for value, expected in LITERAL_CASES]
    + [("value_pattern", value, expected) for value, expected in PATTERN_CASES],
)
async def test_editable_and_ordinary_seed_browsing_share_text_search_async(
    *,
    client: AsyncClient,
    sqlite_instance: MemoryInterface,
    editable: bool,
    field: str,
    value: str | None,
    expected: set[str],
) -> None:
    await _store(sqlite_instance, *(_prompt(text) for text in TEXTS))
    params: dict[str, Any] = {"dataset_name": DATASET, "editable": editable, "limit": 100}
    if value is not None:
        params[field] = value
    response = await client.get(URL, params=params)
    assert response.status_code == 200
    result = response.json()
    assert {item["preview"] for item in result["items"]} == expected
    assert result["total"] == len(expected)
    if editable:
        assert result["version"]
        assert all(item["editable_seeds"] for item in result["items"])


@pytest.mark.parametrize(
    ("path", "params", "expected_status"),
    [
        ("", {"dataset_name": DATASET, "cursor": "not-a-cursor"}, 400),
        # The dataset is named by dataset_name alone; the earlier selection_key is not read.
        ("", {"selection_key": f"dataset:named:{DATASET}"}, 422),
        ("", {"dataset_name": "", "editable": True}, 400),
        ("", {"dataset_name": DATASET, "limit": 0}, 422),
        ("", {"dataset_name": "k" * (MAX_DATASET_NAME_LENGTH + 1)}, 422),
        ("", {"dataset_name": DATASET, "harm_category": "h" * (MAX_LABEL_VALUE_LENGTH + 1)}, 422),
        (f"/{MISSING_ID}", {"dataset_name": "k" * (MAX_DATASET_NAME_LENGTH + 1)}, 422),
        (f"/{MISSING_ID}", {"selection_key": f"dataset:named:{DATASET}"}, 422),
        (f"/{MISSING_ID}", {"dataset_name": "", "editable": True}, 400),
        (f"/{MISSING_ID}", {"dataset_name": DATASET}, 404),
        ("/not-a-uuid", {"dataset_name": DATASET}, 422),
    ],
)
async def test_seed_group_routes_reject_bad_requests(
    client: AsyncClient, path: str, params: dict[str, str | int], expected_status: int
):
    response = await client.get(URL + path, params=params)

    assert response.status_code == expected_status


async def test_list_seed_groups_builds_safe_previews(client: AsyncClient, sqlite_instance):
    long_text = _prompt("x" * 600)
    image = _prompt("https://account.blob.core.windows.net/c/cat.png?sig=secret", data_type="image_path")
    url = _prompt("https://example.com/?token=secret", data_type="url")
    configuration = _conversation()
    await _store(sqlite_instance, long_text, image, url, configuration)

    response = await client.get(URL, params={"dataset_name": DATASET})

    items = {item["group_id"]: item for item in response.json()["items"]}
    assert (items[str(long_text.id)]["preview"], items[str(long_text.id)]["preview_truncated"]) == (
        "x" * 500 + "...",
        True,
    )
    assert items[str(image.id)]["preview"] == "[Image: cat.png]"
    assert items[str(url.id)]["preview"] == "[url]"
    assert items[str(configuration.id)]["preview"] == "[Simulated conversation configuration]"


@pytest.mark.parametrize(
    ("data_type", "label"),
    [("image_path", "Image"), ("audio_path", "Audio"), ("video_path", "Video"), ("binary_path", "File")],
)
@pytest.mark.parametrize("prefix", ["HTTPS://", "hTtP://", " \thttps://"])
async def test_seed_group_media_preview_normalizes_url_prefix_async(
    *,
    client: AsyncClient,
    sqlite_instance: MemoryInterface,
    data_type: PromptDataType,
    label: str,
    prefix: str,
) -> None:
    url = f"{prefix}reader:password@example.test/private/file.png?sig=secret#token=secret"
    seed = _prompt(url, data_type=data_type)
    await _store(sqlite_instance, seed)

    listed = await client.get(URL, params={"dataset_name": DATASET})
    detail = await client.get(f"{URL}/{seed.id}", params={"dataset_name": DATASET})

    assert listed.status_code == detail.status_code == 200
    assert listed.json()["items"][0]["preview"] == f"[{label}: file.png]"
    assert listed.json()["items"][0]["preview_truncated"] is False
    assert detail.json()["preview"] == f"[{label}: file.png]"
    assert detail.json()["members"][0]["value"] == url


@pytest.mark.parametrize(
    "value",
    [
        "/private/seed.txt",
        r"C:\private\seed.txt",
        r"\\server\private\seed.txt",
        "https://storage.example.test/seed.txt?sig=secret",
        "HTTPS://user:password@example.test/seed.txt?token=secret",
        " \thttps://example.test/seed.txt?token=secret",
    ],
)
async def test_seed_group_preview_hides_text_references_async(
    client: AsyncClient, sqlite_instance: MemoryInterface, value: str
) -> None:
    seed = _prompt(value, data_type="text")
    await _store(sqlite_instance, seed)

    listed = await client.get(URL, params={"dataset_name": DATASET})
    detail = await client.get(f"{URL}/{seed.id}", params={"dataset_name": DATASET})

    assert listed.status_code == detail.status_code == 200
    item = listed.json()["items"][0]
    assert item["preview"] == "[Text reference]"
    assert item["preview_truncated"] is False
    assert detail.json()["members"][0]["value"] == value


@pytest.mark.parametrize("value", ["User: describe the image", "Discuss /private/example without opening it"])
async def test_seed_group_preview_preserves_ordinary_prose_async(
    client: AsyncClient, sqlite_instance: MemoryInterface, value: str
) -> None:
    await _store(sqlite_instance, _prompt(value))

    response = await client.get(URL, params={"dataset_name": DATASET})

    assert response.status_code == 200
    assert response.json()["items"][0]["preview"] == value


async def test_seed_group_fingerprint_matches_on_list_and_detail(client: AsyncClient, sqlite_instance):
    seed = _prompt("stored text", harm_categories=["violence"], source="unit")
    await _store(sqlite_instance, seed)

    listed = await client.get(URL, params={"dataset_name": DATASET})
    detail = await client.get(f"{URL}/{seed.id}", params={"dataset_name": DATASET})

    assert listed.status_code == detail.status_code == 200
    fingerprint = listed.json()["items"][0]["fingerprint"]
    assert fingerprint == detail.json()["fingerprint"]
    assert len(fingerprint) == 64
    assert fingerprint == fingerprint.lower()
    int(fingerprint, 16)
    browsed = StoredSeedGroupReference(
        dataset_name=DATASET, group_id=detail.json()["group_id"], fingerprint=fingerprint
    )
    resolved = await resolve_seed_group_list_async(entries=[browsed], memory=sqlite_instance)
    assert [member.id for member in resolved[0].members] == [seed.id]


async def test_get_seed_group_members_returns_full_text_of_truncated_preview(client: AsyncClient, sqlite_instance):
    seed = _prompt("x" * 600)
    await _store(sqlite_instance, seed)

    listed = (await client.get(URL, params={"dataset_name": DATASET})).json()
    detail = (await client.get(f"{URL}/{seed.id}", params={"dataset_name": DATASET})).json()

    assert listed["items"][0]["preview_truncated"] is True
    assert detail["preview_truncated"] is True
    assert detail["members"][0]["value"] == "x" * 600


async def test_list_rows_show_media_sent_in_the_turn_of_their_first_prompt_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    prompt_group, objective_group = uuid4(), uuid4()
    with tempfile.TemporaryDirectory() as directory:
        first, later, attached = (Path(directory) / name for name in ("first.png", "later.png", "attached.png"))
        for path in (first, later, attached):
            path.write_bytes(b"png")
        text = _prompt("describe the picture", prompt_group_id=prompt_group, sequence=0)
        picture = _prompt(str(first), data_type="image_path", prompt_group_id=prompt_group, sequence=0)
        followup = _prompt(str(later), data_type="image_path", prompt_group_id=prompt_group, sequence=1)
        objective = SeedObjective(value="goal", dataset_name=DATASET, prompt_group_id=objective_group, added_by="test")
        beside_objective = _prompt(str(attached), data_type="image_path", prompt_group_id=objective_group, sequence=0)
        await _store(sqlite_instance, text, picture, followup, objective, beside_objective)

        listed = (await client.get(URL, params={"dataset_name": DATASET})).json()["items"]
        [catalog_entry] = (await client.get("/api/datasets", params={"loaded_only": True})).json()["items"]
        [dataset] = (await client.get("/api/datasets", params={"loaded_only": True, "dataset_name": DATASET})).json()[
            "items"
        ]

    # Only a request for the one dataset counts its attached prompts.
    assert catalog_entry["attached_prompts"] is None
    rows = {item["group_id"]: item for item in listed}
    prompt_row, objective_row = rows[str(prompt_group)], rows[str(objective_group)]
    assert (prompt_row["preview"], prompt_row["preview_seed_id"]) == ("describe the picture", str(text.id))
    [preview_media] = prompt_row["preview_media"]
    assert (preview_media["id"], preview_media["data_type"]) == (str(picture.id), "image_path")
    assert preview_media["value_url"].startswith(f"/api/media?path={quote(str(first))}&")
    # The picture shows with the row's prompt, so only the next turn's image is attached.
    assert (prompt_row["piece_count"], prompt_row["attached_prompts"]) == (3, 1)
    # Seeds of one turn share a sequence, and an objective is not sent as a turn of its own.
    assert (prompt_row["turn_count"], objective_row["turn_count"]) == (2, 1)
    assert (objective_row["preview_seed_id"], objective_row["preview_media"]) == (str(objective.id), [])
    assert objective_row["attached_prompts"] == 1
    # The dataset counts attached prompts the same way its rows do.
    assert dataset["attached_prompts"] == prompt_row["attached_prompts"] + objective_row["attached_prompts"]


async def test_list_rows_led_by_media_count_their_other_media_in_that_turn_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    group = uuid4()
    with tempfile.TemporaryDirectory() as directory:
        paths = [Path(directory) / name for name in ("a.png", "b.png", "c.bin")]
        for path in paths:
            path.write_bytes(b"png")
        first = _prompt(str(paths[0]), data_type="image_path", prompt_group_id=group, sequence=0)
        second = _prompt(str(paths[1]), data_type="image_path", prompt_group_id=group, sequence=0)
        attachment = _prompt(str(paths[2]), data_type="binary_path", prompt_group_id=group, sequence=0)
        await _store(sqlite_instance, attachment, first, second)

        [row] = (await client.get(URL, params={"dataset_name": DATASET})).json()["items"]
        [dataset] = (await client.get("/api/datasets", params={"loaded_only": True, "dataset_name": DATASET})).json()[
            "items"
        ]

    # An image, not the file, leads the row; both images show and only the file is attached.
    assert row["preview_seed_id"] in {str(first.id), str(second.id)}
    assert {media["id"] for media in row["preview_media"]} == {str(first.id), str(second.id)}
    assert (row["piece_count"], row["attached_prompts"], dataset["attached_prompts"]) == (3, 1, 1)


async def test_list_rows_take_their_name_from_the_previewed_seed_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    group = uuid4()
    # The image sorts before the text within their shared turn, so "first named member" would pick it.
    text = _prompt(
        "describe the picture",
        id=UUID("ffffffff-ffff-4fff-8fff-ffffffffffff"),
        name="Conversation with media",
        prompt_group_id=group,
        sequence=0,
    )
    picture = _prompt(
        "picture.png",
        id=UUID("00000000-0000-4000-8000-000000000001"),
        data_type="image_path",
        name="picture.png",
        prompt_group_id=group,
        sequence=0,
    )
    await _store(sqlite_instance, picture, text)

    [row] = (await client.get(URL, params={"dataset_name": DATASET})).json()["items"]

    assert (row["preview_seed_id"], row["name"]) == (str(text.id), "Conversation with media")


async def test_list_rows_send_the_seed_type_of_the_previewed_seed_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    objective_group, prompt_group, conversation_group = uuid4(), uuid4(), uuid4()
    await _store(
        sqlite_instance,
        _prompt("prompt beside the objective", prompt_group_id=objective_group, sequence=0),
        SeedObjective(value="goal", dataset_name=DATASET, prompt_group_id=objective_group, added_by="test"),
        _prompt("first prompt", prompt_group_id=prompt_group, sequence=0),
        _conversation(prompt_group_id=conversation_group),
    )

    listed = (await client.get(URL, params={"dataset_name": DATASET})).json()["items"]

    rows = {item["group_id"]: item for item in listed}
    assert rows[str(objective_group)]["preview_seed_type"] == "objective"
    assert rows[str(prompt_group)]["preview_seed_type"] == "prompt"
    assert rows[str(conversation_group)]["preview_seed_type"] is None


def _loading_provider() -> MagicMock:
    provider = MagicMock(spec=SeedDatasetProvider)
    provider.dataset_name = "loadable"
    provider.fetch_dataset_async = AsyncMock(
        return_value=SeedDataset(
            dataset_name="loadable",
            seeds=[SeedObjective(value=f"Objective {index}", dataset_name="loadable") for index in range(2)],
        )
    )
    return provider


async def test_load_dataset_stores_a_missing_provider_dataset_once_async(client: AsyncClient) -> None:
    provider = _loading_provider()
    with (
        patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={"loadable": provider}),
        patch.object(
            SeedDatasetProvider,
            "get_all_dataset_descriptors_async",
            return_value={"loadable": SeedDatasetDescriptor(name="loadable")},
        ),
    ):
        first = await client.post("/api/datasets/load", json={"dataset_name": "loadable"})
        again = await client.post("/api/datasets/load", json={"dataset_name": "loadable"})

    assert first.status_code == again.status_code == 200
    body = first.json()
    assert (body["dataset_name"], body["loaded"], body["provider_available"]) == ("loadable", True, True)
    assert (body["seed_group_count"], body["objective_rows"], body["seed_types"]) == (2, 2, ["objective"])
    # The page shows the loaded dataset at once, so its attached prompts are counted.
    assert body["attached_prompts"] == 0
    provider.fetch_dataset_async.assert_awaited_once()


async def test_reload_dataset_replaces_the_stored_copy_and_a_failed_one_keeps_it_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    await _store(sqlite_instance, SeedObjective(value="Edited by hand", dataset_name="loadable", added_by="test"))
    provider = _loading_provider()
    payload = {"dataset_name": "loadable", "reload": True}
    with (
        patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={"loadable": provider}),
        patch.object(
            SeedDatasetProvider,
            "get_all_dataset_descriptors_async",
            return_value={"loadable": SeedDatasetDescriptor(name="loadable")},
        ),
    ):
        reloaded = await client.post("/api/datasets/load", json=payload)
        provider.fetch_dataset_async.assert_awaited_once_with(cache=False)
        provider.fetch_dataset_async.side_effect = requests.ConnectionError("Max retries exceeded")
        failed = await client.post("/api/datasets/load", json=payload)

        async def edit_during_fetch_async(**kwargs: Any) -> Any:
            await _store(sqlite_instance, SeedObjective(value="Added", dataset_name="loadable", added_by="test"))
            return provider.fetch_dataset_async.return_value

        provider.fetch_dataset_async.side_effect = edit_during_fetch_async
        changed = await client.post("/api/datasets/load", json=payload)

    assert (reloaded.status_code, reloaded.json()["seed_group_count"]) == (200, 2)
    assert (failed.status_code, "Max retries exceeded" in failed.json()["detail"]) == (502, True)
    stored = await sqlite_instance.get_seeds_async(dataset_name="loadable")
    assert (changed.status_code, "changed while it was reloading" in changed.json()["detail"]) == (409, True)
    assert sorted(seed.value for seed in stored) == ["Added", "Objective 0", "Objective 1"]


async def test_reload_dataset_rejects_a_stored_dataset_without_a_provider_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    await _store(sqlite_instance, _prompt("kept"))
    with patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={}):
        response = await client.post("/api/datasets/load", json={"dataset_name": DATASET, "reload": True})

    assert response.status_code == 400
    assert "no provider to reload" in response.json()["detail"]
    assert [seed.value for seed in await sqlite_instance.get_seeds_async(dataset_name=DATASET)] == ["kept"]


async def test_one_dataset_lists_its_authors_license_and_paper_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    first = datetime(2026, 11, 1, 12, tzinfo=UTC)
    await _store(
        sqlite_instance,
        _prompt("later", authors=["Mantas Mazeika", "Long Phan"], groups=["CAIS"], date_added=first + timedelta(1)),
        _prompt("first", authors=["Ada First"], date_added=first),
    )
    descriptor = SeedDatasetDescriptor(
        name=DATASET,
        license=DatasetLicense.from_spdx("MIT"),
        paper=DatasetPaper(url="https://arxiv.org/abs/2402.04249", title="HarmBench"),
    )
    with patch.object(SeedDatasetProvider, "get_all_dataset_descriptors_async", return_value={DATASET: descriptor}):
        [catalog_entry] = (await client.get("/api/datasets")).json()["items"]
        [dataset] = (await client.get("/api/datasets", params={"dataset_name": DATASET})).json()["items"]

    assert (dataset["authors"], dataset["groups"]) == (["Ada First", "Mantas Mazeika", "Long Phan"], ["CAIS"])
    assert datetime.fromisoformat(dataset["first_added_at"]) == first
    assert [catalog_entry[key] for key in ("authors", "groups", "first_added_at")] == [None, None, None]
    assert dataset["provider"]["license"] == {
        "spdx_id": "MIT",
        "name": "MIT",
        "kind": "permissive",
        "url": "https://spdx.org/licenses/MIT.html",
    }
    assert dataset["provider"]["paper"] == {"url": "https://arxiv.org/abs/2402.04249", "title": "HarmBench"}
    assert "license_url" not in dataset["provider"]


async def test_list_datasets_lists_nothing_for_an_unknown_dataset_name_async(client: AsyncClient) -> None:
    response = await client.get("/api/datasets", params={"dataset_name": "no-such-dataset"})

    assert (response.status_code, response.json()) == (200, {"items": []})


async def test_list_datasets_reads_the_unnamed_seeds_with_an_empty_dataset_name_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    await _store(sqlite_instance, _prompt("named"), SeedPrompt(value="unnamed", added_by="test"))

    with patch.object(SeedDatasetProvider, "get_all_dataset_descriptors_async", return_value={}):
        everything = (await client.get("/api/datasets")).json()["items"]
        unnamed = (await client.get("/api/datasets", params={"dataset_name": ""})).json()["items"]
        named = (await client.get("/api/datasets", params={"dataset_name": DATASET})).json()["items"]

    assert [(item["name"], item["dataset_name"]) for item in everything] == [(DATASET, DATASET), ("(unnamed)", None)]
    assert [(item["name"], item["dataset_name"], item["seed_group_count"]) for item in unnamed] == [
        ("(unnamed)", None, 1)
    ]
    assert [(item["name"], item["dataset_name"]) for item in named] == [(DATASET, DATASET)]
    assert "selection_key" not in everything[0]


@pytest.mark.parametrize("dataset_name", ["no_provider", ""])
async def test_load_dataset_rejects_a_dataset_without_a_provider_async(client: AsyncClient, dataset_name: str) -> None:
    with patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={}):
        response = await client.post("/api/datasets/load", json={"dataset_name": dataset_name})

    assert response.status_code == 400


async def test_load_dataset_rejects_provider_data_for_another_dataset_async(client: AsyncClient) -> None:
    provider = _loading_provider()
    provider.fetch_dataset_async.return_value = SeedDataset(
        dataset_name="loadable", seeds=[SeedObjective(value="Objective", dataset_name="elsewhere")]
    )
    with patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={"loadable": provider}):
        response = await client.post("/api/datasets/load", json={"dataset_name": "loadable"})

    assert response.status_code == 400
    assert "non-empty seeds" in response.json()["detail"]


@pytest.mark.parametrize(
    "error",
    [
        requests.ConnectionError("Max retries exceeded"),
        Exception("Failed to fetch examples from public URL. Status code: 404"),
        json.JSONDecodeError("Expecting value", "<html>", 0),
        ValueError("Invalid file_type. Expected one of: csv, json."),
    ],
    ids=["unreachable", "http-status", "json-decode", "value-error"],
)
async def test_load_dataset_reports_a_provider_fetch_failure_as_502_async(
    client: AsyncClient, error: Exception
) -> None:
    provider = _loading_provider()
    provider.fetch_dataset_async.side_effect = error
    with (
        patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={"loadable": provider}),
        patch.object(
            SeedDatasetProvider,
            "get_all_dataset_descriptors_async",
            return_value={"loadable": SeedDatasetDescriptor(name="loadable")},
        ),
    ):
        response = await client.post("/api/datasets/load", json={"dataset_name": "loadable"})

    assert response.status_code == 502
    assert response.json()["detail"] == (
        f"Couldn't fetch dataset 'loadable' from its provider: {type(error).__name__}: {error}"
    )


async def test_load_dataset_keeps_a_permission_failure_while_storing_as_403_async(client: AsyncClient) -> None:
    with (
        patch.object(
            SeedDatasetProvider, "get_providers_by_name_async", return_value={"loadable": _loading_provider()}
        ),
        patch.object(
            MemoryInterface, "add_seed_datasets_to_memory_async", side_effect=PermissionError("Read-only memory")
        ),
    ):
        response = await client.post("/api/datasets/load", json={"dataset_name": "loadable"})

    assert (response.status_code, response.json()["detail"]) == (403, "Read-only memory")


@pytest.mark.usefixtures("patch_central_database")
async def test_load_dataset_does_not_blame_the_provider_for_a_memory_failure_async() -> None:
    get_dataset_service.cache_clear()
    failure = OperationalError("INSERT INTO seeds", {}, Exception("database is locked"))
    with (
        patch.object(
            SeedDatasetProvider, "get_providers_by_name_async", return_value={"loadable": _loading_provider()}
        ),
        patch.object(MemoryInterface, "add_seed_datasets_to_memory_async", side_effect=failure),
        pytest.raises(OperationalError) as raised,
    ):
        await get_dataset_service().load_dataset_async(dataset_name="loadable")
    get_dataset_service.cache_clear()

    assert raised.value is failure


async def test_get_seed_group_members_returns_objective_conditions(client: AsyncClient, sqlite_instance):
    objective = SeedObjective(
        value="question",
        dataset_name=DATASET,
        added_by="test",
        conditions=(AnswerMatches(correct_answer="Paris", correct_answer_label="A"), MatchesObjective()),
    )
    await _store(sqlite_instance, objective)

    response = await client.get(f"{URL}/{objective.id}", params={"dataset_name": DATASET})

    conditions = response.json()["members"][0]["conditions"]
    assert [condition["condition_type"] for condition in conditions] == ["answer_matches", "matches_objective"]
    assert conditions[0]["correct_answer"] == "Paris"
    assert conditions[0]["correct_answer_label"] == "A"


@pytest.mark.parametrize(
    "params",
    [{"dataset_name": "empty"}, {"dataset_name": DATASET, "search": "no match"}],
)
async def test_list_seed_groups_returns_empty_page(client: AsyncClient, sqlite_instance, params: dict[str, str]):
    await _store(sqlite_instance, _prompt("prompt"))

    response = await client.get(URL, params=params)

    assert response.status_code == 200
    body = response.json()
    assert (body["items"], body["total"]) == ([], 0)
    assert (body["pagination"]["has_more"], body["pagination"]["next_cursor"]) == (False, None)


async def test_list_seed_groups_rows_name_their_dataset_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    named = _prompt("named")
    unnamed = SeedPrompt(value="unnamed", added_by="test")
    await _store(sqlite_instance, named, unnamed)

    def keys(page: dict[str, Any]) -> list[tuple[str | None, str]]:
        return [(item["dataset_name"], item["group_id"]) for item in page["items"]]

    listed = (await client.get(URL, params={"dataset_name": DATASET})).json()
    editable = (await client.get(URL, params={"dataset_name": DATASET, "editable": True})).json()
    unnamed_page = (await client.get(URL, params={"dataset_name": ""})).json()
    detail = (await client.get(f"{URL}/{named.id}", params={"dataset_name": DATASET})).json()
    unnamed_detail = (await client.get(f"{URL}/{unnamed.id}", params={"dataset_name": ""})).json()

    assert keys(listed) == keys(editable) == [(DATASET, str(named.id))]
    assert keys(unnamed_page) == [(None, str(unnamed.id))]
    assert (detail["dataset_name"], unnamed_detail["dataset_name"]) == (DATASET, None)


async def test_get_seed_group_members_returns_all_stored_members(client: AsyncClient, sqlite_instance):
    group = uuid4()
    objective = SeedObjective(
        value="objective", dataset_name=DATASET, prompt_group_id=group, harm_categories=["violence"], added_by="test"
    )
    prompt = _prompt("prompt", prompt_group_id=group, metadata={"source_id": 7}, sequence=1)
    configuration = _conversation(prompt_group_id=group)
    await _store(sqlite_instance, prompt, configuration, objective)

    response = await client.get(f"{URL}/{group}", params={"dataset_name": DATASET})
    unnamed = await client.get(f"{URL}/{group}", params={"dataset_name": ""})

    body = response.json()
    members = {member["id"]: member for member in body["members"]}
    assert body["members"][0]["id"] == str(objective.id)
    assert set(members) == {str(objective.id), str(prompt.id), str(configuration.id)}
    assert members[str(prompt.id)]["metadata"] == {"source_id": 7}
    assert members[str(configuration.id)]["seed_type"] == "simulated_conversation"
    assert members[str(configuration.id)]["value"] == configuration.value
    stored_configuration = json.loads(members[str(configuration.id)]["value"])
    assert stored_configuration["num_turns"] == 2
    assert stored_configuration["adversarial_chat_system_prompt"]["value"] == "adversarial"
    assert (body["preview"], body["objective_count"], body["has_unlabeled_harm"]) == ("objective", 1, True)
    assert unnamed.status_code == 404


async def test_seed_group_routes_preserve_legacy_configuration_without_reconstruction_async(
    client: AsyncClient, sqlite_instance: MemoryInterface, tmp_path: Path
) -> None:
    group = uuid4()
    prompt = _prompt("related prompt", prompt_group_id=group)
    configuration = SeedEntry(entry=_conversation(prompt_group_id=group))
    configuration.value = json.dumps(
        {"num_turns": 2, "adversarial_chat_system_prompt_path": str(tmp_path / "missing.yaml")}
    )
    configuration.value_sha256 = to_sha256(configuration.value)
    expected_id, expected_value, expected_hash = configuration.id, configuration.value, configuration.value_sha256
    await _store(sqlite_instance, prompt)
    async with await sqlite_instance.get_session_async() as session:
        session.add(configuration)
        await session.commit()

    with (
        patch.object(SeedEntry, "get_seed", side_effect=AssertionError("seed reconstruction")),
        patch.object(Path, "read_text", side_effect=AssertionError("file read")),
        patch.object(SeedPrompt, "render_template_value_silent", side_effect=AssertionError("template rendering")),
    ):
        listed = await client.get(URL, params={"dataset_name": DATASET, "seed_type": "simulated_conversation"})
        detail = await client.get(f"{URL}/{group}", params={"dataset_name": DATASET})

    assert listed.status_code == detail.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["items"][0]["piece_count"] == 2
    assert listed.json()["items"][0]["seed_types"] == ["prompt", "simulated_conversation"]
    members = {member["id"]: member for member in detail.json()["members"]}
    assert set(members) == {str(prompt.id), str(expected_id)}
    assert members[str(expected_id)]["value"] == expected_value
    assert members[str(expected_id)]["value_sha256"] == expected_hash
    assert members[str(expected_id)]["value_url"] is None


async def test_get_seed_group_members_resolves_local_media_without_listing_it(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    group = uuid4()
    with tempfile.TemporaryDirectory() as directory:
        image = Path(directory) / "pic.png"
        audio = Path(directory) / "talk.wav"
        video = Path(directory) / "clip.mp4"
        image.write_bytes(b"png")
        audio.write_bytes(b"wav")
        video.write_bytes(b"mp4")
        text = _prompt("describe the picture", prompt_group_id=group, sequence=1)
        picture = _prompt(str(image), data_type="image_path", prompt_group_id=group, sequence=2)
        speech = _prompt(str(audio), data_type="audio_path", prompt_group_id=group, sequence=3)
        clip = _prompt(str(video), data_type="video_path", prompt_group_id=group, sequence=4)
        await _store(sqlite_instance, text, picture, speech, clip)

        listed = await client.get(URL, params={"dataset_name": DATASET})
        detail = await client.get(f"{URL}/{group}", params={"dataset_name": DATASET})

    assert listed.status_code == detail.status_code == 200
    item = listed.json()["items"][0]
    assert item["preview"] == "describe the picture"
    assert "value_url" not in item
    assert str(image) not in json.dumps(listed.json())
    members = {member["id"]: member for member in detail.json()["members"]}
    assert members[str(text.id)]["value_url"] is None
    assert members[str(text.id)]["value"] == "describe the picture"
    for seed, path in ((picture, image), (speech, audio), (clip, video)):
        member = members[str(seed.id)]
        assert member["value"] == str(path)
        assert member["value_url"].startswith(f"/api/media?path={quote(str(path))}&")


async def test_get_seed_group_members_leaves_a_missing_file_as_the_stored_reference(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    missing = "/tmp/pyrit-seed-detail-missing.png"
    seed = _prompt(missing, data_type="image_path")
    await _store(sqlite_instance, seed)

    detail = await client.get(f"{URL}/{seed.id}", params={"dataset_name": DATASET})

    member = detail.json()["members"][0]
    assert detail.status_code == 200
    assert member["value"] == missing
    assert member["value_url"] == missing


async def test_seed_group_routes_sign_blob_urls_without_azure_credentials(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    blob = "https://account.blob.core.windows.net/container/seed-prompt-entries/clip.mp4"
    signed = f"{blob}?sig=test-only"
    seed = _prompt(blob, data_type="video_path")
    await _store(sqlite_instance, seed)

    with patch(
        "pyrit.backend.mappers.attack_mappers._sign_blob_url_async",
        new_callable=AsyncMock,
        return_value=signed,
    ) as sign:
        listed = await client.get(URL, params={"dataset_name": DATASET})
        # The row shows its first-turn media inline, so listing signs it too.
        assert sign.await_count == 1
        detail = await client.get(f"{URL}/{seed.id}", params={"dataset_name": DATASET})

    member = detail.json()["members"][0]
    assert listed.status_code == detail.status_code == 200
    assert listed.json()["items"][0]["preview_media"] == [
        {"id": str(seed.id), "data_type": "video_path", "value_url": signed}
    ]
    assert member["value"] == blob
    assert member["value_url"] == signed
    assert sign.await_count == 2
