# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for persisting the loose content a score is anchored on.

``score_text_async`` scores content that was never a conversation turn, so before
``ScorableContentEntries`` the score's anchor resolved to nothing.
"""

import asyncio
import hashlib
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from sqlalchemy.dialects import mssql
from unit.async_utils import TEST_WATCHDOG_SECONDS

from pyrit.memory import AzureBlobStorageIO, MemoryInterface, StorageIO
from pyrit.memory.memory_models import ScorableContentEntry, ScoreEntry
from pyrit.models import (
    ComponentIdentifier,
    ContentEntryScorable,
    ContentScorable,
    Score,
)
from pyrit.score import MessageScorableResolver


def _scorer_id() -> ComponentIdentifier:
    return ComponentIdentifier(class_name="TestScorer", class_module="tests.unit.memory")


def _content_score(content: ContentScorable, *, value: str = "true") -> Score:
    return Score(
        id=uuid4(),
        score_value=value,
        score_type="true_false",
        score_rationale="because",
        scorer_class_identifier=_scorer_id(),
        scorable=content,
    )


async def test_loose_content_is_persisted_and_anchor_becomes_a_reference(sqlite_instance: MemoryInterface):
    content = ContentScorable(value="loose text", data_type="text")
    score = _content_score(content)

    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))

    # The in-hand score now names the stored row rather than carrying the payload.
    assert isinstance(score.scorable, ContentEntryScorable)

    stored = (await sqlite_instance.get_scores_async(score_ids=[str(score.id)]))[0]
    assert isinstance(stored.scorable, ContentEntryScorable)
    assert (await sqlite_instance.get_scorable_content_async(content_ids=[stored.scorable.content_id])) == {
        stored.scorable.content_id: content
    }


async def test_scores_over_the_same_content_share_one_row(sqlite_instance: MemoryInterface):
    content = ContentScorable(value="shared text")
    scores = [_content_score(content), _content_score(content, value="false")]

    (await sqlite_instance.add_scores_to_memory_async(scores=scores))

    anchors = {score.scorable.content_id for score in scores}  # type: ignore[union-attr]
    assert len(anchors) == 1
    assert len(sqlite_instance._query_entries(ScorableContentEntry)) == 1


async def test_content_reference_is_promoted_to_a_foreign_key_column(sqlite_instance: MemoryInterface):
    score = _content_score(ContentScorable(value="joinable text"))

    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))

    entry = sqlite_instance._query_entries(ScoreEntry, conditions=ScoreEntry.id == score.id)[0]
    # The id is promoted out of the JSON so the reference is enforced and joinable.
    assert entry.scorable_content_id == score.scorable.content_id  # type: ignore[union-attr]
    assert entry.scorable["content_id"] == str(entry.scorable_content_id)


async def test_message_anchored_score_leaves_the_content_column_null(sqlite_instance: MemoryInterface):
    score = Score(
        id=uuid4(),
        score_value="true",
        score_type="true_false",
        score_rationale="because",
        scorer_class_identifier=_scorer_id(),
    )

    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))

    entry = sqlite_instance._query_entries(ScoreEntry, conditions=ScoreEntry.id == score.id)[0]
    assert entry.scorable_content_id is None


async def test_unicode_content_round_trips_with_sha256(sqlite_instance: MemoryInterface):
    content = ContentScorable(value="Zażółć gęślą jaźń — 你好")
    score = _content_score(content)

    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))

    entry = sqlite_instance._query_entries(ScorableContentEntry)[0]
    assert entry.value == content.value
    assert entry.value_sha256 == hashlib.sha256(content.value.encode("utf-8")).hexdigest()
    assert (await sqlite_instance.get_scorable_content_async(content_ids=[entry.id]))[entry.id] == content


def test_content_value_uses_unicode_on_sql_server():
    column_type = ScorableContentEntry.__table__.c.value.type.compile(dialect=mssql.dialect())

    assert column_type.startswith("NVARCHAR")


def test_sync_persistence_rejects_unmanaged_file_content(
    sqlite_instance: MemoryInterface,
    tmp_path: Path,
):
    source = tmp_path / "source.png"
    source.write_bytes(b"image")

    with (
        pytest.warns(DeprecationWarning, match="add_scores_to_memory"),
        pytest.raises(ValueError, match="add_scores_to_memory_async"),
    ):
        sqlite_instance.add_scores_to_memory(
            scores=[_content_score(ContentScorable(value=str(source), data_type="image_path"))]
        )


async def test_file_content_is_copied_hashed_shared_and_resolvable(
    sqlite_instance: MemoryInterface,
    tmp_path: Path,
):
    source = tmp_path / "source.png"
    image_bytes = b"\x89PNG durable evidence"
    source.write_bytes(image_bytes)
    content = ContentScorable(value=str(source), data_type="image_path")
    scores = [_content_score(content), _content_score(content, value="false")]

    await sqlite_instance.add_scores_to_memory_async(scores=scores)

    assert all(isinstance(score.scorable, ContentEntryScorable) for score in scores)
    assert scores[0].scorable == scores[1].scorable
    entries = sqlite_instance._query_entries(ScorableContentEntry)
    assert len(entries) == 1
    entry = entries[0]
    assert entry.value_sha256 == hashlib.sha256(image_bytes).hexdigest()

    stored_content = (await sqlite_instance.get_scorable_content_async(content_ids=[entry.id]))[entry.id]
    managed_path = Path(stored_content.value)
    assert managed_path != source
    assert "scorable-content-entries" in managed_path.parts
    assert managed_path.read_bytes() == image_bytes

    source.unlink()
    resolved = await MessageScorableResolver().resolve_async(
        scorable=scores[0].scorable,  # type: ignore[arg-type]
        memory=sqlite_instance,
    )
    assert Path(resolved.get_piece().converted_value).read_bytes() == image_bytes


async def test_file_content_missing_source_fails_before_database_write(
    sqlite_instance: MemoryInterface,
    tmp_path: Path,
):
    missing = tmp_path / "missing.wav"
    score = _content_score(ContentScorable(value=str(missing), data_type="audio_path"))

    with pytest.raises(FileNotFoundError, match="missing.wav"):
        await sqlite_instance.add_scores_to_memory_async(scores=[score])

    assert (await sqlite_instance.get_scores_async(score_ids=[str(score.id)])) == []
    assert sqlite_instance._query_entries(ScorableContentEntry) == []


async def test_file_content_uses_configured_azure_results_storage(
    sqlite_instance: MemoryInterface,
    tmp_path: Path,
):
    source = tmp_path / "source.bin"
    content_bytes = b"binary evidence"
    source.write_bytes(content_bytes)
    digest = hashlib.sha256(content_bytes).hexdigest()
    storage = AsyncMock(spec=StorageIO)
    storage.canonical_path.side_effect = AzureBlobStorageIO.__new__(AzureBlobStorageIO).canonical_path
    results_path = "https://account.blob.core.windows.net/container/results"
    score = _content_score(ContentScorable(value=str(source), data_type="binary_path"))

    with (
        patch.object(sqlite_instance, "results_path", results_path),
        patch.object(sqlite_instance, "results_storage_io", storage),
    ):
        await sqlite_instance.add_scores_to_memory_async(scores=[score])

    expected_path = f"{results_path}/scorable-content-entries/binaries/{digest}.bin"
    storage.write_file_async.assert_awaited_once_with(expected_path, content_bytes)
    entry = sqlite_instance._query_entries(ScorableContentEntry)[0]
    assert entry.value == expected_path
    assert entry.value_sha256 == digest


@pytest.mark.parametrize("name", ["report;v2.pdf", "report%3Bv2.pdf"])
async def test_copy_preserves_blob_extension_after_semicolon_async(
    *, sqlite_instance: MemoryInterface, name: str
) -> None:
    results_path = "https://account.blob.core.windows.net/container"
    source = f"{results_path}/prompt-memory-entries/{name}?sv=example"
    storage = AsyncMock(spec=StorageIO)
    storage.read_file_async.return_value = b"binary evidence"
    storage.path_exists_async.return_value = True
    with (
        patch.object(sqlite_instance, "results_path", results_path),
        patch.object(sqlite_instance, "results_storage_io", storage),
    ):
        prepared = await sqlite_instance._prepare_scorable_content_async(
            scorable=ContentScorable(value=source, data_type="binary_path")
        )

    storage.read_file_async.assert_awaited_once_with(source)
    assert prepared.stored.value.endswith(".pdf")


async def test_failed_media_copy_cancels_the_other_copies_async(
    sqlite_instance: MemoryInterface, tmp_path: Path
) -> None:
    sibling_started = asyncio.Event()
    sibling_cancelled = asyncio.Event()
    failure = OSError("disk full")
    first = ContentScorable(value=str(tmp_path / "first.png"), data_type="image_path")
    second = ContentScorable(value=str(tmp_path / "second.png"), data_type="image_path")

    async def prepare_async(*, scorable: ContentScorable) -> object:
        if scorable == first:
            sibling_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                sibling_cancelled.set()
                raise
        await asyncio.wait_for(sibling_started.wait(), timeout=TEST_WATCHDOG_SECONDS)
        raise failure

    with (
        patch.object(sqlite_instance, "_prepare_scorable_content_async", side_effect=prepare_async),
        pytest.raises(OSError, match="disk full") as exc_info,
    ):
        await sqlite_instance.add_scores_to_memory_async(scores=[_content_score(first), _content_score(second)])

    assert exc_info.value is failure
    assert sibling_cancelled.is_set()
    assert sqlite_instance._query_entries(ScoreEntry) == []
