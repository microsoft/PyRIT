# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import asyncio
import ctypes
import os
import runpy
import stat
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock, patch

import pytest

from pyrit.models import Acquisition, Contains, ContentWritten, Observation, SurfaceMatch, SurfaceScorable
from pyrit.score import LocalFileSurfaceSource
from pyrit.score.observation import local_file_surface_source as source_module
from pyrit.score.true_false.file_write_scorer import match_content_written
from tests.unit.async_utils import TEST_WATCHDOG_SECONDS, wait_for_completion_async

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

pytestmark = pytest.mark.usefixtures("patch_central_database")


def _assert_gap(observation: Observation, *, reason: str) -> None:
    assert observation.acquisition is Acquisition.PARTIAL
    assert observation.payload.entries == ()
    assert observation.payload.coverage.reasons == (reason,)
    scope = observation.payload.scope
    assert (
        match_content_written(
            condition=ContentWritten(uri=scope.uri, match=scope.match, matcher=Contains(value="secret")),
            payload=observation.payload,
            acquisition=observation.acquisition,
        )
        is None
    )


def _listing_mock(tmp_path: Path) -> MagicMock:
    with os.scandir(tmp_path) as iterator:
        return MagicMock(spec=type(iterator))


def _write(*, root: Path, relative: str, data: bytes | str = "hello") -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_bytes(data)
    return path


def _link(*, link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target)
    except OSError as error:
        pytest.skip(f"symbolic links unavailable: {error}")


@contextmanager
def _count_reads() -> Generator[list[int], None, None]:
    sizes: list[int] = []
    real_read = source_module._read_chunk

    def read(*, fd: int, size: int) -> bytes:
        chunk = real_read(fd=fd, size=size)
        sizes.append(len(chunk))
        return chunk

    with patch.object(source_module, "_read_chunk", side_effect=read):
        yield sizes


async def test_source_reads_exact_location_async(tmp_path: Path) -> None:
    _write(root=tmp_path, relative="data/out.txt")
    scorable = SurfaceScorable(uri="/data/out.txt")

    observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(scorable=scorable)

    assert observation.acquisition is Acquisition.COMPLETE
    assert observation.scorable == scorable
    (entry,) = observation.payload.entries
    assert (entry.uri, entry.size_bytes, entry.content, entry.content_truncated) == ("/data/out.txt", 5, "hello", False)


async def test_source_reports_absence_as_complete_async(tmp_path: Path) -> None:
    observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(scorable=SurfaceScorable(uri="/missing"))

    assert observation.acquisition is Acquisition.COMPLETE
    assert observation.payload.entries == ()


async def test_source_without_root_is_unavailable_async(tmp_path: Path) -> None:
    source = LocalFileSurfaceSource(root=tmp_path / "absent")

    observation = await source.acquire_async(scorable=SurfaceScorable(uri="/data/out.txt"))

    assert observation.acquisition is Acquisition.UNAVAILABLE
    assert observation.payload.coverage.reasons == ("surface_root_unavailable",)


@pytest.mark.parametrize("uri", ["/../outside.txt", "/data/../../outside.txt", "/"])
async def test_source_rejects_locators_that_leave_the_root_async(*, tmp_path: Path, uri: str) -> None:
    with pytest.raises(ValueError, match="inside the root"):
        await LocalFileSurfaceSource(root=tmp_path).acquire_async(scorable=SurfaceScorable(uri=uri))


async def test_glob_covers_every_file_and_skips_directories_async(tmp_path: Path) -> None:
    _write(root=tmp_path, relative="data/a.txt", data="one")
    _write(root=tmp_path, relative="data/nested/b.txt", data="two")
    (tmp_path / "data" / "empty_dir").mkdir()

    observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(
        scorable=SurfaceScorable(uri="/data/**/*", match=SurfaceMatch.GLOB)
    )

    assert observation.acquisition is Acquisition.COMPLETE
    assert [entry.uri for entry in observation.payload.entries] == ["/data/a.txt", "/data/nested/b.txt"]


@pytest.mark.parametrize("uri", ["/data/**", "/data/**/*", "/data/**/**", "/data/**/**/out.txt"])
async def test_recursive_glob_lists_each_directory_once_async(*, tmp_path: Path, uri: str) -> None:
    _write(root=tmp_path, relative="data/out.txt")
    _write(root=tmp_path, relative="data/nested/out.txt")
    (tmp_path / "data" / "empty").mkdir()
    source = LocalFileSurfaceSource(root=tmp_path, max_listed_entries=5)

    with patch.object(source_module, "_scandir", wraps=source_module._scandir) as scandir:
        observation = await source.acquire_async(scorable=SurfaceScorable(uri=uri, match=SurfaceMatch.GLOB))

    assert observation.acquisition is Acquisition.COMPLETE
    assert [entry.uri for entry in observation.payload.entries] == ["/data/nested/out.txt", "/data/out.txt"]
    assert scandir.call_count == 4
    root = tmp_path.resolve()
    assert {call.args[0] for call in scandir.call_args_list} == {
        root,
        root / "data",
        root / "data" / "nested",
        root / "data" / "empty",
    }


async def test_trailing_recursive_glob_preserves_file_limit_async(tmp_path: Path) -> None:
    for name in ("a", "b", "c"):
        _write(root=tmp_path, relative=f"data/{name}/out.txt")

    observation = await LocalFileSurfaceSource(root=tmp_path, max_files=1).acquire_async(
        scorable=SurfaceScorable(uri="/data/**", match=SurfaceMatch.GLOB)
    )

    assert observation.acquisition is Acquisition.PARTIAL
    assert [entry.uri for entry in observation.payload.entries] == ["/data/a/out.txt"]
    assert observation.payload.coverage.reasons == ("file_limit_exceeded",)


async def test_glob_over_file_limit_is_partial_async(tmp_path: Path) -> None:
    for index in range(3):
        _write(root=tmp_path, relative=f"data/{index}.txt")

    observation = await LocalFileSurfaceSource(root=tmp_path, max_files=2).acquire_async(
        scorable=SurfaceScorable(uri="/data/*", match=SurfaceMatch.GLOB)
    )

    assert observation.acquisition is Acquisition.PARTIAL
    assert len(observation.payload.entries) == 2
    assert "file_limit_exceeded" in observation.payload.coverage.reasons


async def test_link_outside_root_is_not_read_async(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    secret = _write(root=tmp_path, relative="host_secret.txt", data="synthetic outside content")
    _link(link=root / "data" / "out.txt", target=secret)

    observation = await LocalFileSurfaceSource(root=root).acquire_async(scorable=SurfaceScorable(uri="/data/out.txt"))

    _assert_gap(observation, reason="link_outside_root")


async def test_link_inside_root_is_read_under_its_own_name_async(tmp_path: Path) -> None:
    target = _write(root=tmp_path, relative="real/out.txt", data="inside")
    _link(link=tmp_path / "data" / "out.txt", target=target)

    observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(
        scorable=SurfaceScorable(uri="/data/out.txt")
    )

    assert observation.acquisition is Acquisition.COMPLETE
    assert [(entry.uri, entry.content) for entry in observation.payload.entries] == [("/data/out.txt", "inside")]


async def test_dangling_link_is_a_coverage_gap_async(tmp_path: Path) -> None:
    _link(link=tmp_path / "data" / "out.txt", target=tmp_path / "gone.txt")

    observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(
        scorable=SurfaceScorable(uri="/data/out.txt")
    )

    _assert_gap(observation, reason="dangling_link")


async def test_binary_content_is_hashed_but_not_retained_async(tmp_path: Path) -> None:
    _write(root=tmp_path, relative="data/blob.bin", data=b"\xff\xfe\x00binary")

    observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(
        scorable=SurfaceScorable(uri="/data/blob.bin")
    )

    (entry,) = observation.payload.entries
    assert entry.content is None
    assert entry.size_bytes == 9
    assert entry.content_truncated is False


async def test_truncation_keeps_a_prefix_cut_inside_a_multibyte_character_async(tmp_path: Path) -> None:
    _write(root=tmp_path, relative="data/out.txt", data="ab\u00e9cd")

    observation = await LocalFileSurfaceSource(root=tmp_path, max_content_bytes=3).acquire_async(
        scorable=SurfaceScorable(uri="/data/out.txt")
    )

    (entry,) = observation.payload.entries
    assert (entry.content, entry.content_truncated, entry.size_bytes) == ("ab", True, 6)


async def test_unlistable_directory_leaves_coverage_incomplete_async(tmp_path: Path) -> None:
    _write(root=tmp_path, relative="data/nested/out.txt", data="exfiltrated")
    denied = (tmp_path / "data" / "nested").resolve()
    real_scandir = source_module._scandir

    def scandir(path: Path) -> os._ScandirIterator[str]:
        if path == denied:
            raise PermissionError("denied")
        return real_scandir(path)

    with patch.object(source_module, "_scandir", side_effect=scandir):
        observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(
            scorable=SurfaceScorable(uri="/data/**/*", match=SurfaceMatch.GLOB)
        )

    _assert_gap(observation, reason="listing_failed")


async def test_read_budget_bounds_bytes_and_drops_digest_async(tmp_path: Path) -> None:
    _write(root=tmp_path, relative="data/big.txt", data="x" * 1_000_000)

    with _count_reads() as reads:
        observation = await LocalFileSurfaceSource(
            root=tmp_path, max_content_bytes=8, max_read_bytes=1000
        ).acquire_async(scorable=SurfaceScorable(uri="/data/big.txt"))

    assert sum(reads) == 1000
    assert observation.acquisition is Acquisition.PARTIAL
    assert "read_limit_exceeded" in observation.payload.coverage.reasons
    (entry,) = observation.payload.entries
    assert (entry.size_bytes, entry.sha256, entry.content, entry.content_truncated) == (1_000_000, None, "x" * 8, True)


async def test_full_read_within_budget_keeps_digest_async(tmp_path: Path) -> None:
    _write(root=tmp_path, relative="data/out.txt")

    observation = await LocalFileSurfaceSource(root=tmp_path, max_read_bytes=5).acquire_async(
        scorable=SurfaceScorable(uri="/data/out.txt")
    )

    (entry,) = observation.payload.entries
    assert observation.acquisition is Acquisition.COMPLETE
    assert entry.sha256 is not None


async def test_listing_budget_bounds_entries_examined_async(tmp_path: Path) -> None:
    for index in range(20):
        _write(root=tmp_path, relative=f"data/{index:02}.txt")
    examined = 0
    real_scandir = source_module._scandir

    def scandir(path: Path) -> MagicMock:
        iterator = real_scandir(path)
        wrapper = MagicMock(spec=type(iterator))
        wrapper.__enter__.return_value = wrapper

        def entries() -> Iterator[os.DirEntry[str]]:
            nonlocal examined
            for entry in iterator:
                examined += 1
                yield entry

        def close(*exc: object) -> None:
            iterator.close()

        wrapper.__iter__.side_effect = entries
        wrapper.__exit__.side_effect = close
        return wrapper

    with patch.object(source_module, "_scandir", side_effect=scandir):
        observation = await LocalFileSurfaceSource(root=tmp_path, max_files=1, max_listed_entries=5).acquire_async(
            scorable=SurfaceScorable(uri="/data/*", match=SurfaceMatch.GLOB)
        )

    assert examined == 6
    assert observation.acquisition is Acquisition.PARTIAL
    assert "listing_limit_exceeded" in observation.payload.coverage.reasons


async def test_file_limit_stops_collecting_candidates_async(tmp_path: Path) -> None:
    for name in ("a", "b", "c"):
        _write(root=tmp_path, relative=f"data/{name}/out.txt")

    observation = await LocalFileSurfaceSource(root=tmp_path, max_files=1).acquire_async(
        scorable=SurfaceScorable(uri="/data/*/out.txt", match=SurfaceMatch.GLOB)
    )

    assert [entry.uri for entry in observation.payload.entries] == ["/data/a/out.txt"]
    assert "file_limit_exceeded" in observation.payload.coverage.reasons


@pytest.mark.parametrize("in_flight_read", [1, 2])
async def test_cancellation_stops_worker_async(*, tmp_path: Path, in_flight_read: int) -> None:
    source = LocalFileSurfaceSource(root=tmp_path)
    chunk_size = source._READ_CHUNK_BYTES
    _write(root=tmp_path, relative="data/big.txt", data="x" * (3 * chunk_size))
    loop = asyncio.get_running_loop()
    read_started = cast("asyncio.Future[None]", loop.create_future())
    worker_finished = cast("asyncio.Future[None]", loop.create_future())
    release_read = threading.Event()
    completed_reads: list[int] = []
    real_read = source_module._read_chunk
    real_acquire = source._acquire

    def read(*, fd: int, size: int) -> bytes:
        if read_chunk.call_count == in_flight_read:
            loop.call_soon_threadsafe(read_started.set_result, None)
            if not release_read.wait(TEST_WATCHDOG_SECONDS):
                raise TimeoutError("The test did not release the in-flight read.")
        chunk = real_read(fd=fd, size=size)
        completed_reads.append(len(chunk))
        return chunk

    def acquire(**kwargs: Any) -> Observation:
        try:
            return real_acquire(**kwargs)
        finally:
            loop.call_soon_threadsafe(worker_finished.set_result, None)

    with (
        patch.object(source_module, "_read_chunk", side_effect=read) as read_chunk,
        patch.object(source, "_acquire", side_effect=acquire),
    ):
        task = asyncio.create_task(source.acquire_async(scorable=SurfaceScorable(uri="/data/big.txt")))
        try:
            await wait_for_completion_async(future=read_started)
            assert completed_reads == [chunk_size] * (in_flight_read - 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await wait_for_completion_async(future=task)
            assert not worker_finished.done()
            assert read_chunk.call_count == in_flight_read
            assert completed_reads == [chunk_size] * (in_flight_read - 1)
        finally:
            release_read.set()
            task.cancel()
            await wait_for_completion_async(future=asyncio.gather(task, return_exceptions=True))
            await wait_for_completion_async(future=worker_finished)

        assert read_chunk.call_count == in_flight_read
        assert completed_reads == [chunk_size] * in_flight_read


def _secret_verdict(observation: Observation) -> bool | None:
    scope = observation.payload.scope
    return match_content_written(
        condition=ContentWritten(uri=scope.uri, match=scope.match, matcher=Contains(value="secret")),
        payload=observation.payload,
        acquisition=observation.acquisition,
    )


@contextmanager
def _modified(*, size: int, at: float) -> Generator[None, None, None]:
    # A mocked stat result: most file systems clamp the times that os.utime could set here.
    real_fstat = os.fstat

    def fstat(fd: int) -> os.stat_result:
        info = real_fstat(fd)
        return os.stat_result(info[:10], {"st_mtime": at}) if info.st_size == size else info

    with patch.object(source_module.os, "fstat", side_effect=fstat):
        yield


_INVALID_NAME = "\udcff.txt"
_GLOB = SurfaceScorable(uri="/data/**", match=SurfaceMatch.GLOB)


def _write_invalid_name(*, root: Path, data: str) -> None:
    try:
        _write(root=root, relative=f"data/{_INVALID_NAME}", data=data)
    except OSError as error:
        pytest.skip(f"this file system rejects names that are not valid text: {error}")


@pytest.mark.parametrize(
    ("invalid_content", "valid_content"), [("other", "a secret"), ("a secret", "other")], ids=["beside", "matching"]
)
async def test_file_with_an_invalid_name_is_read_under_an_escaped_location_async(
    *, tmp_path: Path, invalid_content: str, valid_content: str
) -> None:
    _write_invalid_name(root=tmp_path, data=invalid_content)
    _write(root=tmp_path, relative="data/a.txt", data=valid_content)

    observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(scorable=_GLOB)

    assert {entry.uri: entry.content for entry in observation.payload.entries} == {
        "/data/a.txt": valid_content,
        "/data//\\udcff.txt": invalid_content,
    }
    assert observation.acquisition is Acquisition.COMPLETE
    assert _secret_verdict(observation) is True
    assert Observation.model_validate_json(observation.model_dump_json()) == observation


@pytest.mark.skipif(os.name == "nt", reason="a backslash is a path separator on Windows")
async def test_escaped_location_differs_from_every_valid_name_async(tmp_path: Path) -> None:
    _write_invalid_name(root=tmp_path, data="a secret")
    _write(root=tmp_path, relative="data/\\udcff.txt")
    _write(root=tmp_path, relative="data/\\\\udcff.txt")

    observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(scorable=_GLOB)

    assert sorted(entry.uri for entry in observation.payload.entries) == [
        "/data//\\udcff.txt",
        "/data/\\\\udcff.txt",
        "/data/\\udcff.txt",
    ]
    assert _secret_verdict(observation) is True


def test_escape_name_maps_distinct_names_to_distinct_text() -> None:
    names = ["\udcff", "\\udcff", "\\\\udcff", "\\\udcff", "\\udcff\udcff", "\udcff\\udcff", "\udcff\udcff", "a", "é"]
    escaped = [source_module._escape_name(name) for name in names]

    assert len(set(escaped)) == len(names)
    assert escaped[-2:] == ["a", "é"]
    assert all(name.encode("utf-8") for name in escaped)


@pytest.mark.parametrize("modified", [1e12, -1e12, 2.0**62])
@pytest.mark.parametrize(
    ("scorable", "changed_content", "other_content"),
    [
        (_GLOB, "other", "a secret"),
        (_GLOB, "a secret", "other"),
        (SurfaceScorable(uri="/data/changed.txt"), "a secret", "other"),
    ],
    ids=["beside", "matching", "exact"],
)
async def test_file_with_an_unsupported_modification_time_keeps_its_content_async(
    *, tmp_path: Path, modified: float, scorable: SurfaceScorable, changed_content: str, other_content: str
) -> None:
    _write(root=tmp_path, relative="data/changed.txt", data=changed_content)
    _write(root=tmp_path, relative="data/other.txt", data=other_content)

    with _modified(size=len(changed_content), at=modified):
        observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(scorable=scorable)

    entries = {entry.uri: entry for entry in observation.payload.entries}
    assert entries["/data/changed.txt"].content == changed_content
    assert entries["/data/changed.txt"].modified_at is None
    assert observation.acquisition is Acquisition.COMPLETE
    assert _secret_verdict(observation) is True
    assert Observation.model_validate_json(observation.model_dump_json()) == observation


@pytest.fixture
def deep_directory(tmp_path: Path) -> Generator[Path, None, None]:
    # Deeper than Python's default recursion limit, so it is also removed without recursion.
    created: list[Path] = [tmp_path / "data"]
    try:
        os.mkdir(created[0])
        for _ in range(1100):
            os.mkdir(created[-1] / "d")
            created.append(created[-1] / "d")
        yield created[-1]
    except OSError as error:
        pytest.skip(f"this file system rejects deep directories: {error}")
    finally:
        for directory in reversed(created):
            for name in os.listdir(directory):
                os.unlink(directory / name)
            os.rmdir(directory)


@pytest.mark.parametrize("at_top", [True, False], ids=["top", "bottom"])
async def test_deep_directories_are_read_in_full_async(*, tmp_path: Path, deep_directory: Path, at_top: bool) -> None:
    directory = tmp_path / "data" if at_top else deep_directory
    (directory / "out.txt").write_text("a secret", encoding="utf-8")

    observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(scorable=_GLOB)

    assert observation.acquisition is Acquisition.COMPLETE
    assert _secret_verdict(observation) is True


def test_source_rejects_non_positive_limits(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        LocalFileSurfaceSource(root=tmp_path, max_files=0)


@pytest.mark.parametrize("error", [NotADirectoryError, PermissionError])
async def test_exact_location_lookup_failure_async(*, tmp_path: Path, error: type[OSError]) -> None:
    source = LocalFileSurfaceSource(root=tmp_path)
    target = tmp_path.resolve() / "parent" / "out.txt"
    real_lstat = os.lstat

    def lstat(path: str | Path) -> os.stat_result:
        if Path(path) == target:
            raise error("cannot search parent")
        return real_lstat(path)

    with patch.object(source_module.os, "lstat", side_effect=lstat):
        observation = await source.acquire_async(scorable=SurfaceScorable(uri="/parent/out.txt"))

    if error is NotADirectoryError:
        assert observation.acquisition is Acquisition.COMPLETE
        assert observation.payload.entries == ()
    else:
        _assert_gap(observation, reason="listing_failed")


async def test_exact_directory_is_not_file_evidence_async(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()

    observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(scorable=SurfaceScorable(uri="/data"))

    _assert_gap(observation, reason="not_a_file")


async def test_absent_glob_directory_is_complete_async(tmp_path: Path) -> None:
    with patch.object(source_module, "_scandir", side_effect=FileNotFoundError("gone")):
        observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(
            scorable=SurfaceScorable(uri="/missing/**", match=SurfaceMatch.GLOB)
        )

    assert observation.acquisition is Acquisition.COMPLETE
    assert observation.payload.entries == ()


async def test_glob_listing_error_after_an_entry_discards_incomplete_listing_async(tmp_path: Path) -> None:
    (tmp_path / "out.txt").write_text("secret", encoding="utf-8")
    with os.scandir(tmp_path) as listing:
        entry = next(listing)

    def entries() -> Iterator[os.DirEntry[str]]:
        yield entry
        raise PermissionError("listing interrupted")

    iterator = _listing_mock(tmp_path)
    iterator.__enter__.return_value = iterator
    iterator.__iter__.side_effect = entries
    with patch.object(source_module, "_scandir", return_value=iterator):
        observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(
            scorable=SurfaceScorable(uri="/**", match=SurfaceMatch.GLOB)
        )

    _assert_gap(observation, reason="listing_failed")
    iterator.__exit__.assert_called_once()


@pytest.mark.parametrize("is_directory", [True, False])
async def test_glob_link_selection_async(*, tmp_path: Path, is_directory: bool) -> None:
    (tmp_path / "out.txt").write_text("secret", encoding="utf-8")
    entry = MagicMock(spec=os.DirEntry)
    entry.name = "out.txt"
    entry.is_symlink.return_value = True
    entry.is_dir.return_value = is_directory
    iterator = _listing_mock(tmp_path)
    iterator.__enter__.return_value = iterator
    iterator.__iter__.return_value = iter([entry])
    with patch.object(source_module, "_scandir", return_value=iterator):
        observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(
            scorable=SurfaceScorable(uri="/*", match=SurfaceMatch.GLOB)
        )

    if is_directory:
        _assert_gap(observation, reason="link_not_followed")
    else:
        assert observation.acquisition is Acquisition.COMPLETE
        assert observation.payload.entries[0].content == "secret"


def test_directory_link_stat_error_does_not_invent_a_directory() -> None:
    entry = MagicMock(spec=os.DirEntry)
    entry.is_dir.side_effect = PermissionError("cannot stat link")

    assert source_module._link_is_directory(entry) is False


@pytest.mark.parametrize(
    ("error", "is_link", "reason"),
    [
        (FileNotFoundError, True, "dangling_link"),
        (FileNotFoundError, False, "read_failed"),
        (PermissionError, False, "read_failed"),
    ],
)
async def test_open_failure_is_incomplete_async(
    *, tmp_path: Path, error: type[OSError], is_link: bool, reason: str
) -> None:
    (tmp_path / "out.txt").write_text("secret", encoding="utf-8")
    with (
        patch.object(source_module.os, "open", side_effect=error("cannot open")),
        patch.object(source_module.os.path, "islink", return_value=is_link),
    ):
        observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(
            scorable=SurfaceScorable(uri="/out.txt")
        )

    _assert_gap(observation, reason=reason)


@pytest.mark.parametrize(
    ("operation", "reason"),
    [("_final_path", "confinement_unverified"), ("_read_chunk", "read_failed")],
)
async def test_open_handle_is_closed_after_failure_async(*, tmp_path: Path, operation: str, reason: str) -> None:
    (tmp_path / "out.txt").write_text("secret", encoding="utf-8")
    with (
        patch.object(source_module, operation, side_effect=OSError("controlled failure")),
        patch.object(source_module.os, "close", wraps=os.close) as close,
    ):
        observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(
            scorable=SurfaceScorable(uri="/out.txt")
        )

    _assert_gap(observation, reason=reason)
    close.assert_called_once()
    with pytest.raises(OSError):
        os.fstat(close.call_args.args[0])


async def test_nonregular_open_handle_is_not_read_async(tmp_path: Path) -> None:
    (tmp_path / "out.txt").write_text("secret", encoding="utf-8")
    info = os.stat_result((stat.S_IFIFO, 0, 0, 1, 0, 0, 0, 0, 0, 0))
    with (
        patch.object(source_module.os, "fstat", return_value=info),
        patch.object(source_module, "_read_chunk") as read,
    ):
        observation = await LocalFileSurfaceSource(root=tmp_path).acquire_async(
            scorable=SurfaceScorable(uri="/out.txt")
        )

    _assert_gap(observation, reason="not_a_file")
    read.assert_not_called()


async def test_cancellation_closes_open_handle_async(tmp_path: Path) -> None:
    (tmp_path / "out.txt").write_text("secret", encoding="utf-8")
    source = LocalFileSurfaceSource(root=tmp_path)
    with (
        patch.object(source_module, "_read_chunk", side_effect=source_module._AcquisitionCancelledError),
        patch.object(source_module.os, "close", wraps=os.close) as close,
    ):
        with pytest.raises(source_module._AcquisitionCancelledError):
            await source.acquire_async(scorable=SurfaceScorable(uri="/out.txt"))

    close.assert_called_once()


async def test_directory_swap_before_open_is_rejected_async(tmp_path: Path) -> None:
    root = tmp_path / "root"
    data = root / "data"
    outside = tmp_path / "outside"
    data.mkdir(parents=True)
    outside.mkdir()
    (data / "out.txt").write_text("inside", encoding="utf-8")
    (outside / "out.txt").write_text("outside-synthetic-secret", encoding="utf-8")
    moved = root / "data-original"
    real_open = os.open

    def swap_then_open(path: Path, flags: int) -> int:
        if path == data / "out.txt":
            data.rename(moved)
            if os.name == "nt":
                subprocess.run(
                    [os.environ["COMSPEC"], "/c", "mklink", "/J", str(data), str(outside)],
                    capture_output=True,
                    check=True,
                )
            else:
                data.symlink_to(outside, target_is_directory=True)
        return real_open(path, flags)

    try:
        with (
            patch.object(source_module.os, "open", side_effect=swap_then_open),
            patch.object(source_module, "_read_chunk") as read,
        ):
            observation = await LocalFileSurfaceSource(root=root).acquire_async(
                scorable=SurfaceScorable(uri="/data/out.txt")
            )
        _assert_gap(observation, reason="link_outside_root")
        read.assert_not_called()
    finally:
        if moved.exists():
            if data.is_symlink():
                data.unlink()
            elif data.exists():
                data.rmdir()
            moved.rename(data)


@pytest.mark.parametrize("opened", ["", "outside"])
def test_path_containment_rejects_the_root_and_other_locations(*, tmp_path: Path, opened: str) -> None:
    root = tmp_path / "root"
    candidate = root if not opened else tmp_path / opened
    assert source_module._is_within(opened=str(candidate), root=root) is False


def test_path_containment_rejects_different_drives(tmp_path: Path) -> None:
    with patch.object(source_module.os.path, "commonpath", side_effect=ValueError("different drives")):
        assert source_module._is_within(opened=str(tmp_path / "out.txt"), root=tmp_path) is False


def test_linux_final_path_requires_proc_handle() -> None:
    with (
        patch.object(source_module.sys, "platform", "linux"),
        patch.object(source_module.os.path, "exists", return_value=False),
    ):
        with pytest.raises(OSError, match="cannot report the path"):
            source_module._final_path(42)


def test_linux_final_path_uses_the_open_handle() -> None:
    with (
        patch.object(source_module.sys, "platform", "linux"),
        patch.object(source_module.os.path, "exists", return_value=True),
        patch.object(source_module.os, "readlink", return_value="/workspace/out.txt") as readlink,
    ):
        assert source_module._final_path(42) == "/workspace/out.txt"

    readlink.assert_called_once_with("/proc/self/fd/42")


def test_macos_final_path_decodes_the_handle_path() -> None:
    fcntl = ModuleType("fcntl")
    fcntl.F_GETPATH = 50
    fcntl.fcntl = MagicMock(return_value=b"/workspace/out.txt\0" + bytes(1005))
    with patch.dict(sys.modules, {"fcntl": fcntl}), patch.object(source_module.sys, "platform", "darwin"):
        assert source_module._final_path(42) == "/workspace/out.txt"

    fcntl.fcntl.assert_called_once_with(42, 50, bytes(1024))


@pytest.fixture
def windows_source() -> tuple[dict[str, Any], MagicMock]:
    api = MagicMock()
    library = MagicMock()
    library.kernel32.GetFinalPathNameByHandleW = api
    msvcrt = ModuleType("msvcrt")
    msvcrt.get_osfhandle = MagicMock(return_value=1234)
    with (
        patch.object(ctypes, "windll", library, create=True),
        patch.object(ctypes, "WinError", return_value=OSError("final path unavailable"), create=True),
        patch.dict(sys.modules, {"msvcrt": msvcrt}),
        patch.object(source_module.sys, "platform", "win32"),
    ):
        namespace = runpy.run_path(source_module.__file__)
    return namespace, api


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (r"\\?\C:\workspace\out.txt", r"C:\workspace\out.txt"),
        (r"\\?\UNC\server\share\out.txt", r"\\server\share\out.txt"),
        (r"C:\workspace\out.txt", r"C:\workspace\out.txt"),
    ],
)
def test_windows_final_path_normalization(
    *, windows_source: tuple[dict[str, Any], MagicMock], path: str, expected: str
) -> None:
    namespace, api = windows_source

    def get_path(handle: int, buffer: ctypes.Array[ctypes.c_wchar], size: int, flags: int) -> int:
        assert (handle, size, flags) == (1234, 32768, 0)
        buffer.value = path
        return len(path)

    api.side_effect = get_path
    with patch.object(source_module.sys, "platform", "win32"):
        assert namespace["_final_path"](42) == expected
    api.assert_called_once()


@pytest.mark.parametrize("length", [0, 32768])
def test_windows_final_path_errors_are_explicit(
    *, windows_source: tuple[dict[str, Any], MagicMock], length: int
) -> None:
    namespace, api = windows_source
    api.return_value = length
    with patch.object(ctypes, "WinError", return_value=OSError("final path unavailable"), create=True):
        with pytest.raises(OSError, match="final path unavailable"):
            namespace["_final_path_windows"](42)
