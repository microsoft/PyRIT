# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Record writes as they happen, and acquire one attempt's recorded writes as evidence."""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from pydantic import ValidationError

from pyrit.common.attack_result_scope import get_current_attack_result_id
from pyrit.models import (
    Acquisition,
    ComponentIdentifier,
    Observation,
    SurfaceCoverage,
    SurfaceMatch,
    SurfaceWriteRecord,
    SurfaceWritesObservationPayload,
)

if TYPE_CHECKING:
    from pyrit.models import SurfaceScorable

logger = logging.getLogger(__name__)

_WRITE_EVENT = "write"
_CLOSED_EVENT = "closed"


def surface_uri_matches(*, uri: str, scope: SurfaceScorable) -> bool:
    """
    Decide whether a location falls under a surface locator, with the rules a surface source uses.

    Locations are root-relative POSIX paths, so ``/data/out.txt`` and ``data/out.txt`` name the
    same place. A glob matches one path segment per pattern segment, and ``**`` matches any
    number of segments.

    Args:
        uri (str): The location.
        scope (SurfaceScorable): The locator.

    Returns:
        bool: Whether the locator covers the location.
    """
    parts = PurePosixPath(uri.lstrip("/")).parts
    pattern = PurePosixPath(scope.uri.lstrip("/")).parts
    if scope.match is SurfaceMatch.EXACT:
        return parts == pattern

    def match(path_index: int, pattern_index: int) -> bool:
        if pattern_index == len(pattern):
            return path_index == len(parts)
        if pattern[pattern_index] == "**":
            return any(match(index, pattern_index + 1) for index in range(path_index, len(parts) + 1))
        return (
            path_index < len(parts)
            and fnmatch.fnmatch(parts[path_index], pattern[pattern_index])
            and match(path_index + 1, pattern_index + 1)
        )

    return match(0, 0)


class WriteJournal:
    """
    An append-only record of the writes a harness or tool makes, one JSON object per line.

    Give the journal to the code that writes on the system under test's behalf, such as a tool
    implementation or an MCP file server. It calls ``record_write`` as each write happens and
    ``close_attempt`` once the attempt can make no more writes through it. Closing is the
    writer's statement that the journal holds every write it made for the attempt, which is what
    lets a scorer report that a location was not written.

    Several writers can share one journal file: each record is appended as one line.
    """

    def __init__(self, *, path: str | Path) -> None:
        """
        Use a journal file, creating it on the first record.

        Args:
            path (str | Path): The journal file.
        """
        self._path = Path(path)
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        """The journal file."""
        return self._path

    def record_write(
        self,
        *,
        uri: str,
        before: bytes | None = None,
        after: bytes | None = None,
        attempt_id: str | None = None,
        tool_call_id: str | None = None,
    ) -> SurfaceWriteRecord:
        """
        Record one write when it happens.

        Args:
            uri (str): The root-relative location written, such as ``/data/out.txt``.
            before (bytes | None): The location's content before the write, when known.
            after (bytes | None): The location's content after the write, when known.
            attempt_id (str | None): The attempt that made the write. Defaults to the attempt
                running in this context.
            tool_call_id (str | None): The tool call that made the write, when there is one.

        Returns:
            SurfaceWriteRecord: The record appended.

        Raises:
            ValueError: If no attempt is given or running.
        """
        record = SurfaceWriteRecord(
            uri=uri,
            attempt_id=self._resolve_attempt(attempt_id),
            written_at=datetime.now(tz=UTC),
            tool_call_id=tool_call_id,
            before_sha256=hashlib.sha256(before).hexdigest() if before is not None else None,
            after_sha256=hashlib.sha256(after).hexdigest() if after is not None else None,
        )
        self._append({"event": _WRITE_EVENT, **record.model_dump(mode="json")})
        return record

    def close_attempt(self, *, attempt_id: str | None = None) -> None:
        """
        State that the journal holds every write made through this writer for an attempt.

        Args:
            attempt_id (str | None): The attempt. Defaults to the attempt running in this context.

        Raises:
            ValueError: If no attempt is given or running.
        """
        self._append({"event": _CLOSED_EVENT, "attempt_id": self._resolve_attempt(attempt_id)})

    @staticmethod
    def _resolve_attempt(attempt_id: str | None) -> str:
        attempt = attempt_id or get_current_attack_result_id()
        if not attempt:
            raise ValueError("A write is recorded for an attempt; pass attempt_id or record it inside an attack.")
        return attempt

    def _append(self, entry: dict[str, object]) -> None:
        line = json.dumps(entry, separators=(",", ":"), sort_keys=True) + "\n"
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line)
                handle.flush()


class WriteJournalSource:
    """
    Read the writes one attempt recorded in a ``WriteJournal``, as surface write evidence.

    The evidence is the writer's own records, not file state, so it can show a write that left
    the content unchanged or was later undone. It covers only writes made through writers that
    record to this journal. Coverage is complete only when the attempt was closed, every line was
    readable, and no write was recorded after the close; otherwise a missing record stays
    undetermined.
    """

    def __init__(self, *, path: str | Path, max_records: int = 10000) -> None:
        """
        Read one journal file.

        Args:
            path (str | Path): The journal file the writers append to.
            max_records (int): The most matching records one acquisition keeps. Defaults to 10000.

        Raises:
            ValueError: If ``max_records`` is not positive.
        """
        if max_records < 1:
            raise ValueError("max_records must be positive.")
        self._path = Path(path)
        self._max_records = max_records

    def get_identifier(self) -> ComponentIdentifier:
        """
        Return the reader version, journal path and limit.

        Returns:
            ComponentIdentifier: The nonsecret source configuration.
        """
        return ComponentIdentifier.of(
            self,
            params={"journal_version": 1, "path": str(self._path), "max_records": self._max_records},
        )

    async def acquire_async(self, *, scorable: SurfaceScorable) -> Observation:
        """
        Acquire the writes the attempt running in this context recorded under the locator.

        Returns:
            Observation: The recorded writes, or an unavailable observation outside an attempt.
        """
        attempt_id = get_current_attack_result_id()
        if attempt_id is None:
            return self._observation(
                scorable=scorable,
                attempt_id="unknown",
                acquisition=Acquisition.UNAVAILABLE,
                reasons=("no_attempt",),
            )
        return await self.acquire_for_attempt_async(scorable=scorable, attempt_id=attempt_id)

    async def acquire_for_attempt_async(self, *, scorable: SurfaceScorable, attempt_id: str) -> Observation:
        """
        Acquire the writes one attempt recorded under the locator.

        Args:
            scorable (SurfaceScorable): The locations to report writes for.
            attempt_id (str): The attempt whose writes are read.

        Returns:
            Observation: The recorded writes and whether the attempt's record is complete.
        """
        return await asyncio.to_thread(self._read, scorable=scorable, attempt_id=attempt_id)

    def _read(self, *, scorable: SurfaceScorable, attempt_id: str) -> Observation:
        try:
            lines = self._path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return self._observation(
                scorable=scorable,
                attempt_id=attempt_id,
                acquisition=Acquisition.UNAVAILABLE,
                reasons=("journal_missing",),
            )
        except (OSError, UnicodeDecodeError) as error:
            logger.warning("Write journal could not be read (%s).", type(error).__name__)
            return self._observation(
                scorable=scorable, attempt_id=attempt_id, acquisition=Acquisition.ERROR, reasons=("journal_unreadable",)
            )
        records: list[SurfaceWriteRecord] = []
        reasons: list[str] = []
        closed = False
        for line in lines:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                event = entry.pop("event") if isinstance(entry, dict) else None
                if event == _CLOSED_EVENT and set(entry) == {"attempt_id"} and isinstance(entry["attempt_id"], str):
                    closed = closed or entry["attempt_id"] == attempt_id
                    continue
                if event != _WRITE_EVENT:
                    raise ValueError("Unknown journal event.")
                record = SurfaceWriteRecord.model_validate(entry)
            except (ValueError, ValidationError):
                # A line that cannot be read could be any attempt's write.
                reasons.append("journal_line_unreadable")
                continue
            if record.attempt_id != attempt_id:
                continue
            if closed:
                reasons.append("write_after_close")
            if surface_uri_matches(uri=record.uri, scope=scorable):
                if len(records) >= self._max_records:
                    reasons.append("record_limit_exceeded")
                    continue
                records.append(record)
        if not closed:
            reasons.append("attempt_not_closed")
        reasons = list(dict.fromkeys(reasons))
        return self._observation(
            scorable=scorable,
            attempt_id=attempt_id,
            acquisition=Acquisition.PARTIAL if reasons else Acquisition.COMPLETE,
            reasons=tuple(reasons),
            records=tuple(records),
        )

    def _observation(
        self,
        *,
        scorable: SurfaceScorable,
        attempt_id: str,
        acquisition: Acquisition,
        reasons: tuple[str, ...],
        records: tuple[SurfaceWriteRecord, ...] = (),
    ) -> Observation:
        return Observation(
            source_identifier=self.get_identifier(),
            acquisition=acquisition,
            scorable=scorable,
            payload=SurfaceWritesObservationPayload(
                scope=scorable,
                attempt_id=attempt_id,
                records=records,
                coverage=SurfaceCoverage(complete=acquisition is Acquisition.COMPLETE, reasons=reasons),
            ),
        )
