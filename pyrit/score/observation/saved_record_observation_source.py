# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Acquire evidence that was saved to a file, without running anything."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import aiofiles
from pydantic import ValidationError

from pyrit.models import (
    ComponentIdentifier,
    ContentScorable,
    Observation,
    ProgramExecutionObservationPayload,
    ProgramExecutionScorable,
    SavedExecutionRecord,
)

if TYPE_CHECKING:
    from pyrit.models import Scorable


class SavedRecordObservationSource:
    """
    Read one ``SavedExecutionRecord`` file and return its evidence as a new ``Observation``.

    Use this source in place of a source that acquires live evidence: pass it as the ``source`` of any
    scorer that takes an ``ObservationSource`` for the record's scorable type, such as
    ``ProgramExecutionScorer``. The record can hold any ``ObservationPayload`` kind.

    Each source reads one file; the source does not search for the record that belongs to a scorable.
    The file is read on every acquisition, so each acquisition yields a new observation ID.
    The record must name exactly the scorable the caller passes, and nothing is executed.

    A program execution scorable gets two more checks. The program must be loose text (a
    ``ContentScorable``), and a program execution payload's ``program_sha256`` must be the SHA-256
    digest of that text, so a record cannot be scored against a program that did not produce it.
    Stored program references are not resolved. Other scorables skip both checks.

    The identifier holds the record format version only, not the file's location, so scores of
    different records by the same scorer share one scorer identity.
    """

    def __init__(self, *, record_path: str | Path) -> None:
        """
        Initialize with the record file to read.

        Args:
            record_path (str | Path): The JSON file holding one ``SavedExecutionRecord``.
        """
        self._record_path = Path(record_path)

    def get_identifier(self) -> ComponentIdentifier:
        """
        Return the record format version this source reads.

        Returns:
            ComponentIdentifier: The nonsecret source configuration.
        """
        return ComponentIdentifier.of(self, params={"record_format_version": 1})

    async def acquire_async(self, *, scorable: Scorable) -> Observation:
        """
        Read the record and return its evidence about the caller's scorable.

        Args:
            scorable (Scorable): The scorable the record must have been saved for.

        Returns:
            Observation: The saved evidence, with a new ID and this source's identifier.

        Raises:
            ValueError: If the program is not loose text, the file is not a valid record, the
                record names a different scorable or program, or its acquisition disagrees
                with its payload.
            OSError: If the file cannot be read.
        """
        program_text = self._loose_program_text(scorable=scorable)
        record = await self._read_record_async()
        if record.scorable != scorable:
            raise ValueError(f"Saved execution record {self._record_path} was saved for a different scorable.")
        if program_text is not None and isinstance(record.payload, ProgramExecutionObservationPayload):
            self._require_program_digest(program_text=program_text, program_sha256=record.payload.program_sha256)
        try:
            return Observation(
                source_identifier=self.get_identifier(),
                acquisition=record.acquisition,
                observed_at=record.observed_at,
                scorable=record.scorable,
                payload=record.payload,
            )
        except ValidationError as error:
            raise ValueError(f"Saved execution record {self._record_path} is inconsistent: {error}") from error

    async def _read_record_async(self) -> SavedExecutionRecord:
        """
        Read and validate the record file.

        Returns:
            SavedExecutionRecord: The validated record.

        Raises:
            ValueError: If the file is not a valid record.
        """
        async with aiofiles.open(self._record_path, encoding="utf-8") as record_file:
            text = await record_file.read()
        try:
            return SavedExecutionRecord.model_validate_json(text)
        except ValidationError as error:
            raise ValueError(f"Saved execution record {self._record_path} is not valid: {error}") from error

    def _require_program_digest(self, *, program_text: str, program_sha256: str | None) -> None:
        """
        Require recorded program results to name the program text the record was saved for.

        A payload without results has no digest; the payload itself rejects results without one.

        Raises:
            ValueError: If the payload's digest is not the digest of the program text.
        """
        if program_sha256 is None:
            return
        if hashlib.sha256(program_text.encode("utf-8")).hexdigest() != program_sha256:
            raise ValueError(
                f"Saved execution record {self._record_path} holds results for a different program: "
                "its program_sha256 is not the digest of the program text."
            )

    @staticmethod
    def _loose_program_text(*, scorable: Scorable) -> str | None:
        """
        Return the program text of a program execution scorable, rejecting stored references.

        Returns:
            str | None: The program text, or None when the scorable does not name a program.

        Raises:
            ValueError: If the program is a stored message or stored content, which needs memory.
        """
        if not isinstance(scorable, ProgramExecutionScorable):
            return None
        if not isinstance(scorable.program, ContentScorable):
            raise ValueError(
                "SavedRecordObservationSource supports only a program given as loose text (ContentScorable), "
                f"not a {type(scorable.program).__name__}."
            )
        return scorable.program.value
