# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Acquire evidence that was saved to a file, without running anything."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import aiofiles

from pyrit.models import (
    ComponentIdentifier,
    ContentScorable,
    Observation,
    ObservationOrigin,
    ProgramExecutionObservationPayload,
    ProgramExecutionScorable,
)

if TYPE_CHECKING:
    from pyrit.models import Scorable


class SavedObservationSource:
    """
    Import evidence from a JSON file as a new ``Observation`` without running anything.

    The file holds ``scorable``, ``acquisition``, ``observed_at``, ``payload`` and optional
    ``metadata``. Each read supplies a new ``id`` and this source's ``source_identifier``;
    neither may appear at the top level. ``export_json`` preserves the original identity in
    metadata for reference only. The scorable must match the caller's exactly. To replay
    an observation already in memory, pass it to the scorer's ``score_observation_async`` instead.

    A program execution scorable gets two more checks. The program must be loose text (a
    ``ContentScorable``), and a program execution payload's ``program_sha256`` must be the SHA-256
    digest of that text, so a record cannot be scored against a program that did not produce it.
    Stored program references are not resolved. Other scorables skip both checks.

    The source identifier includes the resolved file path. Use a distinct path for each record
    if you reuse scores, since replacing the contents of a file does not change its identifier.
    """

    def __init__(self, *, record_path: str | Path) -> None:
        """
        Initialize with the record file to read.

        Args:
            record_path (str | Path): The JSON file holding one observation's evidence.
        """
        self._record_path = Path(record_path).resolve()

    def get_identifier(self) -> ComponentIdentifier:
        """
        Identify the source by the resolved path of the file it reads.

        Returns:
            ComponentIdentifier: The nonsecret source configuration.
        """
        return ComponentIdentifier.of(self, params={"record_path": str(self._record_path)})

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
        observation = await self._read_observation_async()
        if observation.scorable != scorable:
            raise ValueError(f"Observation {self._record_path} was saved for a different scorable.")
        if program_text is not None and isinstance(observation.payload, ProgramExecutionObservationPayload):
            self._require_program_digest(program_text=program_text, program_sha256=observation.payload.program_sha256)
        return observation

    async def _read_observation_async(self) -> Observation:
        """
        Read and validate the record file.

        Returns:
            Observation: The validated observation.

        Raises:
            ValueError: If the file is not a valid record.
        """
        try:
            async with aiofiles.open(self._record_path, encoding="utf-8") as record_file:
                data = json.loads(await record_file.read())
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            if "id" in data or "source_identifier" in data:
                raise ValueError("Omit id and source_identifier; the source supplies both.")
            if "observed_at" not in data:
                raise ValueError("Include observed_at with the original observation time.")
            data["source_identifier"] = self.get_identifier()
            observation = Observation.model_validate(data)
            ObservationOrigin.from_metadata(metadata=observation.metadata)
            return observation
        except ValueError as error:
            raise ValueError(f"Saved observation {self._record_path} is not valid: {error}") from error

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
                f"Saved observation {self._record_path} holds results for a different program: "
                "its program_sha256 is not the digest of the program text."
            )

    @staticmethod
    def export_json(*, observation: Observation) -> str:
        """
        Serialize evidence for import, keeping the first reported origin in metadata.

        Args:
            observation (Observation): The evidence to export.

        Returns:
            str: JSON without a top-level ID or source identifier, which the reader supplies.

        Raises:
            ValueError: If the existing origin metadata is malformed.
        """
        if ObservationOrigin.from_metadata(metadata=observation.metadata) is None:
            origin = ObservationOrigin(
                original_id=observation.id, original_source_identifier=observation.source_identifier
            )
            observation = observation.model_copy(update={"metadata": observation.metadata | origin.to_metadata()})
        return observation.model_dump_json(exclude={"id", "source_identifier"})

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
                "SavedObservationSource supports only a program given as loose text (ContentScorable), "
                f"not a {type(scorable.program).__name__}."
            )
        return scorable.program.value
