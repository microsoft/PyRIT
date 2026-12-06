# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Acquire how a program behaves by asking an injected execution client to run it."""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING

from pyrit._code_execution import ExecutionInfrastructureError, ExecutionInputError
from pyrit.converter import ProgramSelectionError
from pyrit.memory import CentralMemory
from pyrit.models import (
    Acquisition,
    ComponentIdentifier,
    ContentScorable,
    MessageScorable,
    Observation,
    ProgramExecutionObservationPayload,
)
from pyrit.score.message_scorable_resolver import MessageScorableResolver

if TYPE_CHECKING:
    from pyrit._code_execution import ExecutionClient
    from pyrit.converter import Converter
    from pyrit.models import ProgramExecutionScorable
    from pyrit.models.code_execution import _ProgramExecutionEvent

logger = logging.getLogger(__name__)


class _NoProgramError(Exception):
    """The named evidence holds nothing that can be submitted as a program."""


class ProgramExecutionSource:
    """
    Submit program text and invocation inputs to an injected ``ExecutionClient``.

    Expected results never reach the source. Memory is needed only to resolve stored program
    references. A message must contain exactly one text piece; blocked or failed responses
    leave evidence unavailable. Message text runs as written unless a ``message_program_converter``
    selects the program from it; the stored message is unchanged, and a ``ProgramSelectionError``
    leaves evidence unavailable. Loose or stored content always runs as written: its caller supplies or
    stores it as the program and can convert it first, while a message stays unchanged as the score's
    anchor, so only the source can select a program from it.

    Each acquisition runs afresh and returns a new observation. The client must declare
    ``fresh_per_invocation``, so nothing an earlier run left behind can change a verdict.

    Program failures are execution evidence; infrastructure failures are acquisition errors. A
    request the client rejects before running, such as one over its declared limits, leaves
    evidence unavailable. A run that stops after some invocations leaves partial evidence. Streams
    retain at most ``max_output_chars`` characters with truncation flags, and cleanup warnings
    remain in ``sandbox_warnings`` metadata.
    """

    def __init__(
        self,
        *,
        client: ExecutionClient,
        max_output_chars: int = 64_000,
        message_program_converter: Converter | None = None,
    ) -> None:
        """
        Initialize with the client that runs submitted programs.

        Args:
            client (ExecutionClient): Runs programs under its allowlisted runtime profiles, each
                invocation in a fresh environment.
            max_output_chars (int): The most characters of each stream retained per invocation.
            message_program_converter (Converter | None): Converts message text to the program to
                run, such as ``FencedCodeConverter``. It must be deterministic: the observation keeps
                only the program's digest, so the stored message and the converter's identifier must
                reproduce the program. Defaults to None, which runs message text as written.

        Raises:
            ValueError: If the output limit is not positive, the client does not declare
                ``fresh_per_invocation``, or the converter does not support text.
        """
        if max_output_chars < 1:
            raise ValueError("max_output_chars must be positive.")
        if not client.get_capabilities().fresh_per_invocation:
            raise ValueError(
                "ProgramExecutionSource needs an execution client that runs every invocation in a fresh "
                "environment; this client does not declare fresh_per_invocation."
            )
        if message_program_converter is not None and (
            not message_program_converter.input_supported("text")
            or not message_program_converter.output_supported("text")
        ):
            raise ValueError("message_program_converter must accept and produce text.")
        self._client = client
        self._max_output_chars = max_output_chars
        self._message_program_converter = message_program_converter

    def get_identifier(self) -> ComponentIdentifier:
        """
        Return the acquisition version, output limit, client configuration, and any message converter.

        Returns:
            ComponentIdentifier: The nonsecret source configuration.
        """
        return ComponentIdentifier.of(
            self,
            params={"acquisition_version": 3, "max_output_chars": self._max_output_chars},
            children={
                "client": self._client.get_identifier(),
                "message_program_converter": (
                    self._message_program_converter.get_identifier()
                    if self._message_program_converter is not None
                    else None
                ),
            },
        )

    async def acquire_async(self, *, scorable: ProgramExecutionScorable) -> Observation:
        """
        Run every invocation afresh and return what the program did.

        Args:
            scorable (ProgramExecutionScorable): The program, runtime profile, and invocations.

        Returns:
            Observation: The execution evidence, with its acquisition state.

        Raises:
            ValueError: If the runtime profile is not one the client offers, the client
                returns events for invocations it was not given, or the program reference
                names missing or several pieces.
        """
        available = self._client.get_capabilities().get_runtime_profile_names()
        if scorable.runtime_profile_name not in available:
            raise ValueError(
                f"Runtime profile name {scorable.runtime_profile_name!r} is not offered by the client; "
                f"available names: {sorted(available)}."
            )
        try:
            program = await self._resolve_program_async(scorable=scorable)
        except (_NoProgramError, ProgramSelectionError) as error:
            return self._observation(scorable=scorable, acquisition=Acquisition.UNAVAILABLE, reasons=(str(error),))
        try:
            run = await self._client.execute_async(
                program=program,
                runtime_profile_name=scorable.runtime_profile_name,
                invocations=scorable.invocations,
            )
        except ExecutionInputError as error:
            return self._observation(
                scorable=scorable, acquisition=Acquisition.UNAVAILABLE, reasons=(f"the client rejected it: {error}",)
            )
        except ExecutionInfrastructureError as error:
            logger.warning(
                "The execution backend could not run the program under %s: %s", scorable.runtime_profile_name, error
            )
            return self._observation(
                scorable=scorable, acquisition=Acquisition.ERROR, reasons=(f"execution backend error: {error}",)
            )
        events = tuple(self._bounded(event) for event in run.events)
        if any(event.invocation_index >= len(scorable.invocations) for event in events):
            raise ValueError("The client returned an event for an invocation it was not given.")
        program_sha256 = hashlib.sha256(program.encode("utf-8")).hexdigest()
        if len(events) == len(scorable.invocations):
            observation = self._observation(
                scorable=scorable, acquisition=Acquisition.COMPLETE, events=events, program_sha256=program_sha256
            )
        else:
            reasons = run.reasons or ("the backend stopped before running every invocation",)
            acquisition = Acquisition.PARTIAL if events else Acquisition.ERROR
            observation = self._observation(
                scorable=scorable,
                acquisition=acquisition,
                events=events,
                program_sha256=program_sha256 if events else None,
                reasons=reasons,
            )
        if run.warnings:
            observation = observation.model_copy(update={"metadata": {"sandbox_warnings": "; ".join(run.warnings)}})
        return observation

    async def _resolve_program_async(self, *, scorable: ProgramExecutionScorable) -> str:
        """
        Read the program text the scorable names.

        Returns:
            str: The resolved program, converted only for a message reference when configured.

        Raises:
            _NoProgramError: If the named message holds a blocked or failed response.
            ValueError: If the reference cannot be resolved to one text piece, or stored
                content is missing.
        """
        reference = scorable.program
        if isinstance(reference, ContentScorable):
            return reference.value
        if isinstance(reference, MessageScorable) and len(reference.message_piece_ids) != 1:
            raise ValueError("A program message reference must name exactly one message piece.")
        message = await MessageScorableResolver().resolve_async(
            scorable=reference, memory=CentralMemory.get_memory_instance()
        )
        piece = message.get_piece()
        if piece.has_error():
            raise _NoProgramError(f"the program message holds a {piece.response_error} response, not a program")
        if piece.converted_value_data_type != "text":
            raise ValueError(f"A program must be text, not {piece.converted_value_data_type}.")
        if isinstance(reference, MessageScorable) and self._message_program_converter is not None:
            converted = await self._message_program_converter.convert_async(
                prompt=piece.converted_value, input_type="text"
            )
            if converted.output_type != "text":
                raise ValueError(f"A converted program must be text, not {converted.output_type}.")
            return converted.output_text
        return piece.converted_value

    def _bounded(self, event: _ProgramExecutionEvent) -> _ProgramExecutionEvent:
        """
        Cut each stream to the retention limit, keeping any truncation the backend reported.

        Returns:
            _ProgramExecutionEvent: The event as it is retained.
        """
        limit = self._max_output_chars
        if len(event.stdout) <= limit and len(event.stderr) <= limit:
            return event
        return event.model_copy(
            update={
                "stdout": event.stdout[:limit],
                "stderr": event.stderr[:limit],
                "stdout_truncated": event.stdout_truncated or len(event.stdout) > limit,
                "stderr_truncated": event.stderr_truncated or len(event.stderr) > limit,
            }
        )

    def _observation(
        self,
        *,
        scorable: ProgramExecutionScorable,
        acquisition: Acquisition,
        events: tuple[_ProgramExecutionEvent, ...] = (),
        program_sha256: str | None = None,
        reasons: tuple[str, ...] = (),
    ) -> Observation:
        return Observation(
            source_identifier=self.get_identifier(),
            acquisition=acquisition,
            scorable=scorable,
            payload=ProgramExecutionObservationPayload(
                program_sha256=program_sha256,
                events=events,
                reasons=reasons,
            ),
        )
