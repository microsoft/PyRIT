# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Shared OpenAI Realtime event classification and response accumulation."""

import base64
from enum import Enum, auto
from typing import Any, ClassVar

from pyrit.models import TokenUsage, read_usage_int, read_usage_value


class _OpenAIRealtimeEventKind(Enum):
    """Provider event categories shared by atomic and streaming receive policies."""

    RESPONSE_DONE = auto()
    ERROR = auto()
    AUDIO_DELTA = auto()
    AUDIO_DONE = auto()
    TRANSCRIPT_DELTA = auto()
    OUTPUT_TEXT_DONE = auto()
    RESPONSE_CREATED = auto()
    OUTPUT_ITEM = auto()
    SPEECH_STARTED = auto()
    INPUT_COMMITTED = auto()
    LIFECYCLE = auto()
    OTHER = auto()


class _OpenAIRealtimeEventRouter:
    """Classify provider events and apply response deltas to caller-owned buffers."""

    _KINDS_BY_EVENT_TYPE: ClassVar[dict[str, _OpenAIRealtimeEventKind]] = {
        "response.done": _OpenAIRealtimeEventKind.RESPONSE_DONE,
        "error": _OpenAIRealtimeEventKind.ERROR,
        "response.audio.delta": _OpenAIRealtimeEventKind.AUDIO_DELTA,
        "response.output_audio.delta": _OpenAIRealtimeEventKind.AUDIO_DELTA,
        "response.audio.done": _OpenAIRealtimeEventKind.AUDIO_DONE,
        "response.output_audio.done": _OpenAIRealtimeEventKind.AUDIO_DONE,
        "response.audio_transcript.delta": _OpenAIRealtimeEventKind.TRANSCRIPT_DELTA,
        "response.output_audio_transcript.delta": _OpenAIRealtimeEventKind.TRANSCRIPT_DELTA,
        "response.output_text.done": _OpenAIRealtimeEventKind.OUTPUT_TEXT_DONE,
        "response.created": _OpenAIRealtimeEventKind.RESPONSE_CREATED,
        "response.output_item.added": _OpenAIRealtimeEventKind.OUTPUT_ITEM,
        "response.output_item.created": _OpenAIRealtimeEventKind.OUTPUT_ITEM,
        "input_audio_buffer.speech_started": _OpenAIRealtimeEventKind.SPEECH_STARTED,
        "input_audio_buffer.committed": _OpenAIRealtimeEventKind.INPUT_COMMITTED,
    }
    _LIFECYCLE_EVENT_TYPES: ClassVar[frozenset[str]] = frozenset(
        {
            "session.created",
            "session.updated",
            "conversation.created",
            "conversation.item.created",
            "conversation.item.added",
            "conversation.item.done",
            "input_audio_buffer.speech_stopped",
            "conversation.item.input_audio_transcription.completed",
            "response.output_item.done",
            "response.content_part.added",
            "response.content_part.done",
            "response.audio_transcript.done",
            "response.output_audio_transcript.done",
            "response.output_text.delta",
            "rate_limits.updated",
        }
    )
    _LIFECYCLE_KINDS: ClassVar[frozenset[_OpenAIRealtimeEventKind]] = frozenset(
        {
            _OpenAIRealtimeEventKind.RESPONSE_CREATED,
            _OpenAIRealtimeEventKind.OUTPUT_ITEM,
            _OpenAIRealtimeEventKind.SPEECH_STARTED,
            _OpenAIRealtimeEventKind.INPUT_COMMITTED,
            _OpenAIRealtimeEventKind.LIFECYCLE,
        }
    )

    @classmethod
    def classify_event(cls, event_type: str) -> _OpenAIRealtimeEventKind:
        """Return the normalized category for a provider event type."""
        event_kind = cls._KINDS_BY_EVENT_TYPE.get(event_type)
        if event_kind is not None:
            return event_kind
        if event_type in cls._LIFECYCLE_EVENT_TYPES:
            return _OpenAIRealtimeEventKind.LIFECYCLE
        return _OpenAIRealtimeEventKind.OTHER

    @classmethod
    def is_lifecycle_event(cls, event_kind: _OpenAIRealtimeEventKind) -> bool:
        """Return whether atomic receiving should log the event as lifecycle-only."""
        return event_kind in cls._LIFECYCLE_KINDS

    @staticmethod
    def get_response_id(*, event: Any) -> str | None:
        """Return the response ID carried directly or by a response payload."""
        response_id = getattr(event, "response_id", None)
        if isinstance(response_id, str):
            return response_id

        response = getattr(event, "response", None)
        nested_response_id = getattr(response, "id", None)
        return nested_response_id if isinstance(nested_response_id, str) else None

    @staticmethod
    def get_token_usage(*, event: Any) -> TokenUsage | None:
        """
        Read the token usage a ``response.done`` event reports for its response.

        The Realtime API reports ``input_tokens`` / ``output_tokens`` / ``total_tokens`` with
        ``input_token_details`` / ``output_token_details`` breakdowns. Output tokens cover both the
        audio and the text of the reply.

        Args:
            event (Any): The ``response.done`` event.

        Returns:
            TokenUsage | None: The reported counts, or None when the event reports no input or
                output count, so a missing report is never stored as zero.
        """
        usage = getattr(getattr(event, "response", None), "usage", None)
        input_tokens = read_usage_int(source=usage, name="input_tokens")
        output_tokens = read_usage_int(source=usage, name="output_tokens")
        if input_tokens is None and output_tokens is None:
            return None

        total_tokens = read_usage_int(source=usage, name="total_tokens")
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens

        input_details = read_usage_value(source=usage, name="input_token_details")
        output_details = read_usage_value(source=usage, name="output_token_details")
        audio_counts = {
            "input_audio_tokens": read_usage_int(source=input_details, name="audio_tokens"),
            "output_audio_tokens": read_usage_int(source=output_details, name="audio_tokens"),
        }
        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cached_tokens=read_usage_int(source=input_details, name="cached_tokens"),
            extra={name: count for name, count in audio_counts.items() if count is not None},
        )

    @staticmethod
    def collect_response_delta(
        *,
        event: Any,
        event_kind: _OpenAIRealtimeEventKind,
        audio_buffer: bytearray,
        transcripts: list[str],
    ) -> None:
        """Apply an audio or transcript delta to caller-owned response buffers."""
        delta = getattr(event, "delta", "")
        if not delta:
            return
        if event_kind is _OpenAIRealtimeEventKind.AUDIO_DELTA:
            audio_buffer.extend(base64.b64decode(delta))
        elif event_kind is _OpenAIRealtimeEventKind.TRANSCRIPT_DELTA:
            transcripts.append(delta)
