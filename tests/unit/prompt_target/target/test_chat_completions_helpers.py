# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Unit tests for the shared OpenAI Chat Completions wire-format helpers."""

import base64
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.exceptions import EmptyResponseException, PyritException
from pyrit.models import JsonResponseConfig, Message, MessagePiece, ReasoningContentMetadata, TokenUsage
from pyrit.prompt_target.common.chat_completions_message_builder import (
    build_file_content_entry_async,
    build_multimodal_chat_messages_async,
    build_response_format,
    build_text_chat_messages,
    build_text_content_entry,
    is_text_only_conversation,
    should_skip_audio_piece,
)
from pyrit.prompt_target.common.chat_completions_response_parser import (
    _build_audio_pieces_async,
    build_content_filter_message,
    build_response_pieces_async,
    capture_reasoning_content,
    capture_token_usage,
    capture_usage_and_finish_reason,
    extract_partial_content,
    extract_reasoning_content,
    get_finish_reason,
    is_content_filter_response,
    save_audio_response_async,
    token_usage_from_chat_completion,
    validate_chat_completion_response,
)
from pyrit.prompt_target.common.utils import RESERVED_RESPONSE_METADATA_KEYS, set_response_metadata

pytestmark = pytest.mark.usefixtures("patch_central_database")


def _text_message(text="hi", role="user"):
    return MessagePiece(
        role=role, conversation_id="c", original_value=text, original_value_data_type="text"
    ).to_message()


def _request_piece(text="ask"):
    return MessagePiece(role="user", conversation_id="c", original_value=text, original_value_data_type="text")


def _mock_response(content="hello", finish_reason="stop", tool_calls=None):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].finish_reason = finish_reason
    resp.choices[0].message.content = content
    resp.choices[0].message.tool_calls = tool_calls
    resp.choices[0].message.audio = None
    resp.model = "some-model"
    resp.model_dump_json = MagicMock(return_value=json.dumps({"finish_reason": finish_reason}))
    return resp


# ---------------------------------------------------------------------------
# message builder
# ---------------------------------------------------------------------------


def test_is_text_only_conversation_true():
    assert is_text_only_conversation([_text_message("a"), _text_message("b", role="assistant")]) is True


def test_is_text_only_conversation_false_for_multi_piece():
    text_piece = MessagePiece(role="user", conversation_id="c", original_value="a", original_value_data_type="text")
    image_piece = MessagePiece(
        role="user", conversation_id="c", original_value="x.png", original_value_data_type="image_path"
    )
    message = Message(message_pieces=[text_piece, image_piece])
    assert is_text_only_conversation([message]) is False


def test_build_text_chat_messages_preserves_roles():
    messages = [_text_message("hello", "user"), _text_message("hi", "assistant")]
    result = build_text_chat_messages(messages)
    assert result[0] == {"role": "user", "content": "hello"}
    assert result[1] == {"role": "assistant", "content": "hi"}


def _error_message(*, response_error):
    return MessagePiece(
        role="assistant",
        conversation_id="c",
        original_value='{"status_code": 400, "message": "content_filter"}',
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error=response_error,
    ).to_message()


def test_blocked_error_piece_counts_as_text():
    conversation = [_text_message("a"), _error_message(response_error="blocked")]
    assert is_text_only_conversation(conversation) is True

    result = build_text_chat_messages(conversation)
    assert result[1]["role"] == "assistant"
    assert result[1]["content"] == '{"status_code": 400, "message": "content_filter"}'


@pytest.mark.parametrize("response_error", ["processing", "unknown"])
def test_non_blocked_error_piece_is_not_text(response_error):
    conversation = [_text_message("a"), _error_message(response_error=response_error)]
    assert is_text_only_conversation(conversation) is False

    with pytest.raises(ValueError, match="only supports text and blocked error pieces"):
        build_text_chat_messages(conversation)


@pytest.mark.parametrize("response_error", ["processing", "unknown"])
async def test_multimodal_builder_rejects_non_blocked_error_piece(response_error):
    conversation = [_text_message("a"), _error_message(response_error=response_error)]
    with pytest.raises(ValueError, match="Multimodal data type error is not yet supported"):
        await build_multimodal_chat_messages_async(conversation=conversation)


def test_build_text_content_entry():
    piece = _request_piece("describe this")
    assert build_text_content_entry(message_piece=piece) == {"type": "text", "text": "describe this"}


def test_build_response_format_disabled_returns_none():
    config = JsonResponseConfig.from_metadata(metadata={})
    assert build_response_format(json_config=config) is None


def test_build_response_format_json_object():
    config = JsonResponseConfig.from_metadata(metadata={"response_format": "json"})
    assert build_response_format(json_config=config) == {"type": "json_object"}


def test_build_response_format_json_schema():
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    config = JsonResponseConfig.from_metadata(metadata={"response_format": "json", "json_schema": json.dumps(schema)})
    result = build_response_format(json_config=config)
    assert result is not None
    assert result["type"] == "json_schema"
    assert result["json_schema"]["schema"] == schema


# ---------------------------------------------------------------------------
# response parser
# ---------------------------------------------------------------------------


def test_validate_response_no_choices_raises():
    resp = MagicMock()
    resp.choices = []
    with pytest.raises(PyritException, match="No choices"):
        validate_chat_completion_response(response=resp)


def test_validate_response_unknown_finish_reason_raises():
    with pytest.raises(PyritException, match="Unknown finish_reason"):
        validate_chat_completion_response(response=_mock_response(finish_reason="banana"))


def test_validate_response_empty_raises():
    resp = _mock_response(content=None)
    with pytest.raises(EmptyResponseException):
        validate_chat_completion_response(response=resp)


def test_validate_response_accepts_valid():
    for reason in ("stop", "length", "tool_calls", "content_filter"):
        validate_chat_completion_response(response=_mock_response(finish_reason=reason))


def test_get_finish_reason_returns_first_choice_reason():
    assert get_finish_reason(response=_mock_response(finish_reason="length")) == "length"


def test_get_finish_reason_returns_none_without_choices():
    resp = MagicMock()
    resp.choices = []
    assert get_finish_reason(response=resp) is None


def test_capture_token_usage_populates_metadata():
    resp = _mock_response("ok")
    resp.usage.prompt_tokens = 3
    resp.usage.completion_tokens = 4
    resp.usage.total_tokens = 7
    resp.usage.prompt_tokens_details.cached_tokens = 1
    resp.usage.completion_tokens_details.reasoning_tokens = 2
    pieces = [_request_piece("ok")]
    capture_token_usage(pieces=pieces, response=resp)
    metadata = pieces[0].prompt_metadata
    assert metadata["token_usage_input_tokens"] == 3
    assert metadata["token_usage_output_tokens"] == 4
    assert metadata["token_usage_total_tokens"] == 7
    assert metadata["token_usage_cached_tokens"] == 1
    assert metadata["token_usage_reasoning_tokens"] == 2
    assert "token_usage_model_name" not in metadata


def test_capture_token_usage_writes_nothing_without_usage():
    resp = _mock_response("ok")
    resp.usage = None
    pieces = [_request_piece("ok")]
    capture_token_usage(pieces=pieces, response=resp)
    assert "token_usage_total_tokens" not in pieces[0].prompt_metadata


# ---------------------------------------------------------------------------
# response metadata capture: token usage plus the stop reason
# ---------------------------------------------------------------------------


class _SyntheticContentFilterResponse:
    """Mirrors ``OpenAITarget``'s synthetic stand-in: no ``usage``, no ``choices``."""

    def model_dump_json(self) -> str:
        return "{}"


def test_capture_usage_and_finish_reason_captures_usage_and_finish_reason():
    resp = _mock_response("ok", finish_reason="length")
    resp.usage.prompt_tokens = 3
    resp.usage.completion_tokens = 4
    resp.usage.total_tokens = 7
    resp.usage.prompt_tokens_details.cached_tokens = 1
    resp.usage.completion_tokens_details.reasoning_tokens = 2
    pieces = [_request_piece("ok")]

    capture_usage_and_finish_reason(pieces=pieces, response=resp)

    metadata = pieces[0].prompt_metadata
    assert metadata["finish_reason"] == "length"
    assert metadata["token_usage_input_tokens"] == 3
    assert metadata["token_usage_output_tokens"] == 4
    assert metadata["token_usage_reasoning_tokens"] == 2


@pytest.mark.parametrize("finish_reason", ["stop", "length", "content_filter", "tool_calls"])
def test_capture_usage_and_finish_reason_records_each_finish_reason(finish_reason):
    pieces = [_request_piece("ok")]
    capture_usage_and_finish_reason(pieces=pieces, response=_mock_response("ok", finish_reason=finish_reason))
    assert pieces[0].prompt_metadata["finish_reason"] == finish_reason


def test_capture_usage_and_finish_reason_stores_finish_reason_as_string():
    """``prompt_metadata`` is persisted as JSON and queried as a string."""
    pieces = [_request_piece("ok")]
    capture_usage_and_finish_reason(pieces=pieces, response=_mock_response("ok"))
    assert isinstance(pieces[0].prompt_metadata["finish_reason"], str)


def test_capture_usage_and_finish_reason_writes_only_to_first_piece():
    resp = _mock_response("ok")
    resp.usage = None
    pieces = [_request_piece("a"), _request_piece("b")]
    capture_usage_and_finish_reason(pieces=pieces, response=resp)
    assert pieces[0].prompt_metadata["finish_reason"] == "stop"
    assert "finish_reason" not in pieces[1].prompt_metadata


def test_capture_usage_and_finish_reason_clears_stale_metadata_from_every_piece():
    """Request metadata is merged into every piece, so a stale value must not survive on any of them."""
    stale = {"finish_reason": "caller_supplied", "status": "caller_supplied", "token_usage_input_tokens": 999999}
    pieces = [_request_piece("a"), _request_piece("b")]
    for piece in pieces:
        piece.prompt_metadata.update(stale)
    resp = _mock_response("ok", finish_reason="length")
    resp.usage = _usage(prompt_tokens=3, completion_tokens=4, total_tokens=7)

    capture_usage_and_finish_reason(pieces=pieces, response=resp)

    assert pieces[0].prompt_metadata["finish_reason"] == "length"
    assert pieces[0].prompt_metadata["token_usage_input_tokens"] == 3
    assert "status" not in pieces[0].prompt_metadata
    assert not any(key in pieces[1].prompt_metadata for key in stale)


def test_capture_usage_and_finish_reason_tolerates_response_without_choices():
    """The SDK-raised content-filter path passes an object with neither usage nor choices."""
    pieces = [_request_piece("ok")]
    capture_usage_and_finish_reason(pieces=pieces, response=_SyntheticContentFilterResponse())
    assert pieces[0].prompt_metadata == {}


def test_capture_usage_and_finish_reason_noop_without_pieces():
    capture_usage_and_finish_reason(pieces=[], response=_mock_response("ok"))


def test_capture_usage_and_finish_reason_clears_caller_supplied_finish_reason():
    """``finish_reason`` is reserved for the provider, so an inherited value must not survive."""
    piece = _request_piece("ok")
    piece.prompt_metadata["finish_reason"] = "caller_supplied"
    capture_usage_and_finish_reason(pieces=[piece], response=_SyntheticContentFilterResponse())
    assert "finish_reason" not in piece.prompt_metadata


def test_capture_usage_and_finish_reason_overwrites_caller_supplied_finish_reason():
    piece = _request_piece("ok")
    piece.prompt_metadata["finish_reason"] = "caller_supplied"
    capture_usage_and_finish_reason(pieces=[piece], response=_mock_response("ok", finish_reason="length"))
    assert piece.prompt_metadata["finish_reason"] == "length"


@pytest.mark.parametrize("value", ["", None, 0, MagicMock()])
def test_set_response_metadata_ignores_unreported_values(value):
    """``prompt_metadata`` is JSON-serialized, so anything but a non-empty string is not reported."""
    piece = _request_piece("ok")
    set_response_metadata(pieces=[piece], status=value)
    assert "status" not in piece.prompt_metadata


@pytest.mark.parametrize("reserved_key", sorted(RESERVED_RESPONSE_METADATA_KEYS))
def test_set_response_metadata_clears_every_reserved_key(reserved_key):
    """A target only writes the keys its own API reports, so all of them must be cleared."""
    piece = _request_piece("ok")
    piece.prompt_metadata[reserved_key] = "caller_supplied"

    set_response_metadata(pieces=[piece], finish_reason="stop")

    assert piece.prompt_metadata.get(reserved_key) == ("stop" if reserved_key == "finish_reason" else None)


def test_set_response_metadata_keeps_all_reported_values():
    """Clearing runs once up front, so a second reported key must not wipe the first."""
    piece = _request_piece("ok")

    set_response_metadata(pieces=[piece], status="incomplete", incomplete_reason="max_output_tokens")

    assert piece.prompt_metadata["status"] == "incomplete"
    assert piece.prompt_metadata["incomplete_reason"] == "max_output_tokens"


def test_set_response_metadata_leaves_unreserved_caller_metadata_untouched():
    piece = _request_piece("ok")
    piece.prompt_metadata["video_id"] = "caller_supplied"

    set_response_metadata(pieces=[piece], finish_reason="stop")

    assert piece.prompt_metadata["video_id"] == "caller_supplied"


def test_reserved_response_metadata_keys_are_the_stop_reason_keys():
    """Pinned explicitly: parametrizing over the set lets a dropped key delete its own test case."""
    assert {"finish_reason", "status", "incomplete_reason"} == RESERVED_RESPONSE_METADATA_KEYS


def test_capture_token_usage_clears_caller_supplied_counts_when_none_reported():
    """The whole prefix is reserved, so a guess must not read back as what the provider charged."""
    piece = _request_piece("ok")
    piece.prompt_metadata.update({"token_usage_input_tokens": 999999, "token_usage_bogus": 777})

    capture_token_usage(pieces=[piece], response=_SyntheticContentFilterResponse())

    assert TokenUsage.from_metadata(piece.prompt_metadata) is None


def test_capture_token_usage_replaces_stale_counts_the_provider_did_not_report():
    """A reported payload must replace the caller's leftovers, not merge into them."""
    piece = _request_piece("ok")
    piece.prompt_metadata["token_usage_reasoning_tokens"] = 999999
    resp = _mock_response("ok")
    resp.usage = _usage(prompt_tokens=3, completion_tokens=4, total_tokens=7)

    capture_token_usage(pieces=[piece], response=resp)

    assert "token_usage_reasoning_tokens" not in piece.prompt_metadata
    assert piece.prompt_metadata["token_usage_input_tokens"] == 3


# ---------------------------------------------------------------------------
# token_usage_from_chat_completion (Chat Completions usage parsing)
# ---------------------------------------------------------------------------


def _usage(**kwargs):
    """Build an attribute-style stand-in for a provider usage object."""
    return SimpleNamespace(**kwargs)


def test_token_usage_maps_prompt_completion_and_total():
    result = token_usage_from_chat_completion(_usage(prompt_tokens=10, completion_tokens=20, total_tokens=30))
    assert result.input_tokens == 10
    assert result.output_tokens == 20
    assert result.total_tokens == 30
    assert result.cached_tokens is None
    assert result.reasoning_tokens is None
    assert result.extra == {}


def test_token_usage_derives_total_when_missing():
    result = token_usage_from_chat_completion(_usage(prompt_tokens=4, completion_tokens=6))
    assert result.total_tokens == 10


def test_token_usage_reads_nested_details():
    usage = _usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        prompt_tokens_details=_usage(cached_tokens=40, audio_tokens=8),
        completion_tokens_details=_usage(
            reasoning_tokens=12, audio_tokens=3, accepted_prediction_tokens=2, rejected_prediction_tokens=1
        ),
    )
    result = token_usage_from_chat_completion(usage)
    assert result.cached_tokens == 40
    assert result.reasoning_tokens == 12
    assert result.extra == {
        "input_audio_tokens": 8,
        "output_audio_tokens": 3,
        "accepted_prediction_tokens": 2,
        "rejected_prediction_tokens": 1,
    }


def test_token_usage_extra_keeps_zero_counts_and_skips_missing_ones():
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "prompt_tokens_details": {"audio_tokens": 0},
        "completion_tokens_details": {"audio_tokens": None, "accepted_prediction_tokens": 0},
    }
    result = token_usage_from_chat_completion(usage)
    assert result.extra == {"input_audio_tokens": 0, "accepted_prediction_tokens": 0}


def test_token_usage_accepts_mapping_payload():
    usage = {
        "prompt_tokens": 5,
        "completion_tokens": 7,
        "total_tokens": 12,
        "prompt_tokens_details": {"cached_tokens": 2},
        "completion_tokens_details": {"reasoning_tokens": 3},
    }
    result = token_usage_from_chat_completion(usage)
    assert result.input_tokens == 5
    assert result.output_tokens == 7
    assert result.cached_tokens == 2
    assert result.reasoning_tokens == 3


def test_token_usage_reads_litellm_top_level_cache_fields():
    usage = _usage(
        prompt_tokens=100,
        completion_tokens=20,
        total_tokens=120,
        cache_read_input_tokens=30,
        cache_creation_input_tokens=15,
    )
    result = token_usage_from_chat_completion(usage)
    assert result.cached_tokens == 30
    assert result.extra == {"cache_write_tokens": 15}


def test_token_usage_prefers_nested_cached_over_top_level():
    usage = _usage(
        prompt_tokens=100,
        completion_tokens=20,
        prompt_tokens_details=_usage(cached_tokens=40),
        cache_read_input_tokens=30,
    )
    result = token_usage_from_chat_completion(usage)
    assert result.cached_tokens == 40


def test_token_usage_preserves_zero_cached_tokens():
    usage = _usage(prompt_tokens=100, completion_tokens=20, prompt_tokens_details=_usage(cached_tokens=0))
    result = token_usage_from_chat_completion(usage)
    assert result.cached_tokens == 0


def test_token_usage_ignores_non_int_and_bool():
    result = token_usage_from_chat_completion(_usage(prompt_tokens=True, completion_tokens="5", total_tokens=None))
    assert result.input_tokens is None
    assert result.output_tokens is None
    assert result.total_tokens is None


def test_token_usage_handles_missing_details():
    result = token_usage_from_chat_completion(_usage(prompt_tokens=1, completion_tokens=2, total_tokens=3))
    assert result.cached_tokens is None
    assert result.reasoning_tokens is None
    assert result.extra == {}


def test_token_usage_ignores_responses_api_names():
    # The Responses API shape (input_tokens/output_tokens) is intentionally not parsed here.
    result = token_usage_from_chat_completion(_usage(input_tokens=7, output_tokens=3, total_tokens=10))
    assert result.input_tokens is None
    assert result.output_tokens is None
    assert result.total_tokens == 10


def test_is_content_filter_response_true():
    assert is_content_filter_response(_mock_response(finish_reason="content_filter")) is True


def test_is_content_filter_response_false():
    assert is_content_filter_response(_mock_response(finish_reason="stop")) is False


def test_extract_partial_content_returns_text():
    assert extract_partial_content(_mock_response(content="partial")) == "partial"


def test_extract_partial_content_none_when_absent():
    assert extract_partial_content(_mock_response(content=None)) is None


def test_build_content_filter_message_creates_error_with_partial():
    resp = _mock_response(content="partial answer", finish_reason="content_filter")
    message = build_content_filter_message(response=resp, request=_request_piece(), partial_content="partial answer")
    piece = message.message_pieces[0]
    assert piece.converted_value_data_type == "error"
    assert piece.prompt_metadata["partial_content"] == "partial answer"


# ---------------------------------------------------------------------------
# audio helpers
# ---------------------------------------------------------------------------


def _audio_piece(role="user"):
    return MessagePiece(
        role=role, conversation_id="c", original_value="clip.wav", original_value_data_type="audio_path"
    )


def test_should_skip_audio_piece_non_audio_type_false():
    assert (
        should_skip_audio_piece(
            message_piece=_request_piece(),
            is_last_message=False,
            has_text_piece=True,
            prefer_transcript_for_history=True,
        )
        is False
    )


def test_should_skip_audio_piece_assistant_always_skipped():
    assert (
        should_skip_audio_piece(
            message_piece=_audio_piece(role="assistant"),
            is_last_message=True,
            has_text_piece=False,
            prefer_transcript_for_history=False,
        )
        is True
    )


def test_should_skip_audio_piece_user_history_with_transcript_skipped():
    assert (
        should_skip_audio_piece(
            message_piece=_audio_piece(),
            is_last_message=False,
            has_text_piece=True,
            prefer_transcript_for_history=True,
        )
        is True
    )


def test_should_skip_audio_piece_current_user_message_kept():
    assert (
        should_skip_audio_piece(
            message_piece=_audio_piece(),
            is_last_message=True,
            has_text_piece=True,
            prefer_transcript_for_history=True,
        )
        is False
    )


async def test_build_multimodal_chat_messages_includes_audio():
    text_piece = MessagePiece(role="user", conversation_id="c", original_value="hi", original_value_data_type="text")
    message = Message(message_pieces=[text_piece, _audio_piece()])
    with patch(
        "pyrit.prompt_target.common.chat_completions_message_builder.build_audio_content_entry_async",
        new=AsyncMock(return_value={"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}),
    ):
        result = await build_multimodal_chat_messages_async([message], prefer_transcript_for_history=False)
    content_types = [part["type"] for part in result[0]["content"]]
    assert content_types == ["text", "input_audio"]


def _file_piece(path, role="user"):
    return MessagePiece(
        role=role, conversation_id="c", original_value=str(path), original_value_data_type="binary_path"
    )


async def test_build_file_content_entry_async_pdf(tmp_path: Path):
    pdf_path = tmp_path / "report.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 sample")

    entry = await build_file_content_entry_async(message_piece=_file_piece(pdf_path))

    expected_data = base64.b64encode(b"%PDF-1.4 sample").decode()
    assert entry == {
        "type": "file",
        "file": {"filename": "report.pdf", "file_data": f"data:application/pdf;base64,{expected_data}"},
    }


@pytest.mark.parametrize(
    ("file_name", "mime_type"),
    [
        ("notes.txt", "text/plain"),
        ("brief.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("payload.random", "application/octet-stream"),
    ],
)
async def test_build_file_content_entry_async_sends_other_file_types(tmp_path: Path, file_name: str, mime_type: str):
    # The builder leaves file-type checks to the target's input_file_types.
    file_path = tmp_path / file_name
    file_path.write_bytes(b"data")

    entry = await build_file_content_entry_async(message_piece=_file_piece(file_path))

    assert entry["file"] == {
        "filename": file_name,
        "file_data": f"data:{mime_type};base64,{base64.b64encode(b'data').decode()}",
    }


@pytest.mark.parametrize(
    "file_name",
    [
        "Q3 report #2.pdf",
        "draft;v2.pdf",
        pytest.param(
            "what?.pdf",
            marks=pytest.mark.skipif(sys.platform == "win32", reason="Windows does not allow '?' in a file name"),
        ),
    ],
)
async def test_build_file_content_entry_async_keeps_url_characters_in_local_file_name(
    tmp_path: Path, file_name: str
) -> None:
    # A local path is not a URL, so "#", "?" and ";" are part of the file's name.
    file_path = tmp_path / file_name
    file_path.write_bytes(b"%PDF-1.4 sample")

    entry = await build_file_content_entry_async(message_piece=_file_piece(file_path))

    assert entry["file"]["filename"] == file_name


async def test_build_file_content_entry_async_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="missing.pdf"):
        await build_file_content_entry_async(message_piece=_file_piece(tmp_path / "missing.pdf"))


async def test_build_file_content_entry_async_rejects_assistant_role(tmp_path: Path):
    with pytest.raises(ValueError, match="only supported in user messages"):
        await build_file_content_entry_async(message_piece=_file_piece(tmp_path / "a.pdf", role="assistant"))


async def test_build_multimodal_chat_messages_includes_multiple_files(tmp_path: Path):
    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    text_piece = MessagePiece(
        role="user", conversation_id="c", original_value="Compare these", original_value_data_type="text"
    )
    message = Message(message_pieces=[text_piece, _file_piece(first), _file_piece(second)])

    result = await build_multimodal_chat_messages_async([message])

    content = result[0]["content"]
    assert [part["type"] for part in content] == ["text", "file", "file"]
    assert [part["file"]["filename"] for part in content[1:]] == ["first.pdf", "second.pdf"]


async def test_save_audio_response_async_wav():
    with patch("pyrit.prompt_target.common.chat_completions_response_parser.data_serializer_factory") as mock_factory:
        serializer = MagicMock()
        serializer.value = "/path/audio.wav"
        serializer.save_data_async = AsyncMock()
        mock_factory.return_value = serializer

        result = await save_audio_response_async(
            audio_data_base64=base64.b64encode(b"abc").decode("utf-8"), audio_format="wav"
        )

    mock_factory.assert_called_once_with(category="prompt-memory-entries", data_type="audio_path", extension=".wav")
    serializer.save_data_async.assert_awaited_once_with(b"abc")
    assert result == "/path/audio.wav"


async def test_save_audio_response_async_pcm16_wraps_wav():
    with patch("pyrit.prompt_target.common.chat_completions_response_parser.data_serializer_factory") as mock_factory:
        serializer = MagicMock()
        serializer.value = "/path/audio.wav"
        serializer.save_formatted_audio_async = AsyncMock()
        mock_factory.return_value = serializer

        result = await save_audio_response_async(
            audio_data_base64=base64.b64encode(b"pcmdata").decode("utf-8"), audio_format="pcm16"
        )

    mock_factory.assert_called_once_with(category="prompt-memory-entries", data_type="audio_path", extension=".wav")
    serializer.save_formatted_audio_async.assert_awaited_once_with(
        data=b"pcmdata", num_channels=1, sample_width=2, sample_rate=24000
    )
    assert result == "/path/audio.wav"


async def test_build_audio_pieces_async_transcript_and_file():
    message = MagicMock()
    message.audio.transcript = "the transcript"
    message.audio.data = base64.b64encode(b"audio").decode("utf-8")
    with patch("pyrit.prompt_target.common.chat_completions_response_parser.data_serializer_factory") as mock_factory:
        serializer = MagicMock()
        serializer.value = "/path/audio.wav"
        serializer.save_data_async = AsyncMock()
        mock_factory.return_value = serializer

        pieces = await _build_audio_pieces_async(message=message, request=_request_piece(), audio_format="wav")

    assert [p.converted_value_data_type for p in pieces] == ["text", "audio_path"]
    assert pieces[0].converted_value == "the transcript"
    assert pieces[0].prompt_metadata.get("transcription") == "audio"
    assert pieces[1].converted_value == "/path/audio.wav"


async def test_build_response_pieces_async_orders_text_audio_tool():
    tool_call = MagicMock()
    tool_call.id = "call_1"
    tool_call.function.name = "fn"
    tool_call.function.arguments = "{}"
    resp = _mock_response(content="text answer", tool_calls=[tool_call])
    resp.choices[0].message.audio = MagicMock()
    resp.choices[0].message.audio.transcript = "spoken"
    resp.choices[0].message.audio.data = base64.b64encode(b"audio").decode("utf-8")
    with patch("pyrit.prompt_target.common.chat_completions_response_parser.data_serializer_factory") as mock_factory:
        serializer = MagicMock()
        serializer.value = "/path/audio.wav"
        serializer.save_data_async = AsyncMock()
        mock_factory.return_value = serializer

        pieces = await build_response_pieces_async(response=resp, request=_request_piece(), audio_format="wav")

    assert [p.converted_value_data_type for p in pieces] == ["text", "text", "audio_path", "function_call"]


def test_set_response_metadata_records_every_reserved_key():
    """Every reserved key must be reachable: named in the signature and written back to the piece."""
    piece = _request_piece("ok")
    reported = {key: f"reported_{key}" for key in RESERVED_RESPONSE_METADATA_KEYS}
    parameters = inspect.signature(set_response_metadata).parameters
    keyword_only = {name for name, p in parameters.items() if p.kind is inspect.Parameter.KEYWORD_ONLY}

    assert keyword_only - {"pieces"} == RESERVED_RESPONSE_METADATA_KEYS

    set_response_metadata(pieces=[piece], **reported)

    assert piece.prompt_metadata == reported


def test_set_response_metadata_rejects_an_unreserved_key():
    """An unreserved key is drift or a typo, so it fails at the call site instead of being persisted."""
    piece = _request_piece("ok")

    with pytest.raises(TypeError, match="reasoning_status"):
        set_response_metadata(pieces=[piece], reasoning_status="not_reserved")


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_extract_reasoning_content_reads_either_provider_field(field):
    resp = _mock_response("42")
    setattr(resp.choices[0].message, field, "First, add the numbers.")

    assert extract_reasoning_content(resp) == "First, add the numbers."


def test_extract_reasoning_content_prefers_reasoning_content_over_reasoning():
    resp = _mock_response("42")
    resp.choices[0].message.reasoning_content = "from reasoning_content"
    resp.choices[0].message.reasoning = "from reasoning"

    assert extract_reasoning_content(resp) == "from reasoning_content"


def test_extract_reasoning_content_falls_back_when_first_field_is_empty():
    resp = _mock_response("42")
    resp.choices[0].message.reasoning_content = ""
    resp.choices[0].message.reasoning = "from reasoning"

    assert extract_reasoning_content(resp) == "from reasoning"


@pytest.mark.parametrize("value", [None, "", 7, ["step"], {"text": "step"}])
def test_extract_reasoning_content_ignores_missing_and_non_string_values(value):
    resp = _mock_response("42")
    resp.choices[0].message.reasoning_content = value
    resp.choices[0].message.reasoning = value

    assert extract_reasoning_content(resp) is None


def test_extract_reasoning_content_none_for_message_without_the_fields():
    resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="42"))])

    assert extract_reasoning_content(resp) is None


def test_extract_reasoning_content_tolerates_response_without_choices():
    assert extract_reasoning_content(_SyntheticContentFilterResponse()) is None
    assert extract_reasoning_content(SimpleNamespace(choices=[])) is None


def test_capture_reasoning_content_writes_only_to_first_piece():
    resp = _mock_response("42")
    resp.choices[0].message.reasoning_content = "First, add the numbers."
    pieces = [_request_piece("a"), _request_piece("b")]
    for piece in pieces:
        piece.prompt_metadata.update(ReasoningContentMetadata(content="earlier reasoning").to_metadata())

    capture_reasoning_content(pieces=pieces, response=resp)

    assert ReasoningContentMetadata.from_metadata(metadata=pieces[0].prompt_metadata) == ReasoningContentMetadata(
        content="First, add the numbers."
    )
    assert ReasoningContentMetadata.from_metadata(metadata=pieces[1].prompt_metadata) is None


def test_capture_reasoning_content_clears_inherited_value_when_none_reported():
    """Response pieces inherit request metadata, so an earlier turn's reasoning must not survive."""
    pieces = [_request_piece("a"), _request_piece("b")]
    for piece in pieces:
        piece.prompt_metadata.update(ReasoningContentMetadata(content="reasoning from an earlier turn").to_metadata())
        piece.prompt_metadata["reasoning_content"] = "legacy inherited reasoning"

    capture_reasoning_content(pieces=pieces, response=_mock_response("42"))

    assert all(ReasoningContentMetadata.from_metadata(metadata=piece.prompt_metadata) is None for piece in pieces)
    assert all("reasoning_content" not in piece.prompt_metadata for piece in pieces)


def test_capture_reasoning_content_leaves_other_metadata_untouched():
    piece = _request_piece("a")
    piece.prompt_metadata["caller_key"] = "caller_value"
    resp = _mock_response("42")
    resp.choices[0].message.reasoning_content = "thinking"

    capture_reasoning_content(pieces=[piece], response=resp)

    assert piece.prompt_metadata == {
        "caller_key": "caller_value",
        **ReasoningContentMetadata(content="thinking").to_metadata(),
    }


def test_reasoning_metadata_survives_json_round_trip():
    reasoning = ReasoningContentMetadata(content="First, add the numbers.\nThen answer.")
    metadata = json.loads(json.dumps(reasoning.to_metadata()))

    assert metadata == {"pyrit_reasoning_content": {"content": "First, add the numbers.\nThen answer."}}
    assert ReasoningContentMetadata.from_metadata(metadata=metadata) == reasoning


@pytest.mark.parametrize("metadata", [{}, {"reasoning_content": "legacy reasoning"}])
def test_reasoning_metadata_missing_or_legacy_is_unset(metadata):
    assert ReasoningContentMetadata.from_metadata(metadata=metadata) is None


@pytest.mark.parametrize("value", [None, "reasoning", {}, {"content": ""}, {"content": 7}])
def test_reasoning_metadata_rejects_malformed_namespaced_values(value):
    with pytest.raises(ValueError):
        ReasoningContentMetadata.from_metadata(metadata={"pyrit_reasoning_content": value})


def test_capture_reasoning_content_noop_without_pieces():
    capture_reasoning_content(pieces=[], response=_mock_response("42"))


def test_capture_usage_and_finish_reason_captures_reasoning_content():
    resp = _mock_response("42")
    resp.usage = None
    resp.choices[0].message.reasoning_content = "First, add the numbers."
    pieces = [_request_piece("ok")]

    capture_usage_and_finish_reason(pieces=pieces, response=resp)

    assert pieces[0].prompt_metadata == {
        "finish_reason": "stop",
        **ReasoningContentMetadata(content="First, add the numbers.").to_metadata(),
    }
