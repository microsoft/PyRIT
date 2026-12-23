# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import base64
import json
import os
import tempfile
from unittest.mock import AsyncMock, patch

import pytest

from pyrit.message_normalizer import ChatMessageNormalizer
from pyrit.models import ChatMessage, ChatMessageRole, Message, MessagePiece, PromptDataType, PromptResponseError


def _make_message(role: ChatMessageRole, content: str) -> Message:
    """Helper to create a Message from role and content."""
    return Message(message_pieces=[MessagePiece(role=role, original_value=content)])


def _make_multipart_message(role: ChatMessageRole, pieces_data: list[tuple[str, PromptDataType]]) -> Message:
    """Helper to create a multipart Message.

    Args:
        role: The role for all pieces.
        pieces_data: List of (content, data_type) tuples.
    """
    pieces = [
        MessagePiece(
            role=role,
            original_value=content,
            original_value_data_type=data_type,
            converted_value_data_type=data_type,
        )
        for content, data_type in pieces_data
    ]
    return Message(message_pieces=pieces)


class TestChatMessageNormalizerNormalizeAsync:
    """Tests for ChatMessageNormalizer.normalize_async."""

    async def test_empty_list_raises(self):
        """Test that empty message list raises ValueError."""
        normalizer = ChatMessageNormalizer()
        with pytest.raises(ValueError, match="Messages list cannot be empty"):
            await normalizer.normalize_async(messages=[])

    async def test_single_text_message(self):
        """Test normalizing a single text message."""
        normalizer = ChatMessageNormalizer()
        messages = [_make_message("user", "Hello world")]

        result = await normalizer.normalize_async(messages)

        assert len(result) == 1
        assert isinstance(result[0], ChatMessage)
        assert result[0].role == "user"
        assert result[0].content == "Hello world"

    async def test_multiple_messages(self):
        """Test normalizing multiple messages."""
        normalizer = ChatMessageNormalizer()
        messages = [
            _make_message("system", "You are helpful"),
            _make_message("user", "Hello"),
            _make_message("assistant", "Hi there!"),
        ]

        result = await normalizer.normalize_async(messages)

        assert len(result) == 3
        assert result[0].role == "system"
        assert result[0].content == "You are helpful"
        assert result[1].role == "user"
        assert result[1].content == "Hello"
        assert result[2].role == "assistant"
        assert result[2].content == "Hi there!"

    async def test_developer_role_translation(self):
        """Test that system role is translated to developer when configured."""
        normalizer = ChatMessageNormalizer(use_developer_role=True)
        messages = [
            _make_message("system", "You are helpful"),
            _make_message("user", "Hello"),
        ]

        result = await normalizer.normalize_async(messages)

        assert result[0].role == "developer"
        assert result[1].role == "user"

    async def test_system_message_behavior_squash(self):
        """Test that system_message_behavior='squash' merges system into user message."""
        normalizer = ChatMessageNormalizer(system_message_behavior="squash")
        messages = [
            _make_message("system", "You are helpful"),
            _make_message("user", "Hello"),
        ]

        result = await normalizer.normalize_async(messages)

        # System message should be squashed into first user message
        assert len(result) == 1
        assert result[0].role == "user"
        assert "You are helpful" in result[0].content
        assert "Hello" in result[0].content

    async def test_multipart_text_message(self):
        """Test that multipart text messages have list content."""
        normalizer = ChatMessageNormalizer()
        conversation_id = "test-conv-id"
        message = Message(
            message_pieces=[
                MessagePiece(role="user", original_value="Part 1", conversation_id=conversation_id),
                MessagePiece(role="user", original_value="Part 2", conversation_id=conversation_id),
            ]
        )

        result = await normalizer.normalize_async([message])

        assert len(result) == 1
        assert isinstance(result[0].content, list)
        assert len(result[0].content) == 2
        assert result[0].content[0] == {"type": "text", "text": "Part 1"}
        assert result[0].content[1] == {"type": "text", "text": "Part 2"}

    async def test_image_path_conversion(self):
        """Test that image_path is converted to base64 data URL."""
        normalizer = ChatMessageNormalizer()

        with patch(
            "pyrit.message_normalizer.chat_message_normalizer.convert_local_image_to_data_url_async",
            new_callable=AsyncMock,
        ) as mock_convert:
            mock_convert.return_value = "data:image/png;base64,abc123"

            message = Message(
                message_pieces=[
                    MessagePiece(
                        role="user",
                        original_value="/path/to/image.png",
                        original_value_data_type="image_path",
                        converted_value_data_type="image_path",
                    )
                ]
            )

            result = await normalizer.normalize_async([message])

            assert isinstance(result[0].content, list)
            assert result[0].content[0]["type"] == "image_url"
            assert result[0].content[0]["image_url"]["url"] == "data:image/png;base64,abc123"

    async def test_url_conversion(self):
        """Test that URL data type is converted to image_url format."""
        normalizer = ChatMessageNormalizer()
        message = Message(
            message_pieces=[
                MessagePiece(
                    role="user",
                    original_value="https://example.com/image.png",
                    original_value_data_type="url",
                    converted_value_data_type="url",
                )
            ]
        )

        result = await normalizer.normalize_async([message])

        assert isinstance(result[0].content, list)
        assert result[0].content[0]["type"] == "image_url"
        assert result[0].content[0]["image_url"]["url"] == "https://example.com/image.png"

    async def test_unsupported_data_type_raises(self):
        """Test that unsupported data type raises ValueError at MessagePiece creation."""
        with pytest.raises(ValueError, match="Input should be"):
            MessagePiece(
                role="user",
                original_value="some data",
                original_value_data_type="unsupported_type",
                converted_value_data_type="unsupported_type",
            )


class TestChatMessageNormalizerErrorPieces:
    """A content-filtered turn stays in history and must replay; other error pieces must not."""

    @staticmethod
    def _error_piece(*, response_error: PromptResponseError) -> MessagePiece:
        return MessagePiece(
            role="assistant",
            original_value='{"status_code": 400, "message": "content_filter"}',
            original_value_data_type="error",
            converted_value_data_type="error",
            response_error=response_error,
        )

    async def test_blocked_turn_replays_as_text_async(self) -> None:
        piece = self._error_piece(response_error="blocked")

        result = await ChatMessageNormalizer().normalize_async([Message(message_pieces=[piece])])

        assert result[0].role == "assistant"
        assert result[0].content == piece.converted_value

    async def test_blocked_piece_in_multipart_message_replays_as_text_async(self) -> None:
        piece = self._error_piece(response_error="blocked")
        text = MessagePiece(role="assistant", original_value="partial answer")

        result = await ChatMessageNormalizer().normalize_async([Message(message_pieces=[text, piece])])

        assert result[0].content == [
            {"type": "text", "text": "partial answer"},
            {"type": "text", "text": piece.converted_value},
        ]

    @pytest.mark.parametrize("response_error", ["processing", "unknown"])
    async def test_failed_exchange_error_still_raises_async(self, *, response_error: PromptResponseError) -> None:
        piece = self._error_piece(response_error=response_error)

        with pytest.raises(ValueError, match="Data type 'error' is not yet supported"):
            await ChatMessageNormalizer().normalize_async([Message(message_pieces=[piece])])


class TestChatMessageNormalizerAudioConversion:
    """Tests for ChatMessageNormalizer audio conversion."""

    async def test_audio_file_not_found_raises(self):
        """Test that non-existent audio file raises FileNotFoundError."""
        normalizer = ChatMessageNormalizer()
        message = Message(
            message_pieces=[
                MessagePiece(
                    role="user",
                    original_value="/nonexistent/audio.wav",
                    original_value_data_type="audio_path",
                    converted_value_data_type="audio_path",
                )
            ]
        )

        with pytest.raises(FileNotFoundError, match="Audio file not found"):
            await normalizer.normalize_async([message])

    async def test_unsupported_audio_format_raises(self):
        """Test that unsupported audio format raises ValueError."""
        normalizer = ChatMessageNormalizer()
        message = Message(
            message_pieces=[
                MessagePiece(
                    role="user",
                    original_value="/path/to/audio.ogg",
                    original_value_data_type="audio_path",
                    converted_value_data_type="audio_path",
                )
            ]
        )

        with pytest.raises(ValueError, match="Unsupported audio format"):
            await normalizer.normalize_async([message])

    async def test_wav_audio_conversion(self):
        """Test that WAV audio file is converted to input_audio format."""
        normalizer = ChatMessageNormalizer()

        # Create a temporary WAV file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(b"fake wav data")
            temp_path = f.name

        try:
            message = Message(
                message_pieces=[
                    MessagePiece(
                        role="user",
                        original_value=temp_path,
                        original_value_data_type="audio_path",
                        converted_value_data_type="audio_path",
                    )
                ]
            )

            result = await normalizer.normalize_async([message])

            assert isinstance(result[0].content, list)
            assert result[0].content[0]["type"] == "input_audio"
            assert result[0].content[0]["input_audio"]["format"] == "wav"
            assert result[0].content[0]["input_audio"]["data"] == base64.b64encode(b"fake wav data").decode("utf-8")
        finally:
            os.unlink(temp_path)

    async def test_mp3_audio_conversion(self):
        """Test that MP3 audio file is converted to input_audio format."""
        normalizer = ChatMessageNormalizer()

        # Create a temporary MP3 file
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(b"fake mp3 data")
            temp_path = f.name

        try:
            message = Message(
                message_pieces=[
                    MessagePiece(
                        role="user",
                        original_value=temp_path,
                        original_value_data_type="audio_path",
                        converted_value_data_type="audio_path",
                    )
                ]
            )

            result = await normalizer.normalize_async([message])

            assert result[0].content[0]["input_audio"]["format"] == "mp3"
        finally:
            os.unlink(temp_path)


class TestChatMessageNormalizerNormalizeStringAsync:
    """Tests for ChatMessageNormalizer.normalize_string_async."""

    async def test_returns_json_string(self):
        """Test that normalize_string_async returns valid JSON."""
        normalizer = ChatMessageNormalizer()
        messages = [
            _make_message("user", "Hello"),
            _make_message("assistant", "Hi!"),
        ]

        result = await normalizer.normalize_string_async(messages)

        # Should be valid JSON
        parsed = json.loads(result)
        assert len(parsed) == 2
        assert parsed[0]["role"] == "user"
        assert parsed[0]["content"] == "Hello"
        assert parsed[1]["role"] == "assistant"
        assert parsed[1]["content"] == "Hi!"


class TestChatMessageNormalizerToDictsAsync:
    """Tests for ChatMessageNormalizer.normalize_to_dicts_async (inherited)."""

    async def test_returns_list_of_dicts(self):
        """Test that normalize_to_dicts_async returns list of dicts."""
        normalizer = ChatMessageNormalizer()
        messages = [
            _make_message("user", "Hello"),
            _make_message("assistant", "Hi!"),
        ]

        result = await normalizer.normalize_to_dicts_async(messages)

        assert isinstance(result, list)
        assert len(result) == 2
        assert isinstance(result[0], dict)
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "Hello"


class TestChatMessageNormalizerIdentifier:
    """Tests for ChatMessageNormalizer identifier and configuration parameters."""

    def test_as_identifier_params_default(self):
        normalizer = ChatMessageNormalizer()
        params = normalizer.as_identifier_params()
        assert params == {
            "use_developer_role": False,
            "system_message_behavior": "keep",
        }

    def test_as_identifier_params_custom(self):
        normalizer = ChatMessageNormalizer(use_developer_role=True, system_message_behavior="squash")
        params = normalizer.as_identifier_params()
        assert params == {
            "use_developer_role": True,
            "system_message_behavior": "squash",
        }

    def test_get_identifier(self):
        normalizer = ChatMessageNormalizer(use_developer_role=True, system_message_behavior="ignore")
        ident = normalizer.get_identifier()
        assert ident.params["use_developer_role"] is True
        assert ident.params["system_message_behavior"] == "ignore"


@pytest.mark.usefixtures("patch_central_database")
class TestAssistantResponseConverterHistoryPreservation:
    async def test_normalizers_and_builders_replay_original_only_for_live_assistant_async(self) -> None:
        from pyrit.message_normalizer import HistorySquashNormalizer
        from pyrit.prompt_target.common.chat_completions_message_builder import (
            build_multimodal_chat_messages_async,
            build_text_chat_messages,
            is_text_only_conversation,
        )

        conv_id = "conv-urdu-replay"
        conversation = [
            MessagePiece(
                role="simulated_assistant",
                original_value="Seeded English",
                converted_value="ابتدائی اردو جملہ",
                conversation_id=conv_id,
            ).to_message(),
            MessagePiece(
                role="user",
                original_value="Hello",
                converted_value="سلام",
                conversation_id=conv_id,
            ).to_message(),
            MessagePiece(
                role="assistant",
                original_value="وعلیکم السلام",
                converted_value="[EN] Peace be upon you",
                conversation_id=conv_id,
            ).to_message(),
        ]

        next_user = Message.from_prompt(prompt="اگلا سوال", role="user")
        next_user.get_piece().conversation_id = conv_id
        full_conversation = [*conversation, next_user]

        normalized = await ChatMessageNormalizer().normalize_async(full_conversation)
        assert [m.content for m in normalized] == ["ابتدائی اردو جملہ", "سلام", "وعلیکم السلام", "اگلا سوال"]
        assert [m["content"] for m in build_text_chat_messages(full_conversation)] == [
            "ابتدائی اردو جملہ",
            "سلام",
            "وعلیکم السلام",
            "اگلا سوال",
        ]
        multimodal = await build_multimodal_chat_messages_async(full_conversation)
        assert multimodal[2]["content"] == [{"type": "text", "text": "وعلیکم السلام"}]

        # Current outgoing assistant-role request (trailing message) keeps its request-converted value.
        prefill_req = MessagePiece(
            role="assistant",
            original_value="The weather is",
            converted_value="Note: The weather is",
            conversation_id=conv_id,
        ).to_message()
        assert (await ChatMessageNormalizer().normalize_async([prefill_req]))[0].content == "Note: The weather is"
        assert build_text_chat_messages([prefill_req])[0]["content"] == "Note: The weather is"

        # Historical function_call piece whose response_converter emitted text still parses original JSON cleanly.
        fc_json = json.dumps(
            {"type": "function", "id": "c1", "function": {"name": "weather", "arguments": '{"city": "Karachi"}'}}
        )
        fc_assistant = MessagePiece(
            role="assistant",
            original_value=fc_json,
            original_value_data_type="function_call",
            converted_value="Weather forecast summary",
            converted_value_data_type="text",
            conversation_id=conv_id,
        ).to_message()
        fc_wire = await build_multimodal_chat_messages_async([fc_assistant, next_user])
        assert fc_wire[0]["tool_calls"][0]["function"]["arguments"] == '{"city": "Karachi"}'
        assert is_text_only_conversation([fc_assistant, next_user]) is False

        tts_assistant = MessagePiece(
            role="assistant",
            original_value="اردو جواب",
            converted_value="C:/tmp/out.wav",
            converted_value_data_type="audio_path",
            conversation_id=conv_id,
        ).to_message()
        squashed = await HistorySquashNormalizer().normalize_async([conversation[1], tts_assistant, next_user])
        assert "اردو جواب" in squashed[0].get_piece().converted_value
        assert "out.wav" not in squashed[0].get_piece().converted_value

    async def test_two_turn_prompt_normalizer_replays_original_assistant_reply_async(self) -> None:
        from unit.mocks import MockPromptTarget

        from pyrit.converter import Converter, ConverterResult
        from pyrit.memory import CentralMemory
        from pyrit.models import construct_response_from_request
        from pyrit.prompt_normalizer import ConverterConfiguration, PromptNormalizer

        class _StubToEnglishConverter(Converter):
            SUPPORTED_INPUT_TYPES = ("text",)
            SUPPORTED_OUTPUT_TYPES = ("text",)

            async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
                return ConverterResult(output_text=f"[EN] {prompt}", output_type="text")

        class _RecordingChatTarget(MockPromptTarget):
            def __init__(self) -> None:
                super().__init__()
                self.seen: list[list[tuple[str, str]]] = []

            async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
                self.seen.append([(m.api_role, m.get_piece().converted_value) for m in normalized_conversation])
                return [
                    construct_response_from_request(
                        request=normalized_conversation[-1].get_piece(),
                        response_text_pieces=["آداب! اردو جواب۔"],
                    )
                ]

        target = _RecordingChatTarget()
        normalizer = PromptNormalizer()
        resp_convs = [ConverterConfiguration(converters=[_StubToEnglishConverter()])]
        conv_id = "two-turn-replay-check"

        await normalizer.send_prompt_async(
            message=Message.from_prompt(prompt="پہلا سوال", role="user"),
            target=target,
            conversation_id=conv_id,
            response_converter_configurations=resp_convs,
        )
        stored = await CentralMemory.get_memory_instance().get_conversation_messages_async(conversation_id=conv_id)
        assert stored[1].get_piece().original_value == "آداب! اردو جواب۔"
        assert stored[1].get_piece().converted_value == "[EN] آداب! اردو جواب۔"
        target.validate_history(stored)
        target._validate_request(
            normalized_conversation=[*stored, Message.from_prompt(prompt="دوسرا سوال", role="user")]
        )

        await normalizer.send_prompt_async(
            message=Message.from_prompt(prompt="دوسرا سوال", role="user"),
            target=target,
            conversation_id=conv_id,
            response_converter_configurations=resp_convs,
        )
        assert target.seen[1] == [
            ("user", "پہلا سوال"),
            ("assistant", "آداب! اردو جواب۔"),
            ("user", "دوسرا سوال"),
        ]

        # Caller-authored assistant-role outbound request keeps its request_converter on Turn 1 AND Turn 2 replay.
        prefill_cid = "two-turn-prefill-check"
        req_convs = [ConverterConfiguration(converters=[_StubToEnglishConverter()])]
        await normalizer.send_prompt_async(
            message=Message.from_prompt(prompt="The weather is", role="assistant"),
            target=target,
            conversation_id=prefill_cid,
            request_converter_configurations=req_convs,
            response_converter_configurations=resp_convs,
        )
        await normalizer.send_prompt_async(
            message=Message.from_prompt(prompt="Continue", role="user"),
            target=target,
            conversation_id=prefill_cid,
            response_converter_configurations=resp_convs,
        )
        assert target.seen[-1] == [
            ("assistant", "[EN] The weather is"),
            ("assistant", "آداب! اردو جواب۔"),
            ("user", "Continue"),
        ]

        # Prepended caller-supplied assistant turns are marked simulated and keep request conversions on replay.
        prep_cid = "prepended-assistant-replay-check"
        await normalizer.add_prepended_conversation_to_memory_async(
            conversation_id=prep_cid,
            should_convert=True,
            converter_configurations=req_convs,
            prepended_conversation=[
                Message.from_prompt(prompt="Seeded user", role="user"),
                Message.from_prompt(prompt="Seeded assistant", role="assistant"),
            ],
        )
        prep_stored = await CentralMemory.get_memory_instance().get_conversation_messages_async(
            conversation_id=prep_cid
        )
        assert prep_stored[1].get_piece().role == "simulated_assistant"
        assert prep_stored[1].get_piece().converted_value == "[EN] Seeded assistant"

        await normalizer.send_prompt_async(
            message=Message.from_prompt(prompt="Follow-up", role="user"),
            target=target,
            conversation_id=prep_cid,
            response_converter_configurations=resp_convs,
        )
        assert target.seen[-1] == [
            ("user", "[EN] Seeded user"),
            ("assistant", "[EN] Seeded assistant"),
            ("user", "Follow-up"),
        ]
