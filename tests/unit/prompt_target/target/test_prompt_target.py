# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
from collections.abc import MutableSequence
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types.chat import ChatCompletion
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import MockPromptTarget, get_sample_conversations, openai_chat_response_json_dict

from pyrit.executor.attack import AttackStrategy
from pyrit.memory import MemoryInterface
from pyrit.message_normalizer import HistorySquashNormalizer
from pyrit.models import (
    ChatMessageRole,
    ComponentIdentifier,
    Conversation,
    LogprobParameterResolution,
    Message,
    MessagePiece,
    ParameterResolution,
    PromptDataType,
    RequestGenerationInfo,
    flatten_to_message_pieces,
)
from pyrit.prompt_target import (
    AzureBlobStorageTarget,
    AzureMLChatTarget,
    CapabilityHandlingPolicy,
    CapabilityName,
    OpenAIChatTarget,
    PromptShieldTarget,
    TargetCapabilities,
    TargetConfiguration,
    UnsupportedCapabilityBehavior,
)
from pyrit.prompt_target.common.target_send_context import ProvidedHistorySendContext


@pytest.fixture
def sample_entries() -> MutableSequence[MessagePiece]:
    conversations = get_sample_conversations()
    return flatten_to_message_pieces(conversations)


@pytest.fixture
def openai_response_json() -> dict:
    return openai_chat_response_json_dict()


@pytest.fixture
def azure_openai_target(patch_central_database):
    return OpenAIChatTarget(
        model_name="gpt-4",
        endpoint="test",
        api_key="test",
    )


@pytest.fixture
def mock_attack_strategy():
    """Create a mock attack strategy for testing"""
    strategy = MagicMock(spec=AttackStrategy)
    strategy.execute_async = AsyncMock()
    strategy.execute_with_context_async = AsyncMock()
    strategy.get_identifier.return_value = ComponentIdentifier(
        class_name="TestAttack",
        class_module="pyrit.executor.attack.test_attack",
    )
    return strategy


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("error", [None, ValueError, asyncio.CancelledError])
def test_capabilities_scope_restores_configuration_and_preserves_policy(error: type[BaseException] | None) -> None:
    target = MockPromptTarget(
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(supports_multi_turn=True),
            normalizer_overrides={CapabilityName.EDITABLE_HISTORY: HistorySquashNormalizer()},
        )
    )
    other = MockPromptTarget()
    original = target.configuration
    other_original = other.configuration
    saved = original.capabilities.model_copy(update={"supports_multi_turn": False, "supports_json_output": True})

    def scoped_operation() -> None:
        with target.capabilities_scope(saved):
            assert target.configuration is not original
            assert target.configuration.policy is original.policy
            assert target.configuration.normalizer_overrides == original.normalizer_overrides
            assert target.configuration.pipeline.has_normalizer_for(capability=CapabilityName.EDITABLE_HISTORY)
            assert target.capabilities == saved
            assert other.configuration is other_original
            with other.capabilities_scope(saved):
                assert target.capabilities == saved
                assert other.capabilities == saved
                with target.capabilities_scope(original.capabilities):
                    assert target.capabilities == original.capabilities
                assert target.capabilities == saved
            if error is not None:
                raise error("Interrupted scoped operation")

    if error is None:
        scoped_operation()
    else:
        with pytest.raises(error):
            scoped_operation()
    assert target.configuration is original
    assert target.capabilities == original.capabilities
    assert other.configuration is other_original


@pytest.mark.usefixtures("patch_central_database")
async def test_probe_scope_changes_settings_only_for_its_own_task() -> None:
    target = MockPromptTarget()
    target._execute_tools = True
    original = target.configuration
    probe_configuration = TargetConfiguration(capabilities=TargetCapabilities(supports_json_output=True))
    probing = asyncio.Event()
    probed = asyncio.Event()
    seen_by_other_task: list[object] = []

    async def concurrent_send_async() -> None:
        await probing.wait()
        seen_by_other_task.extend([target.configuration, target._execute_tools])
        probed.set()

    other_task = asyncio.create_task(concurrent_send_async())
    with target._probe_scope(configuration=probe_configuration, attributes={"_execute_tools": False}):
        assert target.configuration is probe_configuration
        assert target._execute_tools is False
        probing.set()
        await asyncio.wait_for(probed.wait(), timeout=TEST_WATCHDOG_SECONDS)
    await other_task

    assert seen_by_other_task == [original, True]
    assert target.configuration is original
    assert target._execute_tools is True


@pytest.mark.usefixtures("patch_central_database")
def test_probe_scope_rejects_attributes_that_would_change_every_task() -> None:
    target = MockPromptTarget()
    with pytest.raises(ValueError, match="MockPromptTarget._endpoint cannot be overridden for one task"):
        with target._probe_scope(configuration=target.configuration, attributes={"_endpoint": "elsewhere"}):
            pass


@pytest.mark.usefixtures("patch_central_database")
async def test_capabilities_scope_does_not_change_concurrent_target_reads_async() -> None:
    target = MockPromptTarget()
    original = target.configuration
    saved = target.capabilities.model_copy(update={"supports_multi_turn": False})
    entered = asyncio.Event()
    release = asyncio.Event()

    async def scoped_operation_async() -> None:
        with target.capabilities_scope(saved):
            entered.set()
            await asyncio.wait_for(release.wait(), timeout=TEST_WATCHDOG_SECONDS)
            assert target.capabilities == saved

    task = asyncio.create_task(scoped_operation_async())
    try:
        await asyncio.wait_for(entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
        assert target.configuration is original
        assert target.capabilities.supports_multi_turn
    finally:
        release.set()
        await task
    assert target.configuration is original


@pytest.mark.parametrize("data_type", ["audio_path", "video_path"])
@pytest.mark.parametrize("converted", [False, True])
def test_validate_history_checks_all_effective_types(
    *, azure_openai_target: OpenAIChatTarget, data_type: PromptDataType, converted: bool
) -> None:
    piece = MessagePiece(
        role="user",
        original_value="not-loaded",
        original_value_data_type="text" if converted else data_type,
        converted_value="not-loaded",
        converted_value_data_type=data_type,
    )
    history = [piece.to_message(), MessagePiece(role="simulated_assistant", original_value="reply").to_message()]
    before = [message.model_dump() for message in history]
    with pytest.raises(ValueError, match=data_type):
        azure_openai_target.validate_history(history)
    assert [message.model_dump() for message in history] == before


def test_validate_history_uses_converted_type_and_allows_incomplete_history(
    azure_openai_target: OpenAIChatTarget,
) -> None:
    azure_openai_target.validate_history([])
    history = [
        MessagePiece(
            role="user",
            original_value="not-loaded.wav",
            original_value_data_type="audio_path",
            converted_value="transcript",
            converted_value_data_type="text",
        ).to_message(),
        MessagePiece(role="simulated_assistant", original_value="reply").to_message(),
    ]
    azure_openai_target.validate_history(history)
    azure_openai_target.apply_capabilities(
        capabilities=azure_openai_target.capabilities.model_copy(
            update={"input_modalities": frozenset({frozenset({"text"}), frozenset({"function_call"})})}
        )
    )
    history.append(
        MessagePiece(
            role="simulated_assistant",
            original_value='{"call_id":"call-1","name":"lookup","arguments":"{}"}',
            original_value_data_type="function_call",
        ).to_message()
    )
    azure_openai_target.validate_history(history)


@pytest.mark.parametrize(
    ("file_types", "file_name", "accepted"),
    [
        (None, "report.docx", True),
        (None, "data", True),
        ({"application/pdf"}, "report.pdf", True),
        ({"application/pdf"}, "report.docx", False),
        ({"application/pdf"}, "data", False),
    ],
)
def test_validate_history_checks_file_types(
    *, azure_openai_target: OpenAIChatTarget, file_types: set[str] | None, file_name: str, accepted: bool
) -> None:
    if file_types is not None:
        azure_openai_target.apply_capabilities(
            capabilities=azure_openai_target.capabilities.model_copy(update={"input_file_types": frozenset(file_types)})
        )
    history = [
        MessagePiece(
            role="user",
            original_value=file_name,
            original_value_data_type="binary_path",
            converted_value=file_name,
            converted_value_data_type="binary_path",
        ).to_message(),
        MessagePiece(role="simulated_assistant", original_value="reply").to_message(),
    ]
    if accepted:
        azure_openai_target.validate_history(history)
    else:
        with pytest.raises(ValueError, match="history file types"):
            azure_openai_target.validate_history(history)


def test_validate_history_preserves_provider_validation(azure_openai_target: OpenAIChatTarget) -> None:
    history = [MessagePiece(role="user", original_value="text").to_message()]
    with patch.object(azure_openai_target, "validate_tool_history", side_effect=ValueError("provider constraint")):
        with pytest.raises(ValueError, match="provider constraint"):
            azure_openai_target.validate_history(history)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("configuration", "allowed"),
    [
        pytest.param(
            TargetConfiguration(
                capabilities=TargetCapabilities(supports_multi_turn=True, supports_editable_history=True)
            ),
            True,
            id="native-editable-history",
        ),
        pytest.param(
            TargetConfiguration(capabilities=TargetCapabilities(supports_multi_turn=True)),
            False,
            id="no-replay-path",
        ),
        pytest.param(
            TargetConfiguration(
                capabilities=TargetCapabilities(supports_multi_turn=True),
                policy=CapabilityHandlingPolicy(
                    behaviors={CapabilityName.EDITABLE_HISTORY: UnsupportedCapabilityBehavior.ADAPT}
                ),
            ),
            False,
            id="policy-without-adapter",
        ),
        pytest.param(
            TargetConfiguration(
                capabilities=TargetCapabilities(supports_multi_turn=True),
                normalizer_overrides={CapabilityName.EDITABLE_HISTORY: HistorySquashNormalizer()},
            ),
            True,
            id="explicit-history-adapter",
        ),
        pytest.param(
            TargetConfiguration(
                capabilities=TargetCapabilities(),
                policy=CapabilityHandlingPolicy(
                    behaviors={CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.ADAPT}
                ),
            ),
            True,
            id="single-turn-history-adaptation",
        ),
        pytest.param(
            TargetConfiguration(
                capabilities=TargetCapabilities(supports_multi_turn=True),
                normalizer_overrides={CapabilityName.MULTI_TURN: HistorySquashNormalizer()},
            ),
            False,
            id="unused-multi-turn-adapter",
        ),
    ],
)
def test_validate_history_replay_checks_configured_path(*, configuration: TargetConfiguration, allowed: bool) -> None:
    target = MockPromptTarget(custom_configuration=configuration)
    if allowed:
        target.validate_history_replay()
    else:
        with pytest.raises(ValueError, match="supports_editable_history"):
            target.validate_history_replay()
    assert target.configuration is configuration
    assert not target.prompt_sent


async def test_set_system_prompt(azure_openai_target: OpenAIChatTarget, mock_attack_strategy: AttackStrategy):
    (
        await azure_openai_target.set_system_prompt_async(
            system_prompt="system prompt",
            conversation_id="1",
        )
    )

    chats = await azure_openai_target._memory.get_message_pieces_async(conversation_id="1")
    assert len(chats) == 1, f"Expected 1 chat, got {len(chats)}"
    assert chats[0].api_role == "system"
    assert chats[0].converted_value == "system prompt"


async def test_set_system_prompt_adds_memory(
    azure_openai_target: OpenAIChatTarget, mock_attack_strategy: AttackStrategy
):
    (
        await azure_openai_target.set_system_prompt_async(
            system_prompt="system prompt",
            conversation_id="1",
        )
    )

    chats = await azure_openai_target._memory.get_message_pieces_async(conversation_id="1")
    assert len(chats) == 1, f"Expected 1 chats, got {len(chats)}"
    assert chats[0].api_role == "system"


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("supports_multi_turn", "supports_editable_history", "supports_system_prompt", "policy", "expected_error"),
    [
        pytest.param(True, False, True, None, None, id="native-system-without-editable-history"),
        pytest.param(
            True,
            True,
            False,
            CapabilityHandlingPolicy(behaviors={CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.ADAPT}),
            None,
            id="editable-history-without-native-system",
        ),
        pytest.param(False, True, True, None, ValueError, id="without-multi-turn-editable"),
        pytest.param(False, False, True, None, ValueError, id="without-multi-turn-native-system"),
        pytest.param(True, False, False, None, ValueError, id="without-editable-or-native-system"),
    ],
)
async def test_set_system_prompt_capability_admission_and_nonmutation(
    *,
    sqlite_instance: MemoryInterface,
    supports_multi_turn: bool,
    supports_editable_history: bool,
    supports_system_prompt: bool,
    policy: CapabilityHandlingPolicy | None,
    expected_error: type[ValueError] | None,
) -> None:
    conversation_id = "system-prompt-capability-conversation"
    target = _make_identifier_target(
        capabilities=TargetCapabilities(
            supports_multi_turn=supports_multi_turn,
            supports_editable_history=supports_editable_history,
            supports_system_prompt=supports_system_prompt,
        ),
        policy=policy,
    )

    if expected_error is None:
        await target.set_system_prompt_async(system_prompt="be concise", conversation_id=conversation_id)
        stored = await sqlite_instance.get_conversation_messages_async(conversation_id=conversation_id)
        assert len(stored) == 1
        piece = stored[0].get_piece()
        assert piece.api_role == "system"
        assert piece.converted_value == "be concise"
        assert piece.conversation_id == conversation_id
    else:
        with pytest.raises(
            expected_error,
            match="It must support multi-turn conversations and either editable history or native system prompts.",
        ):
            await target.set_system_prompt_async(system_prompt="be concise", conversation_id=conversation_id)
        assert await sqlite_instance.get_conversation_messages_async(conversation_id=conversation_id) == []
        assert (
            await sqlite_instance.get_target_identifiers_async(identifier_hashes=[target.get_identifier().hash]) == []
        )


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("existing_role", "existing_content"),
    [
        pytest.param("system", "be concise", id="repeated-system-prompt"),
        pytest.param("user", "existing user message", id="existing-user-message"),
    ],
)
async def test_set_system_prompt_rejects_nonempty_conversation_without_mutation(
    *,
    sqlite_instance: MemoryInterface,
    existing_role: str,
    existing_content: str,
) -> None:
    conversation_id = "nonempty-system-prompt-conversation"
    target = _make_identifier_target(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            supports_editable_history=False,
            supports_system_prompt=True,
        )
    )
    if existing_role == "system":
        await target.set_system_prompt_async(system_prompt=existing_content, conversation_id=conversation_id)
    else:
        await sqlite_instance.add_conversation_to_memory_async(
            conversation=Conversation(conversation_id=conversation_id, target_identifier=target.get_identifier())
        )
        await sqlite_instance.add_message_to_memory_async(
            request=MessagePiece(
                role="user",
                conversation_id=conversation_id,
                original_value=existing_content,
                converted_value=existing_content,
            ).to_message()
        )

    with pytest.raises(RuntimeError, match="Conversation already exists"):
        await target.set_system_prompt_async(system_prompt="be expansive", conversation_id=conversation_id)

    stored = await sqlite_instance.get_conversation_messages_async(conversation_id=conversation_id)
    assert len(stored) == 1
    piece = stored[0].get_piece()
    assert piece.api_role == existing_role
    assert piece.converted_value == existing_content
    assert piece.conversation_id == conversation_id


@pytest.mark.parametrize("multi_turn,editable_history", [(False, True), (True, False)])
async def test_set_system_prompt_rejects_unsupported_history_without_writing(
    azure_openai_target: OpenAIChatTarget, multi_turn: bool, editable_history: bool
) -> None:
    azure_openai_target.apply_capabilities(
        capabilities=TargetCapabilities(supports_multi_turn=multi_turn, supports_editable_history=editable_history)
    )
    with pytest.raises(
        ValueError, match="multi-turn conversations and either editable history or native system prompts"
    ):
        await azure_openai_target.set_system_prompt_async(system_prompt="rejected", conversation_id="unsupported")
    assert await azure_openai_target._memory.get_message_pieces_async(conversation_id="unsupported") == []


async def test_set_system_prompt_preserves_existing_conversation(azure_openai_target: OpenAIChatTarget) -> None:
    memory = azure_openai_target._memory
    piece = MessagePiece(role="user", original_value="existing", conversation_id="existing")
    await memory.add_message_to_memory_async(request=piece.to_message())

    with pytest.raises(RuntimeError, match="Conversation already exists"):
        await azure_openai_target.set_system_prompt_async(system_prompt="rejected", conversation_id="existing")

    stored = await memory.get_message_pieces_async(conversation_id="existing")
    assert [(item.id, item.converted_value) for item in stored] == [(piece.id, "existing")]


async def test_dispose_db_engine_awaits_memory_cleanup(azure_openai_target: OpenAIChatTarget) -> None:
    with (
        patch.object(azure_openai_target._memory, "dispose_engine_async", new_callable=AsyncMock) as dispose,
        patch.object(azure_openai_target._memory, "dispose_engine", side_effect=AssertionError("Sync cleanup")),
    ):
        await azure_openai_target.dispose_db_engine_async()
    dispose.assert_awaited_once()


async def test_send_prompt_with_system_calls_chat_complete(
    azure_openai_target: OpenAIChatTarget,
    openai_response_json: dict,
    sample_entries: MutableSequence[MessagePiece],
    mock_attack_strategy: AttackStrategy,
):
    # Mock SDK response
    mock_response = MagicMock()
    mock_choice = MagicMock()
    mock_choice.logprobs = None
    mock_choice.finish_reason = "stop"
    mock_message = MagicMock()
    mock_message.content = "hi"
    mock_message.audio = None  # Explicitly set to avoid MagicMock auto-creation
    mock_message.tool_calls = None
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]

    with patch.object(
        azure_openai_target._async_client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = mock_response

        (
            await azure_openai_target.set_system_prompt_async(
                system_prompt="system prompt",
                conversation_id="1",
            )
        )

        request = sample_entries[0]
        request.converted_value = "hi, I am a victim chatbot, how can I help?"
        request.conversation_id = "1"

        await azure_openai_target.send_prompt_async(message=Message(message_pieces=[request]))

        mock_create.assert_called_once()


async def test_send_prompt_async_with_delay(
    azure_openai_target: OpenAIChatTarget,
    openai_response_json: dict,
    sample_entries: MutableSequence[MessagePiece],
):
    azure_openai_target._max_requests_per_minute = 10

    # Mock SDK response
    mock_response = MagicMock()
    mock_choice = MagicMock()
    mock_choice.logprobs = None
    mock_choice.finish_reason = "stop"
    mock_message = MagicMock()
    mock_message.content = "hi"
    mock_message.audio = None  # Explicitly set to avoid MagicMock auto-creation
    mock_message.tool_calls = None
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]

    with (
        patch.object(
            azure_openai_target._async_client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create,
        patch("asyncio.sleep") as mock_sleep,
    ):
        mock_create.return_value = mock_response

        request = sample_entries[0]
        request.converted_value = "hi, I am a victim chatbot, how can I help?"

        await azure_openai_target.send_prompt_async(message=Message(message_pieces=[request]))

        mock_create.assert_called_once()
        mock_sleep.assert_called_once_with(6)  # 60/max_requests_per_minute


# ---------------------------------------------------------------------------
# Normalizer metadata and conversation ownership
# ---------------------------------------------------------------------------

_LINEAGE_CONVERSATION_ID = "original-conv-id-12345"
_LINEAGE_PROMPT_METADATA = {"scenario": "test_scenario", "turn": 3}


def _make_lineage_piece(*, role: ChatMessageRole, content: str) -> MessagePiece:
    return MessagePiece(
        role=role,
        conversation_id=_LINEAGE_CONVERSATION_ID,
        original_value=content,
        converted_value=content,
        original_value_data_type="text",
        converted_value_data_type="text",
        prompt_metadata=dict(_LINEAGE_PROMPT_METADATA),
    )


def _make_lineage_message(*, role: ChatMessageRole, content: str) -> Message:
    return Message(message_pieces=[_make_lineage_piece(role=role, content=content)])


def _make_mock_chat_completion(content: str = "response") -> MagicMock:
    mock = MagicMock(spec=ChatCompletion)
    mock.choices = [MagicMock()]
    mock.choices[0].logprobs = None
    mock.choices[0].finish_reason = "stop"
    mock.choices[0].message.content = content
    mock.choices[0].message.audio = None
    mock.choices[0].message.tool_calls = None
    mock.model_dump_json.return_value = json.dumps(
        {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
    )
    return mock


@pytest.mark.usefixtures("patch_central_database")
async def test_history_squash_preserves_metadata_on_normalized_message():
    """
    History squash preserves the current request's metadata, and the target stamps
    the active conversation ID on its output.
    """
    target = OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=False,
                supports_system_prompt=True,
                supports_multi_message_pieces=True,
                input_modalities=frozenset({frozenset(["text"])}),
            ),
            policy=CapabilityHandlingPolicy(
                behaviors={
                    CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.ADAPT,
                    CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.RAISE,
                }
            ),
        ),
    )

    history_msg = _make_lineage_message(role="assistant", content="previous answer")
    user_msg = _make_lineage_message(role="user", content="follow-up question")

    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[history_msg])
    target._memory = mock_memory

    normalized = await target._get_normalized_conversation_async(message=user_msg)

    assert len(normalized) == 1

    normalized_piece = normalized[0].message_pieces[0]

    assert normalized_piece.conversation_id == _LINEAGE_CONVERSATION_ID
    assert normalized_piece.prompt_metadata == _LINEAGE_PROMPT_METADATA


@pytest.mark.usefixtures("patch_central_database")
async def test_response_preserves_metadata_after_history_squash():
    """
    End-to-end: after history squash the response must carry the original
    request's conversation ID and prompt metadata.
    """
    target = OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=False,
                supports_system_prompt=True,
                supports_multi_message_pieces=True,
                input_modalities=frozenset({frozenset(["text"])}),
            ),
            policy=CapabilityHandlingPolicy(
                behaviors={
                    CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.ADAPT,
                    CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.RAISE,
                }
            ),
        ),
    )

    history_msg = _make_lineage_message(role="assistant", content="previous answer")
    user_msg = _make_lineage_message(role="user", content="follow-up question")

    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[history_msg])
    target._memory = mock_memory

    mock_completion = _make_mock_chat_completion("target response")
    target._async_client.chat.completions.create = AsyncMock(return_value=mock_completion)

    response_messages = await target.send_prompt_async(message=user_msg)

    assert len(response_messages) == 1
    response_piece = response_messages[0].message_pieces[0]

    assert response_piece.conversation_id == _LINEAGE_CONVERSATION_ID
    # Lineage metadata survives alongside the metadata captured from the API response.
    info = RequestGenerationInfo(
        temperature=ParameterResolution(requested=None, resolved=None, source="provider_default"),
        logprobs=LogprobParameterResolution(requested=None, resolved=None, source="provider_default"),
        top_logprobs=LogprobParameterResolution(requested=None, resolved=None, source="provider_default"),
        request_piece_ids=(str(user_msg.get_piece().id),),
    )
    assert response_piece.prompt_metadata == {
        **_LINEAGE_PROMPT_METADATA,
        "finish_reason": "stop",
        **info.to_metadata(),
    }


@pytest.mark.usefixtures("patch_central_database")
async def test_system_squash_preserves_metadata():
    """
    GenericSystemSquashNormalizer preserves the current request's metadata when
    it builds the replacement user message.
    """
    target = OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=True,
                supports_system_prompt=False,
                supports_multi_message_pieces=True,
                input_modalities=frozenset({frozenset(["text"])}),
            ),
            policy=CapabilityHandlingPolicy(
                behaviors={
                    CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.RAISE,
                    CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.ADAPT,
                }
            ),
        ),
    )

    system_msg = _make_lineage_message(role="system", content="be helpful")
    user_msg = _make_lineage_message(role="user", content="hello")

    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[system_msg])
    target._memory = mock_memory

    normalized = await target._get_normalized_conversation_async(message=user_msg)

    assert len(normalized) == 1
    assert "be helpful" in normalized[0].get_value()

    normalized_piece = normalized[0].message_pieces[0]

    assert normalized_piece.conversation_id == _LINEAGE_CONVERSATION_ID
    assert normalized_piece.prompt_metadata == _LINEAGE_PROMPT_METADATA


@pytest.mark.usefixtures("patch_central_database")
async def test_history_squash_preserves_metadata_on_all_output_pieces():
    """
    Every piece produced by history squash keeps the current request's metadata
    and receives the active conversation ID.
    """
    target = OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=False,
                supports_system_prompt=True,
                supports_multi_message_pieces=True,
                input_modalities=frozenset({frozenset(["text"])}),
            ),
            policy=CapabilityHandlingPolicy(
                behaviors={
                    CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.ADAPT,
                    CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.RAISE,
                }
            ),
        ),
    )

    history_msg = _make_lineage_message(role="assistant", content="previous answer")
    # Build a user message with two pieces to exercise multi-piece stamping.
    user_msg = Message(
        message_pieces=[
            _make_lineage_piece(role="user", content="first part"),
            _make_lineage_piece(role="user", content="second part"),
        ]
    )

    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[history_msg])
    target._memory = mock_memory

    normalized = await target._get_normalized_conversation_async(message=user_msg)

    assert len(normalized) == 1

    for piece in normalized[0].message_pieces:
        assert piece.conversation_id == _LINEAGE_CONVERSATION_ID
        assert piece.prompt_metadata == _LINEAGE_PROMPT_METADATA


@pytest.mark.usefixtures("patch_central_database")
async def test_conversation_id_stamped_without_merging_normalizer_output_metadata():
    """
    The target stamps conversation_id on every normalized output while leaving
    each normalizer-produced message's metadata authoritative.
    """
    target = OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
    )

    history_msg = _make_lineage_message(role="assistant", content="previous answer")
    # Give history distinct metadata to verify it's preserved.
    history_msg.message_pieces[0].prompt_metadata = {"original": "history_meta"}

    user_msg = _make_lineage_message(role="user", content="hello")

    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[history_msg])
    target._memory = mock_memory

    # Simulate a normalizer that inserts a new message with a random conversation_id.
    new_piece = MessagePiece(
        role="user",
        conversation_id="random-normalizer-uuid",
        original_value="injected",
        converted_value="injected",
        original_value_data_type="text",
        converted_value_data_type="text",
    )
    new_msg = Message(message_pieces=[new_piece])
    replacement_piece = MessagePiece(
        role="user",
        conversation_id="another-normalizer-uuid",
        original_value="replacement",
        converted_value="replacement",
        original_value_data_type="text",
        converted_value_data_type="text",
    )
    replacement_msg = Message(message_pieces=[replacement_piece])

    with patch.object(target.configuration, "normalize_async", new_callable=AsyncMock) as mock_normalize:
        mock_normalize.return_value = [history_msg, new_msg, replacement_msg]
        normalized = await target._get_normalized_conversation_async(message=user_msg)

        # All messages should carry the correct conversation_id.
        for msg in normalized:
            for piece in msg.message_pieces:
                assert piece.conversation_id == _LINEAGE_CONVERSATION_ID

        # History message's other metadata should be untouched.
        assert normalized[0].message_pieces[0].prompt_metadata == {"original": "history_meta"}

        # New messages keep exactly the metadata produced by the normalizer.
        assert normalized[1].message_pieces[0].prompt_metadata == {}
        assert normalized[-1].message_pieces[0].prompt_metadata == {}


@pytest.mark.usefixtures("patch_central_database")
async def test_json_schema_stripped_for_non_schema_target_remains_authoritative():
    """
    Regression: for a non-schema target (default ADAPT) the embedded json_schema is
    removed by JsonSchemaNormalizer and must not be reintroduced from the source
    request metadata.
    """
    target = OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
    )
    assert target.configuration.capabilities.supports_json_schema is False

    piece = MessagePiece(
        role="user",
        conversation_id=_LINEAGE_CONVERSATION_ID,
        original_value="score this",
        converted_value="score this",
        original_value_data_type="text",
        converted_value_data_type="text",
        prompt_metadata={"response_format": "json", "json_schema": {"type": "object"}},
    )
    user_msg = Message(message_pieces=[piece])

    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[])
    target._memory = mock_memory

    normalized = await target._get_normalized_conversation_async(message=user_msg)

    last_piece = normalized[-1].message_pieces[0]
    assert "json_schema" not in last_piece.prompt_metadata
    assert last_piece.prompt_metadata.get("response_format") == "json"


@pytest.mark.usefixtures("patch_central_database")
async def test_json_schema_only_metadata_fully_stripped_remains_authoritative():
    """
    Regression: even when json_schema is the ONLY metadata key, the strip leaves empty
    metadata and the target must not restore the original json_schema.
    """
    target = OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
    )

    piece = MessagePiece(
        role="user",
        conversation_id=_LINEAGE_CONVERSATION_ID,
        original_value="score this",
        converted_value="score this",
        original_value_data_type="text",
        converted_value_data_type="text",
        prompt_metadata={"json_schema": {"type": "object"}},
    )
    user_msg = Message(message_pieces=[piece])

    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[])
    target._memory = mock_memory

    normalized = await target._get_normalized_conversation_async(message=user_msg)

    last_piece = normalized[-1].message_pieces[0]
    assert "json_schema" not in last_piece.prompt_metadata


@pytest.mark.usefixtures("patch_central_database")
async def test_no_warning_when_message_count_unchanged():
    """
    No warning is logged when the normalizer does not increase the message count.
    """
    target = OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
    )

    user_msg = _make_lineage_message(role="user", content="hello")

    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[])
    target._memory = mock_memory

    with patch.object(target.configuration, "normalize_async", new_callable=AsyncMock) as mock_normalize:
        mock_normalize.return_value = [user_msg]

        import logging

        with patch.object(logging.getLogger("pyrit.prompt_target.common.prompt_target"), "warning") as mock_warn:
            await target._get_normalized_conversation_async(message=user_msg)

        mock_warn.assert_not_called()


# ---------------------------------------------------------------------------
# _create_identifier — capabilities are NOT part of the identifier
# ---------------------------------------------------------------------------


def _make_identifier_target(
    *,
    capabilities: TargetCapabilities | None = None,
    policy: CapabilityHandlingPolicy | None = None,
) -> OpenAIChatTarget:
    kwargs: dict[str, Any] = {}
    if capabilities is not None or policy is not None:
        kwargs["custom_configuration"] = TargetConfiguration(
            capabilities=capabilities or TargetCapabilities(),
            policy=policy,
        )
    return OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        **kwargs,
    )


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_excludes_capability_params():
    target = _make_identifier_target(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            supports_multi_message_pieces=True,
            supports_json_schema=True,
            supports_json_output=True,
            supports_editable_history=False,
            supports_system_prompt=True,
        ),
    )

    params = target.get_identifier().params

    # Capabilities can change with deployment configuration, so they are
    # deliberately not part of a target's identity.
    assert "target_configuration" not in params
    assert "supports_multi_turn" not in params


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_same_when_capabilities_differ():
    a = _make_identifier_target(capabilities=TargetCapabilities(supports_json_schema=False))
    b = _make_identifier_target(capabilities=TargetCapabilities(supports_json_schema=True))

    # Capabilities are not part of identity, so differing capabilities alone
    # must not change the identifier hash.
    assert a.get_identifier().hash == b.get_identifier().hash


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_same_when_policy_differs():
    capabilities = TargetCapabilities(supports_multi_turn=False, supports_system_prompt=False)
    a = _make_identifier_target(
        capabilities=capabilities,
        policy=CapabilityHandlingPolicy(
            behaviors={
                CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.RAISE,
                CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.RAISE,
            }
        ),
    )
    b = _make_identifier_target(
        capabilities=capabilities,
        policy=CapabilityHandlingPolicy(
            behaviors={
                CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.ADAPT,
                CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.RAISE,
            }
        ),
    )

    # Handling policy is part of the (non-identity) configuration, not identity.
    assert a.get_identifier().hash == b.get_identifier().hash


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_is_deterministic_across_instances():
    capabilities = TargetCapabilities(
        supports_multi_turn=True,
        supports_multi_message_pieces=True,
        input_modalities=frozenset({frozenset(["text"]), frozenset(["image_path"])}),
        output_modalities=frozenset({frozenset(["text"])}),
    )

    a = _make_identifier_target(capabilities=capabilities)
    b = _make_identifier_target(capabilities=capabilities)

    assert a.get_identifier().hash == b.get_identifier().hash


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_same_when_normalizer_overrides_differ():
    from pyrit.message_normalizer import GenericSystemSquashNormalizer, MessageListNormalizer
    from pyrit.models import Message
    from pyrit.prompt_target import CapabilityName

    class _CustomSystemSquash(MessageListNormalizer[Message]):
        async def normalize_async(self, messages):  # pragma: no cover - not exercised
            return messages

    capabilities = TargetCapabilities(supports_multi_turn=True, supports_system_prompt=False)
    policy = CapabilityHandlingPolicy(behaviors={CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.ADAPT})

    default_cfg = TargetConfiguration(
        capabilities=capabilities,
        policy=policy,
        normalizer_overrides={CapabilityName.SYSTEM_PROMPT: GenericSystemSquashNormalizer()},
    )
    custom_cfg = TargetConfiguration(
        capabilities=capabilities,
        policy=policy,
        normalizer_overrides={CapabilityName.SYSTEM_PROMPT: _CustomSystemSquash()},
    )

    a = OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        custom_configuration=default_cfg,
    )
    b = OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        custom_configuration=custom_cfg,
    )

    # The resolved normalization pipeline is configuration, not identity.
    assert a.get_identifier().hash == b.get_identifier().hash


def test_apply_capabilities_replaces_capabilities_and_preserves_policy(patch_central_database):
    initial_policy = CapabilityHandlingPolicy(
        behaviors={
            CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.ADAPT,
            CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.RAISE,
        }
    )
    target = OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(supports_multi_turn=False, supports_system_prompt=False),
            policy=initial_policy,
        ),
    )

    new_caps = TargetCapabilities(supports_multi_turn=True, supports_system_prompt=True)
    target.apply_capabilities(capabilities=new_caps)

    assert target.capabilities == new_caps
    # Policy is preserved by identity, not just by value.
    assert target.configuration.policy is initial_policy


def test_apply_capabilities_rebuilds_pipeline(patch_central_database):
    adapt_policy = CapabilityHandlingPolicy(
        behaviors={
            CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.ADAPT,
            CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.RAISE,
        }
    )
    target = OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(supports_multi_turn=False, supports_system_prompt=True),
            policy=adapt_policy,
        ),
    )
    assert target.configuration.pipeline._normalizers, "Expected ADAPT pipeline to be non-empty"

    target.apply_capabilities(capabilities=TargetCapabilities(supports_multi_turn=True, supports_system_prompt=True))
    assert not target.configuration.pipeline._normalizers, "Expected pipeline to be rebuilt as empty"


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("target_class", "kwargs"),
    [
        (AzureMLChatTarget, {"endpoint": "https://example.inference.ml.azure.com/score", "api_key": "test-key"}),
        (PromptShieldTarget, {"endpoint": "https://example.cognitiveservices.azure.com/", "api_key": "test-key"}),
        (AzureBlobStorageTarget, {"container_url": "https://example.blob.core.windows.net/container"}),
    ],
)
def test_targets_without_no_key_support_reject_none_auth_mode(target_class: type, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=f"{target_class.__name__} does not support auth_mode='none'"):
        target_class(auth_mode="none", **kwargs)


_CALLER_CONVERSATION_ID = "caller-owned-conversation"


def _caller_message(role: ChatMessageRole, value: str) -> Message:
    return MessagePiece(role=role, conversation_id=_CALLER_CONVERSATION_ID, original_value=value).to_message()


def _caller_history() -> list[Message]:
    return [
        _caller_message("system", "You are the agent."),
        _caller_message("user", "Remember ORCHID."),
        _caller_message("assistant", "OK"),
    ]


@pytest.mark.usefixtures("patch_central_database")
async def test_provided_history_send_context_supplies_its_history_to_every_send_async() -> None:
    context = ProvidedHistorySendContext(conversation_id=_CALLER_CONVERSATION_ID, history=_caller_history())
    target = MockPromptTarget()

    with patch.object(
        target,
        "_send_prompt_to_target_async",
        new_callable=AsyncMock,
        return_value=[_caller_message("assistant", "ORCHID")],
    ) as send:
        for question in ("What was the word?", "Spell it."):
            await target.send_prompt_async(message=_caller_message("user", question), send_context=context)

    sent = [[message.get_value() for message in call.kwargs["normalized_conversation"]] for call in send.call_args_list]
    assert sent == [
        ["You are the agent.", "Remember ORCHID.", "OK", "What was the word?"],
        ["You are the agent.", "Remember ORCHID.", "OK", "Spell it."],
    ]


@pytest.mark.usefixtures("patch_central_database")
async def test_send_prompt_async_leaves_the_selected_history_unchanged_async() -> None:
    history = _caller_history()
    original_history = list(history)
    context = ProvidedHistorySendContext(conversation_id=_CALLER_CONVERSATION_ID, history=history)
    target = MockPromptTarget()

    # Return the caller's own list, as a context that doesn't copy it would.
    with (
        patch.object(context, "select_history", return_value=history),
        patch.object(
            target,
            "_send_prompt_to_target_async",
            new_callable=AsyncMock,
            return_value=[_caller_message("assistant", "ORCHID")],
        ),
    ):
        await target.send_prompt_async(message=_caller_message("user", "What was the word?"), send_context=context)

    assert history == original_history
