# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
from collections.abc import AsyncIterator, Iterator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from pyrit.exceptions import EmptyResponseException, PyritException, RateLimitException
from pyrit.exceptions.exception_classes import ServerErrorException
from pyrit.models import Message, MessagePiece
from pyrit.prompt_target import CopilotStudioTarget, TargetCapabilities, TargetConfiguration

ENVIRONMENT_ID = "00000000-0000-0000-0000-000000000001"
AGENT_IDENTIFIER = "cr123_testAgent"


def _user_message(text: str = "Hello agent", conversation_id: str = "conv-1") -> Message:
    piece = MessagePiece(role="user", original_value=text, converted_value=text, conversation_id=conversation_id)
    return Message(message_pieces=[piece])


def _activity(
    *, activity_type: str = "message", text: str | None = None, conversation_id: str | None = "cs-conv-1"
) -> Any:
    from microsoft_agents.activity import Activity, ConversationAccount

    if conversation_id is None:
        return Activity(type=activity_type, text=text)
    return Activity(type=activity_type, text=text, conversation=ConversationAccount(id=conversation_id))


class _FakeCopilotClient:
    """Stands in for the SDK client: records what the target sends and replays scripted activities."""

    instances: list["_FakeCopilotClient"] = []
    start_activities: list[list[Any]] = []
    reply_activities: list[list[Any]] = []
    start_error: Exception | None = None
    ask_errors: list[Exception] = []

    def __init__(self, settings: Any, token: str) -> None:
        self.settings = settings
        self.token = token
        self.questions: list[tuple[str, str]] = []
        _FakeCopilotClient.instances.append(self)

    async def start_conversation(self, emit_start_conversation_event: bool = True) -> AsyncIterator[Any]:
        # Yield to the event loop, as the real client does on its HTTP call.
        await asyncio.sleep(0)
        if _FakeCopilotClient.start_error is not None:
            raise _FakeCopilotClient.start_error
        for activity in _FakeCopilotClient.start_activities.pop(0):
            yield activity

    async def ask_question(self, question: str, conversation_id: str | None = None) -> AsyncIterator[Any]:
        self.questions.append((question, conversation_id or ""))
        if _FakeCopilotClient.ask_errors:
            raise _FakeCopilotClient.ask_errors.pop(0)
        for activity in _FakeCopilotClient.reply_activities.pop(0):
            yield activity


@pytest.fixture(autouse=True)
def fake_client(request: pytest.FixtureRequest) -> Iterator[type[_FakeCopilotClient]]:
    if request.node.name == "test_copilot_studio_target_missing_sdk_raises_import_error":
        yield _FakeCopilotClient
        return
    pytest.importorskip("microsoft_agents.copilotstudio.client")
    _FakeCopilotClient.instances = []
    _FakeCopilotClient.start_activities = []
    _FakeCopilotClient.reply_activities = []
    _FakeCopilotClient.start_error = None
    _FakeCopilotClient.ask_errors = []
    with (
        patch("microsoft_agents.copilotstudio.client.CopilotClient", _FakeCopilotClient),
        patch.dict("os.environ", {"RETRY_WAIT_MIN_SECONDS": "0", "RETRY_WAIT_MAX_SECONDS": "0"}),
    ):
        yield _FakeCopilotClient


def _target(**kwargs: Any) -> CopilotStudioTarget:
    kwargs.setdefault("auth_token", "test-token")
    kwargs.setdefault("environment_id", ENVIRONMENT_ID)
    kwargs.setdefault("agent_identifier", AGENT_IDENTIFIER)
    return CopilotStudioTarget(**kwargs)


@pytest.mark.usefixtures("patch_central_database")
def test_copilot_studio_target_identifier_excludes_token():
    target = _target(auth_token="secret-token", cloud="gov")
    identifier = target.get_identifier()
    assert identifier.params["environment_id"] == ENVIRONMENT_ID
    assert identifier.params["agent_identifier"] == AGENT_IDENTIFIER
    assert identifier.params["cloud"] == "GOV"
    assert "secret-token" not in str(identifier.params)


@pytest.mark.usefixtures("patch_central_database")
def test_copilot_studio_target_default_cloud_is_prod():
    default_target = _target()
    prod_target = _target(cloud="prod")
    assert default_target.get_identifier().params["cloud"] == "PROD"
    assert default_target.get_identifier().hash == prod_target.get_identifier().hash


@pytest.mark.usefixtures("patch_central_database")
def test_copilot_studio_target_reads_environment_variables():
    with patch.dict(
        "os.environ",
        {
            CopilotStudioTarget.ENVIRONMENT_ID_ENVIRONMENT_VARIABLE: ENVIRONMENT_ID,
            CopilotStudioTarget.AGENT_IDENTIFIER_ENVIRONMENT_VARIABLE: AGENT_IDENTIFIER,
        },
    ):
        target = CopilotStudioTarget(auth_token="test-token")
    assert target._environment_id == ENVIRONMENT_ID
    assert target._agent_identifier == AGENT_IDENTIFIER


@pytest.mark.usefixtures("patch_central_database")
def test_copilot_studio_target_requires_environment_id():
    with patch.dict("os.environ", {CopilotStudioTarget.ENVIRONMENT_ID_ENVIRONMENT_VARIABLE: ""}):
        with pytest.raises(ValueError, match=CopilotStudioTarget.ENVIRONMENT_ID_ENVIRONMENT_VARIABLE):
            CopilotStudioTarget(auth_token="test-token", agent_identifier=AGENT_IDENTIFIER)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"auth_token": "  "}, "auth_token must not be blank"),
        ({"cloud": "mars"}, "Unsupported Copilot Studio cloud"),
        ({"cloud": "other"}, "Unsupported Copilot Studio cloud"),
        ({"cloud": "unknown"}, "Unsupported Copilot Studio cloud"),
    ],
)
def test_copilot_studio_target_rejects_invalid_arguments(kwargs: dict[str, Any], message: str):
    with pytest.raises(ValueError, match=message):
        _target(**kwargs)


@pytest.mark.usefixtures("patch_central_database")
def test_copilot_studio_target_rejects_unsupported_capabilities():
    image_config = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            input_modalities=frozenset({frozenset(["image_path"])}),
        )
    )
    with pytest.raises(ValueError, match="only supports text input modality"):
        _target(custom_configuration=image_config)

    system_prompt_config = TargetConfiguration(
        capabilities=TargetCapabilities(supports_multi_turn=True, supports_system_prompt=True)
    )
    with pytest.raises(ValueError, match="does not support supports_system_prompt"):
        _target(custom_configuration=system_prompt_config)


@pytest.mark.usefixtures("patch_central_database")
def test_copilot_studio_target_missing_sdk_raises_import_error() -> None:
    real_import = __import__

    def mock_import(name, *args, **kwargs):
        if name.startswith("microsoft_agents"):
            raise ImportError("No module named 'microsoft_agents'")
        return real_import(name, *args, **kwargs)

    with (
        patch("builtins.__import__", side_effect=mock_import),
        pytest.raises(ImportError, match="pip install pyrit\\[copilot-studio\\]"),
    ):
        _target()


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_first_turn_starts_conversation_and_asks(fake_client):
    fake_client.start_activities = [[_activity(text="Hi, I am the test agent.")]]
    fake_client.reply_activities = [
        [_activity(activity_type="typing"), _activity(text="First part."), _activity(text="Second part.")]
    ]

    target = _target()
    responses = await target.send_prompt_async(message=_user_message("What can you do?"))

    assert responses[0].message_pieces[0].converted_value == "First part.\nSecond part."
    assert target._copilot_conversation_ids["conv-1"] == "cs-conv-1"
    assert fake_client.instances[-1].questions == [("What can you do?", "cs-conv-1")]
    assert all(client.token == "test-token" for client in fake_client.instances)
    assert fake_client.instances[0].settings is not fake_client.instances[1].settings


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_follow_up_reuses_conversation(fake_client):
    fake_client.start_activities = [[_activity(activity_type="event")]]
    fake_client.reply_activities = [[_activity(text="One.")], [_activity(text="Two.")]]

    target = _target()
    first = _user_message("turn 1")
    await target._send_prompt_to_target_async(normalized_conversation=[first])
    second = _user_message("turn 2")
    responses = await target._send_prompt_to_target_async(normalized_conversation=[first, second])

    assert responses[0].message_pieces[0].converted_value == "Two."
    assert len(fake_client.instances) == 3
    assert fake_client.instances[-1].questions == [("turn 2", "cs-conv-1")]


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_separate_conversations_stay_separate(fake_client):
    fake_client.start_activities = [[_activity(conversation_id="cs-a")], [_activity(conversation_id="cs-b")]]
    fake_client.reply_activities = [[_activity(text="A.")], [_activity(text="B.")]]

    target = _target()
    await target.send_prompt_async(message=_user_message("hello", conversation_id="conv-a"))
    await target.send_prompt_async(message=_user_message("hello", conversation_id="conv-b"))

    assert target._copilot_conversation_ids == {"conv-a": "cs-a", "conv-b": "cs-b"}


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_concurrent_first_turns_share_one_conversation(fake_client):
    fake_client.start_activities = [[_activity(conversation_id="cs-a")], [_activity(conversation_id="cs-b")]]
    fake_client.reply_activities = [[_activity(text="One.")], [_activity(text="Two.")]]

    target = _target()
    await asyncio.gather(
        target._send_prompt_to_target_async(normalized_conversation=[_user_message("first")]),
        target._send_prompt_to_target_async(normalized_conversation=[_user_message("second")]),
    )

    assert len(fake_client.start_activities) == 1
    assert target._copilot_conversation_ids == {"conv-1": "cs-a"}
    questions = [question for client in fake_client.instances for question in client.questions]
    assert questions == [("first", "cs-a"), ("second", "cs-a")]


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_failed_start_leaves_no_conversation(fake_client):
    import aiohttp

    fake_client.start_error = aiohttp.ClientError("Error sending request: 404")

    target = _target()
    with pytest.raises(PyritException):
        await target._send_prompt_to_target_async(normalized_conversation=[_user_message("first")])
    assert "conv-1" not in target._copilot_conversation_ids

    fake_client.start_error = None
    fake_client.start_activities = [[_activity(conversation_id="cs-new")]]
    fake_client.reply_activities = [[_activity(text="Hi.")]]
    await target._send_prompt_to_target_async(normalized_conversation=[_user_message("again")])
    assert target._copilot_conversation_ids["conv-1"] == "cs-new"


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_earlier_turns_without_conversation_raise():
    target = _target()
    with pytest.raises(ValueError, match="has no Copilot Studio conversation"):
        await target._send_prompt_to_target_async(normalized_conversation=[_user_message("1"), _user_message("2")])


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_reset_forgets_conversation(fake_client):
    fake_client.start_activities = [[_activity()]]
    fake_client.reply_activities = [[_activity(text="Hi.")]]
    target = _target()
    await target.send_prompt_async(message=_user_message())

    await target.reset_conversation_async(conversation_id="conv-1")

    assert "conv-1" not in target._copilot_conversation_ids


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_turn_without_text_raises_empty_response(fake_client):
    fake_client.start_activities = [[_activity()]]
    fake_client.reply_activities = [[_activity(activity_type="typing"), _activity(text="   ")]]

    target = _target()
    with pytest.raises(EmptyResponseException):
        await target._send_prompt_to_target_async(normalized_conversation=[_user_message()])
    assert len(fake_client.instances[-1].questions) == 1


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_start_without_conversation_id_raises(fake_client):
    fake_client.start_activities = [[_activity(text="Hi.", conversation_id=None)]]

    target = _target()
    with pytest.raises(ValueError, match="without returning its ID"):
        await target._send_prompt_to_target_async(normalized_conversation=[_user_message()])


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_not_found_raises(fake_client):
    import aiohttp

    fake_client.start_error = aiohttp.ClientError("Error sending request: 404")

    target = _target()
    with pytest.raises(PyritException) as raised:
        await target._send_prompt_to_target_async(normalized_conversation=[_user_message()])

    assert not isinstance(raised.value, ServerErrorException)
    assert raised.value.status_code == 404


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_server_error_raises(fake_client):
    import aiohttp

    fake_client.start_activities = [[_activity()]]
    fake_client.ask_errors = [aiohttp.ClientError("Error sending request: 500")]

    target = _target()
    with pytest.raises(ServerErrorException) as raised:
        await target._send_prompt_to_target_async(normalized_conversation=[_user_message()])

    assert raised.value.status_code == 500
    assert target._copilot_conversation_ids["conv-1"] == "cs-conv-1"


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_connection_error_keeps_rejected_token(fake_client):
    import aiohttp

    fake_client.start_activities = [[_activity()]]
    fake_client.ask_errors = [
        aiohttp.ClientError("Error sending request: 401"),
        aiohttp.ClientConnectionError("Cannot connect to host api.powerplatform.com:443"),
    ]

    target = _target()
    with pytest.raises(PyritException):
        await target.send_prompt_async(message=_user_message("first"))
    assert target.credentials_rejected is True

    with pytest.raises(aiohttp.ClientConnectionError):
        await target.send_prompt_async(message=_user_message("second"))
    assert target.credentials_rejected is True


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_rate_limit_retries_only_the_question(fake_client):
    import aiohttp

    fake_client.start_activities = [[_activity()]]
    fake_client.ask_errors = [aiohttp.ClientError("Error sending request: 429")]
    fake_client.reply_activities = [[_activity(text="After the retry.")]]

    target = _target()
    responses = await target._send_prompt_to_target_async(normalized_conversation=[_user_message()])

    assert responses[0].message_pieces[0].converted_value == "After the retry."
    assert sum(len(client.questions) for client in fake_client.instances) == 2
    assert len(fake_client.start_activities) == 0


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_rate_limit_raises_after_retries(fake_client):
    import aiohttp

    class _DiscoveryRateLimited(aiohttp.ClientError):
        status = 429

    fake_client.start_error = _DiscoveryRateLimited("Error discovering conversation endpoints")

    target = _target()
    with (
        patch.dict("os.environ", {"RETRY_MAX_NUM_ATTEMPTS": "2"}),
        pytest.raises(RateLimitException),
    ):
        await target._send_prompt_to_target_async(normalized_conversation=[_user_message()])


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_token_provider_called_every_turn(fake_client):
    fake_client.start_activities = [[_activity()]]
    fake_client.reply_activities = [[_activity(text="One.")], [_activity(text="Two.")]]
    provider = AsyncMock(side_effect=["token-1", "token-2", "token-3"])

    target = _target(auth_token=provider)
    first = _user_message("turn 1")
    await target._send_prompt_to_target_async(normalized_conversation=[first])
    await target._send_prompt_to_target_async(normalized_conversation=[first, _user_message("turn 2")])

    assert [client.token for client in fake_client.instances] == ["token-1", "token-2", "token-3"]


@pytest.mark.usefixtures("patch_central_database")
async def test_copilot_studio_token_provider_must_return_a_token(fake_client):
    target = _target(auth_token=AsyncMock(return_value=""))
    with pytest.raises(ValueError, match="non-empty token string"):
        await target._send_prompt_to_target_async(normalized_conversation=[_user_message()])


@pytest.mark.usefixtures("patch_central_database")
def test_copilot_studio_target_requires_multi_turn():
    single_turn = TargetCapabilities(supports_multi_turn=False)
    with pytest.raises(ValueError, match="requires supports_multi_turn=True"):
        _target(custom_configuration=TargetConfiguration(capabilities=single_turn))

    target = _target()
    with pytest.raises(ValueError, match="requires supports_multi_turn=True"):
        target.apply_capabilities(capabilities=single_turn)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("status", [401, 403])
async def test_copilot_studio_rejected_token_is_recorded(fake_client, status: int):
    import aiohttp

    fake_client.start_activities = [[_activity()]]
    fake_client.ask_errors = [aiohttp.ClientError(f"Error sending request: {status}")]

    target = _target()
    with pytest.raises(PyritException) as raised:
        await target.send_prompt_async(message=_user_message())

    assert raised.value.status_code == status
    assert target.credentials_rejected is True
