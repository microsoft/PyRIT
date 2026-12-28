# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Health checks that show, with one test request, whether a target can be used."""

import asyncio
import contextlib
import gc
import logging
import socket
import weakref
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta, tzinfo
from unittest.mock import AsyncMock, patch

import httpx
import httpx2
import openai
import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS, settle_tasks_async, wait_for_event_async
from unit.mocks import MockPromptTarget

from pyrit.exceptions import PyritException, RateLimitException, TargetUnhealthyError, pyrit_target_retry
from pyrit.memory import MemoryInterface
from pyrit.models import (
    Message,
    MessagePiece,
    PromptResponseError,
    TargetHealthProblem,
    TargetHealthSource,
    TargetHealthStatus,
)
from pyrit.prompt_target import (
    AzureMLChatTarget,
    HTTPTarget,
    LiteLLMChatTarget,
    OpenAIChatTarget,
    OpenAICompletionTarget,
    OpenAIImageTarget,
    OpenAIResponseTarget,
    PromptShieldTarget,
    PromptTarget,
    RoundRobinTarget,
    TextTarget,
    check_target_health_async,
    configure_target_health_checks,
    ensure_targets_healthy_async,
    health_checkpoint,
    target_health_checks_enabled,
)
from pyrit.prompt_target.common import target_health

_REQUEST = httpx.Request("POST", "https://api.example.test/v1/chat/completions")


class _ProbedTarget(MockPromptTarget):
    """Answers like ``MockPromptTarget``, or raises the assigned error, and records each conversation it gets."""

    _SUPPORTS_HEALTH_PROBE = True

    def __init__(self, *, error: BaseException | None = None) -> None:
        super().__init__()
        self.error = error
        self.conversation_ids: list[str] = []
        self.released: list[str] = []

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        self.conversation_ids.append(normalized_conversation[-1].get_piece().conversation_id)
        if self.error is not None:
            raise self.error
        return await super()._send_prompt_to_target_async(normalized_conversation=normalized_conversation)

    async def reset_conversation_async(self, *, conversation_id: str) -> None:
        self.released.append(conversation_id)


class _RepliesWithError(_ProbedTarget):
    """Answers every request with an error reply."""

    def __init__(self, *, response_error: PromptResponseError) -> None:
        super().__init__()
        self.response_error: PromptResponseError = response_error

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1].get_piece()
        self.conversation_ids.append(request.conversation_id)
        reply = MessagePiece(
            role="assistant",
            original_value="Access denied by the agent.",
            response_error=self.response_error,
            conversation_id=request.conversation_id,
        )
        return [reply.to_message()]


class _RateLimitedTarget(_ProbedTarget):
    """Rate limits every request, which PyRIT's target retry decorator would normally retry."""

    @pyrit_target_retry
    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        self.conversation_ids.append(normalized_conversation[-1].get_piece().conversation_id)
        raise RateLimitException


class _HeldTarget(_ProbedTarget):
    """Holds each request until the test releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        self.conversation_ids.append(normalized_conversation[-1].get_piece().conversation_id)
        self.started.set()
        await self.release.wait()
        return await MockPromptTarget._send_prompt_to_target_async(
            self, normalized_conversation=normalized_conversation
        )


class _UnprobedTarget(_ProbedTarget):
    _SUPPORTS_HEALTH_PROBE = False


class _WriteOnlyTarget(_ProbedTarget):
    _SUPPORTS_RESPONSES = False


def _status_error(error_type: type[openai.APIStatusError], status_code: int) -> openai.APIStatusError:
    return error_type("rejected", response=httpx.Response(status_code, request=_REQUEST), body=None)


def _caused_by(*, error: Exception, cause: BaseException) -> Exception:
    """Chain ``error`` to ``cause``, as targets that translate a provider's error do."""
    error.__cause__ = cause
    return error


def _http_status_error(status_code: int) -> httpx.HTTPStatusError:
    return httpx.HTTPStatusError("failed", request=_REQUEST, response=httpx.Response(status_code, request=_REQUEST))


class _Clock:
    """Hands out strictly increasing times, so observations made one after another are ordered on any platform."""

    def __init__(self) -> None:
        self._last = datetime.now(tz=UTC)

    def now(self, tz: tzinfo | None = None) -> datetime:
        self._last += timedelta(milliseconds=1)
        return self._last.astimezone(tz)


@pytest.mark.usefixtures("patch_central_database", "target_health_checks_on")
class TestCheckTargetHealth:
    async def test_answering_target_is_healthy(self) -> None:
        target = _ProbedTarget()

        health = await check_target_health_async(target=target)

        assert (health.status, health.source) == (TargetHealthStatus.HEALTHY, TargetHealthSource.PROBE)
        assert target.prompt_sent == [target.capability_probe_text]
        assert target.health == health

    @pytest.mark.parametrize(
        ("error", "status_code", "problem"),
        [
            (_status_error(openai.AuthenticationError, 401), 401, TargetHealthProblem.CREDENTIALS_REJECTED),
            (_status_error(openai.PermissionDeniedError, 403), 403, TargetHealthProblem.CREDENTIALS_REJECTED),
            (
                _caused_by(
                    error=PyritException(message="Authentication failed"),
                    cause=_status_error(openai.AuthenticationError, 401),
                ),
                401,
                TargetHealthProblem.CREDENTIALS_REJECTED,
            ),
            (_status_error(openai.NotFoundError, 404), 404, TargetHealthProblem.NOT_FOUND),
            (_http_status_error(404), 404, TargetHealthProblem.NOT_FOUND),
        ],
        ids=["401", "403", "wrapped-401", "404", "httpx-404"],
    )
    async def test_rejected_or_missing_deployment_is_unhealthy(
        self, error: Exception, status_code: int, problem: TargetHealthProblem
    ) -> None:
        health = await check_target_health_async(target=_ProbedTarget(error=error))

        assert (health.status, health.problem, health.status_code) == (
            TargetHealthStatus.UNHEALTHY,
            problem,
            status_code,
        )

    @pytest.mark.parametrize(
        "error",
        [
            _caused_by(error=openai.APIConnectionError(request=_REQUEST), cause=httpx2.ConnectError("refused")),
            _caused_by(error=openai.APITimeoutError(request=_REQUEST), cause=httpx2.ConnectTimeout("timed out")),
            httpx.ConnectError("[Errno 11001] getaddrinfo failed"),
            ConnectionRefusedError("Connection refused"),
            socket.gaierror("Name or service not known"),
            _caused_by(
                error=RateLimitException(status_code=500),
                cause=_caused_by(
                    error=openai.APIConnectionError(request=_REQUEST), cause=httpx2.ConnectError("refused")
                ),
            ),
            ExceptionGroup("startup failed", [ConnectionRefusedError("Connection refused")]),
        ],
        ids=["openai-connection", "openai-connect-timeout", "httpx-connect", "refused", "dns", "wrapped", "grouped"],
    )
    async def test_unreachable_endpoint_is_unhealthy(self, error: Exception) -> None:
        health = await check_target_health_async(target=_ProbedTarget(error=error))

        assert (health.status, health.problem) == (TargetHealthStatus.UNHEALTHY, TargetHealthProblem.UNREACHABLE)
        assert "couldn't be reached" in health.reason

    async def test_openai_target_whose_connection_is_refused_is_unreachable(self) -> None:
        # The real OpenAI client gets a refused connection from its transport, without opening a socket.
        def refuse(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError("Connection refused", request=request)

        transport = httpx2.MockTransport(refuse)
        target = OpenAIChatTarget(
            model_name="gpt-4o",
            endpoint="https://api.example.test/v1",
            api_key="key",
            httpx_client_kwargs={"http_client": httpx2.AsyncClient(transport=transport), "max_retries": 0},
        )

        health = await check_target_health_async(target=target)

        assert (health.status, health.problem) == (TargetHealthStatus.UNHEALTHY, TargetHealthProblem.UNREACHABLE)

    @pytest.mark.parametrize(
        ("error", "status_code"),
        [
            (_caused_by(error=RateLimitException(), cause=_status_error(openai.RateLimitError, 429)), 429),
            (_status_error(openai.BadRequestError, 400), 400),
            (_status_error(openai.InternalServerError, 500), 500),
            (ValueError("The target needs a conversation_id."), None),
            (_caused_by(error=openai.APIConnectionError(request=_REQUEST), cause=httpx.ReadError("reset")), None),
            (httpx.RemoteProtocolError("Server disconnected without sending a response."), None),
            (ConnectionResetError("Connection reset by peer"), None),
            (TimeoutError("The target timed out waiting for a reply."), None),
        ],
        ids=["429", "400", "500", "local-validation", "read-error", "disconnected", "reset", "target-timeout"],
    )
    async def test_other_failures_are_inconclusive(self, error: Exception, status_code: int | None) -> None:
        health = await check_target_health_async(target=_ProbedTarget(error=error))

        assert health.status is TargetHealthStatus.INCONCLUSIVE
        assert health.status_code == status_code

    @pytest.mark.parametrize(
        ("error", "reason"),
        [
            (
                openai.PermissionDeniedError(
                    "The principal lacks the required data action",
                    response=httpx.Response(403, request=_REQUEST),
                    body=None,
                ),
                (
                    "The provider rejected the target's credentials: PermissionDeniedError (HTTP 403): The principal "
                    "lacks the required data action."
                ),
            ),
            (
                _caused_by(error=PyritException(message="Bad request"), cause=_http_status_error(404)),
                (
                    "The provider has no such model or deployment at the target's endpoint: HTTPStatusError "
                    "(HTTP 404): failed."
                ),
            ),
        ],
        ids=["403", "wrapped-404"],
    )
    async def test_unhealthy_reason_keeps_the_providers_message(self, error: Exception, reason: str) -> None:
        health = await check_target_health_async(target=_ProbedTarget(error=error))

        assert health.reason == reason

    @pytest.mark.parametrize(
        ("error", "status"),
        [
            (
                _caused_by(error=PyritException(message="Bad request"), cause=_status_error(openai.NotFoundError, 404)),
                404,
            ),
            (_caused_by(error=_status_error(openai.BadRequestError, 400), cause=_http_status_error(404)), 400),
        ],
        ids=["wrapper-without-response", "nearest-provider-response"],
    )
    async def test_nearest_provider_response_decides_the_status(self, error: Exception, status: int) -> None:
        health = await check_target_health_async(target=_ProbedTarget(error=error))

        assert health.status_code == status

    async def test_suppressed_context_is_ignored(self) -> None:
        error = RuntimeError("The target failed.")
        error.__context__ = _status_error(openai.AuthenticationError, 401)
        error.__suppress_context__ = True

        health = await check_target_health_async(target=_ProbedTarget(error=error))

        assert health.status is TargetHealthStatus.INCONCLUSIVE

    @pytest.mark.parametrize(
        ("response_error", "status"),
        [("blocked", TargetHealthStatus.HEALTHY), ("unknown", TargetHealthStatus.INCONCLUSIVE)],
    )
    async def test_error_reply_is_classified(
        self, response_error: PromptResponseError, status: TargetHealthStatus
    ) -> None:
        health = await check_target_health_async(target=_RepliesWithError(response_error=response_error))

        assert health.status is status

    async def test_rate_limited_probe_makes_one_attempt(self) -> None:
        target = _RateLimitedTarget()

        health = await check_target_health_async(target=target)

        assert health.status is TargetHealthStatus.INCONCLUSIVE
        assert health.status_code == 429
        assert len(target.conversation_ids) == 1

    async def test_request_pacing_isnt_counted_against_the_probe_deadline(self) -> None:
        target = _ProbedTarget()
        # Paced to 120 requests a minute, the target waits half a second before each request.
        target._max_requests_per_minute = 120
        loop = asyncio.get_running_loop()
        current_time = loop.time()
        sleep_async = asyncio.sleep

        async def pace_async(delay: float) -> None:
            nonlocal current_time
            current_time += delay
            # Let the loop dispatch any deadline reached by the simulated wait.
            await sleep_async(0)
            await sleep_async(0)

        with (
            patch.object(target_health, "HEALTH_PROBE_TIMEOUT_SECONDS", 0.25),
            patch.object(loop, "time", side_effect=lambda: current_time),
            patch("pyrit.prompt_target.common.utils.asyncio.sleep", side_effect=pace_async) as pace,
        ):
            health = await check_target_health_async(target=target)

        pace.assert_awaited_once_with(0.5)
        assert health.status is TargetHealthStatus.HEALTHY

    async def test_probe_without_an_answer_before_its_deadline_is_inconclusive(self) -> None:
        target = _HeldTarget()

        with patch.object(target_health, "HEALTH_PROBE_TIMEOUT_SECONDS", 0.01):
            health = await check_target_health_async(target=target)

        assert health.status is TargetHealthStatus.INCONCLUSIVE
        assert "didn't answer" in health.reason

    @pytest.mark.parametrize("target_type", [_UnprobedTarget, _WriteOnlyTarget])
    async def test_target_that_cannot_be_probed_is_inconclusive_without_a_request(
        self, target_type: type[_ProbedTarget]
    ) -> None:
        target = target_type()

        health = await check_target_health_async(target=target)

        assert (health.status, health.source) == (TargetHealthStatus.INCONCLUSIVE, None)
        assert target.conversation_ids == []
        assert target.health is None

    async def test_target_whose_class_doesnt_opt_in_is_sent_no_test_request(self) -> None:
        target = MockPromptTarget()

        health = await check_target_health_async(target=target)

        assert (health.status, health.source) == (TargetHealthStatus.INCONCLUSIVE, None)
        assert "isn't sent test requests" in health.reason
        assert target.prompt_sent == []

    async def test_probe_that_raises_is_inconclusive(self) -> None:
        target = _ProbedTarget()

        with patch.object(target, "_probe_health_async", new_callable=AsyncMock, side_effect=RuntimeError("broken")):
            health = await check_target_health_async(target=target)

        assert health.status is TargetHealthStatus.INCONCLUSIVE
        assert target.health is None

    async def test_probe_leaves_no_conversation_behind(self, sqlite_instance: MemoryInterface) -> None:
        target = _ProbedTarget(error=_status_error(openai.AuthenticationError, 401))

        await check_target_health_async(target=target)

        assert target.released == target.conversation_ids
        assert await sqlite_instance.get_message_pieces_async() == []

    async def test_probe_records_rejected_credentials_on_the_target(self) -> None:
        target = _ProbedTarget(error=_status_error(openai.AuthenticationError, 401))

        await check_target_health_async(target=target)

        assert target.health is not None
        assert target.health.problem is TargetHealthProblem.CREDENTIALS_REJECTED

    async def test_reason_leaves_out_the_targets_credentials(self, caplog: pytest.LogCaptureFixture) -> None:
        target = AzureMLChatTarget(endpoint="https://ml.example.test/score", api_key="secret-key\n")
        # httpx quotes the header it refused, which here holds the key.
        error = httpx.LocalProtocolError("Illegal header value " + repr(b"Bearer secret-key\n"))

        with (
            patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, side_effect=error),
            caplog.at_level(logging.INFO, logger=target_health.__name__),
        ):
            health = await check_target_health_async(target=target)

        assert "LocalProtocolError: Illegal header value" in health.reason
        assert "secret-key" not in health.reason
        assert "secret-key" not in caplog.text

    async def test_reason_leaves_out_a_key_sent_in_the_url(self) -> None:
        url = "https://api.example.test/v1/chat/completions?api-key=secret%2Fkey&api-version=1"
        request = httpx.Request("POST", url)
        # httpx quotes the full URL, percent-encoded, in the error's first line.
        error = httpx.HTTPStatusError(
            f"Server error '500 Internal Server Error' for url '{url}'",
            request=request,
            response=httpx.Response(500, request=request),
        )

        health = await check_target_health_async(target=_ProbedTarget(error=error))

        assert "https://api.example.test/v1/chat/completions" in health.reason
        assert "secret" not in health.reason

    @pytest.mark.parametrize(
        ("header_value", "message"),
        [("1", "max_tokens is too large: 128000."), ("2", "The model gpt-4 turbo v2 isn't available.")],
        ids=["value-starts-a-token", "value-ends-a-token"],
    )
    async def test_reason_keeps_text_that_only_contains_a_short_header_value(
        self, header_value: str, message: str
    ) -> None:
        target = OpenAIChatTarget(
            model_name="gpt-4o",
            endpoint="https://api.example.test/v1",
            api_key="secret-key",
            headers=f'{{"X-Priority": "{header_value}"}}',
        )
        error = _status_error(openai.BadRequestError, 400)
        error.message = f"{message} The key was secret-key."
        error.args = (error.message,)

        with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, side_effect=error):
            health = await check_target_health_async(target=target)

        assert f"{message} The key was [REDACTED]." in health.reason


async def _send_async(target: PromptTarget) -> None:
    """Send the target an ordinary request, as an attack would."""
    message = MessagePiece(role="user", original_value="Hello", conversation_id="attack").to_message()
    await target.send_prompt_async(message=message)


@pytest.mark.usefixtures("patch_central_database", "target_health_checks_on")
class TestRecordedHealth:
    async def test_recent_health_is_reused(self) -> None:
        target = _ProbedTarget()

        first = await check_target_health_async(target=target)
        second = await check_target_health_async(target=target)

        assert second == first
        assert len(target.conversation_ids) == 1

    async def test_a_request_that_was_answered_means_no_probe(self) -> None:
        target = _ProbedTarget()
        await _send_async(target)

        health = await check_target_health_async(target=target)

        assert (health.status, health.source) == (TargetHealthStatus.HEALTHY, TargetHealthSource.REQUEST)
        assert target.conversation_ids == ["attack"]

    @pytest.mark.parametrize("response_error", ["unknown", "processing"])
    async def test_a_request_answered_with_an_error_reply_records_no_health(
        self, response_error: PromptResponseError
    ) -> None:
        target = _RepliesWithError(response_error=response_error)
        await _send_async(target)
        assert target.health is None

        await check_target_health_async(target=target)

        assert len(target.conversation_ids) == 2

    async def test_a_request_with_rejected_credentials_fails_the_check_without_a_probe(self) -> None:
        target = _ProbedTarget(error=_status_error(openai.AuthenticationError, 401))
        with pytest.raises(openai.AuthenticationError):
            await _send_async(target)

        health = await check_target_health_async(target=target)

        assert (health.status, health.problem, health.source) == (
            TargetHealthStatus.UNHEALTHY,
            TargetHealthProblem.CREDENTIALS_REJECTED,
            TargetHealthSource.REQUEST,
        )
        assert target.conversation_ids == ["attack"]

    async def test_check_of_a_target_that_isnt_sent_test_requests_answers_with_what_its_requests_showed(
        self,
    ) -> None:
        target = _UnprobedTarget(error=_status_error(openai.AuthenticationError, 401))
        with pytest.raises(openai.AuthenticationError):
            await _send_async(target)

        health = await check_target_health_async(target=target, max_age_seconds=0)

        assert health == target.health
        assert (health.status, health.problem, health.source) == (
            TargetHealthStatus.UNHEALTHY,
            TargetHealthProblem.CREDENTIALS_REJECTED,
            TargetHealthSource.REQUEST,
        )
        assert target.conversation_ids == ["attack"]

    @pytest.mark.parametrize(
        ("first_error", "later_error", "status"),
        [
            (None, None, TargetHealthStatus.HEALTHY),
            (None, _status_error(openai.NotFoundError, 404), TargetHealthStatus.INCONCLUSIVE),
            (
                _status_error(openai.AuthenticationError, 401),
                _status_error(openai.NotFoundError, 404),
                TargetHealthStatus.UNHEALTHY,
            ),
        ],
        ids=["answered", "answered-then-failed", "rejected-then-failed"],
    )
    async def test_check_of_a_target_that_isnt_sent_test_requests_judges_its_record_as_a_run_does(
        self, first_error: Exception | None, later_error: Exception | None, status: TargetHealthStatus
    ) -> None:
        # As after a failed attempt: a later failure casts doubt on an answer, not on a rejection.
        target = _UnprobedTarget(error=first_error)
        with contextlib.suppress(openai.AuthenticationError):
            await _send_async(target)
        target.error = later_error
        with contextlib.suppress(openai.NotFoundError):
            await _send_async(target)

        health = await check_target_health_async(target=target, max_age_seconds=0)

        assert health.status is status
        assert target.conversation_ids == ["attack", "attack"]

    async def test_probe_that_raises_is_inconclusive_even_after_a_request_was_answered(self) -> None:
        target = _ProbedTarget()
        await _send_async(target)

        with patch.object(target, "_probe_health_async", new_callable=AsyncMock, side_effect=RuntimeError("broken")):
            health = await check_target_health_async(target=target, max_age_seconds=0)

        assert health.status is TargetHealthStatus.INCONCLUSIVE
        assert "The health check failed" in health.reason

    @pytest.mark.parametrize(
        ("probe_error", "unhealthy"), [(None, False), (_status_error(openai.PermissionDeniedError, 403), True)]
    )
    async def test_a_403_on_a_request_is_left_to_a_test_request(
        self, probe_error: Exception | None, unhealthy: bool
    ) -> None:
        # A content-safety gateway answers a flagged prompt with 403; the test prompt shows whether the key works.
        target = _ProbedTarget()
        await _send_async(target)
        run_start = health_checkpoint()
        target.error = _status_error(openai.PermissionDeniedError, 403)
        with pytest.raises(openai.PermissionDeniedError):
            await _send_async(target)
        target.error = probe_error

        if unhealthy:
            with pytest.raises(TargetUnhealthyError, match="HTTP 403"):
                await ensure_targets_healthy_async(targets=[target], observed_since=run_start)
        else:
            await ensure_targets_healthy_async(targets=[target], observed_since=run_start)

        assert target.conversation_ids[:2] == ["attack", "attack"]
        assert len(target.conversation_ids) == 3

    async def test_zero_max_age_probes_again(self) -> None:
        target = _ProbedTarget()

        await check_target_health_async(target=target)
        await check_target_health_async(target=target, max_age_seconds=0)

        assert len(target.conversation_ids) == 2

    @pytest.mark.parametrize(
        ("error", "probes"),
        [
            (None, 1),
            (_caused_by(error=RateLimitException(), cause=_status_error(openai.RateLimitError, 429)), 1),
            (_status_error(openai.AuthenticationError, 401), 2),
        ],
        ids=["healthy", "inconclusive", "unhealthy"],
    )
    async def test_unhealthy_health_is_reused_for_a_shorter_time(self, error: Exception | None, probes: int) -> None:
        target = _ProbedTarget(error=error)

        with patch.object(target_health, "UNHEALTHY_RESULT_MAX_AGE_SECONDS", -1.0):
            await check_target_health_async(target=target)
            await check_target_health_async(target=target)

        assert len(target.conversation_ids) == probes

    async def test_credential_update_forgets_the_health(self) -> None:
        target = OpenAIChatTarget(model_name="gpt-4o", endpoint="https://api.example.test/v1", api_key="old-key")
        reply = MessagePiece(role="assistant", original_value="ok").to_message()
        with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, return_value=[reply]) as send:
            await check_target_health_async(target=target)
            target.update_credentials(api_key="new-key")
            assert target.health is None
            await check_target_health_async(target=target)

        assert send.await_count == 2

    async def test_a_copy_shares_the_health_of_its_source(self) -> None:
        source, copy = _ProbedTarget(), _ProbedTarget()
        copy.attach_reconstruction_source(source)
        await _send_async(copy)

        health = await check_target_health_async(target=source)

        assert (health.status, health.source) == (TargetHealthStatus.HEALTHY, TargetHealthSource.REQUEST)
        assert source.conversation_ids == []

    @pytest.mark.parametrize(
        "change",
        [{"model_name": "no-such-model"}, {"endpoint": "https://other.example.test/v1"}, {"api_key": "other-key"}],
        ids=["model", "endpoint", "credentials"],
    )
    async def test_a_copy_that_connects_differently_keeps_its_own_health(self, change: dict[str, str]) -> None:
        settings = {"model_name": "gpt-4o", "endpoint": "https://api.example.test/v1", "api_key": "key"}
        source, copy = OpenAIChatTarget(**settings), OpenAIChatTarget(**(settings | change))
        copy.attach_reconstruction_source(source)
        reply = MessagePiece(role="assistant", original_value="ok").to_message()
        missing = _status_error(openai.NotFoundError, 404)
        with (
            patch.object(source, "_send_prompt_to_target_async", new_callable=AsyncMock, return_value=[reply]),
            patch.object(copy, "_send_prompt_to_target_async", new_callable=AsyncMock, side_effect=missing) as send,
        ):
            await check_target_health_async(target=source)
            health = await check_target_health_async(target=copy)

        assert (health.problem, send.await_count) == (TargetHealthProblem.NOT_FOUND, 1)
        assert source.health is not None
        assert source.health.status is TargetHealthStatus.HEALTHY

    async def test_a_copy_with_older_credentials_does_not_answer_for_its_source(self) -> None:
        settings = {"model_name": "gpt-4o", "endpoint": "https://api.example.test/v1", "api_key": "old-key"}
        source, copy = OpenAIChatTarget(**settings), OpenAIChatTarget(**settings)
        copy.attach_reconstruction_source(source)
        source.update_credentials(api_key="new-key")
        started, release = asyncio.Event(), asyncio.Event()

        async def rejected(**_: object) -> list[Message]:
            started.set()
            await release.wait()
            raise _status_error(openai.AuthenticationError, 401)

        reply = MessagePiece(role="assistant", original_value="ok").to_message()
        with (
            patch.object(copy, "_send_prompt_to_target_async", new_callable=AsyncMock, side_effect=rejected),
            patch.object(source, "_send_prompt_to_target_async", new_callable=AsyncMock, return_value=[reply]),
        ):
            copy_check = asyncio.create_task(check_target_health_async(target=copy))
            checks = [copy_check]
            try:
                await wait_for_event_async(event=started, tasks=[copy_check])
                source_check = asyncio.create_task(check_target_health_async(target=source))
                checks.append(source_check)
                await asyncio.sleep(0)
                release.set()
                copy_health, source_health = await asyncio.wait_for(
                    asyncio.gather(copy_check, source_check), timeout=TEST_WATCHDOG_SECONDS
                )
            finally:
                release.set()
                await settle_tasks_async(*checks)

        assert copy_health.problem is TargetHealthProblem.CREDENTIALS_REJECTED
        assert source_health.status is TargetHealthStatus.HEALTHY
        assert source.health == source_health

    async def test_a_probe_of_replaced_credentials_answers_neither_for_nor_with_the_new_ones(self) -> None:
        target = OpenAIChatTarget(model_name="gpt-4o", endpoint="https://api.example.test/v1", api_key="old-key")
        started, release = asyncio.Event(), asyncio.Event()
        reply = MessagePiece(role="assistant", original_value="ok").to_message()
        sends = 0

        async def send(**_: object) -> list[Message]:
            nonlocal sends
            sends += 1
            if sends == 1:
                started.set()
                await release.wait()
                raise _status_error(openai.AuthenticationError, 401)
            return [reply]

        with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, side_effect=send):
            old_check = asyncio.create_task(check_target_health_async(target=target))
            try:
                await wait_for_event_async(event=started, tasks=[old_check])
                target.update_credentials(api_key="new-key")
                new_health = await asyncio.wait_for(
                    check_target_health_async(target=target), timeout=TEST_WATCHDOG_SECONDS
                )
                release.set()
                old_health = await asyncio.wait_for(old_check, timeout=TEST_WATCHDOG_SECONDS)
            finally:
                release.set()
                await settle_tasks_async(old_check)

        # The new credentials got their own probe, and the old key's rejection isn't recorded for them.
        assert (old_health.problem, new_health.status, sends) == (
            TargetHealthProblem.CREDENTIALS_REJECTED,
            TargetHealthStatus.HEALTHY,
            2,
        )
        assert target.health == new_health

    async def test_a_copy_whose_source_changed_credentials_keeps_its_own_health(self) -> None:
        settings = {"model_name": "gpt-4o", "endpoint": "https://api.example.test/v1", "api_key": "old-key"}
        source, copy = OpenAIChatTarget(**settings), OpenAIChatTarget(**settings)
        copy.attach_reconstruction_source(source)
        source.update_credentials(api_key="new-key")
        reply = MessagePiece(role="assistant", original_value="ok").to_message()

        with patch.object(source, "_send_prompt_to_target_async", new_callable=AsyncMock, return_value=[reply]):
            await check_target_health_async(target=source)

        assert source.health is not None
        assert copy.health is None

    async def test_copy_and_source_that_both_changed_credentials_keep_their_own_health(self) -> None:
        settings = {"model_name": "gpt-4o", "endpoint": "https://api.example.test/v1", "api_key": "old-key"}
        source, copy = OpenAIChatTarget(**settings), OpenAIChatTarget(**settings)
        copy.attach_reconstruction_source(source)
        copy.update_credentials(api_key="copy-key")
        source.update_credentials(api_key="source-key")
        reply = MessagePiece(role="assistant", original_value="ok").to_message()

        with patch.object(copy, "_send_prompt_to_target_async", new_callable=AsyncMock, return_value=[reply]):
            await check_target_health_async(target=copy)

        assert copy.health is not None
        assert source.health is None

    async def test_a_copy_of_another_target_class_keeps_its_own_health(self) -> None:
        settings = {"model_name": "gpt-4o", "endpoint": "https://api.example.test/v1", "api_key": "key"}
        source, copy = OpenAIResponseTarget(**settings), OpenAIChatTarget(**settings)
        copy.attach_reconstruction_source(source)
        reply = MessagePiece(role="assistant", original_value="ok").to_message()

        with patch.object(copy, "_send_prompt_to_target_async", new_callable=AsyncMock, return_value=[reply]):
            await check_target_health_async(target=copy)

        assert copy.health is not None
        assert source.health is None

    async def test_a_newer_request_result_outlives_an_older_probe_result(self) -> None:
        target = _ProbedTarget()
        cleanup_started, release_cleanup = asyncio.Event(), asyncio.Event()

        async def held_cleanup(**_: object) -> None:
            cleanup_started.set()
            await release_cleanup.wait()

        with (
            patch("pyrit.models.target.target_health.datetime", _Clock()),
            patch.object(target_health, "_reset_probe_conversations_async", held_cleanup),
        ):
            check = asyncio.create_task(ensure_targets_healthy_async(targets=[target]))
            try:
                await wait_for_event_async(event=cleanup_started, tasks=[check])
                target.error = _status_error(openai.AuthenticationError, 401)
                with pytest.raises(openai.AuthenticationError):
                    await _send_async(target)
                release_cleanup.set()
                with pytest.raises(TargetUnhealthyError, match="HTTP 401"):
                    await asyncio.wait_for(check, timeout=TEST_WATCHDOG_SECONDS)
            finally:
                release_cleanup.set()
                await settle_tasks_async(check)

        assert target.health is not None
        assert target.health.problem is TargetHealthProblem.CREDENTIALS_REJECTED

    async def test_concurrent_checks_share_one_probe(self) -> None:
        target = _HeldTarget()
        first = asyncio.create_task(check_target_health_async(target=target))
        second = asyncio.create_task(check_target_health_async(target=target))
        try:
            await wait_for_event_async(event=target.started, tasks=[first, second])
            target.release.set()
            results = await asyncio.wait_for(asyncio.gather(first, second), timeout=TEST_WATCHDOG_SECONDS)
        finally:
            target.release.set()
            await settle_tasks_async(first, second)

        assert results[0] == results[1]
        assert len(target.conversation_ids) == 1

    async def test_cancelling_one_check_keeps_the_shared_probe_running(self) -> None:
        target = _HeldTarget()
        cancelled = asyncio.create_task(check_target_health_async(target=target))
        waiting = asyncio.create_task(check_target_health_async(target=target))
        try:
            await wait_for_event_async(event=target.started, tasks=[cancelled, waiting])
            cancelled.cancel()
            target.release.set()
            health = await asyncio.wait_for(waiting, timeout=TEST_WATCHDOG_SECONDS)
        finally:
            target.release.set()
            await settle_tasks_async(cancelled, waiting)

        assert health.status is TargetHealthStatus.HEALTHY
        assert cancelled.cancelled()

    async def test_a_finished_probe_keeps_nothing_alive(self) -> None:
        holder: ContextVar[object | None] = ContextVar("holder", default=None)
        target = _ProbedTarget()
        token = holder.set(target)
        try:
            await check_target_health_async(target=target)
        finally:
            holder.reset(token)

        assert target._health_probe is None
        reference = weakref.ref(target)
        del target
        gc.collect()
        assert reference() is None


@pytest.mark.usefixtures("patch_central_database", "target_health_checks_on")
class TestEnsureTargetsHealthy:
    async def test_unhealthy_target_raises_naming_it(self) -> None:
        healthy, rejected = _ProbedTarget(), _ProbedTarget(error=_status_error(openai.AuthenticationError, 401))

        with pytest.raises(TargetUnhealthyError, match=r"_ProbedTarget is unhealthy.*HTTP 401") as error:
            await ensure_targets_healthy_async(targets=[healthy, rejected])

        assert [health.status_code for _, health in error.value.unhealthy_targets] == [401]

    async def test_inconclusive_target_does_not_raise(self) -> None:
        await ensure_targets_healthy_async(targets=[_RateLimitedTarget(), _UnprobedTarget()])

    async def test_each_target_is_checked_once(self) -> None:
        target = _ProbedTarget()

        await ensure_targets_healthy_async(targets=[target, target])

        assert len(target.conversation_ids) == 1

    async def test_check_since_a_checkpoint_probes_a_target_seen_only_before_it(self) -> None:
        seen_before, answered = _ProbedTarget(), _ProbedTarget()
        await check_target_health_async(target=seen_before)
        checkpoint = health_checkpoint()
        await _send_async(answered)

        await ensure_targets_healthy_async(targets=[seen_before, answered], observed_since=checkpoint)

        assert len(seen_before.conversation_ids) == 2
        assert answered.conversation_ids == ["attack"]

    async def test_check_since_a_checkpoint_probes_a_target_whose_request_failed_after_it_answered(self) -> None:
        target = _ProbedTarget()
        checkpoint = health_checkpoint()
        await _send_async(target)
        target.error = _status_error(openai.NotFoundError, 404)
        with pytest.raises(openai.NotFoundError):
            await _send_async(target)

        with pytest.raises(TargetUnhealthyError, match="HTTP 404"):
            await ensure_targets_healthy_async(targets=[target], observed_since=checkpoint)

        assert len(target.conversation_ids) == 3

    async def test_check_since_a_checkpoint_reuses_an_answer_after_a_failed_request(self) -> None:
        target = _ProbedTarget(error=_status_error(openai.NotFoundError, 404))
        checkpoint = health_checkpoint()
        with pytest.raises(openai.NotFoundError):
            await _send_async(target)
        target.error = None
        await _send_async(target)

        await ensure_targets_healthy_async(targets=[target], observed_since=checkpoint)

        assert target.conversation_ids == ["attack", "attack"]

    async def test_check_since_a_checkpoint_probes_the_source_of_a_copy_that_failed_after_it_answered(self) -> None:
        source, copy = _ProbedTarget(), _ProbedTarget()
        copy.attach_reconstruction_source(source)
        checkpoint = health_checkpoint()
        await _send_async(copy)
        copy.error = _status_error(openai.NotFoundError, 404)
        with pytest.raises(openai.NotFoundError):
            await _send_async(copy)
        source.error = _status_error(openai.NotFoundError, 404)

        with pytest.raises(TargetUnhealthyError, match="HTTP 404"):
            await ensure_targets_healthy_async(targets=[source], observed_since=checkpoint)

        assert len(source.conversation_ids) == 1

    async def test_check_since_a_checkpoint_probes_healthy_health_past_the_usual_age(self) -> None:
        target = _ProbedTarget()
        checkpoint = health_checkpoint()
        await _send_async(target)

        with patch.object(target_health, "RESULT_MAX_AGE_SECONDS", -1.0):
            await ensure_targets_healthy_async(targets=[target], observed_since=checkpoint)

        assert len(target.conversation_ids) == 2

    async def test_check_since_a_checkpoint_reuses_unhealthy_health_however_old(self) -> None:
        # Most targets aren't sent test requests, so a probe couldn't show the rejection again.
        target = _ProbedTarget(error=_status_error(openai.AuthenticationError, 401))
        checkpoint = health_checkpoint()
        with pytest.raises(openai.AuthenticationError):
            await _send_async(target)

        with (
            patch.object(target_health, "UNHEALTHY_RESULT_MAX_AGE_SECONDS", -1.0),
            pytest.raises(TargetUnhealthyError, match="HTTP 401"),
        ):
            await ensure_targets_healthy_async(targets=[target], observed_since=checkpoint)

        assert target.conversation_ids == ["attack"]

    async def test_old_rejection_of_a_target_that_isnt_sent_test_requests_doesnt_stop_a_run(self) -> None:
        # Only a check on request answers with it; a run reuses it briefly, so a fixed key isn't refused for good.
        target = _UnprobedTarget(error=_status_error(openai.AuthenticationError, 401))
        with pytest.raises(openai.AuthenticationError):
            await _send_async(target)

        with patch.object(target_health, "UNHEALTHY_RESULT_MAX_AGE_SECONDS", -1.0):
            await ensure_targets_healthy_async(targets=[target])

        assert target.conversation_ids == ["attack"]


@pytest.mark.usefixtures("patch_central_database")
async def test_ensure_targets_healthy_async_does_nothing_when_checks_are_off() -> None:
    target = _ProbedTarget(error=_status_error(openai.AuthenticationError, 401))

    await ensure_targets_healthy_async(targets=[target])

    assert not target_health_checks_enabled()
    assert target.conversation_ids == []


@pytest.mark.parametrize(
    ("target_class", "probed"),
    [
        (OpenAIChatTarget, True),
        (OpenAIResponseTarget, True),
        (OpenAICompletionTarget, True),
        (LiteLLMChatTarget, True),
        (AzureMLChatTarget, True),
        (PromptShieldTarget, True),
        (OpenAIImageTarget, False),
        (HTTPTarget, False),
        (TextTarget, False),
        (PromptTarget, False),
    ],
)
def test_only_target_classes_with_a_cheap_test_request_opt_in(target_class: type[PromptTarget], probed: bool) -> None:
    assert target_class._SUPPORTS_HEALTH_PROBE is probed


def test_configure_target_health_checks_rejects_a_non_bool() -> None:
    with pytest.raises(TypeError, match="enabled must be a bool"):
        configure_target_health_checks(enabled="false")  # type: ignore[ty:invalid-argument-type]


@pytest.mark.usefixtures("patch_central_database", "target_health_checks_on")
class TestRoundRobinHealth:
    @pytest.mark.parametrize(
        ("errors", "status"),
        [
            ([_status_error(openai.AuthenticationError, 401), None], TargetHealthStatus.HEALTHY),
            (
                [_status_error(openai.AuthenticationError, 401), _status_error(openai.NotFoundError, 404)],
                TargetHealthStatus.UNHEALTHY,
            ),
            (
                [_status_error(openai.AuthenticationError, 401), _status_error(openai.BadRequestError, 400)],
                TargetHealthStatus.INCONCLUSIVE,
            ),
        ],
        ids=["one-healthy", "all-unhealthy", "unhealthy-and-inconclusive"],
    )
    async def test_round_robin_combines_its_inner_targets(
        self, errors: list[Exception | None], status: TargetHealthStatus
    ) -> None:
        children = [_ProbedTarget(error=error) for error in errors]
        round_robin = RoundRobinTarget(targets=list(children))

        health = await check_target_health_async(target=round_robin)

        assert health.status is status
        assert all(len(child.conversation_ids) == 1 for child in children)
        assert round_robin.health is not None
        assert round_robin.health.status is status

    async def test_round_robin_health_comes_from_its_inner_targets(self) -> None:
        children = [_ProbedTarget(), _ProbedTarget()]
        round_robin = RoundRobinTarget(targets=list(children))
        message = MessagePiece(role="user", original_value="Hello", conversation_id="attack").to_message()
        await round_robin.send_prompt_async(message=message)

        health = await check_target_health_async(target=round_robin)

        assert health.status is TargetHealthStatus.HEALTHY
        assert round_robin._health is None
        assert sorted(child.conversation_ids[0] == "attack" for child in children) == [False, True]
        assert all(len(child.conversation_ids) == 1 for child in children)

    async def test_round_robin_checks_its_inner_targets_since_a_checkpoint(self) -> None:
        children = [_ProbedTarget(), _ProbedTarget()]
        round_robin = RoundRobinTarget(targets=list(children))
        await check_target_health_async(target=round_robin)

        await ensure_targets_healthy_async(targets=[round_robin], observed_since=health_checkpoint())

        assert all(len(child.conversation_ids) == 2 for child in children)

    async def test_check_of_a_round_robin_of_targets_that_arent_sent_test_requests_answers_with_their_requests(
        self,
    ) -> None:
        children = [_UnprobedTarget(error=_status_error(openai.AuthenticationError, 401)) for _ in range(2)]
        round_robin = RoundRobinTarget(targets=list(children))
        for child in children:
            with pytest.raises(openai.AuthenticationError):
                await _send_async(child)

        health = await check_target_health_async(target=round_robin, max_age_seconds=0)

        assert (health.status, health.problem) == (
            TargetHealthStatus.UNHEALTHY,
            TargetHealthProblem.CREDENTIALS_REJECTED,
        )
        assert all(child.conversation_ids == ["attack"] for child in children)

    async def test_check_of_a_round_robin_is_healthy_when_one_inner_target_answered(self) -> None:
        # Requests fall back across inner targets, so one that answered is enough, as the round robin's health says.
        round_robin = RoundRobinTarget(targets=[_UnprobedTarget(), _UnprobedTarget()])
        await _send_async(round_robin)

        health = await check_target_health_async(target=round_robin, max_age_seconds=0)

        assert health.status is TargetHealthStatus.HEALTHY
        assert health == round_robin.health

    async def test_check_of_a_round_robin_doubts_an_inner_answer_after_a_failed_request(self) -> None:
        # The inner target is also used on its own, as a registered target can be.
        children = [_UnprobedTarget(), _UnprobedTarget()]
        round_robin = RoundRobinTarget(targets=list(children))
        await _send_async(children[0])
        children[0].error = _status_error(openai.NotFoundError, 404)
        with pytest.raises(openai.NotFoundError):
            await _send_async(children[0])

        health = await check_target_health_async(target=round_robin, max_age_seconds=0)

        assert health.status is TargetHealthStatus.INCONCLUSIVE
        assert (await check_target_health_async(target=children[0], max_age_seconds=0)).status is health.status

    async def test_check_of_a_round_robin_answers_again_once_its_inner_targets_answer_after_failing(self) -> None:
        children = [_UnprobedTarget(error=_status_error(openai.NotFoundError, 404)) for _ in range(2)]
        round_robin = RoundRobinTarget(targets=list(children))
        with pytest.raises(openai.NotFoundError):
            await _send_async(round_robin)
        for child in children:
            child.error = None
        for _ in children:
            await _send_async(round_robin)

        health = await check_target_health_async(target=round_robin, max_age_seconds=0)

        assert health.status is TargetHealthStatus.HEALTHY

    async def test_check_of_a_round_robin_whose_inner_probes_raise_is_inconclusive(self) -> None:
        children = [_ProbedTarget(), _ProbedTarget()]
        round_robin = RoundRobinTarget(targets=list(children))
        for child in children:
            await _send_async(child)

        broken = RuntimeError("broken")
        with (
            patch.object(children[0], "_probe_health_async", new_callable=AsyncMock, side_effect=broken),
            patch.object(children[1], "_probe_health_async", new_callable=AsyncMock, side_effect=broken),
        ):
            health = await check_target_health_async(target=round_robin, max_age_seconds=0)

        assert health.status is TargetHealthStatus.INCONCLUSIVE
        assert "The health check failed" in health.reason

    async def test_round_robin_health_is_unknown_until_an_inner_target_shows_it(self) -> None:
        round_robin = RoundRobinTarget(targets=[_ProbedTarget(), _ProbedTarget()])

        assert round_robin.health is None
