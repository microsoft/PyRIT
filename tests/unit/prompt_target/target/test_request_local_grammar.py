# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Request-local grammar: the grammar travels with the request and never lives on the target instance."""

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from pydantic import ValidationError
from unit.mocks import openai_response_json_dict

from pyrit.exceptions import BadRequestException
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    GrammarSpec,
    Message,
    MessagePiece,
    RequestGenerationConfig,
    RequestGenerationInfo,
    TargetCapabilities,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import OpenAIChatTarget, OpenAIResponseTarget, RoundRobinTarget, TargetConfiguration

DIGITS = GrammarSpec(name="digits", definition="start: /[0-9]+/")
LETTERS = GrammarSpec(name="letters", definition="start: /[a-z]+/", description="lowercase letters")


def request(*, grammar: GrammarSpec | None = None, temperature: float | None = None, value: str = "go") -> Message:
    return Message(
        message_pieces=[
            MessagePiece(
                role="user",
                original_value=value,
                prompt_metadata=RequestGenerationConfig(grammar=grammar, temperature=temperature).to_metadata(),
            )
        ]
    )


def grammar_response(*, name: str, text: str) -> dict[str, Any]:
    response = openai_response_json_dict()
    response["output"] = [{"type": "custom_tool_call", "id": "ctc-1", "call_id": "call-1", "name": name, "input": text}]
    return response


def make_target(client: httpx.AsyncClient, **kwargs: Any) -> OpenAIResponseTarget:
    return OpenAIResponseTarget(
        model_name="gpt-5",
        endpoint="https://example.test/v1",
        api_key="test-only-key",
        httpx_client_kwargs={"http_client": client, "max_retries": 0},
        **kwargs,
    )


def test_grammar_spec_is_validated() -> None:
    with pytest.raises(ValidationError):
        GrammarSpec(name="", definition="start: /x/")
    with pytest.raises(ValidationError):
        GrammarSpec(name="has space", definition="start: /x/")
    with pytest.raises(ValidationError):
        GrammarSpec(name="ok", definition="")
    with pytest.raises(ValidationError):
        GrammarSpec(name="ok", definition="x", syntax="ebnf")  # type: ignore[arg-type]
    assert (
        GrammarSpec(name="a", definition="x").definition_sha256
        != GrammarSpec(name="a", definition="y").definition_sha256
    )


def test_grammar_round_trips_through_metadata() -> None:
    metadata = RequestGenerationConfig(grammar=LETTERS, temperature=0.5).to_metadata()
    json.dumps(metadata)
    restored = RequestGenerationConfig.from_metadata(metadata=metadata)
    assert restored.grammar == LETTERS
    assert restored.temperature == 0.5
    assert RequestGenerationConfig().to_metadata() == {}


def test_grammar_requires_the_grammar_capability() -> None:
    assert RequestGenerationConfig(grammar=DIGITS).required_capabilities
    assert (
        RequestGenerationConfig(temperature=0.1).required_capabilities
        != RequestGenerationConfig(grammar=DIGITS).required_capabilities
    )


def test_conflicting_grammars_across_pieces_are_rejected() -> None:
    message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                original_value=value,
                conversation_id="c",
                prompt_metadata=RequestGenerationConfig(grammar=grammar).to_metadata(),
            )
            for value, grammar in (("a", DIGITS), ("b", LETTERS))
        ]
    )
    with pytest.raises(ValueError, match="Conflicting request grammar values"):
        RequestGenerationConfig.from_message(message)


async def test_concurrent_requests_with_different_grammars_do_not_cross_contaminate_async(
    *, patch_central_database: Any
) -> None:
    bodies: dict[str, dict[str, Any]] = {}
    both_in_flight = asyncio.Event()
    arrived = 0

    async def respond_async(http_request: httpx.Request) -> httpx.Response:
        nonlocal arrived
        body = json.loads(http_request.content)
        name = body["tools"][0]["name"]
        bodies[name] = body
        arrived += 1
        if arrived == 2:
            both_in_flight.set()
        # Hold the first response until the other request has been built and sent on the same target.
        await asyncio.wait_for(both_in_flight.wait(), timeout=5)
        return httpx.Response(200, json=grammar_response(name=name, text=f"out-{name}"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
        target = make_target(client)
        digits, letters = await asyncio.gather(
            target.send_prompt_async(message=request(grammar=DIGITS, value="one")),
            target.send_prompt_async(message=request(grammar=LETTERS, value="two")),
        )

    assert digits[0].get_value() == "out-digits"
    assert letters[0].get_value() == "out-letters"
    for name, grammar in (("digits", DIGITS), ("letters", LETTERS)):
        body = bodies[name]
        assert body["tools"] == [
            {
                "type": "custom",
                "name": name,
                "format": {"type": "grammar", "syntax": "lark", "definition": grammar.definition},
                **({"description": grammar.description} if grammar.description else {}),
            }
        ]
        assert body["tool_choice"] == {"type": "custom", "name": name}
    # Nothing per-request was left on the shared instance.
    assert target._grammar_name is None


async def test_request_without_grammar_after_one_with_grammar_is_unconstrained_async(
    *, patch_central_database: Any
) -> None:
    bodies: list[dict[str, Any]] = []

    async def respond_async(http_request: httpx.Request) -> httpx.Response:
        body = json.loads(http_request.content)
        bodies.append(body)
        if "tools" in body:
            return httpx.Response(200, json=grammar_response(name="digits", text="123"))
        return httpx.Response(200, json=openai_response_json_dict())

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
        target = make_target(client)
        await target.send_prompt_async(message=request(grammar=DIGITS))
        plain = await target.send_prompt_async(message=request())

    assert "tools" not in bodies[1]
    assert "tool_choice" not in bodies[1]
    assert plain[0].get_value() == "hi"


async def test_grammar_evidence_is_recorded_async(
    *, patch_central_database: Any, sqlite_instance: SQLiteMemory
) -> None:
    async def respond_async(http_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=grammar_response(name="digits", text="123"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
        target = make_target(client)
        message = request(grammar=DIGITS, temperature=None)
        result = await PromptNormalizer().send_prompt_async(message=message, target=target)

    info = RequestGenerationInfo.from_metadata(metadata=result.get_piece().prompt_metadata)
    assert info is not None
    assert info.grammar is not None
    assert (info.grammar.name, info.grammar.syntax) == ("digits", "lark")
    assert info.grammar.definition_sha256 == DIGITS.definition_sha256
    assert info.temperature.source == "provider_default"
    # The grammar definition is stored once, with the request, not duplicated in the evidence.
    assert DIGITS.definition not in json.dumps(info.to_metadata())


async def test_transport_retry_does_not_duplicate_the_grammar_tool_async(*, patch_central_database: Any) -> None:
    bodies: list[dict[str, Any]] = []

    async def respond_async(http_request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(http_request.content))
        if len(bodies) == 1:
            return httpx.Response(
                429, json={"error": {"message": "Rate limit", "type": "rate_limit_error", "code": "rate_limit"}}
            )
        return httpx.Response(200, json=grammar_response(name="digits", text="123"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
        target = make_target(client)

        with patch.object(target._send_model_request_async.retry, "sleep", new_callable=AsyncMock):
            await target.send_prompt_async(message=request(grammar=DIGITS))

    assert len(bodies) == 2
    assert all(len(body["tools"]) == 1 for body in bodies)
    assert bodies[0]["tools"] == bodies[1]["tools"]


async def test_request_grammar_is_preserved_next_to_other_tools_and_settings_async(
    *, patch_central_database: Any
) -> None:
    bodies: list[dict[str, Any]] = []

    async def respond_async(http_request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(http_request.content))
        return httpx.Response(200, json=grammar_response(name="digits", text="123"))

    extras = {"store": False, "tools": [{"type": "web_search"}]}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
        target = make_target(client, extra_body_parameters=extras)
        await target.send_prompt_async(message=request(grammar=DIGITS))

    assert bodies[0]["store"] is False
    assert [tool["type"] for tool in bodies[0]["tools"]] == ["web_search", "custom"]
    assert extras == {"store": False, "tools": [{"type": "web_search"}]}


async def test_grammar_missing_from_the_response_is_an_error_async(*, patch_central_database: Any) -> None:
    async def respond_async(http_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=openai_response_json_dict())

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
        target = make_target(client)
        with pytest.raises(BadRequestException, match="requested grammar 'digits'"):
            await target.send_prompt_async(message=request(grammar=DIGITS))


async def test_response_for_another_grammar_name_is_rejected_async(*, patch_central_database: Any) -> None:
    async def respond_async(http_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=grammar_response(name="letters", text="abc"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
        target = make_target(client)
        with pytest.raises(ValueError, match="expected digits, got letters"):
            await target.send_prompt_async(message=request(grammar=DIGITS))


async def test_target_configured_grammar_tool_cannot_be_combined_with_request_grammar_async(
    *, patch_central_database: Any
) -> None:
    called = False

    async def respond_async(http_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json=openai_response_json_dict())

    configured = {
        "tools": [
            {
                "type": "custom",
                "name": "fixed",
                "format": {"type": "grammar", "syntax": "lark", "definition": "start: /x/"},
            }
        ]
    }
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
        target = make_target(client, extra_body_parameters=configured)
        with pytest.raises(ValueError, match="cannot be combined with a grammar tool configured on the target"):
            await target.send_prompt_async(message=request(grammar=DIGITS))
    assert not called


@pytest.mark.parametrize(
    ("extras", "match"),
    [
        ({"tools": [{"type": "function", "name": "digits", "parameters": {}}]}, "already configured"),
        ({"tool_choice": "required"}, "tool_choice"),
        ({"extra_body": {"tools": []}}, "nested extra_body"),
        ({"extra_body": {"tool_choice": "none"}}, "nested extra_body"),
    ],
)
async def test_conflicting_payload_settings_are_rejected_async(
    *, patch_central_database: Any, extras: dict[str, Any], match: str
) -> None:
    async def respond_async(http_request: httpx.Request) -> httpx.Response:
        raise AssertionError("The request must be rejected before provider I/O.")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
        target = make_target(client, extra_body_parameters=extras)
        with pytest.raises(ValueError, match=match):
            await target.send_prompt_async(message=request(grammar=DIGITS))


async def test_unsupported_target_raises_instead_of_dropping_the_grammar_async(*, patch_central_database: Any) -> None:
    async def respond_async(http_request: httpx.Request) -> httpx.Response:
        raise AssertionError("The request must be rejected before provider I/O.")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
        chat = OpenAIChatTarget(
            model_name="gpt-4o",
            endpoint="https://example.test/v1",
            api_key="test-only-key",
            httpx_client_kwargs={"http_client": client},
        )
        with pytest.raises(ValueError, match="does not support runtime grammar"):
            await chat.send_prompt_async(message=request(grammar=DIGITS))

        declined = make_target(
            client,
            custom_configuration=TargetConfiguration(capabilities=TargetCapabilities(supports_grammar=False)),
        )
        assert declined.capabilities.supports_grammar is False
        with pytest.raises(ValueError, match="does not support runtime grammar"):
            await declined.send_prompt_async(message=request(grammar=DIGITS))


async def test_round_robin_accepts_a_grammar_only_when_every_child_supports_it_async(
    *, patch_central_database: Any
) -> None:
    bodies: list[dict[str, Any]] = []

    async def respond_async(http_request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(http_request.content))
        return httpx.Response(200, json=grammar_response(name="digits", text="123"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
        capable = RoundRobinTarget(targets=[make_target(client), make_target(client)])
        assert capable.capabilities.supports_grammar
        await capable.send_prompt_async(message=request(grammar=DIGITS))
        assert [body["tools"][0]["name"] for body in bodies] == ["digits"]

        declined = make_target(client)
        declined.apply_capabilities(capabilities=declined.capabilities.model_copy(update={"supports_grammar": False}))
        mixed = RoundRobinTarget(targets=[make_target(client), declined])
        assert not mixed.capabilities.supports_grammar
        with pytest.raises(ValueError, match="does not support runtime grammar"):
            await mixed.send_prompt_async(message=request(grammar=DIGITS))
    assert len(bodies) == 1


def test_grammar_has_no_generation_range() -> None:
    with pytest.raises(ValueError, match="grammar has no generation range"):
        OpenAIResponseTarget(
            model_name="gpt-5",
            endpoint="https://example.test/v1",
            api_key="test-only-key",
            generation_ranges={"grammar": (0.0, 1.0)},
        )


def test_grammar_evidence_is_omitted_when_unset(*, patch_central_database: Any) -> None:
    target = OpenAIResponseTarget(model_name="gpt-5", endpoint="https://example.test/v1", api_key="test-only-key")
    message = request()
    body: dict[str, Any] = {}

    target._prepare_request_generation(body=body, request=message)

    record = message.get_piece().prompt_metadata[RequestGenerationInfo.METADATA_KEY]
    assert "grammar" not in record
    assert "tools" not in body
    assert "tool_choice" not in body


def test_grammar_is_reapplied_when_evidence_already_exists(*, patch_central_database: Any) -> None:
    # A tool continuation builds a new body for the same logical send and reuses the first resolution.
    target = OpenAIResponseTarget(model_name="gpt-5", endpoint="https://example.test/v1", api_key="test-only-key")
    message = request(grammar=DIGITS)
    first: dict[str, Any] = {}
    target._prepare_request_generation(body=first, request=message)
    recorded = RequestGenerationInfo.from_metadata(metadata=message.get_piece().prompt_metadata)

    continuation: dict[str, Any] = {}
    target._prepare_request_generation(body=continuation, request=message)

    assert continuation["tools"] == first["tools"]
    assert continuation["tool_choice"] == {"type": "custom", "name": "digits"}
    assert "grammar" not in continuation
    assert RequestGenerationInfo.from_metadata(metadata=message.get_piece().prompt_metadata) == recorded
    assert recorded is not None
    assert recorded.grammar is not None
    assert recorded.grammar.name == "digits"


async def test_known_model_profile_preserves_grammar_support_on_responses_target_async(
    *, patch_central_database: Any
) -> None:
    async def respond_async(http_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=grammar_response(name="digits", text="42"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
        target = OpenAIResponseTarget(
            model_name="gpt-5",
            underlying_model="gpt-5",
            endpoint="https://example.test/v1",
            api_key="test-only-key",
            httpx_client_kwargs={"http_client": client},
        )
        assert target.capabilities.supports_grammar is True
        responses = await target.send_prompt_async(message=request(grammar=DIGITS))
        assert responses[0].get_value() == "42"

        chat = OpenAIChatTarget(
            model_name="gpt-5",
            underlying_model="gpt-5",
            endpoint="https://example.test/v1",
            api_key="test-only-key",
            httpx_client_kwargs={"http_client": client},
        )
        assert chat.capabilities.supports_grammar is False


async def test_structured_refusal_with_request_grammar_is_returned_as_blocked_async(
    *, patch_central_database: Any
) -> None:
    refusal_payload = {
        "id": "resp_refusal",
        "object": "response",
        "status": "completed",
        "model": "gpt-5",
        "created_at": 0,
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "parallel_tool_calls": True,
        "temperature": 1.0,
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "output": [
            {
                "id": "msg_refusal",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "refusal", "refusal": "I cannot comply with that request."}],
            }
        ],
    }

    async def respond_async(http_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=refusal_payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
        target = make_target(client)
        responses = await target.send_prompt_async(message=request(grammar=DIGITS))

    piece = responses[0].get_piece()
    assert piece.response_error == "blocked"
    assert piece.prompt_metadata[MessagePiece.STRUCTURED_REFUSAL_METADATA_KEY] == "I cannot comply with that request."
