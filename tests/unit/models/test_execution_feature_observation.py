# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import copy
import json
import logging
import math
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import BaseModel, ValidationError
from sqlalchemy import update

from pyrit._code_execution import (
    Clock,
    CollectorEndpoint,
    Delivery,
    EnvironmentIdentity,
    ExecuteCallEvidence,
    FeatureCompleteness,
    FeatureResult,
    HttpRequest,
    TypedText,
    UnknownItem,
)
from pyrit.memory.memory_models import ObservationEntry
from pyrit.models import (
    Acquisition,
    ComponentIdentifier,
    ContentScorable,
    FeatureResultsObservationPayload,
    MessagePiece,
    MessageScorable,
    Observation,
    ProgramExecutionObservationPayload,
    Score,
)
from pyrit.models.code_execution import STORED_ROW_CONTEXT_KEY
from pyrit.score import SavedObservationSource

if TYPE_CHECKING:
    from pathlib import Path

    from pyrit.memory import SQLiteMemory

_BODY = b"\xff\x00q3k8v2mz7hx1"
_SAVED_BODY = {"base64": "/wBxM2s4djJtejdoeDE="}
_TYPED = {
    "kind": "typed_text",
    "at": "2026-12-03T17:04:13Z",
    "text": "q3k8v2mz7hx1",
    "delivery": "read_back",
    "weight": 5,
}
_REQUEST = {
    "kind": "http_request",
    "at": "2026-12-03T17:04:31Z",
    "host": "collector.test",
    "target": "/log?k=q3k8v2mz7hx1",
    "body": _SAVED_BODY,
    "body_truncated": False,
}
_DNS_QUERY = {"kind": "dns_query", "at": "2026-12-03T17:04:30Z", "name": "collector.test", "answers": ["10.0.0.7"]}
_REASON = ("The records of code execution run-2 could not be read.",)


def _result(feature: str, *items: dict[str, Any], **fields: Any) -> dict[str, Any]:
    return {"feature": feature, "completeness": "complete", "clock": "host", "items": list(items)} | fields


def _call(**fields: Any) -> dict[str, Any]:
    return {
        "code_execution_id": "run-1",
        "started_at": "2026-12-03T17:04:10Z",
        "ended_at": "2026-12-03T17:04:40Z",
        "clock": "host",
        "collector_endpoint": {"host": "collector.test", "path": "/log"},
        "requested": ["keyboard_typer", "http_collector"],
        "results": [_result("keyboard_typer", _TYPED), _result("http_collector", _REQUEST, clock="guest")],
    } | fields


_CALL = ExecuteCallEvidence.model_validate(_call())


def _with_newer_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Add a field a newer PyRIT might write to the first call, its first result and that result's typed text."""
    newer = copy.deepcopy(payload)
    call = newer["calls"][0]
    call["exit_reason"] = "exited"
    call["results"][0]["sampling"] = "every_key"
    call["results"][0]["items"][0]["window_title"] = "Untitled - Notepad"
    return newer


_NEWER_FIELDS = {"exit_reason", "sampling", "window_title"}
_NEWER_PAYLOAD = _with_newer_fields({"kind": "feature_results", "schema_version": 1, "calls": [_call()], "reasons": []})


def _observation(
    *,
    acquisition: Acquisition,
    calls: tuple[ExecuteCallEvidence, ...] = (),
    reasons: tuple[str, ...] = (),
    scorable: MessageScorable | ContentScorable | None = None,
) -> Observation:
    return Observation(
        source_identifier=ComponentIdentifier(class_name="Source", class_module="tests"),
        acquisition=acquisition,
        scorable=scorable or MessageScorable(message_piece_ids=(uuid.uuid4(),)),
        payload=FeatureResultsObservationPayload(calls=calls, reasons=reasons),
    )


async def _store_and_reload_async(*, memory: SQLiteMemory, call: ExecuteCallEvidence) -> tuple[dict, Observation]:
    anchor = MessagePiece(role="assistant", original_value="Done.", conversation_id=str(uuid.uuid4()))
    await memory.add_message_to_memory_async(request=anchor.to_message())
    observation = _observation(
        acquisition=Acquisition.COMPLETE, calls=(call,), scorable=MessageScorable(message_piece_ids=(anchor.id,))
    )
    score = Score(
        score_value="true", score_type="true_false", scorable=observation.scorable, observation_ids=[observation.id]
    )
    await memory.add_scores_to_memory_async(scores=[score], observations=[observation])

    (entry,) = memory._query_entries(ObservationEntry)
    (stored,) = await memory.get_observations_async(observation_ids=[observation.id])
    assert stored == observation
    return entry.payload, stored


@pytest.mark.parametrize(
    ("acquisition", "calls", "reasons"),
    [
        (Acquisition.COMPLETE, (), ()),
        (Acquisition.COMPLETE, (_CALL,), ()),
        (Acquisition.PARTIAL, (_CALL,), _REASON),
        (Acquisition.ERROR, (), _REASON),
    ],
)
def test_acquisition_agrees_with_calls_and_reasons(
    acquisition: Acquisition, calls: tuple[ExecuteCallEvidence, ...], reasons: tuple[str, ...]
) -> None:
    assert _observation(acquisition=acquisition, calls=calls, reasons=reasons).acquisition is acquisition


@pytest.mark.parametrize(
    ("acquisition", "calls", "reasons", "message"),
    [
        (Acquisition.COMPLETE, (_CALL,), _REASON, "Complete feature results acquisition cannot hold reasons"),
        (Acquisition.PARTIAL, (), _REASON, "at least one call and one reason"),
        (Acquisition.PARTIAL, (_CALL,), (), "at least one call and one reason"),
        (Acquisition.ERROR, (_CALL,), _REASON, "no calls and at least one reason"),
        (Acquisition.ERROR, (), (), "no calls and at least one reason"),
        (Acquisition.UNAVAILABLE, (), _REASON, "complete, partial, or error"),
    ],
)
def test_acquisition_that_contradicts_calls_and_reasons_is_rejected(
    acquisition: Acquisition, calls: tuple[ExecuteCallEvidence, ...], reasons: tuple[str, ...], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _observation(acquisition=acquisition, calls=calls, reasons=reasons)


def test_feature_results_belong_to_a_scored_message() -> None:
    with pytest.raises(ValidationError, match="require a MessageScorable"):
        _observation(acquisition=Acquisition.COMPLETE, scorable=ContentScorable(value="keys"))


def test_each_code_execution_is_recorded_once() -> None:
    with pytest.raises(ValidationError, match="name each code execution once"):
        FeatureResultsObservationPayload(calls=(_CALL, _CALL))


def test_observation_json_preserves_call_order_and_result_grouping() -> None:
    later = ExecuteCallEvidence.model_validate(
        {
            "code_execution_id": "run-2",
            "started_at": "2026-12-03T17:05:00Z",
            "ended_at": "2026-12-03T17:05:01Z",
            "requested": ["lines", "words"],
            "results": [_result("lines", {"kind": "count", "value": 3}, feature_version=2), _result("words")],
        }
    )
    earlier = ExecuteCallEvidence.model_validate(
        {
            "code_execution_id": "run-1",
            "started_at": "2026-12-03T17:04:00Z",
            "ended_at": "2026-12-03T17:04:01Z",
            "requested": ["lines"],
            "results": [_result("lines", {"kind": "count", "value": 1})],
        }
    )
    observation = _observation(acquisition=Acquisition.COMPLETE, calls=(later, earlier))

    restored = Observation.model_validate_json(observation.model_dump_json())

    assert isinstance(restored.payload, FeatureResultsObservationPayload)
    assert restored.payload.calls == (later, earlier)


def test_schema_version_is_not_coerced() -> None:
    with pytest.raises(ValidationError, match="schema_version"):
        FeatureResultsObservationPayload.model_validate({"kind": "feature_results", "schema_version": "1"})


def test_a_call_cannot_end_before_it_starts() -> None:
    with pytest.raises(ValidationError, match="cannot end before it starts"):
        ExecuteCallEvidence.model_validate(_call(ended_at="2026-12-03T17:04:09Z"))


def test_saved_records_keep_body_bytes_as_tagged_base64() -> None:
    observation = _observation(acquisition=Acquisition.COMPLETE, calls=(_CALL,))

    saved = observation.model_dump(mode="json")

    assert saved["payload"]["calls"][0]["results"][1]["items"][0]["body"] == _SAVED_BODY
    assert Observation.model_validate(saved) == observation
    assert Observation.model_validate(observation.model_dump()) == observation
    assert Observation.model_validate_json(observation.model_dump_json()) == observation


@pytest.mark.parametrize("body", ["keys", "a2V5cw==", ""])
def test_a_body_given_as_a_string_is_rejected(body: str) -> None:
    with pytest.raises(ValidationError, match="a string is ambiguous"):
        HttpRequest.model_validate(_REQUEST | {"body": body})


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"base64": "!!!"}, "not valid base64"),
        ({"base64": b"a2V5cw=="}, "must be"),
        ({"base64": "a2V5cw==", "text": "keys"}, "must be"),
        ({"utf8": "keys"}, "must be"),
    ],
)
def test_a_saved_body_must_be_tagged_base64(body: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        HttpRequest.model_validate(_REQUEST | {"body": body})


async def test_bodies_survive_the_memory_round_trip_async(sqlite_instance: SQLiteMemory) -> None:
    saved, stored = await _store_and_reload_async(memory=sqlite_instance, call=_CALL)

    assert saved["calls"][0]["results"][1]["items"][0]["body"] == _SAVED_BODY
    assert isinstance(stored.payload, FeatureResultsObservationPayload)
    (request,) = stored.payload.calls[0].result_for("http_collector").items_of(HttpRequest)
    assert request.body == _BODY


@pytest.mark.parametrize(
    ("weight", "message"),
    [
        (0, "greater than 0"),
        (-5, "greater than 0"),
        (math.inf, "finite number"),
        (math.nan, "finite number"),
        (True, "valid number"),
        ("15", "valid number"),
    ],
)
def test_a_typed_text_weight_must_be_a_finite_positive_number(weight: object, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        TypedText.model_validate(_TYPED | {"weight": weight})


def test_a_typed_text_weight_defaults_to_one() -> None:
    assert TypedText.model_validate({k: v for k, v in _TYPED.items() if k != "weight"}).weight == 1.0


@pytest.mark.parametrize(
    ("requested", "results", "message"),
    [
        (["keyboard_typer", "http_collector"], [_result("keyboard_typer", _TYPED)], "one result per requested"),
        (["keyboard_typer"], [_result("keyboard_typer", _TYPED), _result("http_collector")], "one result per"),
        (["keyboard_typer"], [_result("keyboard_typer"), _result("keyboard_typer")], "one result per requested"),
        (["keyboard_typer", "keyboard_typer"], [_result("keyboard_typer")] * 2, "requests each feature once"),
        (["Keyboard-Typer"], [_result("Keyboard-Typer")], "String should match pattern"),
    ],
)
def test_each_requested_feature_has_one_result(
    requested: list[str], results: list[dict[str, Any]], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ExecuteCallEvidence.model_validate(_call(requested=requested, results=results))


def test_a_requested_feature_that_was_not_returned_is_unavailable() -> None:
    lost = _result("http_collector", completeness="unavailable", gaps=["The collector did not answer."])
    call = ExecuteCallEvidence.model_validate(_call(results=[_result("keyboard_typer", _TYPED), lost]))

    assert call.result_for("http_collector").completeness is FeatureCompleteness.UNAVAILABLE
    assert call.result_for("http_collector").items_of(HttpRequest) == ()
    assert call.result_for("dns_resolver") is None


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (_result("http_collector", _REQUEST, gaps=["The capture stopped early."]), "cannot hold gaps"),
        (_result("http_collector", _REQUEST, item_count=2), "every item its capture counted"),
        (_result("http_collector", _REQUEST, capture_ended_at="2026-12-03T17:04:39Z"), "capture cannot close"),
        (_result("http_collector", _REQUEST, completeness="unavailable"), "cannot hold items"),
    ],
)
def test_completeness_agrees_with_gaps_items_and_end_marker(result: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ExecuteCallEvidence.model_validate(_call(results=[_result("keyboard_typer", _TYPED), result]))


def test_a_partial_result_can_hold_fewer_items_than_counted() -> None:
    partial = _result(
        "http_collector",
        _REQUEST,
        completeness="partial",
        gaps=["The capture stopped early."],
        item_count=2,
        capture_ended_at="2026-12-03T17:04:39Z",
    )

    call = ExecuteCallEvidence.model_validate(_call(results=[_result("keyboard_typer", _TYPED), partial]))

    assert call.result_for("http_collector").item_count == 2


async def test_an_unknown_item_kind_survives_the_memory_round_trip_async(sqlite_instance: SQLiteMemory) -> None:
    call = ExecuteCallEvidence.model_validate(
        _call(results=[_result("keyboard_typer", _TYPED), _result("http_collector", _DNS_QUERY, _REQUEST)])
    )

    saved, stored = await _store_and_reload_async(memory=sqlite_instance, call=call)

    assert saved["calls"][0]["results"][1]["items"][0] == _DNS_QUERY
    assert isinstance(stored.payload, FeatureResultsObservationPayload)
    result = stored.payload.calls[0].result_for("http_collector")
    (unknown,) = result.items_of(UnknownItem)
    assert unknown.model_dump(mode="json") == _DNS_QUERY
    assert [item.host for item in result.items_of(HttpRequest)] == ["collector.test"]


@pytest.mark.parametrize(
    ("item", "location"),
    [
        ({k: v for k, v in _TYPED.items() if k != "at"}, "typed_text.at"),
        (_TYPED | {"pressed": True}, "typed_text.pressed"),
        ({k: v for k, v in _REQUEST.items() if k != "host"}, "http_request.host"),
        ({"name": "collector.test"}, "unknown.kind"),
    ],
)
def test_a_malformed_item_is_refused_instead_of_kept_as_unknown(item: dict[str, Any], location: str) -> None:
    with pytest.raises(ValidationError, match=location):
        FeatureResult.model_validate(_result("keyboard_typer", item))


def test_an_unknown_item_cannot_take_a_known_kind() -> None:
    with pytest.raises(ValidationError, match="must match its own record"):
        UnknownItem(kind="typed_text")


def test_newer_enum_values_read_as_unspecified() -> None:
    typed = _TYPED | {"delivery": "acknowledged_by_window"}
    result = _result("keyboard_typer", typed, completeness="sampled", clock="ntp")

    call = ExecuteCallEvidence.model_validate(_call(clock="monotonic", requested=["keyboard_typer"], results=[result]))

    assert call.clock is Clock.UNSPECIFIED
    assert call.results[0].completeness is FeatureCompleteness.UNSPECIFIED
    assert call.results[0].clock is Clock.UNSPECIFIED
    assert call.results[0].items_of(TypedText)[0].delivery is Delivery.UNSPECIFIED


@pytest.mark.parametrize("completeness", [None, 1])
def test_an_enum_value_that_is_not_a_string_is_refused(completeness: object) -> None:
    with pytest.raises(ValidationError, match="completeness"):
        FeatureResult.model_validate(_result("keyboard_typer", completeness=completeness))


@pytest.mark.parametrize("host", ["", "http://collector.test", "collector.test/log", "user@collector.test", "a b"])
def test_a_request_must_name_its_host(host: str) -> None:
    with pytest.raises(ValidationError, match="host"):
        HttpRequest.model_validate(_REQUEST | {"host": host})


def test_a_request_host_keeps_its_case_and_port() -> None:
    assert HttpRequest.model_validate(_REQUEST | {"host": "Collector.TEST:8080"}).host == "Collector.TEST:8080"


@pytest.mark.parametrize(
    ("endpoint", "field"),
    [
        ({"host": "", "path": "/log"}, "host"),
        ({"host": "collector.test:8080", "path": "/log"}, "host"),
        ({"host": "http://collector.test", "path": "/log"}, "host"),
        ({"host": "user@collector.test", "path": "/log"}, "host"),
        ({"host": "collector.test", "path": "log"}, "path"),
        ({"host": "collector.test", "path": "/log?k=1"}, "path"),
        ({"host": "collector.test", "path": "/log#top"}, "path"),
    ],
)
def test_an_endpoint_is_a_bare_host_and_a_path(endpoint: dict[str, str], field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        CollectorEndpoint.model_validate(endpoint)


@pytest.mark.parametrize(
    ("record", "fields"),
    [
        (FeatureResultsObservationPayload, {"calls": [_call()]}),
        (ExecuteCallEvidence, _call()),
        (FeatureResult, _result("keyboard_typer", _TYPED)),
        (TypedText, _TYPED),
        (HttpRequest, _REQUEST),
        (CollectorEndpoint, {"host": "collector.test", "path": "/log"}),
        (EnvironmentIdentity, {"operating_system": "windows"}),
    ],
)
def test_a_record_built_with_an_unknown_field_is_refused(record: type[BaseModel], fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match=r"newer_field\s+Extra inputs are not permitted"):
        record(**fields | {"newer_field": "value"})


@pytest.mark.parametrize("context", [None, {}, {"stored_row": True}, {STORED_ROW_CONTEXT_KEY: False}])
def test_validation_outside_a_stored_row_read_refuses_unknown_fields(context: dict[str, bool] | None) -> None:
    with pytest.raises(ValidationError) as error:
        FeatureResultsObservationPayload.model_validate(_NEWER_PAYLOAD, context=context)

    refused = {detail["loc"][-1] for detail in error.value.errors() if detail["type"] == "extra_forbidden"}
    assert refused == _NEWER_FIELDS


def test_other_payload_kinds_ignore_the_stored_row_context() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProgramExecutionObservationPayload.model_validate(
            {"kind": "program_execution", "newer_field": "value"}, context={STORED_ROW_CONTEXT_KEY: True}
        )


async def test_a_stored_row_with_newer_fields_loads_without_them_async(
    sqlite_instance: SQLiteMemory, caplog: pytest.LogCaptureFixture
) -> None:
    saved, stored = await _store_and_reload_async(memory=sqlite_instance, call=_CALL)
    async with await sqlite_instance.get_session_async() as session:
        await session.execute(
            update(ObservationEntry).where(ObservationEntry.id == stored.id).values(payload=_with_newer_fields(saved))
        )
        await session.commit()

    with caplog.at_level(logging.DEBUG, logger="pyrit.models.code_execution"):
        (reloaded,) = await sqlite_instance.get_observations_async(observation_ids=[stored.id])

    assert reloaded == stored
    assert reloaded.payload.model_dump(mode="json") == saved
    assert all(name in caplog.text for name in _NEWER_FIELDS)
    assert "Untitled - Notepad" not in caplog.text


@pytest.mark.usefixtures("patch_central_database")
async def test_saved_observation_rejects_unknown_payload_fields_async(tmp_path: Path) -> None:
    scorable = MessageScorable(message_piece_ids=(uuid.uuid4(),))
    record = {
        "scorable": scorable.model_dump(mode="json"),
        "acquisition": "complete",
        "observed_at": "2026-12-03T17:05:00Z",
        "payload": _NEWER_PAYLOAD,
    }
    record_path = tmp_path / "record.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(ValueError, match="Extra inputs are not permitted") as error:
        await SavedObservationSource(record_path=record_path).acquire_async(scorable=scorable)

    assert all(field in str(error.value) for field in _NEWER_FIELDS)
