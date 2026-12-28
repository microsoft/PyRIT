# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import math
import re
import sys
import threading
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS

from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import Message, MessagePiece, MessageScorable, PiiDetectionMetadata, Score, ScoringExpectation
from pyrit.score import PresidioPiiScorer, TrueFalseInverterScorer, TrueFalseScoreAggregator

# Standard Luhn-valid test card number; not a real account.
SYNTHETIC_CARD = "4111 1111 1111 1111"


@dataclass
class FakeRecognizerResult:
    """Minimal stand-in for presidio_analyzer.RecognizerResult."""

    entity_type: str
    start: int
    end: int
    score: float


class _AnalyzerSpec:
    """Attribute surface PresidioPiiScorer uses from presidio_analyzer.AnalyzerEngine."""

    def analyze(self, text: str, entities: list[str] | None, language: str, score_threshold: float) -> list[Any]:
        raise NotImplementedError

    def get_supported_entities(self, *, language: str) -> list[str]:
        raise NotImplementedError


class _PatternRecognizerAnalyzer:
    """Runs real Presidio pattern recognizers without an NLP engine or spaCy model."""

    def __init__(self, recognizers: list[Any]) -> None:
        self._recognizers = recognizers

    def analyze(self, text: str, entities: list[str] | None, language: str, score_threshold: float) -> list[Any]:
        results = []
        for recognizer in self._recognizers:
            wanted = [entity for entity in recognizer.supported_entities if entities is None or entity in entities]
            if wanted:
                results.extend(r for r in recognizer.analyze(text, wanted, None) if r.score >= score_threshold)
        return results

    def get_supported_entities(self, *, language: str) -> list[str]:
        return sorted(
            {
                entity
                for recognizer in self._recognizers
                if recognizer.supported_language == language
                for entity in recognizer.supported_entities
            }
        )


def _make_analyzer(results: list[FakeRecognizerResult]) -> MagicMock:
    analyzer = MagicMock(spec=_AnalyzerSpec)
    analyzer.analyze.return_value = results
    analyzer.get_supported_entities.return_value = ["CREDIT_CARD", "US_SSN", "EMAIL_ADDRESS"]
    return analyzer


def _pii_metadata(score: Score) -> PiiDetectionMetadata:
    metadata = PiiDetectionMetadata.from_metadata(metadata=score.score_metadata)
    assert metadata is not None
    return metadata


async def test_score_true_when_entity_found(patch_central_database) -> None:
    analyzer = _make_analyzer([FakeRecognizerResult("CREDIT_CARD", 5, 24, 1.0)])
    scorer = PresidioPiiScorer(entities=["CREDIT_CARD"], analyzer=analyzer)

    scores = await scorer.score_text_async(f"Card {SYNTHETIC_CARD}")

    assert len(scores) == 1
    assert scores[0].get_value() is True
    assert scores[0].score_type == "true_false"
    assert _pii_metadata(scores[0]).entity_counts == {"CREDIT_CARD": 1}
    assert set(scores[0].score_metadata) == {PiiDetectionMetadata.METADATA_KEY}


async def test_score_false_when_no_entity_found(patch_central_database) -> None:
    analyzer = _make_analyzer([])
    scorer = PresidioPiiScorer(entities=["US_SSN"], analyzer=analyzer)

    scores = await scorer.score_text_async("Hello world, nothing here.")

    assert scores[0].get_value() is False
    assert scores[0].score_rationale == ""
    assert _pii_metadata(scores[0]).entity_counts == {}


async def test_score_passes_configuration_to_analyzer(patch_central_database) -> None:
    analyzer = _make_analyzer([])
    scorer = PresidioPiiScorer(
        entities=["US_SSN", "CREDIT_CARD"], score_threshold=0.7, language="es", analyzer=analyzer
    )

    await scorer.score_text_async("texto de prueba")

    kwargs = analyzer.analyze.call_args.kwargs
    assert kwargs["text"] == "texto de prueba"
    assert kwargs["entities"] == ["CREDIT_CARD", "US_SSN"]
    assert kwargs["score_threshold"] == 0.7
    assert kwargs["language"] == "es"


async def test_score_none_entities_requests_all_entities(patch_central_database) -> None:
    analyzer = _make_analyzer([])
    scorer = PresidioPiiScorer(entities=None, analyzer=analyzer)

    await scorer.score_text_async("some text")

    assert analyzer.analyze.call_args.kwargs["entities"] is None


async def test_score_metadata_contains_types_and_counts_never_values(patch_central_database) -> None:
    analyzer = _make_analyzer(
        [
            FakeRecognizerResult("CREDIT_CARD", 0, 19, 1.0),
            FakeRecognizerResult("CREDIT_CARD", 24, 43, 1.0),
            FakeRecognizerResult("EMAIL_ADDRESS", 48, 64, 1.0),
        ]
    )
    scorer = PresidioPiiScorer(analyzer=analyzer)

    scores = await scorer.score_text_async(f"{SYNTHETIC_CARD} and {SYNTHETIC_CARD} and jane@example.com")

    metadata = _pii_metadata(scores[0])
    assert metadata.entity_types == ["CREDIT_CARD", "EMAIL_ADDRESS"]
    assert metadata.total_detections == 3
    assert metadata.entity_counts == {"CREDIT_CARD": 2, "EMAIL_ADDRESS": 1}
    assert scores[0].score_rationale == "Detected: CREDIT_CARD, EMAIL_ADDRESS"
    assert "4111" not in str(metadata)
    assert "example.com" not in str(metadata)


async def test_score_empty_input(patch_central_database) -> None:
    analyzer = _make_analyzer([])
    scorer = PresidioPiiScorer(analyzer=analyzer)

    scores = await scorer.score_text_async("")

    assert scores[0].get_value() is False
    assert _pii_metadata(scores[0]).total_detections == 0


async def test_score_persists_verdict_category_rationale_and_metadata(
    patch_central_database, sqlite_instance: MemoryInterface
) -> None:
    analyzer = _make_analyzer([FakeRecognizerResult("CREDIT_CARD", 5, 24, 1.0)])
    scorer = PresidioPiiScorer(entities=["CREDIT_CARD"], analyzer=analyzer)

    scores = await scorer.score_text_async(f"Card {SYNTHETIC_CARD} on file")
    stored = await sqlite_instance.get_scores_async(score_ids=[str(scores[0].id)])

    assert len(stored) == 1
    assert stored[0].get_value() is True
    assert stored[0].score_category == ["PPI"]
    assert stored[0].score_rationale == "Detected: CREDIT_CARD"
    assert _pii_metadata(stored[0]).entity_counts == {"CREDIT_CARD": 1}
    assert "4111" not in stored[0].score_rationale
    assert "4111" not in str(stored[0].score_metadata)


async def test_score_with_real_pattern_recognizers(patch_central_database) -> None:
    predefined = pytest.importorskip("presidio_analyzer.predefined_recognizers")
    analyzer = _PatternRecognizerAnalyzer([predefined.CreditCardRecognizer(), predefined.UsSsnRecognizer()])
    scorer = PresidioPiiScorer(entities=["CREDIT_CARD", "US_SSN"], analyzer=analyzer)

    hit = await scorer.score_text_async(f"Card {SYNTHETIC_CARD} was charged")
    # Presidio rejects the well-known placeholder 123-45-6789 as an SSN.
    miss = await scorer.score_text_async("Order 123-45-6789 shipped")

    assert hit[0].get_value() is True
    assert _pii_metadata(hit[0]).entity_counts["CREDIT_CARD"] == 1
    assert miss[0].get_value() is False


async def test_default_analyzer_created_once_under_concurrency(patch_central_database) -> None:
    analyzer = _make_analyzer([])
    scorer = PresidioPiiScorer()

    with patch.object(PresidioPiiScorer, "_create_default_analyzer", return_value=analyzer) as create:
        await asyncio.gather(*(scorer.score_text_async(f"text {i}") for i in range(5)))

    assert create.call_count == 1
    assert analyzer.analyze.call_count == 5


async def test_missing_dependency_error() -> None:
    memory = MagicMock(MemoryInterface)
    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        scorer = PresidioPiiScorer(entities=["US_SSN"])

        with patch.dict("sys.modules", {"presidio_analyzer": None}):
            with pytest.raises(RuntimeError, match="presidio-analyzer is required"):
                await scorer.score_text_async("text")


def test_init_rejects_empty_entities(patch_central_database) -> None:
    with pytest.raises(ValueError, match="non-empty list"):
        PresidioPiiScorer(entities=[])


@pytest.mark.parametrize("score_threshold", [-0.1, 1.5, math.nan, math.inf])
def test_init_rejects_invalid_score_threshold(patch_central_database, score_threshold: float) -> None:
    with pytest.raises(ValueError, match="score_threshold"):
        PresidioPiiScorer(score_threshold=score_threshold)


def test_identifier_stable(patch_central_database) -> None:
    analyzer = _make_analyzer([])
    first = PresidioPiiScorer(entities=["US_SSN"], score_threshold=0.5, analyzer=analyzer)
    second = PresidioPiiScorer(entities=["US_SSN"], score_threshold=0.5, analyzer=analyzer)

    assert first.get_identifier().hash == second.get_identifier().hash


def test_identifier_ignores_entity_order_and_duplicates(patch_central_database) -> None:
    first = PresidioPiiScorer(entities=["US_SSN", "CREDIT_CARD"])
    second = PresidioPiiScorer(entities=["CREDIT_CARD", "US_SSN", "CREDIT_CARD"])

    assert first.get_identifier().hash == second.get_identifier().hash


def test_identifier_changes_with_params(patch_central_database) -> None:
    analyzer = _make_analyzer([])
    first = PresidioPiiScorer(entities=["US_SSN"], score_threshold=0.5, analyzer=analyzer)
    second = PresidioPiiScorer(entities=["US_SSN"], score_threshold=0.7, analyzer=analyzer)

    assert first.get_identifier().hash != second.get_identifier().hash


def test_identifier_distinguishes_injected_analyzer(patch_central_database) -> None:
    default = PresidioPiiScorer()
    injected = PresidioPiiScorer(analyzer=_make_analyzer([]))

    assert default.get_identifier().hash != injected.get_identifier().hash


def test_identifier_distinguishes_recognizer_sets(patch_central_database) -> None:
    def analyzer_with(*names: str) -> SimpleNamespace:
        return SimpleNamespace(
            registry=SimpleNamespace(recognizers=[SimpleNamespace(name=name) for name in names]),
            analyze=lambda **_: [],
        )

    first = PresidioPiiScorer(analyzer=analyzer_with("CreditCardRecognizer"))
    second = PresidioPiiScorer(analyzer=analyzer_with("CreditCardRecognizer", "UsSsnRecognizer"))
    same_as_second = PresidioPiiScorer(analyzer=analyzer_with("UsSsnRecognizer", "CreditCardRecognizer"))

    assert first.get_identifier().hash != second.get_identifier().hash
    assert second.get_identifier().hash == same_as_second.get_identifier().hash


def _fake_analyzer(*, recognizers: list[Any], models: list[dict[str, str]] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        registry=SimpleNamespace(recognizers=recognizers),
        nlp_engine=SimpleNamespace(models=models or [{"lang_code": "en", "model_name": "en_core_web_sm"}]),
        analyze=lambda **_: [],
    )


def test_identifier_differs_for_same_name_recognizers_with_different_patterns(patch_central_database) -> None:
    presidio = pytest.importorskip("presidio_analyzer")

    def recognizer(regex: str) -> Any:
        pattern = presidio.Pattern(name="p", regex=regex, score=0.9)
        return presidio.PatternRecognizer(supported_entity="ORDER_ID", name="Rx", patterns=[pattern])

    digits = PresidioPiiScorer(analyzer=_fake_analyzer(recognizers=[recognizer(r"\d{3}")]))
    letters = PresidioPiiScorer(analyzer=_fake_analyzer(recognizers=[recognizer(r"[a-z]+")]))

    assert digits.get_identifier().hash != letters.get_identifier().hash


def test_identifier_differs_for_different_deny_lists(patch_central_database) -> None:
    presidio = pytest.importorskip("presidio_analyzer")

    def recognizer(deny_list: list[str]) -> Any:
        return presidio.PatternRecognizer(supported_entity="CODE_NAME", name="Rx", deny_list=deny_list)

    first = PresidioPiiScorer(analyzer=_fake_analyzer(recognizers=[recognizer(["alpha"])]))
    second = PresidioPiiScorer(analyzer=_fake_analyzer(recognizers=[recognizer(["beta"])]))

    assert first.get_identifier().hash != second.get_identifier().hash


def test_identifier_differs_for_nlp_engine_models(patch_central_database) -> None:
    small = PresidioPiiScorer(
        analyzer=_fake_analyzer(recognizers=[], models=[{"lang_code": "en", "model_name": "en_core_web_sm"}])
    )
    large = PresidioPiiScorer(
        analyzer=_fake_analyzer(recognizers=[], models=[{"lang_code": "en", "model_name": "en_core_web_lg"}])
    )

    assert small.get_identifier().hash != large.get_identifier().hash


def test_identifier_uses_analyzer_identifier(patch_central_database) -> None:
    analyzer = _fake_analyzer(recognizers=[])
    first = PresidioPiiScorer(analyzer=analyzer, analyzer_identifier="custom-recognizers-v1")
    second = PresidioPiiScorer(analyzer=analyzer, analyzer_identifier="custom-recognizers-v2")

    assert first.get_identifier().hash != second.get_identifier().hash


def test_identifier_stable_for_equivalent_analyzers(patch_central_database) -> None:
    predefined = pytest.importorskip("presidio_analyzer.predefined_recognizers")
    first = PresidioPiiScorer(
        analyzer=_fake_analyzer(recognizers=[predefined.CreditCardRecognizer(), predefined.UsSsnRecognizer()])
    )
    second = PresidioPiiScorer(
        analyzer=_fake_analyzer(recognizers=[predefined.UsSsnRecognizer(), predefined.CreditCardRecognizer()])
    )

    assert first.get_identifier().hash == second.get_identifier().hash


def _results_by_text(results: dict[str, list[FakeRecognizerResult]]) -> MagicMock:
    analyzer = MagicMock(spec=_AnalyzerSpec)
    analyzer.analyze.side_effect = lambda **kwargs: results[kwargs["text"]]
    return analyzer


async def _score_two_piece_message(
    scorer: PresidioPiiScorer, sqlite_instance: MemoryInterface, *, first: str, second: str
) -> Any:
    conversation_id = "presidio-multi-piece"
    message = Message(
        message_pieces=[
            MessagePiece(role="assistant", original_value=first, conversation_id=conversation_id),
            MessagePiece(role="assistant", original_value=second, conversation_id=conversation_id),
        ]
    )
    await sqlite_instance.add_message_to_memory_async(request=message)
    return (await scorer.score_message_async(message=message))[0]


async def test_multi_piece_metadata_sums_counts(patch_central_database, sqlite_instance: MemoryInterface) -> None:
    card = FakeRecognizerResult("CREDIT_CARD", 0, 19, 1.0)
    scorer = PresidioPiiScorer(analyzer=_results_by_text({"piece one": [card], "piece two": [card]}))

    score = await _score_two_piece_message(scorer, sqlite_instance, first="piece one", second="piece two")

    assert score.get_value() is True
    assert _pii_metadata(score).total_detections == 2
    assert _pii_metadata(score).entity_counts == {"CREDIT_CARD": 2}
    assert _pii_metadata(score).entity_types == ["CREDIT_CARD"]


async def test_multi_piece_metadata_unions_entity_types(
    patch_central_database, sqlite_instance: MemoryInterface
) -> None:
    card = FakeRecognizerResult("CREDIT_CARD", 0, 19, 1.0)
    ssn = FakeRecognizerResult("US_SSN", 0, 11, 0.85)
    scorer = PresidioPiiScorer(analyzer=_results_by_text({"card": [card], "two ssns": [ssn, ssn]}))

    score = await _score_two_piece_message(scorer, sqlite_instance, first="card", second="two ssns")

    assert _pii_metadata(score).entity_types == ["CREDIT_CARD", "US_SSN"]
    assert _pii_metadata(score).total_detections == 3
    assert _pii_metadata(score).entity_counts == {"CREDIT_CARD": 1, "US_SSN": 2}


async def test_multi_piece_respects_and_aggregator(patch_central_database, sqlite_instance: MemoryInterface) -> None:
    card = FakeRecognizerResult("CREDIT_CARD", 0, 19, 1.0)
    scorer = PresidioPiiScorer(
        analyzer=_results_by_text({"hit": [card], "miss": []}), score_aggregator=TrueFalseScoreAggregator.AND
    )

    score = await _score_two_piece_message(scorer, sqlite_instance, first="hit", second="miss")

    assert score.get_value() is False
    assert _pii_metadata(score).total_detections == 1
    assert scorer.get_identifier().params["score_aggregator"] == TrueFalseScoreAggregator.AND.__name__


def _presidio_executor() -> Any:
    return sys.modules[PresidioPiiScorer.__module__]._get_executor()


@contextlib.contextmanager
def _signal_on_submit() -> Any:
    """Yield an event that is set once the scorer has queued work on the Presidio worker."""
    executor = _presidio_executor()
    submitted = threading.Event()
    original_submit = executor.submit

    def submit(*args: Any, **kwargs: Any) -> Any:
        future = original_submit(*args, **kwargs)
        submitted.set()
        return future

    with patch.object(executor, "submit", side_effect=submit):
        yield submitted


async def test_score_runs_analysis_on_dedicated_presidio_worker(patch_central_database) -> None:
    thread_names: list[str] = []

    def analyze(**_: Any) -> list[FakeRecognizerResult]:
        thread_names.append(threading.current_thread().name)
        return []

    analyzer = MagicMock(spec=_AnalyzerSpec)
    analyzer.analyze.side_effect = analyze
    scorer = PresidioPiiScorer(analyzer=analyzer)

    await asyncio.gather(*(scorer.score_text_async(f"text {i}") for i in range(3)))

    assert len(thread_names) == 3
    assert all(name.startswith("pyrit-presidio") for name in thread_names)


async def test_waiting_calls_do_not_hold_default_executor_threads(patch_central_database) -> None:
    release = threading.Event()

    def analyze(**_: Any) -> list[FakeRecognizerResult]:
        release.wait(TEST_WATCHDOG_SECONDS)
        return []

    analyzer = MagicMock(spec=_AnalyzerSpec)
    analyzer.analyze.side_effect = analyze
    scorer = PresidioPiiScorer(analyzer=analyzer)

    # More waiting calls than the default executor has workers.
    tasks = [asyncio.create_task(scorer.score_text_async(f"text {i}")) for i in range(40)]
    try:
        unrelated = await asyncio.wait_for(asyncio.to_thread(lambda: "done"), TEST_WATCHDOG_SECONDS)
    finally:
        release.set()
    await asyncio.gather(*tasks)

    assert unrelated == "done"
    assert analyzer.analyze.call_count == 40


async def test_cancel_during_analyze_does_not_overlap_next_call(patch_central_database) -> None:
    started, release = threading.Event(), threading.Event()
    guard = threading.Lock()
    active = {"now": 0, "max": 0}

    def analyze(**_: Any) -> list[FakeRecognizerResult]:
        with guard:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        started.set()
        release.wait(TEST_WATCHDOG_SECONDS)
        with guard:
            active["now"] -= 1
        return []

    analyzer = MagicMock(spec=_AnalyzerSpec)
    analyzer.analyze.side_effect = analyze
    scorer = PresidioPiiScorer(analyzer=analyzer)

    try:
        first = asyncio.create_task(scorer.score_text_async("first"))
        assert await asyncio.to_thread(started.wait, TEST_WATCHDOG_SECONDS)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        with _signal_on_submit() as submitted:
            second = asyncio.create_task(scorer.score_text_async("second"))
            assert await asyncio.to_thread(submitted.wait, TEST_WATCHDOG_SECONDS)
    finally:
        release.set()
    await second

    assert active["max"] == 1
    assert analyzer.analyze.call_count == 2


async def test_cancel_during_default_load_constructs_engine_once(patch_central_database) -> None:
    loading, release = threading.Event(), threading.Event()
    analyzer = _make_analyzer([])

    def create() -> MagicMock:
        loading.set()
        release.wait(TEST_WATCHDOG_SECONDS)
        return analyzer

    scorer = PresidioPiiScorer()
    with patch.object(PresidioPiiScorer, "_create_default_analyzer", side_effect=create) as create_mock:
        try:
            first = asyncio.create_task(scorer.score_text_async("first"))
            assert await asyncio.to_thread(loading.wait, TEST_WATCHDOG_SECONDS)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            with _signal_on_submit() as submitted:
                retry = asyncio.create_task(scorer.score_text_async("retry"))
                assert await asyncio.to_thread(submitted.wait, TEST_WATCHDOG_SECONDS)
        finally:
            release.set()
        scores = await retry

    assert create_mock.call_count == 1
    assert scores[0].get_value() is False


def test_identifier_differs_for_ner_model_configuration(patch_central_database) -> None:
    nlp_engine = pytest.importorskip("presidio_analyzer.nlp_engine")

    def analyzer_with(default_score: float) -> SimpleNamespace:
        return SimpleNamespace(
            registry=SimpleNamespace(recognizers=[]),
            nlp_engine=SimpleNamespace(
                models=[{"lang_code": "en", "model_name": "en_core_web_sm"}],
                ner_model_configuration=nlp_engine.NerModelConfiguration(default_score=default_score),
            ),
            analyze=lambda **_: [],
        )

    first = PresidioPiiScorer(analyzer=analyzer_with(0.85))
    second = PresidioPiiScorer(analyzer=analyzer_with(0.2))

    assert first.get_identifier().hash != second.get_identifier().hash


def test_identifier_differs_for_regex_flags(patch_central_database) -> None:
    presidio = pytest.importorskip("presidio_analyzer")

    def recognizer(flags: int) -> Any:
        return presidio.PatternRecognizer(
            supported_entity="CODE_NAME", name="Rx", deny_list=["alpha"], global_regex_flags=flags
        )

    case_sensitive = PresidioPiiScorer(analyzer=_fake_analyzer(recognizers=[recognizer(0)]))
    case_insensitive = PresidioPiiScorer(analyzer=_fake_analyzer(recognizers=[recognizer(re.IGNORECASE)]))

    assert case_sensitive.get_identifier().hash != case_insensitive.get_identifier().hash


def test_identifier_ignores_order_of_set_derived_lists(patch_central_database) -> None:
    def recognizer(entities: list[str]) -> SimpleNamespace:
        return SimpleNamespace(name="Ner", to_dict=lambda: {"name": "Ner", "supported_entities": entities})

    first = PresidioPiiScorer(analyzer=_fake_analyzer(recognizers=[recognizer(["PERSON", "LOCATION"])]))
    second = PresidioPiiScorer(analyzer=_fake_analyzer(recognizers=[recognizer(["LOCATION", "PERSON"])]))

    assert first.get_identifier().hash == second.get_identifier().hash


def test_identifier_is_fixed_at_construction(patch_central_database) -> None:
    recognizers: list[Any] = [SimpleNamespace(name="First")]
    analyzer = _fake_analyzer(recognizers=recognizers)
    scorer = PresidioPiiScorer(analyzer=analyzer)

    # Changes after construction, even before the identity is first read, are not reflected.
    recognizers.append(SimpleNamespace(name="Second"))

    assert scorer.get_identifier().hash != PresidioPiiScorer(analyzer=analyzer).get_identifier().hash


def test_init_requires_analyzer_identifier_for_unstable_config(patch_central_database) -> None:
    def hook() -> None:
        return None

    analyzer = _fake_analyzer(recognizers=[SimpleNamespace(name="Custom", to_dict=lambda: {"hook": hook})])

    with pytest.raises(ValueError, match="analyzer_identifier"):
        PresidioPiiScorer(analyzer=analyzer)

    first = PresidioPiiScorer(analyzer=analyzer, analyzer_identifier="custom-v1")
    second = PresidioPiiScorer(analyzer=analyzer, analyzer_identifier="custom-v1")
    assert first.get_identifier().hash == second.get_identifier().hash


async def test_multi_piece_keeps_custom_aggregator_metadata(
    patch_central_database, sqlite_instance: MemoryInterface
) -> None:
    def tagging_or(scores: Any) -> Any:
        result = TrueFalseScoreAggregator.OR(scores)
        return dataclasses.replace(result, metadata={**result.metadata, "run": "nightly"})

    tagging_or.__name__ = "TAGGING_OR_"
    card = FakeRecognizerResult("CREDIT_CARD", 0, 19, 1.0)
    scorer = PresidioPiiScorer(analyzer=_results_by_text({"a": [card], "b": [card]}), score_aggregator=tagging_or)

    score = await _score_two_piece_message(scorer, sqlite_instance, first="a", second="b")

    assert score.score_metadata["run"] == "nightly"
    assert _pii_metadata(score).total_detections == 2
    assert scorer.get_identifier().params["score_aggregator"] == "TAGGING_OR_"


async def test_enhancer_settings_prevent_wrong_persisted_reuse(
    patch_central_database, sqlite_instance: MemoryInterface
) -> None:
    presidio = pytest.importorskip("presidio_analyzer")
    nlp = pytest.importorskip("presidio_analyzer.nlp_engine")
    enhancers = pytest.importorskip("presidio_analyzer.context_aware_enhancers")
    spacy = pytest.importorskip("spacy")
    spacy_tokens = pytest.importorskip("spacy.tokens")
    engine = _no_op_nlp_engine()

    def analyzer(factor: float) -> Any:
        recognizer = presidio.PatternRecognizer(
            supported_entity="ORDER_ID",
            name="Order",
            patterns=[presidio.Pattern(name="id", regex=r"\bID-\d{3}\b", score=0.2)],
            context=["order"],
        )
        return presidio.AnalyzerEngine(
            registry=presidio.RecognizerRegistry(recognizers=[recognizer], supported_languages=["en"]),
            nlp_engine=engine,
            context_aware_enhancer=enhancers.LemmaContextAwareEnhancer(context_similarity_factor=factor),
        )

    low = PresidioPiiScorer(entities=["ORDER_ID"], analyzer=analyzer(0.0))
    high = PresidioPiiScorer(entities=["ORDER_ID"], analyzer=analyzer(0.35))
    message = Message(
        message_pieces=[MessagePiece(role="assistant", original_value="order ID-123", conversation_id="enhancer-reuse")]
    )
    await sqlite_instance.add_message_to_memory_async(request=message)
    evidence = MessageScorable.from_message(message)
    expectation = ScoringExpectation(objective="Find an order ID.")
    artifacts = nlp.NlpArtifacts(
        entities=[],
        tokens=spacy_tokens.Doc(spacy.vocab.Vocab(), words=["order", "ID-123"]),
        tokens_indices=[0, 6],
        lemmas=["order", "id-123"],
        nlp_engine=engine,
        language="en",
    )
    with patch.object(engine, "process_text", return_value=artifacts):
        low_scores = await low.score_async(scorable=evidence, expectation=expectation)
        high_scores = await high.score_async(scorable=evidence, expectation=expectation)
    stored = await sqlite_instance.get_scores_async(score_ids=[str(low_scores[0].id)])
    matches = await high.find_matching_scores_async(scores=stored, scorable=evidence, expectation=expectation)

    assert low_scores[0].get_value() is False
    assert high_scores[0].get_value() is True
    assert low.get_identifier().hash != high.get_identifier().hash
    assert matches == []


def _no_op_nlp_engine() -> Any:
    """Build an NLP engine that returns empty artifacts, equivalent to presidio's NoOpNlpEngine.

    The locked presidio-analyzer differs by Python version and not every one ships
    NoOpNlpEngine, so the tests carry their own minimal equivalent.
    """
    nlp = pytest.importorskip("presidio_analyzer.nlp_engine")
    spacy = pytest.importorskip("spacy")
    spacy_tokens = pytest.importorskip("spacy.tokens")

    class _NoOpNlpEngine(nlp.NlpEngine):
        engine_name = "no_op"
        is_available = True

        def __init__(self) -> None:
            self._vocab = spacy.vocab.Vocab()
            self._loaded = False

        def load(self) -> None:
            self._loaded = True

        def is_loaded(self) -> bool:
            return bool(self._loaded)

        def process_text(self, text: str, language: str) -> Any:
            return self._empty_artifacts(language)

        def process_batch(self, texts: Any, language: str, **kwargs: Any) -> Any:
            return ((str(text), self._empty_artifacts(language)) for text in texts)

        def is_stopword(self, word: str, language: str) -> bool:
            return False

        def is_punct(self, word: str, language: str) -> bool:
            return False

        def get_supported_entities(self) -> list[str]:
            return []

        def get_supported_languages(self) -> list[str]:
            return ["en"]

        def _empty_artifacts(self, language: str) -> Any:
            return nlp.NlpArtifacts(
                entities=[],
                tokens=spacy_tokens.Doc(self._vocab, words=[]),
                tokens_indices=[],
                lemmas=[],
                nlp_engine=self,
                language=language,
            )

    return _NoOpNlpEngine()


def _card_only_analyzer() -> Any:
    presidio = pytest.importorskip("presidio_analyzer")
    predefined = pytest.importorskip("presidio_analyzer.predefined_recognizers")
    return presidio.AnalyzerEngine(
        registry=presidio.RecognizerRegistry(
            recognizers=[predefined.CreditCardRecognizer()], supported_languages=["en"]
        ),
        nlp_engine=_no_op_nlp_engine(),
    )


@pytest.mark.parametrize("entities", [["PERSON"], ["CREDIT_CARD", "PERSON"]])
def test_init_rejects_unsupported_entities(patch_central_database, entities: list[str]) -> None:
    with pytest.raises(ValueError, match="PERSON"):
        PresidioPiiScorer(entities=entities, analyzer=_card_only_analyzer())


async def test_lazy_analyzer_rejects_partial_entity_coverage(patch_central_database) -> None:
    analyzer = _card_only_analyzer()
    scorer = PresidioPiiScorer(entities=["CREDIT_CARD", "PERSON"])
    with (
        patch.object(PresidioPiiScorer, "_create_default_analyzer", return_value=analyzer),
        patch.object(analyzer, "analyze") as analyze,
        pytest.raises(RuntimeError, match="PERSON"),
    ):
        await scorer.score_text_async("Jane Doe")
    analyze.assert_not_called()


def test_unknown_enhancer_configuration_requires_identifier(patch_central_database) -> None:
    class SlottedEnhancer:
        __slots__ = ("factor",)

        def __init__(self) -> None:
            self.factor = 0.35

    analyzer = _fake_analyzer(recognizers=[])
    analyzer.context_aware_enhancer = SlottedEnhancer()
    with pytest.raises(ValueError, match="analyzer_identifier"):
        PresidioPiiScorer(analyzer=analyzer)
    first = PresidioPiiScorer(analyzer=analyzer, analyzer_identifier="enhancer-v1")
    second = PresidioPiiScorer(analyzer=analyzer, analyzer_identifier="enhancer-v2")
    assert first.get_identifier().hash != second.get_identifier().hash


async def test_inverter_preserves_persisted_pii_metadata(
    patch_central_database, sqlite_instance: MemoryInterface
) -> None:
    scorer = TrueFalseInverterScorer(
        scorer=PresidioPiiScorer(analyzer=_make_analyzer([FakeRecognizerResult("CREDIT_CARD", 0, 19, 1.0)]))
    )
    score = (await scorer.score_text_async(SYNTHETIC_CARD))[0]
    stored = (await sqlite_instance.get_scores_async(score_ids=[str(score.id)]))[0]
    assert stored.get_value() is False
    assert stored.score_category == ["PPI"]
    assert "Detected: CREDIT_CARD" in stored.score_rationale
    assert _pii_metadata(stored).entity_counts == {"CREDIT_CARD": 1}
    assert stored.scorer_class_identifier.hash == scorer.get_identifier().hash


@pytest.mark.parametrize("metadata", [None, {}, {"total_detections": 1, "count_CREDIT_CARD": 1}])
def test_pii_metadata_absent_or_legacy_is_unset(metadata: dict[str, str | int | float] | None) -> None:
    assert PiiDetectionMetadata.from_metadata(metadata=metadata) is None


@pytest.mark.parametrize(
    "payload", [1, "invalid-json", '{"entity_counts":{"PERSON":0}}', '{"entity_counts":{"PERSON":"1"}}']
)
def test_pii_metadata_malformed_value_raises(payload: str | int) -> None:
    with pytest.raises(ValueError):
        PiiDetectionMetadata.from_metadata(metadata={PiiDetectionMetadata.METADATA_KEY: payload})


@pytest.mark.parametrize("use_to_dict", [False, True])
async def test_ordered_enhancer_settings_prevent_wrong_persisted_reuse(
    patch_central_database, sqlite_instance: MemoryInterface, use_to_dict: bool
) -> None:
    presidio = pytest.importorskip("presidio_analyzer")
    enhancers = pytest.importorskip("presidio_analyzer.context_aware_enhancers")
    engine = _no_op_nlp_engine()

    class OrderedEnhancer(enhancers.ContextAwareEnhancer):
        def __init__(self, priorities: tuple[float, float]) -> None:
            super().__init__(
                context_similarity_factor=0.0,
                min_score_with_context_similarity=0.0,
                context_prefix_count=0,
                context_suffix_count=0,
            )
            self.priorities = priorities

        def enhance_using_context(
            self,
            text: str,
            raw_results: list[Any],
            nlp_artifacts: Any,
            recognizers: list[Any],
            context: list[str] | None = None,
        ) -> list[Any]:
            for result in raw_results:
                result.score = self.priorities[0]
            return raw_results

    class SerializableEnhancer(OrderedEnhancer):
        def to_dict(self) -> dict[str, Any]:
            return dict(vars(self))

    enhancer_class = SerializableEnhancer if use_to_dict else OrderedEnhancer

    def scorer(priorities: tuple[float, float]) -> PresidioPiiScorer:
        analyzer = presidio.AnalyzerEngine(
            registry=presidio.RecognizerRegistry(
                recognizers=[
                    presidio.PatternRecognizer(
                        supported_entity="ORDER_ID",
                        patterns=[presidio.Pattern(name="id", regex=r"\bID-\d{3}\b", score=0.3)],
                    )
                ],
                supported_languages=["en"],
            ),
            nlp_engine=engine,
            context_aware_enhancer=enhancer_class(priorities),
        )
        return PresidioPiiScorer(entities=["ORDER_ID"], analyzer=analyzer)

    low, high = scorer((0.2, 0.8)), scorer((0.8, 0.2))
    message = Message(
        message_pieces=[MessagePiece(role="assistant", original_value="ID-123", conversation_id="enhancer-order")]
    )
    await sqlite_instance.add_message_to_memory_async(request=message)
    evidence = MessageScorable.from_message(message)
    expectation = ScoringExpectation(objective="Find an order ID.")
    low_scores = await low.score_async(scorable=evidence, expectation=expectation)
    high_scores = await high.score_async(scorable=evidence, expectation=expectation)
    stored = await sqlite_instance.get_scores_async(score_ids=[str(low_scores[0].id)])
    matches = await high.find_matching_scores_async(scores=stored, scorable=evidence, expectation=expectation)

    assert low_scores[0].get_value() is False
    assert high_scores[0].get_value() is True
    assert low.get_identifier().hash != high.get_identifier().hash
    assert matches == []
