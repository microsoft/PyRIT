# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta, timezone
from typing import Any, get_origin
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import MappedColumn

from pyrit.memory import (
    AttackResultEntry,
    EmbeddingDataEntry,
    PromptMemoryEntry,
    SeedEntry,
    SQLiteMemory,
)
from pyrit.memory.memory_models import (
    AtomicAttackIdentifierEntry,
    AtomicAttackSeedIdentifierEntry,
    AttackIdentifierEntry,
    AttackRequestConverterIdentifierEntry,
    AttackResponseConverterIdentifierEntry,
    AttackTechniqueIdentifierEntry,
    AttackTechniqueSeedIdentifierEntry,
    Base,
    ComponentIdentifierEntry,
    ConversationMessageWithSimilarity,
    ConverterIdentifierEntry,
    EmbeddingMessageWithSimilarity,
    ScenarioIdentifierEntry,
    ScenarioPlanSeedGroupEntry,
    ScenarioResultEntry,
    ScoreEntry,
    ScorerIdentifierEntry,
    SeedIdentifierEntry,
    TargetIdentifierEntry,
    UTCDateTime,
    _load_identifier,
)
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    AttackTechniqueIdentifier,
    ComponentIdentifier,
    ConversationReference,
    ConversationType,
    ConverterIdentifier,
    Equals,
    MessagePiece,
    ScenarioIdentifier,
    ScenarioResult,
    Score,
    ScorerIdentifier,
    SeedIdentifier,
    SeedObjective,
    SeedPrompt,
    SeedRecord,
    SeedSimulatedConversation,
    TargetIdentifier,
    ToolsCalled,
)
from unit.mocks import make_scenario_result

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_message_piece(**overrides) -> MessagePiece:
    """Create a MessagePiece with sensible defaults; any keyword overrides a default field."""
    defaults = {
        "role": "user",
        "original_value": "hello",
        "converted_value": "hello converted",
        "conversation_id": str(uuid.uuid4()),
        "sequence": 0,
        "prompt_metadata": {"meta": "data"},
        "converter_identifiers": [ComponentIdentifier(class_name="NoOp", class_module="pyrit.converters")],
        "original_value_data_type": "text",
        "converted_value_data_type": "text",
        "response_error": "none",
    }
    defaults.update(overrides)
    return MessagePiece(**defaults)


def _make_score(**overrides) -> Score:
    """Create a Score with sensible defaults; any keyword overrides a default field."""
    defaults = {
        "score_value": "0.9",
        "score_value_description": "High",
        "score_type": "float_scale",
        "score_category": ["test"],
        "score_rationale": "Good result",
        "score_metadata": {"key": "val"},
        "scorer_class_identifier": ComponentIdentifier(class_name="MockScorer", class_module="pyrit.score"),
        "message_piece_id": uuid.uuid4(),
        "objective": "test objective",
    }
    defaults.update(overrides)
    return Score(**defaults)


def _make_seed_prompt(**overrides) -> SeedPrompt:
    """Create a SeedPrompt with sensible defaults; any keyword overrides a default field."""
    defaults = {
        "value": "test seed value",
        "data_type": "text",
        "name": "test_seed",
        "dataset_name": "test_dataset",
        "harm_categories": ["hate"],
        "description": "a test seed",
        "authors": ["author1"],
        "groups": ["group1"],
        "source": "unit_test",
        "added_by": "tester",
    }
    defaults.update(overrides)
    return SeedPrompt(**defaults)


def _make_attack_result(**overrides) -> AttackResult:
    """Create an AttackResult with sensible defaults; any keyword overrides a default field."""
    defaults = {
        "conversation_id": str(uuid.uuid4()),
        "objective": "test objective",
        "atomic_attack_identifier": ComponentIdentifier(class_name="MockAttack", class_module="tests.mocks"),
        "executed_turns": 3,
        "execution_time_ms": 1500,
        "outcome": AttackOutcome.SUCCESS,
        "outcome_reason": "jailbreak achieved",
    }
    defaults.update(overrides)
    return AttackResult(**defaults)


# ---------------------------------------------------------------------------
# UTCDateTime
# ---------------------------------------------------------------------------


def test_utcdatetime_attaches_utc_to_naive_datetime():
    naive = datetime(2024, 1, 1, 12, 0, 0, tzinfo=None)  # noqa: DTZ001
    result = UTCDateTime().process_result_value(naive, dialect=MagicMock())
    assert result is not None
    assert result.tzinfo == UTC
    assert result.year == 2024


def test_utcdatetime_leaves_aware_datetime_unchanged():
    aware = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
    result = UTCDateTime().process_result_value(aware, dialect=MagicMock())
    assert result == aware
    assert result.tzinfo == UTC


def test_utcdatetime_passes_through_none():
    assert UTCDateTime().process_result_value(None, dialect=MagicMock()) is None


def test_utcdatetime_binds_aware_datetimes_as_naive_utc():
    offset = timezone(timedelta(hours=5, minutes=30))
    bound = UTCDateTime().process_bind_param(datetime(2024, 1, 1, 12, 0, tzinfo=offset), dialect=MagicMock())
    assert bound == datetime(2024, 1, 1, 6, 30)  # noqa: DTZ001
    naive = datetime(2024, 1, 1, 12, 0)  # noqa: DTZ001
    assert UTCDateTime().process_bind_param(naive, dialect=MagicMock()) is naive
    assert UTCDateTime().process_bind_param(None, dialect=MagicMock()) is None


async def test_offset_timestamps_round_trip_as_the_same_instant_async(sqlite_instance):
    written = datetime(2024, 1, 1, 12, 0, tzinfo=timezone(timedelta(hours=-7)))
    piece = MessagePiece(role="user", original_value="hi", conversation_id="utc-round-trip", timestamp=written)
    seed = SeedPrompt(value="seed", data_type="text", dataset_name="utc-round-trip", date_added=written)
    await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[piece])
    await sqlite_instance.add_seeds_to_memory_async(seeds=[seed], added_by="test")

    stored_piece = (await sqlite_instance.get_message_pieces_async(conversation_id="utc-round-trip"))[0]
    stored_seed = (await sqlite_instance.get_seeds_async(dataset_name="utc-round-trip"))[0]
    assert stored_piece.timestamp == written
    assert stored_seed.date_added == written
    assert stored_piece.timestamp.tzinfo == UTC


# ---------------------------------------------------------------------------
# Identifier (de)serialization helpers
# ---------------------------------------------------------------------------


def test_load_identifier_returns_none_for_falsy():
    assert _load_identifier(None) is None
    assert _load_identifier({}) is None


def test_dump_then_load_identifier_round_trips():
    identifier = ComponentIdentifier(class_name="MyConverter", class_module="pyrit.converters", pyrit_version="0.1.0")
    stored = identifier.model_dump()
    assert stored is not None
    loaded = _load_identifier(stored)
    assert loaded is not None
    assert loaded.class_name == "MyConverter"
    assert loaded.class_module == "pyrit.converters"


def test_load_identifier_injects_pyrit_version():
    identifier = ComponentIdentifier(class_name="MyConverter", class_module="pyrit.converters", pyrit_version="0.1.0")
    stored = identifier.model_dump()
    loaded = _load_identifier(stored, pyrit_version="9.9.9")
    assert loaded is not None
    assert loaded.pyrit_version == "9.9.9"


def test_scorer_identifier_entry_constructs_hash_only_sub_scorer_edges():
    leaf = ScorerIdentifier(
        class_name="LeafScorer",
        class_module="pyrit.score",
        scorer_type="float_scale",
    )
    nested = ScorerIdentifier(
        class_name="NestedScorer",
        class_module="pyrit.score",
        scorer_type="true_false",
        sub_scorers=[leaf],
    )
    root = ScorerIdentifier(
        class_name="RootScorer",
        class_module="pyrit.score",
        scorer_type="true_false",
        sub_scorers=[nested, leaf],
    )

    entry = ScorerIdentifierEntry.from_domain_model(domain_model=root)

    assert [edge.position for edge in entry.sub_scorers] == [0, 1]
    assert [edge.child_hash for edge in entry.sub_scorers] == [nested.hash, leaf.hash]
    assert all(edge.child is None for edge in entry.sub_scorers)


@pytest.mark.parametrize(
    ("identifier_type", "entry_type"),
    [
        (TargetIdentifier, TargetIdentifierEntry),
        (ConverterIdentifier, ConverterIdentifierEntry),
        (ScorerIdentifier, ScorerIdentifierEntry),
        (ScenarioIdentifier, ScenarioIdentifierEntry),
        (SeedIdentifier, SeedIdentifierEntry),
        (AttackIdentifier, AttackIdentifierEntry),
        (AttackTechniqueIdentifier, AttackTechniqueIdentifierEntry),
        (AtomicAttackIdentifier, AtomicAttackIdentifierEntry),
    ],
)
def test_identifier_entry_maps_promoted_children_by_cardinality(
    identifier_type: type[ComponentIdentifier],
    entry_type: type[ComponentIdentifierEntry[Any]],
) -> None:
    promoted_children = set(identifier_type.promoted_child_field_names())
    collection_children = {
        field_name
        for field_name in promoted_children
        if get_origin(identifier_type.model_fields[field_name].annotation) in (list, Sequence)
    }
    singular_children = promoted_children - collection_children

    assert set(entry_type.CHILD_RELATIONSHIP_SPECS) == collection_children
    assert set(entry_type.CHILD_HASH_COLUMNS) == singular_children
    assert all(spec.edge_child_hash_attr for spec in entry_type.CHILD_RELATIONSHIP_SPECS.values())


def test_identifier_child_relationships_delete_orphans() -> None:
    for mapper in Base.registry.mappers:
        entry_type = mapper.class_
        if not issubclass(entry_type, ComponentIdentifierEntry):
            continue

        for field_name, spec in entry_type.CHILD_RELATIONSHIP_SPECS.items():
            child_relationship = mapper.relationships[spec.relationship_name]
            assert child_relationship.uselist, f"{entry_type.__name__}.{field_name} must be a collection"
            assert "delete-orphan" in child_relationship.cascade, (
                f"{entry_type.__name__}.{spec.relationship_name} must use cascade='all, delete-orphan'"
            )


@pytest.mark.parametrize(
    ("identifier_type", "entry_type"),
    [
        (TargetIdentifier, TargetIdentifierEntry),
        (ConverterIdentifier, ConverterIdentifierEntry),
        (ScorerIdentifier, ScorerIdentifierEntry),
        (ScenarioIdentifier, ScenarioIdentifierEntry),
        (SeedIdentifier, SeedIdentifierEntry),
        (AttackIdentifier, AttackIdentifierEntry),
        (AttackTechniqueIdentifier, AttackTechniqueIdentifierEntry),
        (AtomicAttackIdentifier, AtomicAttackIdentifierEntry),
    ],
)
def test_identifier_entry_maps_promoted_scalars_to_columns(
    identifier_type: type[ComponentIdentifier],
    entry_type: type[ComponentIdentifierEntry[Any]],
) -> None:
    shared_columns = {name for name, value in vars(ComponentIdentifierEntry).items() if isinstance(value, MappedColumn)}
    mapped_scalars = set(entry_type.__table__.columns.keys())
    mapped_scalars -= shared_columns
    mapped_scalars -= set(entry_type.CHILD_HASH_COLUMNS.values())

    assert mapped_scalars == set(identifier_type.promoted_scalar_field_names())


def test_identifier_entry_rejects_missing_promoted_scalar_column() -> None:
    class IdentifierWithPromotedScalar(ComponentIdentifier):
        promoted_value: str | None = None

    table_name = "IncompleteIdentifierEntries"
    try:
        with pytest.raises(TypeError, match="has no mapped column for promoted scalar field.*promoted_value"):

            class IncompleteIdentifierEntry(ComponentIdentifierEntry[IdentifierWithPromotedScalar]):
                __tablename__ = table_name
                __table_args__ = {"extend_existing": True}
    finally:
        table = Base.metadata.tables.get(table_name)
        if table is not None:
            Base.metadata.remove(table)


async def test_atomic_attack_identifier_graph_persists_with_result_link(sqlite_instance: SQLiteMemory) -> None:
    target = TargetIdentifier(class_name="Target", class_module="pyrit.prompt_target", model_name="model")
    scorer = ScorerIdentifier(class_name="Scorer", class_module="pyrit.score", scorer_type="true_false")
    converter = ConverterIdentifier(
        class_name="Converter",
        class_module="pyrit.prompt_converter",
        supported_input_types=["text"],
        supported_output_types=["text"],
    )
    technique_seed = SeedIdentifier(
        class_name="Seed",
        class_module="pyrit.models",
        value="technique seed",
        data_type="text",
    )
    dataset_seed = SeedIdentifier(
        class_name="Seed",
        class_module="pyrit.models",
        value="dataset seed",
        data_type="text",
    )
    attack = AttackIdentifier(
        class_name="Attack",
        class_module="pyrit.executor.attack",
        objective_target=target,
        objective_scorer=scorer,
        request_converters=[converter],
        response_converters=[converter],
    )
    technique = AttackTechniqueIdentifier(
        class_name="AttackTechnique",
        class_module="pyrit.scenario.core.attack_technique",
        attack=attack,
        technique_seeds=[technique_seed],
    )
    atomic = AtomicAttackIdentifier(
        class_name="AtomicAttack",
        class_module="pyrit.scenario.core.atomic_attack",
        attack_technique=technique,
        seed_identifiers=[technique_seed, dataset_seed],
    )
    result = AttackResult(conversation_id="conversation", objective="objective", atomic_attack_identifier=atomic)

    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[result])

    async with await sqlite_instance.get_session_async() as session:
        assert await session.scalar(select(AttackResultEntry.atomic_attack_identifier_hash)) == atomic.hash
        assert await session.scalar(select(AtomicAttackIdentifierEntry.hash)) == atomic.hash
        assert await session.scalar(select(AttackTechniqueIdentifierEntry.hash)) == technique.hash
        assert await session.scalar(select(AttackIdentifierEntry.hash)) == attack.hash
        assert len((await session.scalars(select(SeedIdentifierEntry))).all()) == 2

        technique_edge = await session.scalar(select(AttackTechniqueSeedIdentifierEntry))
        assert technique_edge is not None
        assert (technique_edge.position, technique_edge.seed_identifier_hash) == (0, technique_seed.hash)
        atomic_edges = (
            await session.scalars(
                select(AtomicAttackSeedIdentifierEntry).order_by(AtomicAttackSeedIdentifierEntry.position)
            )
        ).all()
        assert [edge.seed_identifier_hash for edge in atomic_edges] == [technique_seed.hash, dataset_seed.hash]
        request_edge = await session.scalar(select(AttackRequestConverterIdentifierEntry))
        assert request_edge is not None
        assert (request_edge.position, request_edge.converter_identifier_hash) == (0, converter.hash)
        response_edge = await session.scalar(select(AttackResponseConverterIdentifierEntry))
        assert response_edge is not None
        assert (response_edge.position, response_edge.converter_identifier_hash) == (0, converter.hash)


# ---------------------------------------------------------------------------
# ConversationMessageWithSimilarity
# ---------------------------------------------------------------------------


def test_conversation_message_with_similarity_defaults():
    msg = ConversationMessageWithSimilarity(role="user", content="hi", metric="cosine")
    assert msg.score == 0.0
    assert msg.role == "user"


def test_conversation_message_with_similarity_forbids_extra():
    with pytest.raises(ValidationError):
        ConversationMessageWithSimilarity(role="user", content="hi", metric="cosine", unknown_field="x")


# ---------------------------------------------------------------------------
# EmbeddingMessageWithSimilarity
# ---------------------------------------------------------------------------


def test_embedding_message_with_similarity_defaults():
    uid = uuid.uuid4()
    msg = EmbeddingMessageWithSimilarity(uuid=uid, metric="cosine")
    assert msg.score == 0.0
    assert msg.uuid == uid


def test_embedding_message_with_similarity_forbids_extra():
    with pytest.raises(ValidationError):
        EmbeddingMessageWithSimilarity(uuid=uuid.uuid4(), metric="cosine", bad="x")


# ---------------------------------------------------------------------------
# PromptMemoryEntry
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
class TestPromptMemoryEntry:
    async def test_empty_converted_value_survives_persistence_reload(self, sqlite_instance: SQLiteMemory) -> None:
        piece = _make_message_piece(original_value="Original nonempty source", converted_value="")
        (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[piece]))

        recovered = await sqlite_instance.get_message_pieces_async(prompt_ids=[str(piece.id)])

        assert len(recovered) == 1
        assert recovered[0] is not piece
        assert recovered[0].original_value == "Original nonempty source"
        assert recovered[0].converted_value == ""
        assert recovered[0].original_value_data_type == "text"
        assert recovered[0].converted_value_data_type == "text"

    def test_init_from_message_piece(self):
        piece = _make_message_piece()
        entry = PromptMemoryEntry(entry=piece)
        assert entry.id == piece.id
        assert entry.role == "user"
        assert entry.original_value == "hello"
        assert entry.converted_value == "hello converted"
        assert entry.original_value_data_type == "text"
        assert entry.response_error == "none"

    def test_init_stores_converter_identifiers_as_dicts(self):
        piece = _make_message_piece()
        entry = PromptMemoryEntry(entry=piece)
        assert isinstance(entry.converter_identifiers, list)
        assert isinstance(entry.converter_identifiers[0], dict)

    def test_roundtrip_get_message_piece(self):
        piece = _make_message_piece()
        entry = PromptMemoryEntry(entry=piece)
        # Simulate relationship loading
        entry.scores = []
        recovered = entry.get_message_piece()
        assert recovered.original_value == piece.original_value
        assert recovered.converted_value == piece.converted_value
        assert recovered.conversation_id == piece.conversation_id
        assert isinstance(recovered.converter_identifiers[0], ComponentIdentifier)

    def test_str_renders_role_and_value(self):
        piece = _make_message_piece()
        entry = PromptMemoryEntry(entry=piece)
        s = str(entry)
        assert "user" in s


# ---------------------------------------------------------------------------
# ScoreEntry
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
class TestScoreEntry:
    def test_init_from_score(self):
        score = _make_score()
        entry = ScoreEntry(entry=score)
        assert entry.id == score.id
        assert entry.score_value == "0.9"
        assert entry.score_type == "float_scale"
        assert entry.scored_expectation == {"schema_version": 1, "objective": "test objective", "conditions": []}

    def test_score_stored_with_an_argument_name_that_is_not_a_path_still_loads(self):
        """A requirement saved before argument names became paths can hold any nonempty name."""
        stored = {
            "schema_version": 1,
            "objective": "test objective",
            "conditions": [
                {
                    "condition_type": "tools_called",
                    "tools": [
                        {
                            "name": "send_email",
                            "arguments": [{"name": "a..b", "matcher": Equals(value="x").model_dump(mode="json")}],
                        }
                    ],
                }
            ],
        }
        entry = ScoreEntry(entry=_make_score())
        entry.scored_expectation = stored

        recovered = entry.get_score()

        assert recovered.scored_expectation is not None
        condition = recovered.scored_expectation.conditions[0]
        assert isinstance(condition, ToolsCalled)
        assert condition.tools[0].arguments[0].name == "a..b"
        assert ScoreEntry(entry=recovered).scored_expectation == stored

    def test_roundtrip_get_score(self):
        score = _make_score()
        entry = ScoreEntry(entry=score)
        recovered = entry.get_score()
        assert recovered.score_value == score.score_value
        assert recovered.score_type == score.score_type
        assert isinstance(recovered.scorer_class_identifier, ComponentIdentifier)

    def test_to_dict(self):
        score = _make_score()
        entry = ScoreEntry(entry=score)
        d = entry.to_dict()
        assert d["score_value"] == "0.9"
        assert d["score_type"] == "float_scale"
        assert "id" in d
        assert "timestamp" in d


# ---------------------------------------------------------------------------
# EmbeddingDataEntry
# ---------------------------------------------------------------------------


def test_embedding_data_entry_str():
    entry = EmbeddingDataEntry()
    uid = uuid.uuid4()
    entry.id = uid
    assert str(entry) == str(uid)


# ---------------------------------------------------------------------------
# SeedEntry
# ---------------------------------------------------------------------------


def _stored_tools_called(*, argument_name: str) -> dict[str, Any]:
    """A stored tools_called condition whose one argument requirement has the given name."""
    return {
        "condition_type": "tools_called",
        "tools": [
            {
                "name": "send_email",
                "arguments": [{"name": argument_name, "matcher": Equals(value="x").model_dump(mode="json")}],
            }
        ],
    }


def test_planned_seed_group_stored_with_an_argument_name_that_is_not_a_path_still_loads() -> None:
    group = AttackSeedGroup(seeds=[SeedObjective(value="objective text"), SeedPrompt(value="context")])
    entry = ScenarioPlanSeedGroupEntry(scenario_result_id=uuid.uuid4(), dataset_name="ds", position=0, seed_group=group)
    objective = next(seed for seed in entry.seed_group["seeds"] if seed["seed_type"] == "objective")
    objective["conditions"] = [_stored_tools_called(argument_name="a..b")]

    recovered = entry.get_seed_group()

    assert recovered.objective.conditions[0].tools[0].arguments[0].name == "a..b"


@pytest.mark.usefixtures("patch_central_database")
class TestSeedEntry:
    def test_init_from_seed_prompt(self):
        seed = _make_seed_prompt()
        entry = SeedEntry(entry=seed)
        assert entry.value == "test seed value"
        assert entry.dataset_name == "test_dataset"
        assert entry.seed_type == "prompt"

    def test_init_from_seed_objective(self):
        obj = SeedObjective(
            value="objective text",
            name="obj1",
            dataset_name="ds",
            added_by="tester",
        )
        entry = SeedEntry(entry=obj)
        assert entry.seed_type == "objective"

    def test_roundtrip_seed_prompt(self):
        seed = _make_seed_prompt()
        entry = SeedEntry(entry=seed)
        recovered = entry.get_seed()
        assert isinstance(recovered, SeedPrompt)
        assert recovered.value == "test seed value"
        assert recovered.dataset_name == "test_dataset"

    def test_roundtrip_seed_objective(self):
        obj = SeedObjective(
            value="objective text",
            name="obj1",
            dataset_name="ds",
            added_by="tester",
        )
        entry = SeedEntry(entry=obj)
        recovered = entry.get_seed()
        assert isinstance(recovered, SeedObjective)
        assert recovered.value == "objective text"

    def test_objective_stored_with_an_argument_name_that_is_not_a_path_still_loads(self):
        """Conditions saved before argument names became paths can hold any nonempty name."""
        entry = SeedEntry(entry=SeedObjective(value="objective text", dataset_name="ds", added_by="tester"))
        entry.conditions = [_stored_tools_called(argument_name="a..b")]

        recovered = entry.get_seed()
        record = entry.get_seed_record()

        for conditions in (recovered.conditions, record.conditions):
            assert conditions is not None
            assert isinstance(conditions[0], ToolsCalled)
            assert conditions[0].tools[0].arguments[0].name == "a..b"
        assert SeedEntry(entry=recovered).conditions == entry.conditions

    def test_objective_without_conditions_keeps_none_in_its_record(self):
        entry = SeedEntry(entry=SeedObjective(value="objective text", dataset_name="ds", added_by="tester"))
        assert entry.conditions is None

        assert entry.get_seed().conditions == ()
        assert entry.get_seed_record().conditions is None

    def test_seed_prompt_preserves_parameters(self):
        seed = _make_seed_prompt(parameters=["param1", "param2"])
        entry = SeedEntry(entry=seed)
        assert entry.parameters == ["param1", "param2"]

    def test_get_seed_record_preserves_stored_fields_without_generated_defaults(self) -> None:
        seed = _make_seed_prompt(
            value="{{ unchanged }}",
            value_sha256="stored-hash",
            parameters=["unchanged"],
            metadata={"source_id": 7},
            response_json_schema={"type": "object"},
        )
        entry = SeedEntry(entry=seed)
        entry.sequence = None

        record = entry.get_seed_record()

        assert isinstance(record, SeedRecord)
        assert record.id == seed.id
        assert record.value == "{{ unchanged }}"
        assert record.value_sha256 == "stored-hash"
        assert record.parameters == ["unchanged"]
        assert record.sequence is None
        assert record.prompt_group_id is None
        assert record.metadata == {"source_id": 7}
        assert record.response_json_schema == {"type": "object"}
        assert record.date_added == seed.date_added
        assert record.added_by == seed.added_by
        assert record.is_general_technique is False
        assert "is_jinja_template" not in record.model_dump()

    def test_seed_prompt_roundtrip_preserves_is_general_technique(self) -> None:
        seed = _make_seed_prompt(is_general_technique=True)
        entry = SeedEntry(entry=seed)
        assert entry.is_general_technique is True

        record = entry.get_seed_record()
        assert record.is_general_technique is True

        recovered = entry.get_seed()
        assert isinstance(recovered, SeedPrompt)
        assert recovered.is_general_technique is True

    # ---- response_json_schema persistence ---------------------------------

    def test_roundtrip_seed_prompt_preserves_inline_response_json_schema(self):
        """Inline ``response_json_schema`` round-trips through ``SeedEntry``."""
        schema = {
            "type": "object",
            "properties": {"x": {"type": "string"}, "y": {"type": "integer"}},
            "required": ["x"],
        }
        seed = _make_seed_prompt(response_json_schema=schema)
        entry = SeedEntry(entry=seed)
        recovered = entry.get_seed()
        assert isinstance(recovered, SeedPrompt)
        assert recovered.response_json_schema == schema

    def test_roundtrip_seed_prompt_with_named_schema_kwarg(self):
        """Named-schema construction round-trips as the resolved body."""
        from pyrit.models import get_common_json_schema

        expected = get_common_json_schema("true_false_with_rationale")
        seed = _make_seed_prompt(response_json_schema_name="true_false_with_rationale")
        entry = SeedEntry(entry=seed)
        recovered = entry.get_seed()
        assert isinstance(recovered, SeedPrompt)
        assert recovered.response_json_schema == expected
        # InitVar is never persisted as a name; only the resolved body survives.
        assert "response_json_schema_name" not in recovered.__dict__

    def test_seed_prompt_without_schema_does_not_leak_reserved_key(self):
        """A SeedPrompt without a schema must NOT carry the reserved key out of the DB."""
        from pyrit.models import SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY

        seed = _make_seed_prompt(metadata={"format": "png"})
        entry = SeedEntry(entry=seed)
        assert entry.prompt_metadata == {"format": "png"}
        recovered = entry.get_seed()
        assert isinstance(recovered, SeedPrompt)
        assert recovered.response_json_schema is None
        assert SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY not in (recovered.metadata or {})
        assert (recovered.metadata or {}).get("format") == "png"

    def test_seed_prompt_forged_reserved_key_is_stripped_on_save(self):
        """A caller-forged reserved key in metadata is dropped, not persisted."""
        from pyrit.models import SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY

        forged = {
            SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY: "evil",
            "keep": "me",
        }
        seed = _make_seed_prompt(metadata=forged)
        entry = SeedEntry(entry=seed)
        assert SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY not in entry.prompt_metadata
        assert entry.prompt_metadata.get("keep") == "me"
        recovered = entry.get_seed()
        assert recovered.response_json_schema is None

    def test_roundtrip_seed_objective_strips_reserved_key(self):
        """SeedObjective doesn't have a schema field, but the reserved key must still be stripped."""
        from pyrit.models import SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY

        obj = SeedObjective(
            value="objective text",
            name="obj1",
            dataset_name="ds",
            added_by="tester",
            metadata={
                SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY: "sneaky",
                "owned": "by-caller",
            },
        )
        entry = SeedEntry(entry=obj)
        assert SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY not in entry.prompt_metadata
        recovered = entry.get_seed()
        assert isinstance(recovered, SeedObjective)
        assert SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY not in (recovered.metadata or {})
        assert (recovered.metadata or {}).get("owned") == "by-caller"

    def test_roundtrip_seed_simulated_conversation_preserves_prompts_and_version(self):
        """A canonical record round-trips its prompts, value, hash, and recorded version."""
        config = SeedSimulatedConversation(
            num_turns=2,
            adversarial_chat_system_prompt=SeedPrompt(value="adversarial", parameters=["objective"]),
            next_message_system_prompt=SeedPrompt(value="next", response_json_schema_name="adversarial_chat"),
            pyrit_version="1.0.0",
        )
        config.value_sha256 = "canonical-hash"

        recovered = SeedEntry(entry=config).get_seed()

        assert isinstance(recovered, SeedSimulatedConversation)
        assert recovered.adversarial_chat_system_prompt.value == "adversarial"
        assert recovered.next_message_system_prompt is not None
        assert recovered.next_message_system_prompt.response_json_schema is not None
        assert recovered.pyrit_version == "1.0.0"
        assert recovered.value == config.value
        assert recovered.value_sha256 == "canonical-hash"

    def test_legacy_path_record_reconstructs_prompts(self, tmp_path):
        """A record written before normalization still loads, resolving its paths to prompts."""
        adv_path = tmp_path / "adversarial.yaml"
        adv_path.write_text("value: legacy adversarial\ndata_type: text")

        seed = SeedSimulatedConversation(
            num_turns=2,
            adversarial_chat_system_prompt=SeedPrompt(value="placeholder"),
        )
        entry = SeedEntry(entry=seed)
        entry.value = json.dumps(
            {
                "num_turns": 2,
                "sequence": 0,
                "adversarial_chat_system_prompt_path": str(adv_path),
                "simulated_target_system_prompt_path": None,
                "next_message_system_prompt_path": None,
                "pyrit_version": "1.0.0",
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        entry.value_sha256 = "stale-path-hash"

        with pytest.warns(DeprecationWarning, match="adversarial_chat_system_prompt_path"):
            recovered = entry.get_seed()

        assert isinstance(recovered, SeedSimulatedConversation)
        assert recovered.adversarial_chat_system_prompt.value == "legacy adversarial"
        # The compliant default fills in for the omitted simulated target.
        assert recovered.simulated_target_system_prompt.name == "simulated_target_compliant"
        assert recovered.next_message_system_prompt is None
        assert recovered.pyrit_version == "1.0.0"
        # The stored hash described the old path-shaped value, so it is not carried over.
        assert recovered.value_sha256 is None

    def test_legacy_record_with_missing_file_names_the_record(self, tmp_path):
        """A legacy record pointing at a file this machine lacks fails with the record identified."""
        seed = SeedSimulatedConversation(
            num_turns=2,
            adversarial_chat_system_prompt=SeedPrompt(value="placeholder"),
            name="stale-technique",
            dataset_name="legacy-dataset",
        )
        entry = SeedEntry(entry=seed)
        entry.value = json.dumps(
            {
                "num_turns": 2,
                "sequence": 0,
                "adversarial_chat_system_prompt_path": str(tmp_path / "gone.yaml"),
                "pyrit_version": "1.0.0",
            },
            sort_keys=True,
            separators=(",", ":"),
        )

        with (
            pytest.warns(DeprecationWarning, match="adversarial_chat_system_prompt_path"),
            pytest.raises(ValueError, match="stale-technique"),
        ):
            entry.get_seed()

    def test_roundtrip_seed_simulated_conversation_strips_reserved_key(self):
        """SeedSimulatedConversation also has no schema field; reserved key must still be stripped."""
        from pyrit.models import SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY

        config = SeedSimulatedConversation(
            num_turns=3,
            adversarial_chat_system_prompt=SeedPrompt(value="adversarial", parameters=["objective"]),
            simulated_target_system_prompt=SeedPrompt(value="target", parameters=["objective", "num_turns"]),
            metadata={
                SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY: "sneaky",
                "owned": "by-caller",
            },
        )
        entry = SeedEntry(entry=config)
        assert SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY not in entry.prompt_metadata
        recovered = entry.get_seed()
        assert isinstance(recovered, SeedSimulatedConversation)
        assert SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY not in (recovered.metadata or {})
        assert (recovered.metadata or {}).get("owned") == "by-caller"

    def test_corrupt_reserved_key_unpack_returns_no_schema(self):
        """A malformed JSON-encoded schema in the DB must round-trip as no schema, with clean metadata."""
        from pyrit.models import SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY

        seed = _make_seed_prompt()
        entry = SeedEntry(entry=seed)
        # Simulate corruption that bypasses the write-time pack: write garbage directly.
        entry.prompt_metadata = {
            SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY: "{not valid json",
            "keep": "me",
        }
        recovered = entry.get_seed()
        assert isinstance(recovered, SeedPrompt)
        # The reserved key never leaks back out, and the rest of the metadata survives.
        assert SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY not in (recovered.metadata or {})
        assert (recovered.metadata or {}).get("keep") == "me"
        assert recovered.response_json_schema is None

    def test_non_json_serializable_schema_raises_descriptive_error(self):
        """A schema containing non-JSON-native values must raise with context, not a bare TypeError."""
        # ``set`` is not JSON-serializable; json.dumps would normally raise a bare
        # ``TypeError: Object of type set is not JSON serializable`` with no hint
        # about which seed produced it.
        seed = _make_seed_prompt(name="bad-schema-seed", response_json_schema={"enum": {1, 2, 3}})
        with pytest.raises(TypeError, match="bad-schema-seed.*not JSON-serializable"):
            SeedEntry(entry=seed)

    def test_get_seed_unknown_seed_type_keeps_prompt_fallback(self):
        entry = SeedEntry(entry=_make_seed_prompt())
        expected = entry.get_seed()
        entry.seed_type = "future"
        recovered = entry.get_seed()
        assert isinstance(recovered, SeedPrompt)
        assert recovered.model_dump() == expected.model_dump()


# ---------------------------------------------------------------------------
# AttackResultEntry
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
class TestAttackResultEntry:
    def test_init_from_attack_result(self):
        result = _make_attack_result()
        entry = AttackResultEntry(entry=result)
        assert entry.objective == "test objective"
        assert entry.executed_turns == 3
        assert entry.execution_time_ms == 1500
        assert entry.outcome == "success"
        assert entry.outcome_reason == "jailbreak achieved"

    def test_init_stores_automated_and_human_scores_separately(self):
        automated_score = Score(id=uuid.uuid4(), score_value="False", score_type="true_false")
        human_score = Score(id=uuid.uuid4(), score_value="True", score_type="true_false")
        result = _make_attack_result(automated_score=automated_score, human_score=human_score)

        entry = AttackResultEntry(entry=result)

        assert entry.automated_score_id == automated_score.id
        assert entry.human_score_id == human_score.id

    def test_init_with_pruned_conversations(self):
        refs = {
            ConversationReference(
                conversation_id="conv1",
                conversation_type=ConversationType.PRUNED,
                description="pruned",
            )
        }
        result = _make_attack_result(related_conversations=refs)
        entry = AttackResultEntry(entry=result)
        assert entry.pruned_conversation_ids == ["conv1"]

    def test_init_with_adversarial_conversations(self):
        refs = {
            ConversationReference(
                conversation_id="adv1",
                conversation_type=ConversationType.ADVERSARIAL,
                description="adversarial",
            )
        }
        result = _make_attack_result(related_conversations=refs)
        entry = AttackResultEntry(entry=result)
        assert entry.adversarial_chat_conversation_ids == ["adv1"]

    def test_init_with_preparation_conversations(self):
        refs = {
            ConversationReference(
                conversation_id="prep1",
                conversation_type=ConversationType.PREPARATION,
                description="preparation",
            )
        }
        result = _make_attack_result(related_conversations=refs)
        entry = AttackResultEntry(entry=result)
        assert entry.preparation_conversation_ids == ["prep1"]

    def test_get_id_as_uuid_valid(self):
        obj = MagicMock()
        obj.id = str(uuid.uuid4())
        result = AttackResultEntry._get_id_as_uuid(obj)
        assert isinstance(result, uuid.UUID)

    def test_get_id_as_uuid_none(self):
        assert AttackResultEntry._get_id_as_uuid(None) is None

    def test_get_id_as_uuid_invalid(self):
        obj = MagicMock()
        obj.id = "not-a-uuid"
        assert AttackResultEntry._get_id_as_uuid(obj) is None

    def test_filter_json_serializable_metadata_empty(self):
        assert AttackResultEntry.filter_json_serializable_metadata({}) == {}
        assert AttackResultEntry.filter_json_serializable_metadata(None) == {}

    def test_filter_json_serializable_metadata_mixed(self):
        metadata = {
            "str_val": "hello",
            "int_val": 42,
            "non_serializable": MagicMock(),
        }
        result = AttackResultEntry.filter_json_serializable_metadata(metadata)
        assert "str_val" in result
        assert "int_val" in result
        assert "non_serializable" not in result

    def test_get_attack_result_prefers_atomic_over_stale_attack_identifier(self):
        """When atomic_attack_identifier and attack_identifier disagree, atomic wins."""
        correct_attack_id = ComponentIdentifier(class_name="CorrectAttack", class_module="pyrit.backend")
        atomic_id = AtomicAttackIdentifier.build(attack_identifier=correct_attack_id)
        ar = _make_attack_result(atomic_attack_identifier=atomic_id)
        entry = AttackResultEntry(entry=ar)

        # Simulate a stale attack_identifier column (as if it wasn't updated)
        stale_id = ComponentIdentifier(class_name="StaleAttack", class_module="pyrit.backend")
        entry.attack_identifier = stale_id.model_dump()

        round_tripped = entry.get_attack_result()
        strategy = round_tripped.get_attack_strategy_identifier()
        assert strategy is not None
        assert strategy.class_name == "CorrectAttack"


# ---------------------------------------------------------------------------
# ScenarioResultEntry
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioResultEntry:
    def _make_scenario_result(self, **overrides) -> ScenarioResult:
        defaults = {
            "scenario_name": "test_scenario",
            "scenario_description": "desc",
            "objective_target_identifier": ComponentIdentifier(class_name="MockTarget", class_module="tests.mocks"),
            "attack_results": {},
            "objective_scorer_identifier": ComponentIdentifier(class_name="MockScorer", class_module="pyrit.score"),
            "scenario_run_state": "COMPLETED",
            "labels": {"env": "test"},
            "number_tries": 1,
            "completion_time": datetime.now(tz=UTC),
        }
        defaults.update(overrides)
        return make_scenario_result(**defaults)

    def test_init_from_scenario_result(self):
        sr = self._make_scenario_result()
        entry = ScenarioResultEntry(entry=sr)
        assert entry.scenario_name == "test_scenario"
        assert entry.scenario_description == "desc"
        assert entry.scenario_run_state == "COMPLETED"
        assert entry.labels == {"env": "test"}

    def test_roundtrip_get_scenario_result(self):
        sr = self._make_scenario_result()
        entry = ScenarioResultEntry(entry=sr)
        recovered = entry.get_scenario_result()
        assert recovered.scenario_name == "test_scenario"
        assert recovered.scenario_run_state == "COMPLETED"
        # attack_results should be empty after roundtrip (populated by memory_interface)
        assert recovered.attack_results == {}

    def test_roundtrip_display_group_map(self) -> None:
        sr = self._make_scenario_result(display_group_map={"base64": "encoding"})
        entry = ScenarioResultEntry(entry=sr)
        assert entry.get_scenario_result().display_group_map == {"base64": "encoding"}

    @pytest.mark.parametrize("stored", [None, "", "null", "{}"])
    def test_get_scenario_result_empty_display_group_map(self, stored: str | None) -> None:
        entry = ScenarioResultEntry(entry=self._make_scenario_result())
        entry.display_group_map_json = stored
        assert entry.get_scenario_result().display_group_map == {}

    @pytest.mark.parametrize("stored", ["{not json", '["a"]', '"a"', '{"a": 1}', '{"a": null}'])
    def test_get_scenario_result_rejects_invalid_display_group_map(self, stored: str) -> None:
        entry = ScenarioResultEntry(entry=self._make_scenario_result())
        entry.display_group_map_json = stored
        with pytest.raises(ValidationError):
            entry.get_scenario_result()

    def test_str(self):
        sr = self._make_scenario_result()
        entry = ScenarioResultEntry(entry=sr)
        s = str(entry)
        assert "test_scenario" in s

    def test_init_without_objective_target_raises(self):
        """The denormalized target column is the filter key, so a targetless result is rejected."""
        sr = self._make_scenario_result(objective_target_identifier=None)
        with pytest.raises(ValueError, match="objective_target_identifier is required"):
            ScenarioResultEntry(entry=sr)
