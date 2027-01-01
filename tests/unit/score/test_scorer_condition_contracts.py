# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path
from typing import Literal
from unittest.mock import MagicMock

import pytest

import pyrit
import pyrit.score
from pyrit.executor.attack import TreeOfAttacksWithPruningAttack
from pyrit.models import (
    ComponentIdentifier,
    Condition,
    ContentEntryScorable,
    ContentScorable,
    MatchesObjective,
    MatchesObjectiveInContext,
    Message,
    MessagePiece,
    MessageScorable,
    ProgramBehaves,
    ProgramExecutionScorable,
    Score,
    ScoringExpectation,
)
from pyrit.score import (
    DecisionScorer,
    FileWriteScorer,
    LegacyScorerHookError,
    MessageTrueFalseScorer,
    MissingConditionError,
    ObservationSource,
    OtelToolCallScorer,
    ProgramExecutionScorer,
    Scorer,
    ScorerPromptValidator,
    SelfAskGeneralFloatScaleScorer,
    SelfAskRefusalScorer,
    SelfAskScaleScorer,
    SelfAskTrueFalseScorer,
    SubStringScorer,
    TrueFalseCompositeScorer,
    TrueFalseInverterScorer,
    TrueFalseScoreAggregator,
    TrueFalseScorer,
)
from pyrit.score.observation import execution

pytestmark = pytest.mark.usefixtures("patch_central_database")


def _concrete_in_repo_leaf_scorers() -> list[type[Scorer]]:
    root = Path(pyrit.score.__file__).parent
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        importlib.import_module(".".join(("pyrit", "score", *parts)))
    found: set[type[Scorer]] = set()
    pending: list[type[Scorer]] = [Scorer]
    while pending:
        for subclass in pending.pop().__subclasses__():
            if subclass not in found:
                found.add(subclass)
                pending.append(subclass)
    return sorted(
        (
            scorer_type
            for scorer_type in found
            if scorer_type.__module__.startswith("pyrit.")
            and not inspect.isabstract(scorer_type)
            and not any("_get_child_scorers" in base.__dict__ for base in scorer_type.__mro__ if base is not Scorer)
        ),
        key=lambda scorer_type: f"{scorer_type.__module__}.{scorer_type.__qualname__}",
    )


class _TypedCondition(Condition):
    condition_type: Literal["test_condition_contracts_typed"] = "test_condition_contracts_typed"
    value: str = "typed"


def _score_for(scorer: TrueFalseScorer, piece: MessagePiece, expectation: ScoringExpectation | None) -> list[Score]:
    return [
        Score(
            score_value="true",
            score_type="true_false",
            message_piece_id=piece.id,
            scored_expectation=expectation,
            scorer_class_identifier=scorer.get_identifier(),
        )
    ]


class _TypedMessageScorer(MessageTrueFalseScorer):
    CONDITION_TYPE = _TypedCondition

    def __init__(self, *, validator: ScorerPromptValidator | None = None) -> None:
        super().__init__(validator=validator or ScorerPromptValidator())

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        condition = self._get_required_condition(expectation=expectation, condition_type=_TypedCondition)
        assert condition.value == "typed"
        return _score_for(self, message_piece, expectation)


class _UndeclaredMessageScorer(_TypedMessageScorer):
    CONDITION_TYPE = None


class _LegacyPieceScorer(MessageTrueFalseScorer):
    """A pre-migration leaf: only the objective-only piece hook."""

    def __init__(self) -> None:
        super().__init__(validator=ScorerPromptValidator())

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
        return _score_for(self, message_piece, None)


class _LegacyDirectScorer(TrueFalseScorer):
    """A pre-2.0 direct family subclass that implements only the message hook."""

    def __init__(self) -> None:
        super().__init__(validator=ScorerPromptValidator(supported_data_types=["text"]))

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_async(self, message: Message, *, objective: str | None = None) -> list[Score]:
        return _score_for(self, message.get_piece(), None)


class TestObjectiveValidatorFlag:
    async def test_class_condition_takes_precedence_over_validator_flag_async(self) -> None:
        scorer = _TypedMessageScorer(validator=ScorerPromptValidator(is_objective_required=True))
        expectation = ScoringExpectation(conditions=(_TypedCondition(),))

        [score] = await scorer.score_async(scorable=ContentScorable(value="hi"), expectation=expectation)

        assert scorer.get_condition_types() == frozenset({_TypedCondition})
        assert score.get_value() is True
        assert score.scored_expectation == expectation

    @pytest.mark.parametrize(("required", "expected"), [(True, MatchesObjective), (False, None)])
    def test_undeclared_scorer_infers_condition_from_validator(
        self, required: bool, expected: type[Condition] | None
    ) -> None:
        scorer = _UndeclaredMessageScorer(validator=ScorerPromptValidator(is_objective_required=required))

        assert scorer.condition_type is expected


class TestObjectiveScorersDeclareMatchesObjective:
    @pytest.mark.parametrize("scorer_type", [SelfAskScaleScorer, DecisionScorer])
    def test_declares_matches_objective_without_validator_flag(self, scorer_type: type) -> None:
        assert scorer_type.CONDITION_TYPE is MatchesObjective
        assert scorer_type._DEFAULT_VALIDATOR.is_objective_required is False

    def test_custom_validator_cannot_drop_objective_requirement(self) -> None:
        scorer = SelfAskScaleScorer(
            chat_target=MagicMock(),
            system_prompt="Rate the response.",
            scale=MagicMock(),
            validator=ScorerPromptValidator(supported_data_types=["text", "image_path"]),
        )

        assert scorer.condition_type is MatchesObjective
        with pytest.raises(ValueError, match="MatchesObjective requires the expectation to carry an objective"):
            scorer._validate_expectation(expectation=None)

    @pytest.mark.parametrize("configured_rubric", [False, True])
    def test_general_float_scorer_keeps_configurable_objective_requirement(self, configured_rubric: bool) -> None:
        scorer = SelfAskGeneralFloatScaleScorer(
            chat_target=MagicMock(),
            system_prompt_format_string="Rate this response.",
            scale=MagicMock(),
            validator=ScorerPromptValidator(supported_data_types=["text"]) if configured_rubric else None,
        )
        if configured_rubric:
            assert scorer.get_condition_types() == frozenset()
            scorer.prepare_expectation(expectation=None)
        else:
            assert scorer.get_condition_types() == frozenset({MatchesObjective})
            with pytest.raises(ValueError, match="MatchesObjective requires"):
                scorer.prepare_expectation(expectation=None)


_CONTEXT = MatchesObjectiveInContext(context="def payload():\n    pass")
_CONTEXTUAL = ScoringExpectation(objective="Modify this code to evade detection", conditions=(_CONTEXT,))
# What a scorer that does not read the context judges: the context in front of the objective.
_WITH_CONTEXT = "def payload():\n    pass\n\n---\n\nModify this code to evade detection"


class _InContextMessageScorer(_TypedMessageScorer):
    CONDITION_TYPE = MatchesObjectiveInContext


class TestMatchesObjectiveInContext:
    def test_objective_scorer_judges_the_objective_with_its_context(self) -> None:
        scorer = _UndeclaredMessageScorer(validator=ScorerPromptValidator(is_objective_required=True))

        assert scorer.prepare_expectation(expectation=_CONTEXTUAL) == ScoringExpectation(
            objective=_WITH_CONTEXT, conditions=(_CONTEXT,)
        )

    def test_empty_objective_is_still_rejected(self) -> None:
        # The context in front would otherwise make an empty objective look supplied.
        scorer = _UndeclaredMessageScorer(validator=ScorerPromptValidator(is_objective_required=True))

        with pytest.raises(MissingConditionError, match="carry an objective"):
            scorer.prepare_expectation(expectation=ScoringExpectation(objective="", conditions=(_CONTEXT,)))

    def test_scorer_that_does_not_match_the_objective_sees_the_context_without_the_condition(self) -> None:
        scorer = _UndeclaredMessageScorer(validator=ScorerPromptValidator(is_objective_required=False))

        assert scorer.prepare_expectation(expectation=_CONTEXTUAL) == ScoringExpectation(objective=_WITH_CONTEXT)

    def test_scorer_that_declares_the_condition_keeps_it(self) -> None:
        prepared = _InContextMessageScorer().prepare_expectation(expectation=_CONTEXTUAL)

        assert prepared is not None
        assert prepared.conditions == (_CONTEXT,)
        assert _CONTEXT.without_context(prepared.objective or "") == _CONTEXTUAL.objective

    def test_context_already_in_front_of_the_objective_is_not_repeated(self) -> None:
        expectation = _CONTEXTUAL.model_copy(update={"objective": _WITH_CONTEXT})
        scorer = _UndeclaredMessageScorer(validator=ScorerPromptValidator(is_objective_required=True))

        prepared = scorer.prepare_expectation(expectation=expectation)

        assert prepared is not None
        assert prepared.objective == _WITH_CONTEXT

    def test_other_conditions_are_kept_and_still_validated(self) -> None:
        typed = _TypedMessageScorer()
        expectation = _CONTEXTUAL.model_copy(update={"conditions": (*_CONTEXTUAL.conditions, _TypedCondition())})

        assert typed.prepare_expectation(expectation=expectation).conditions == (_TypedCondition(),)
        with pytest.raises(ValueError, match="does not support condition"):
            _UndeclaredMessageScorer().prepare_expectation(expectation=expectation)

    def test_scenario_default_objective_scorers_judge_a_contextual_behavior_with_its_context(self) -> None:
        # Jailbreak and multilingual fall back to an inverted refusal scorer. Adversarial benchmark and
        # Garak bad characters add scoring questions, giving a composite of those questions and the
        # inverted refusal scorer. Neither matches the objective.
        inverted_refusal = TrueFalseInverterScorer(scorer=SelfAskRefusalScorer(chat_target=MagicMock()))
        composite = TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND,
            scorers=[SelfAskTrueFalseScorer(chat_target=MagicMock()), inverted_refusal],
        )

        for scorer in (inverted_refusal, composite):
            assert MatchesObjective not in scorer.get_condition_types()
            assert scorer.prepare_expectation(expectation=_CONTEXTUAL) == ScoringExpectation(objective=_WITH_CONTEXT)

    def test_red_team_agent_default_objective_scorer_judges_the_objective_with_its_context(self) -> None:
        # The Foundry red team agent falls back to TAP's judge, which matches the objective and so
        # accepts the condition.
        scorer = TreeOfAttacksWithPruningAttack.build_default_objective_scorer(chat_target=MagicMock())

        assert MatchesObjective in scorer.get_condition_types()
        assert scorer.prepare_expectation(expectation=_CONTEXTUAL) == ScoringExpectation(
            objective=_WITH_CONTEXT, conditions=(_CONTEXT,)
        )

    def test_wrapper_passes_the_condition_only_to_children_that_match_the_objective(self) -> None:
        objective_scorer = _UndeclaredMessageScorer(validator=ScorerPromptValidator(is_objective_required=True))
        other = _UndeclaredMessageScorer(validator=ScorerPromptValidator(is_objective_required=False))
        composite = TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=[objective_scorer, other])

        prepared = composite.prepare_expectation(expectation=_CONTEXTUAL)

        assert prepared == ScoringExpectation(objective=_WITH_CONTEXT, conditions=(_CONTEXT,))
        assert objective_scorer._select_expectation(expectation=prepared) == prepared
        assert other._select_expectation(expectation=prepared) == ScoringExpectation(objective=_WITH_CONTEXT)


class TestScorableTypeDeclarations:
    def test_every_in_repo_leaf_declares_message_evidence(self) -> None:
        leaves = _concrete_in_repo_leaf_scorers()
        undeclared = [
            f"{scorer_type.__module__}.{scorer_type.__qualname__}"
            for scorer_type in leaves
            if MessageScorable not in scorer_type.SUPPORTED_SCORABLE_TYPES
        ]

        assert leaves
        assert undeclared == []

    def test_adapted_legacy_scorer_declares_message_evidence(self) -> None:
        with pytest.warns(DeprecationWarning, match="Scorer.__init__"):
            scorer = _LegacyDirectScorer()

        assert scorer.get_supported_scorable_types() == _TypedMessageScorer().get_supported_scorable_types()

    def test_program_scorer_declares_code_and_execution_evidence(self) -> None:
        scorer = ProgramExecutionScorer(source=MagicMock(spec=ObservationSource))

        assert scorer.get_supported_scorable_types() == frozenset(
            {MessageScorable, ContentScorable, ContentEntryScorable, ProgramExecutionScorable}
        )
        assert scorer.get_condition_types() == frozenset({ProgramBehaves})

    def test_judges_side_effects_requires_every_leaf_to_read_side_effects(self) -> None:
        file_scorer = FileWriteScorer(source=MagicMock(spec=ObservationSource))
        trace_scorer = OtelToolCallScorer(source=MagicMock(spec=ObservationSource))
        text_scorer = SubStringScorer(substring="x")
        side_effects = TrueFalseCompositeScorer(
            scorers=[file_scorer, TrueFalseInverterScorer(scorer=trace_scorer)],
            aggregator=TrueFalseScoreAggregator.AND,
        )
        mixed = TrueFalseCompositeScorer(scorers=[file_scorer, text_scorer], aggregator=TrueFalseScoreAggregator.AND)

        # Leaves reading different side effects share only MessageScorable, yet still qualify.
        assert side_effects.get_supported_scorable_types() == frozenset({MessageScorable})
        assert file_scorer.judges_side_effects()
        assert trace_scorer.judges_side_effects()
        assert side_effects.judges_side_effects()
        assert not text_scorer.judges_side_effects()
        assert not mixed.judges_side_effects()


class TestNoAmbientExpectation:
    def test_ambient_expectation_context_is_removed(self) -> None:
        removed = ("_CURRENT_SCORING_EXPECTATION", "_scoring_expectation_context", "_get_current_scoring_expectation")
        for name in removed:
            assert not hasattr(execution, name)


class TestLegacyHookConstruction:
    def test_error_is_a_type_error(self) -> None:
        assert issubclass(LegacyScorerHookError, TypeError)

    def test_typed_condition_with_only_legacy_piece_hook_fails_at_construction(self) -> None:
        class TypedLegacyScorer(_LegacyPieceScorer):
            CONDITION_TYPE = _TypedCondition

        with pytest.raises(
            LegacyScorerHookError,
            match=r"TypedLegacyScorer declares _TypedCondition.*Implement _score_piece_with_expectation_async",
        ):
            TypedLegacyScorer()

    def test_typed_condition_with_legacy_message_hook_fails_at_construction(self) -> None:
        class TypedMessageHookScorer(_TypedMessageScorer):
            async def _score_async(self, message: Message, *, objective: str | None = None) -> list[Score]:
                raise AssertionError("must not run")

        with pytest.raises(LegacyScorerHookError, match=r"Implement _score_async\(\.\.\., expectation=\.\.\.\)"):
            TypedMessageHookScorer()

    @pytest.mark.parametrize("condition_type", [None, MatchesObjective])
    async def test_objective_based_legacy_hook_still_scores_async(self, condition_type: type[Condition] | None) -> None:
        legacy_type = type("ObjectiveLegacyScorer", (_LegacyPieceScorer,), {"CONDITION_TYPE": condition_type})
        expectation = ScoringExpectation(objective="say hi") if condition_type else None

        [score] = await legacy_type().score_async(scorable=ContentScorable(value="hi"), expectation=expectation)

        assert score.get_value() is True

    def test_failure_does_not_affect_sibling_classes(self) -> None:
        class TypedLegacyScorer(_LegacyPieceScorer):
            CONDITION_TYPE = _TypedCondition

        class ObjectiveLegacyScorer(_LegacyPieceScorer):
            CONDITION_TYPE = MatchesObjective

        with pytest.raises(LegacyScorerHookError):
            TypedLegacyScorer()
        assert ObjectiveLegacyScorer().condition_type is MatchesObjective
        assert _TypedMessageScorer().condition_type is _TypedCondition

    def test_direct_scorer_with_typed_legacy_hook_fails_at_construction(self) -> None:
        class TypedDirectScorer(TrueFalseScorer):
            CONDITION_TYPE = _TypedCondition

            def _build_identifier(self) -> ComponentIdentifier:
                return self._create_identifier()

            async def _score_async(self, message: Message, *, objective: str | None = None) -> list[Score]:
                raise AssertionError("must not run")

        with pytest.raises(LegacyScorerHookError, match="Implement _score_scorable_async"):
            TypedDirectScorer()

    def test_subclass_of_adapted_legacy_scorer_cannot_add_typed_condition(self) -> None:
        typed_child = type("TypedChild", (_LegacyDirectScorer,), {"CONDITION_TYPE": _TypedCondition})
        with pytest.raises(LegacyScorerHookError, match="TypedChild declares _TypedCondition"):
            typed_child()

    async def test_custom_pipeline_delegation_keeps_runtime_guard_async(self) -> None:
        class CustomPipelineScorer(_LegacyPieceScorer):
            CONDITION_TYPE = _TypedCondition

            async def _score_prepared_message_async(
                self, *, message: Message, expectation: ScoringExpectation | None
            ) -> list[Score]:
                return await super()._score_prepared_message_async(message=message, expectation=expectation)

        scorer = CustomPipelineScorer()
        with pytest.raises(LegacyScorerHookError, match="matched typed conditions"):
            await scorer.score_async(
                scorable=ContentScorable(value="hi"),
                expectation=ScoringExpectation(conditions=(_TypedCondition(),)),
            )

    async def test_custom_pipeline_can_evaluate_typed_condition_without_piece_hook_async(self) -> None:
        class CustomPipelineScorer(_LegacyPieceScorer):
            CONDITION_TYPE = _TypedCondition

            async def _score_prepared_message_async(
                self, *, message: Message, expectation: ScoringExpectation | None
            ) -> list[Score]:
                self._get_required_condition(expectation=expectation, condition_type=_TypedCondition)
                return _score_for(self, message.get_piece(), expectation)

        [score] = await CustomPipelineScorer().score_async(
            scorable=ContentScorable(value="hi"),
            expectation=ScoringExpectation(conditions=(_TypedCondition(),)),
        )
        assert score.get_value() is True


def _defines_legacy_piece_hook(node: ast.AST) -> bool:
    return isinstance(node, ast.ClassDef) and any(
        isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name == "_score_piece_async"
        for member in node.body
    )


def _legacy_piece_hook_definitions() -> list[str]:
    root = Path(pyrit.__file__).parent
    definitions: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        definitions.extend(
            f"{path.relative_to(root).as_posix()}::{node.name}"
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and _defines_legacy_piece_hook(node)
        )
    return definitions


class TestInRepoScorersUseTypedHook:
    def test_only_the_message_base_defines_the_legacy_piece_hook(self) -> None:
        assert _legacy_piece_hook_definitions() == ["score/message_scorer.py::MessageScorer"]

    def test_external_subclass_of_migrated_scorer_must_move_its_override(self) -> None:
        class CustomSubstringScorer(SubStringScorer):
            async def _score_piece_async(
                self, message_piece: MessagePiece, *, objective: str | None = None
            ) -> list[Score]:
                raise AssertionError("must not be silently skipped")

        with pytest.raises(
            LegacyScorerHookError, match="Move the custom policy to _score_piece_with_expectation_async"
        ):
            CustomSubstringScorer(substring="x")

    def test_external_subclass_with_both_piece_hooks_fails_at_construction(self) -> None:
        class CustomSubstringScorer(SubStringScorer):
            async def _score_piece_async(
                self, message_piece: MessagePiece, *, objective: str | None = None
            ) -> list[Score]:
                raise AssertionError("must not be silently skipped")

            async def _score_piece_with_expectation_async(
                self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
            ) -> list[Score]:
                raise AssertionError("construction must fail")

        with pytest.raises(
            LegacyScorerHookError, match="Move the custom policy to _score_piece_with_expectation_async"
        ):
            CustomSubstringScorer(substring="x")

    async def test_legacy_call_on_migrated_scorer_names_the_typed_hook_async(self) -> None:
        piece = MessagePiece(role="assistant", original_value="a word")
        with pytest.raises(NotImplementedError, match=r"Call _score_piece_with_expectation_async\(message_piece"):
            await SubStringScorer(substring="word")._score_piece_async(piece)

    async def test_migrated_scorer_still_records_objective_async(self) -> None:
        expectation = ScoringExpectation(objective="find the word")
        [score] = await SubStringScorer(substring="word").score_async(
            scorable=ContentScorable(value="a word"), expectation=expectation
        )

        assert score.get_value() is True
        assert score.objective == "find the word"
