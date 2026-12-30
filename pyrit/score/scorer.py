# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import abc
import logging
import uuid
from abc import abstractmethod
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, TypeAlias, TypeVar, cast, final, get_args, overload

from pyrit.common import print_deprecation_message
from pyrit.common.task_utils import gather_with_cleanup_async
from pyrit.exceptions import PyritException, execution_context, get_execution_context
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    MEDIA_PATH_DATA_TYPES,
    ComponentIdentifier,
    Condition,
    ContentScorable,
    FloatFeedback,
    Identifiable,
    MatchesObjective,
    MatchesObjectiveInContext,
    Message,
    MessageScorable,
    Observation,
    Scorable,
    ScorableUnion,
    Score,
    ScorerCapabilities,
    ScorerCapabilityName,
    ScorerEvaluationIdentifier,
    ScorerIdentifier,
    ScoreStatus,
    ScoreType,
    ScoringExpectation,
)
from pyrit.prompt_target import CHAT_TARGET_REQUIREMENTS, CapabilityName, TargetRequirements
from pyrit.prompt_target.batch_helper import batch_task_async
from pyrit.score.expectation_errors import (
    AmbiguousConditionError,
    MissingConditionError,
    UnsupportedConditionError,
)
from pyrit.score.observation.execution import (
    NonReplayableObservationError,
    _collect_scores,
    _ObservationEvidence,
    _ObservationEvidenceResolver,
    _scoring_collection,
    _scoring_message_context,
    _scoring_scorable_context,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from pyrit.exceptions import ComponentRole
    from pyrit.models import ChatMessageRole
    from pyrit.prompt_target import PromptTarget
    from pyrit.score.scorer_evaluation.eval_dataset_files import ScorerEvalDatasetFiles
    from pyrit.score.scorer_evaluation.metrics_type import RegistryUpdateBehavior
    from pyrit.score.scorer_evaluation.scorer_metrics import ScorerMetrics
    from pyrit.score.scorer_prompt_validator import ScorerPromptValidator

ScoringValueSource: TypeAlias = Literal["converted", "original"]
_VALID_SCORING_VALUE_SOURCES: tuple[str, ...] = cast("tuple[str, ...]", get_args(ScoringValueSource))

logger = logging.getLogger(__name__)

#: Release in which the message-shaped ``score_async`` parameters are removed.
LEGACY_SCORE_ASYNC_REMOVED_IN = "2.0.0"
SnapshotParticipation: TypeAlias = dict[str, "SnapshotParticipation | None"]
ConditionT = TypeVar("ConditionT", bound=Condition)


def _read_snapshot_participation(score: Score) -> SnapshotParticipation | None:
    """
    Read the same-input child participation tree stored on a wrapper result.

    Returns:
        The validated child tree, or ``None`` when it is absent or invalid.
    """
    raw: Any = score._snapshot_participation
    return cast("SnapshotParticipation", raw) if _is_snapshot_participation(raw) else None


def _keeps_float_feedback(score: Score) -> bool:
    """
    Report whether a stored result meets the float feedback promise.

    Returns:
        bool: True for undetermined or non-true/false results, and for complete ones with a usable value.
    """
    if score.score_type != "true_false" or score.is_undetermined:
        return True
    return FloatFeedback.read(score) is not None


def _is_snapshot_participation(value: Any) -> bool:
    """
    Validate persisted participation metadata before using it to skip a freshness check.

    Returns:
        Whether the value is a valid participation tree.
    """
    return isinstance(value, dict) and all(
        isinstance(index, str)
        and index.isascii()
        and index.isdecimal()
        and (index == "0" or not index.startswith("0"))
        and (child is None or _is_snapshot_participation(child))
        for index, child in value.items()
    )


def _participates_in_snapshot(
    *,
    score: Score,
    child_index: int,
    participation_by_score: dict[str, SnapshotParticipation | None],
) -> bool:
    """Return whether a child participated, conservatively including unknown legacy branches."""
    participation = participation_by_score.get(str(score.id))
    return participation is None or str(child_index) in participation


def _child_snapshot_participation(
    *,
    score: Score,
    child_index: int,
    participation_by_score: dict[str, SnapshotParticipation | None],
) -> SnapshotParticipation | None:
    """Return the nested participation tree for one child, if known."""
    participation = participation_by_score.get(str(score.id))
    return participation.get(str(child_index)) if participation is not None else None


def _validated_snapshot_participation(
    *,
    score: Score,
    child_count: int,
    participation_by_score: dict[str, SnapshotParticipation | None],
) -> SnapshotParticipation | None:
    """
    Treat incomplete or out-of-range participation data as unknown.

    Returns:
        The validated participation tree, or ``None`` when the tree is unknown.
    """
    participation = participation_by_score.get(str(score.id))
    if participation is None or not participation:
        return None
    valid_indices = {str(index) for index in range(child_count)}
    if any(index not in valid_indices for index in participation):
        return None
    return participation


def _set_snapshot_participation(*, score: Score, child_scores: dict[int, Score]) -> None:
    """Attach the exact same-input child branches that contributed to a wrapper score."""
    score._snapshot_participation = {
        str(index): _read_snapshot_participation(child) for index, child in sorted(child_scores.items())
    }


class LegacyScorerHookError(TypeError):
    """
    A scorer's protected hook cannot receive the typed criterion the scorer declares.

    Legacy hooks receive only the objective. They keep working for objective-based and
    constructor-configured scoring until 2.0, but a scorer that declares a typed condition
    must implement an expectation-aware hook so the criterion reaches the code that matches it.
    """


class _SelfContainedJudgeTargetRequirements(TargetRequirements):
    def validate(self, *, target: PromptTarget) -> None:
        requirements = CHAT_TARGET_REQUIREMENTS
        if not target.capabilities.supports_editable_history:
            requirements = replace(
                requirements,
                required=requirements.required - {CapabilityName.EDITABLE_HISTORY},
                native_required=requirements.native_required | {CapabilityName.SYSTEM_PROMPT},
            )
        requirements.validate(target=target)


async def _legacy_score_scorable_async(
    self: Scorer,
    *,
    scorable: Scorable,
    expectation: ScoringExpectation | None,
) -> list[Score]:
    """
    Route a scorable to a pre-2.0 subclass that only implements ``_score_async``.

    Returns:
        list[Score]: The scores the legacy scorer body produced.
    """
    from pyrit.score.message_scorable_resolver import MessageScorableResolver

    print_deprecation_message(
        old_item=f"{type(self).__name__}._score_async on a scorer without a MessageScorer base",
        new_item="pyrit.score.MessageScorer (or MessageTrueFalseScorer / MessageFloatScaleScorer) as the base class",
        removed_in=LEGACY_SCORE_ASYNC_REMOVED_IN,
    )
    self._validate_legacy_hook_expectation(
        expectation=expectation, replacement="a MessageScorer expectation-aware hook"
    )
    resolver = getattr(self, "_message_resolver", None) or MessageScorableResolver()
    message = await resolver.resolve_async(scorable=scorable, memory=self._memory)
    legacy_score_async = self._score_async  # type: ignore[ty:missing-attribute]
    with _scoring_message_context(message):
        # The legacy hook contract returns list[Score]; the call is Any because the hook is read dynamically.
        scores: list[Score] = cast(
            "list[Score]",
            await legacy_score_async(
                message,
                objective=expectation.objective if expectation else None,
            ),
        )
    return scores


def _reject_typed_legacy_condition(cls: type[Scorer]) -> None:
    """
    Reject a typed condition on a scorer whose only hooks receive the objective.

    Raises:
        LegacyScorerHookError: If the class declares a condition other than ``MatchesObjective``.
    """
    condition_type = cls.CONDITION_TYPE
    if condition_type is not None and condition_type is not MatchesObjective:
        raise LegacyScorerHookError(
            f"{cls.__name__} declares {condition_type.__name__}, which the legacy objective-only "
            "hooks cannot receive. Implement _score_scorable_async, or derive from MessageScorer and "
            "implement _score_piece_with_expectation_async. Legacy hooks support objective-based "
            "scoring only, until 2.0."
        )


def _adapt_legacy_message_scorer(cls: type) -> None:
    """
    Give a pre-2.0 direct ``Scorer`` subclass an implementation of the scorable contract.

    Subclasses of ``MessageScorer`` already inherit one, so they are left alone. A class that
    predates the split implements ``_score_async`` or only ``_score_piece_async`` instead, and
    would otherwise fail to instantiate because ``_score_scorable_async`` is abstract.
    ``ABCMeta`` recomputes ``__abstractmethods__`` after ``__init_subclass__``, so assigning
    here is enough. The adapted scorer reads message evidence, so it also declares the message
    scorable types unless it declares its own.
    """
    for base in cls.__mro__:
        if base is Scorer:
            break
        if "_score_scorable_async" in base.__dict__:
            return

    def defines(name: str) -> bool:
        return any(name in base.__dict__ for base in cls.__mro__)

    if not defines("_score_async") and not defines("_score_piece_async"):
        return

    from pyrit.score.message_scorer import MessageScorer

    if not defines("_score_async"):
        # A leaf that only fans in at the piece level used to inherit the message pipeline
        # from its family base. That pipeline now lives on the message-capable family,
        # so lend the matching family implementation here.
        from pyrit.score.float_scale.float_scale_scorer import FloatScaleScorer, MessageFloatScaleScorer
        from pyrit.score.true_false.true_false_scorer import MessageTrueFalseScorer, TrueFalseScorer

        if issubclass(cls, TrueFalseScorer):
            score_async = MessageTrueFalseScorer._score_async
        elif issubclass(cls, FloatScaleScorer):
            score_async = MessageFloatScaleScorer._score_async
        else:
            score_async = MessageScorer._score_async

        cls._score_async = score_async  # type: ignore[ty:invalid-assignment, ty:missing-attribute]
        if not defines("_score_piece_with_expectation_async"):
            cls._score_piece_with_expectation_async = MessageScorer._score_piece_with_expectation_async  # type: ignore[ty:invalid-assignment, ty:missing-attribute]
        if not defines("_get_supported_pieces"):
            cls._get_supported_pieces = MessageScorer._get_supported_pieces  # type: ignore[ty:invalid-assignment, ty:missing-attribute]

    if not cls.SUPPORTED_SCORABLE_TYPES:  # type: ignore[ty:missing-attribute]
        cls.SUPPORTED_SCORABLE_TYPES = MessageScorer.SUPPORTED_SCORABLE_TYPES  # type: ignore[ty:missing-attribute]
    cls._score_scorable_async = _legacy_score_scorable_async  # type: ignore[ty:invalid-assignment, ty:missing-attribute]


class Scorer(Identifiable, abc.ABC):
    """
    Abstract base class for scorers.

    Subclasses must use the keyword-only constructor shape
    (``def __init__(self, *, ...)``); the contract is enforced at class
    definition time via ``enforce_keyword_only_init``. See
    ``.github/instructions/scorers.instructions.md`` for the full contract.
    """

    # Evaluation configuration - maps input dataset files to a result file.
    # Specifies glob patterns for datasets and a result file name.
    evaluation_file_mapping: ScorerEvalDatasetFiles | None = None

    #: Capability requirements placed on the scorer's chat target (if any).
    #: Concrete target-backed scorers validate these through their target collaborator.
    TARGET_REQUIREMENTS: ClassVar[TargetRequirements] = TargetRequirements()

    #: The single required criterion for a leaf, or None for constructor-configured scoring.
    #: Wrappers expose their children instead of declaring their own criterion.
    CONDITION_TYPE: ClassVar[type[Condition] | None] = None
    #: Every criterion an instance may require, depending on its configuration, for a leaf without
    #: ``CONDITION_TYPE`` whose ``_get_condition_type`` decides per instance. An instance requires at
    #: most one of them. It describes the class without building it.
    CONFIGURABLE_CONDITION_TYPES: ClassVar[tuple[type[Condition], ...]] = ()
    SUPPORTED_SCORABLE_TYPES: ClassVar[tuple[type[Scorable], ...]] = ()
    #: The result family every instance of the class returns: ``TRUE_FALSE`` or ``FLOAT_SCALE``.
    #: Float feedback is promised only through ``_preserves_float_scale_value``, which scoring enforces.
    CAPABILITIES: ClassVar[frozenset[ScorerCapabilityName]] = frozenset()

    _identifier: ComponentIdentifier | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Enforce keyword-only constructors and singular leaf condition declarations.

        See ``.github/instructions/scorers.instructions.md`` for the contract.

        Raises:
            TypeError: If a subclass declares invalid or independently derived condition capabilities,
                or a ``CAPABILITIES`` set other than its result family.
        """
        super().__init_subclass__(**kwargs)
        # Local import to avoid a circular dependency at package init time.
        from pyrit.common import enforce_keyword_only_init

        enforce_keyword_only_init(cls, base_name="Scorer")
        if any(
            name in cls.__dict__
            for name in ("MATCHED_CONDITIONS", "REQUIRED_CONDITIONS", "matched_conditions", "required_conditions")
        ):
            raise TypeError(f"{cls.__name__} must declare one CONDITION_TYPE, not condition sets.")
        if any(name in cls.__dict__ for name in ("condition_type", "get_condition_types")):
            raise TypeError(f"{cls.__name__} cannot override derived condition capabilities.")
        cls._check_condition_type(cls.CONDITION_TYPE)
        if cls.CONDITION_TYPE is not None and any(
            "_get_child_scorers" in base.__dict__ for base in cls.__mro__ if base is not Scorer
        ):
            raise TypeError(f"{cls.__name__} wraps scorers and cannot declare its own CONDITION_TYPE.")
        cls._check_result_family()
        _adapt_legacy_message_scorer(cls)

    @classmethod
    def _check_result_family(cls) -> None:
        """
        Require ``CAPABILITIES`` to name at most one result family, keeping any family a base declares.

        Raises:
            TypeError: If it names another guarantee, combines both families, or drops an inherited family.
        """
        families = frozenset({ScorerCapabilityName.TRUE_FALSE, ScorerCapabilityName.FLOAT_SCALE})
        declared = frozenset(cls.CAPABILITIES)
        if declared - families:
            raise TypeError(
                f"{cls.__name__}.CAPABILITIES may name only its result family. Override "
                "_preserves_float_scale_value to promise float feedback, so scoring enforces the promise."
            )
        inherited = families & frozenset().union(*[getattr(base, "CAPABILITIES", ()) for base in cls.__mro__[1:]])
        if len(declared | inherited) > 1:
            raise TypeError(f"{cls.__name__} cannot return both true/false and float-scale results.")
        if not inherited <= declared:
            raise TypeError(f"{cls.__name__}.CAPABILITIES must keep the result family its base declares.")

    def __init__(
        self,
        *,
        chat_target: PromptTarget | None = None,
        validator: ScorerPromptValidator | None = None,
    ) -> None:
        """
        Initialize the Scorer.

        Args:
            chat_target (PromptTarget | None): Deprecated validation-only compatibility parameter,
                removed in 1.4.0. Does not store a target or create a judge.
            validator (ScorerPromptValidator | None): Deprecated. Message validation moved to
                ``MessageScorer``; a value passed here is kept so pre-2.0 subclasses keep working.

        Raises:
            LegacyScorerHookError: If a pre-2.0 subclass declares a typed condition that its
                objective-only hooks cannot receive.
        """
        if type(self)._score_scorable_async is _legacy_score_scorable_async:
            _reject_typed_legacy_condition(type(self))
        if validator is not None:
            print_deprecation_message(
                old_item="Scorer.__init__(validator=...)",
                new_item="MessageScorer.__init__(validator=...)",
                removed_in=LEGACY_SCORE_ASYNC_REMOVED_IN,
            )
            if getattr(self, "_validator", None) is None:
                self._validator = validator
        if chat_target is not None:
            print_deprecation_message(
                old_item="Scorer.__init__(chat_target=...)",
                new_item="TargetJudge(target=..., requirements=...)",
                removed_in="1.4.0",
            )
            type(self).TARGET_REQUIREMENTS.validate(target=chat_target)

    @property
    @final
    def condition_type(self) -> type[Condition] | None:
        """
        The leaf's required condition type, or None for a wrapper or configured criterion.

        Raises:
            TypeError: If a wrapper declares its own condition type.
        """
        condition_type = self._get_condition_type()
        self._check_condition_type(condition_type)
        if condition_type is not None and self._get_child_scorers():
            raise TypeError(f"{type(self).__name__} wraps scorers and cannot declare its own condition type.")
        return condition_type

    def _get_condition_type(self) -> type[Condition] | None:
        """Return the leaf declaration, or its instance-specific equivalent."""
        return self.CONDITION_TYPE

    @staticmethod
    def _check_condition_type(value: object) -> None:
        """
        Enforce a singular, concrete declaration.

        Raises:
            TypeError: If the declaration is not one specific Condition type or None.
        """
        if value is not None and (
            not isinstance(value, type) or not issubclass(value, Condition) or value is Condition
        ):
            raise TypeError("CONDITION_TYPE must be one specific Condition subclass or None.")

    @final
    def get_condition_types(self) -> frozenset[type[Condition]]:
        """
        Derive condition coverage from the scorer tree, not a separate declaration.

        Returns:
            frozenset[type[Condition]]: The union of the leaves' condition types.
        """
        condition_type = self.condition_type
        children = self._get_child_scorers()
        if children:
            return frozenset(condition_type for child in children for condition_type in child.get_condition_types())
        return frozenset({condition_type}) if condition_type is not None else frozenset[type[Condition]]()

    def get_supported_scorable_types(self) -> frozenset[type[Scorable]]:
        """
        Describe accepted evidence references without scoring or acquiring evidence.

        A leaf declares its supported types. A wrapper without its own evidence adapter
        accepts the types shared by all children. An undeclared custom leaf reports none.

        Returns:
            The declared evidence types, or the common types of wrapped scorers.
        """
        if self.SUPPORTED_SCORABLE_TYPES:
            return frozenset(self.SUPPORTED_SCORABLE_TYPES)
        children = self._get_child_scorers()
        if not children:
            return frozenset[type[Scorable]]()
        return (
            children[0]
            .get_supported_scorable_types()
            .intersection(*(child.get_supported_scorable_types() for child in children[1:]))
        )

    def _get_supported_data_types(self) -> frozenset[str]:
        """
        Describe the message data types this scorer reads, without scoring anything.

        A scorer with a validator reads what its validator accepts. A wrapper without one hands
        the same evidence to its children, so it reads the types they all accept. A leaf without
        a validator declares no data types.

        Returns:
            frozenset[str]: The declared data types, or the common types of wrapped scorers.
        """
        validator = getattr(self, "_validator", None)
        if validator is not None:
            return frozenset[str](validator._supported_data_types)
        children = self._get_child_scorers()
        if not children:
            return frozenset[str]()
        return (
            children[0]
            ._get_supported_data_types()
            .intersection(*(child._get_supported_data_types() for child in children[1:]))
        )

    def judges_side_effects(self) -> bool:
        """
        Check whether every leaf judges what the target did rather than what it said.

        A leaf judges side effects when it accepts evidence that records them (e.g. a written
        file or a tool trace); handed a message, it uses it only as an anchor for that evidence.
        Such scorers can judge a target that never replies. A composite qualifies only when all
        of its leaves do, though they may read different kinds of side effects.

        Returns:
            bool: True when every leaf judges side-effect evidence.
        """
        children = self._get_child_scorers()
        if self.SUPPORTED_SCORABLE_TYPES or not children:
            return any(scorable_type.RECORDS_SIDE_EFFECTS for scorable_type in self.get_supported_scorable_types())
        return all(child.judges_side_effects() for child in children)

    def _get_child_scorers(self) -> tuple[Scorer, ...]:
        """Return the wrapped scorers, or an empty tuple for a leaf."""
        return ()

    def _get_required_condition(
        self, *, expectation: ScoringExpectation | None, condition_type: type[ConditionT]
    ) -> ConditionT:
        """
        Retrieve exactly one condition of the requested type.

        Returns:
            ConditionT: The criterion used by this leaf.

        Raises:
            TypeError: If the expectation is invalid or the requested type is not this leaf's criterion.
            MissingConditionError: If the condition is missing.
            AmbiguousConditionError: If the condition is duplicated.
        """
        ScoringExpectation.validate_type(expectation)
        if condition_type is not self.condition_type:
            raise TypeError(f"{type(self).__name__} can only retrieve its declared condition type.")
        matches = [
            condition
            for condition in (expectation.conditions if expectation else ())
            if isinstance(condition, condition_type)
        ]
        if not matches:
            raise MissingConditionError(
                f"{type(self).__name__} requires one {condition_type.__name__} condition. "
                f"Supply it in ScoringExpectation.conditions; objective text alone does not supply this criterion.",
                scorer_name=type(self).__name__,
                condition_names=(condition_type.__name__,),
            )
        if len(matches) > 1:
            raise AmbiguousConditionError(
                f"{type(self).__name__} received {len(matches)} {condition_type.__name__} conditions. "
                "A leaf scorer requires exactly one condition of its declared type."
            )
        return matches[0]

    def _validate_legacy_hook_expectation(self, *, expectation: ScoringExpectation | None, replacement: str) -> None:
        """
        Reject criteria a legacy hook claims to match but cannot receive.

        Raises:
            LegacyScorerHookError: If the hook cannot receive a matched non-objective condition.
        """
        if expectation is not None and any(
            not isinstance(condition, MatchesObjective) for condition in expectation.conditions
        ):
            raise LegacyScorerHookError(
                f"{type(self).__name__} must accept and forward expectation for its matched typed conditions. "
                f"Implement {replacement}."
            )

    def get_chat_target(self) -> PromptTarget | None:
        """
        Return the chat target used by this scorer, or None if it doesn't use one.

        Subclasses that wrap other scorers (e.g. inverters, composites) should
        override to delegate to their inner scorer(s). Batch scoring and evaluation
        use this target to validate rate-limit settings.

        Returns:
            PromptTarget | None: The chat target, or None if not applicable.
        """
        # Only scorers that hold a target define _prompt_target; absence means no target.
        return cast("PromptTarget | None", getattr(self, "_prompt_target", None))

    def get_chat_targets(self) -> list[PromptTarget]:
        """
        Return every chat target this scorer and the scorers it wraps use.

        Unlike ``get_chat_target``, which a wrapper answers with one inner target, this includes every scorer in
        the tree, so callers such as health checks can reach each target scoring will call.

        Returns:
            list[PromptTarget]: The distinct chat targets, in the order the scorers are wrapped.
        """
        own_target = self.get_chat_target()
        targets = [own_target] if own_target is not None else []
        for child in self._get_child_scorers():
            targets.extend(child.get_chat_targets())
        return list({id(target): target for target in targets}.values())

    def with_scorer_block_policy(self, *, raise_if_scorer_blocks: bool) -> Self:
        """
        Return a scorer whose LLM-backed leaves use the given blocked-response policy.

        Scorers that never call an LLM cannot express the policy and return themselves.
        Subclasses that wrap other scorers (e.g. inverters, composites) should override to
        delegate, mirroring ``get_chat_target``, because the leaf that calls the LLM is the
        one that has to decide whether a blocked scoring response raises or yields an
        undetermined score.

        Implementations return ``self`` when nothing changes so shared instances are not
        copied needlessly, and otherwise return an independent scorer; callers may hold a
        registry singleton that must not be mutated.

        Args:
            raise_if_scorer_blocks (bool): The policy to apply to LLM-backed leaves.

        Returns:
            Scorer: ``self`` when already compliant, otherwise a scorer carrying the policy.
        """
        return self

    @property
    def value_source(self) -> ScoringValueSource:
        """
        Piece representation evaluated by this scorer.

        Returns:
            ScoringValueSource: ``"converted"`` by default unless overridden.
        """
        return "converted"

    def with_value_source(self, *, value_source: ScoringValueSource) -> Self:
        """
        Return a scorer configured to evaluate ``converted`` or ``original`` piece values.

        Args:
            value_source (ScoringValueSource): Which representation of a message piece to score.

        Returns:
            Self: ``self`` when unchanged or non-message-based, otherwise a shallow copy with the policy.

        Raises:
            ValueError: If ``value_source`` is not ``"converted"`` or ``"original"``.
        """
        if value_source not in _VALID_SCORING_VALUE_SOURCES:
            raise ValueError(f"Invalid value_source {value_source!r}. Expected one of {_VALID_SCORING_VALUE_SOURCES}.")
        return self

    def get_identifier(self) -> ComponentIdentifier:
        """
        Get the scorer's identifier with eval_hash always attached.

        Overrides the base ``Identifiable.get_identifier()`` so that
        ``to_dict()`` always emits the ``eval_hash`` key.

        Returns:
            ComponentIdentifier: The identity with ``eval_hash`` set.
        """
        identifier = super().get_identifier()
        identifier = identifier.with_eval_hash(ScorerEvaluationIdentifier(identifier).eval_hash)
        self._identifier = identifier
        return identifier

    @property
    def scorer_type(self) -> ScoreType:
        """
        The scorer type, from the result family the scorer declares.

        Returns:
            ScoreType: "true_false" for scorers declaring ``TRUE_FALSE``,
                      "float_scale" for scorers declaring ``FLOAT_SCALE``,
                      "unknown" for other scorers.
        """
        if ScorerCapabilityName.TRUE_FALSE in self.CAPABILITIES:
            return "true_false"
        if ScorerCapabilityName.FLOAT_SCALE in self.CAPABILITIES:
            return "float_scale"
        return "unknown"

    @property
    def capabilities(self) -> ScorerCapabilities:
        """
        Describe what this configured scorer accepts and guarantees, without scoring.

        The view is derived from the scorer's existing contracts (supported evidence types,
        condition coverage, declared ``CAPABILITIES``) plus ``_preserves_float_scale_value``,
        so it is never a second declaration that can drift. Building it constructs nothing
        and calls no model.

        Returns:
            ScorerCapabilities: The derived capability view.
        """
        supported = set(self.CAPABILITIES)
        if self._preserves_float_scale_value():
            supported.add(ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE)
        return ScorerCapabilities(
            scorable_types=self.get_supported_scorable_types(),
            condition_types=self.get_condition_types(),
            supported=frozenset(supported),
        )

    def _validate_float_feedback(self, *, scores: Sequence[Score]) -> None:
        """
        Hold this scorer to its float feedback promise, when it makes one.

        Args:
            scores (Sequence[Score]): Results this scorer is about to return.

        Raises:
            InvalidFloatFeedbackError: If a complete true/false result lacks a finite value in ``[0, 1]``.
        """
        if not self._preserves_float_scale_value():
            return
        for score in scores:
            if score.score_type == "true_false" and not score.is_undetermined:
                FloatFeedback.require(score)

    def _preserves_float_scale_value(self) -> bool:
        """
        Report whether every complete, applicable true/false result keeps its float value.

        The default promises nothing. A scorer that guarantees a finite ``[0, 1]`` value for
        the same criterion on each such result overrides this, so attacks that rank by
        float feedback can require it.

        Returns:
            bool: Whether the output guarantee holds for this configured scorer.
        """
        return False

    @property
    def _memory(self) -> MemoryInterface:
        return CentralMemory.get_memory_instance()

    def _create_identifier(
        self,
        *,
        params: dict[str, Any] | None = None,
        score_aggregator: str | None = None,
        prompt_target: ComponentIdentifier | None = None,
        sub_scorers: list[ComponentIdentifier] | None = None,
        children: dict[str, ComponentIdentifier] | None = None,
        require_refuses_condition: bool | None = None,
    ) -> ComponentIdentifier:
        """
        Construct the scorer identifier.

        Builds a ``ScorerIdentifier`` with the base scorer ``scorer_type`` and
        the scorer's promoted params/child slots. The promoted fields are exposed
        as explicit named parameters (mirroring ``ScorerIdentifier``'s fields) so
        they cannot drift into untyped ``params`` / ``children`` dicts.

        Subclasses should call this method in their _build_identifier() implementation
        to set the identifier with their specific parameters.

        Args:
            params (dict[str, Any] | None): Additional behavioral parameters from
                the subclass (e.g., system_prompt_template, threshold). Merged into
                the base params.
            score_aggregator (str | None): Name of the aggregator function that
                combines sub-scores, promoted to ``ScorerIdentifier.score_aggregator``.
            prompt_target (ComponentIdentifier | None): The target an LLM-backed
                scorer calls, promoted to ``ScorerIdentifier.prompt_target``.
            sub_scorers (list[ComponentIdentifier] | None): Nested scorers a
                composite wraps, promoted to ``ScorerIdentifier.sub_scorers``.
            children (dict[str, ComponentIdentifier] | None): Additional component
                dependencies not covered by the promoted child slots.
            require_refuses_condition (bool | None): Whether a refusal scorer judges only objectives
                that declare ``Refuses``, promoted to ``ScorerIdentifier.require_refuses_condition``.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        merged_params = dict(params) if params is not None else None
        configured_value_source = getattr(self, "_value_source", "converted")
        if configured_value_source != "converted":
            merged_params = dict(merged_params or {})
            merged_params.setdefault("value_source", configured_value_source)

        return ScorerIdentifier.of(
            self,
            params=merged_params,
            scorer_type=self.scorer_type,
            score_aggregator=score_aggregator,
            prompt_target=prompt_target,
            sub_scorers=sub_scorers,
            children=children,
            require_refuses_condition=require_refuses_condition,
        )

    async def score_async(
        self,
        *,
        scorable: Scorable,
        expectation: ScoringExpectation | None = None,
    ) -> list[Score]:
        """
        Score a scorable against an expectation, persist the results, and return them.

        Every supplied condition must be supported by this scorer tree.

        Args:
            scorable (Scorable): What to look at.
            expectation (ScoringExpectation | None): What to look for. Defaults to None.

        Returns:
            list[Score]: Zero or more persisted scores. An empty list means that this scorer
                does not apply to the evidence. A non-empty list contains completed or
                undetermined verdicts.

        Raises:
            TypeError: If this scorer does not support this kind of scorable.
            ValueError: If conditions are unsupported, missing, or duplicated.
            PyritException: If scoring raises a PyRIT exception (re-raised with enhanced context).
            LegacyScorerHookError: If a legacy hook cannot receive the typed criteria.
            RuntimeError: If scoring raises a non-PyRIT exception (wrapped with scorer context).
        """
        expectation = self.prepare_expectation(expectation=expectation)
        with _scoring_collection() as collector:
            try:
                with _scoring_scorable_context(scorable):
                    scores = await self._score_scorable_async(scorable=scorable, expectation=expectation)
            except PyritException as e:
                e.message = f"Error in scorer {self.__class__.__name__}: {e.message}"
                e.args = (f"Status Code: {e.status_code}, Message: {e.message}",)
                raise
            except LegacyScorerHookError:
                raise
            except Exception as e:
                raise RuntimeError(f"Error in scorer {self.__class__.__name__}: {str(e)}") from e

            self._stamp_scored_expectation(scores=scores, expectation=expectation)
            observations = collector.referenced_by(scores=[*scores, *collector.intermediate_scores])
            return await self._validate_and_persist_scores_async(
                scores=scores,
                observations=observations,
                intermediate_scores=collector.intermediate_scores,
            )

    @staticmethod
    def _stamp_scored_expectation(*, scores: list[Score], expectation: ScoringExpectation | None) -> None:
        """
        Record on each score the expectation it was judged against.

        The scorer, not the score, knows the expectation it used, so it stamps the finished
        scores before they persist. ``objective`` is the derived view, so it is refreshed to
        match. A ``None`` expectation leaves the scores unchanged.

        Args:
            scores (list[Score]): The scores to stamp.
            expectation (ScoringExpectation | None): The expectation the scorer used.
        """
        if expectation is None:
            return
        for score in scores:
            object.__setattr__(score, "scored_expectation", expectation)
            object.__setattr__(score, "objective", expectation.objective)

    @staticmethod
    async def score_with_scorers_async(
        *,
        scorable: Scorable,
        scorers: Sequence[Scorer],
        expectation: ScoringExpectation | None = None,
        scorer_roles: Sequence[ComponentRole] | None = None,
    ) -> list[list[Score]]:
        """
        Score evidence concurrently with independently persisted scoring roots.

        Each root receives the original scorable and complete expectation through its public
        ``score_async`` method. Each root is validated independently before any scorer runs.
        This does not apply message-specific evidence policies.
        If a root fails or is cancelled, unfinished roots are cancelled and drained before
        the error propagates. Scores persisted by already-completed roots are retained.

        Args:
            scorable (Scorable): The evidence each scorer acquires.
            scorers (Sequence[Scorer]): The ordered scoring roots.
            expectation (ScoringExpectation | None): The complete scoring question. Defaults to None.
            scorer_roles (Sequence[ComponentRole] | None): One execution role per scorer, in
                input order. Omission preserves the caller's execution context.

        Returns:
            list[list[Score]]: One score list per root, in input order, including empty lists.

        Raises:
            TypeError: If the expectation is not a ``ScoringExpectation``.
            ValueError: If conditions are unmatched, ambiguous, or missing required criteria,
                or the role count differs from the scorer count.
        """
        roots = tuple(scorers)
        roles = tuple(scorer_roles) if scorer_roles is not None else (None,) * len(roots)
        if len(roles) != len(roots):
            raise ValueError("scorer_roles must have one entry per scorer.")
        Scorer.validate_expectation_for_scorers(scorers=roots, expectation=expectation)
        return await gather_with_cleanup_async(
            Scorer._score_with_context_async(
                scorer=scorer, scorable=scorable, expectation=expectation, component_role=role
            )
            for scorer, role in zip(roots, roles, strict=True)
        )

    @staticmethod
    async def _score_with_context_async(
        *,
        scorer: Scorer,
        scorable: Scorable,
        expectation: ScoringExpectation | None,
        component_role: ComponentRole | None,
    ) -> list[Score]:
        """
        Call a scoring root with an optional role and its own component identifier.

        Returns:
            list[Score]: The root's persisted scores.
        """
        if component_role is None:
            return await scorer.score_async(scorable=scorable, expectation=expectation)
        parent = get_execution_context()
        with execution_context(
            component_role=component_role,
            component_identifier=scorer.get_identifier(),
            attack_strategy_name=parent.attack_strategy_name if parent else None,
            attack_identifier=parent.attack_identifier if parent else None,
            objective_target_conversation_id=parent.objective_target_conversation_id if parent else None,
            objective=parent.objective if parent else None,
        ):
            return await scorer.score_async(scorable=scorable, expectation=expectation)

    @staticmethod
    def validate_expectation_for_scorers(
        *,
        scorers: Sequence[Scorer],
        expectation: ScoringExpectation | None,
    ) -> None:
        """
        Validate the complete expectation independently against each scoring root.

        Args:
            scorers (Sequence[Scorer]): The independent scoring roots.
            expectation (ScoringExpectation | None): The complete scoring question.

        Raises:
            TypeError: If the expectation is not a ``ScoringExpectation``.
            ValueError: If conditions are unmatched, ambiguous, or missing required criteria.
        """
        ScoringExpectation.validate_type(expectation)
        if not scorers and expectation is not None and expectation.conditions:
            raise ValueError("No scorer is configured to evaluate the supplied conditions.")
        for scorer in scorers:
            scorer.prepare_expectation(expectation=expectation)

    def prepare_expectation(self, *, expectation: ScoringExpectation | None) -> ScoringExpectation | None:
        """
        Resolve objective-only input and validate the complete scorer tree.

        Returns:
            ScoringExpectation | None: The effective input used for judgment and attribution.
        """
        expectation = self._normalize_expectation(expectation=expectation)
        self._validate_expectation(expectation=expectation)
        return expectation

    def _normalize_expectation(self, *, expectation: ScoringExpectation | None) -> ScoringExpectation | None:
        """
        Supply the objective criterion only for an original condition-free input.

        A ``MatchesObjectiveInContext`` condition puts its context in front of the objective, so a
        scorer that only reads the objective still judges it with its context. A scorer that does
        not cover the condition then scores the input without it.

        Returns:
            ScoringExpectation | None: The input with its objective default resolved.
        """
        ScoringExpectation.validate_type(expectation)
        if expectation is None:
            return None
        condition_types = self.get_condition_types()
        if not expectation.conditions and MatchesObjective in condition_types:
            return expectation.model_copy(update={"conditions": (MatchesObjective(),)})
        in_context = next(
            (condition for condition in expectation.conditions if isinstance(condition, MatchesObjectiveInContext)),
            None,
        )
        if in_context is None or expectation.objective is None:
            return expectation
        behavior = in_context.without_context(expectation.objective)
        # A blank behavior is left without its context, even one already in front of it, so the checks that
        # require an objective still reject it.
        if not behavior.strip():
            return expectation.model_copy(update={"objective": behavior})
        supported = tuple(condition_types)
        conditions = tuple(
            condition
            for condition in expectation.conditions
            if condition is not in_context or isinstance(condition, supported)
        )
        return expectation.model_copy(update={"objective": in_context.with_context(behavior), "conditions": conditions})

    @overload
    def _select_expectation(self, *, expectation: ScoringExpectation) -> ScoringExpectation: ...

    @overload
    def _select_expectation(self, *, expectation: None) -> None: ...

    def _select_expectation(self, *, expectation: ScoringExpectation | None) -> ScoringExpectation | None:
        """
        Select this child's conditions without changing shared context or applying defaults.

        Returns:
            ScoringExpectation | None: The supported subset, preserving the input's context.
        """
        if expectation is None:
            return None
        supported = tuple(self.get_condition_types())
        conditions = tuple(condition for condition in expectation.conditions if isinstance(condition, supported))
        return (
            expectation
            if conditions == expectation.conditions
            else expectation.model_copy(update={"conditions": conditions})
        )

    def _get_child_expectations(
        self, *, expectation: ScoringExpectation | None
    ) -> tuple[tuple[Scorer, ScoringExpectation | None], ...]:
        """
        Prepare child inputs for recursive validation, including wrapper-specific context.

        Returns:
            tuple: Each child and its effective expectation.
        """
        return tuple((child, child._select_expectation(expectation=expectation)) for child in self._get_child_scorers())

    def select_expectation(self, *, expectation: ScoringExpectation | None) -> ScoringExpectation | None:
        """
        Select the part of an input that this scorer tree reads, without validation.

        Callers that decide which scorers apply to an input use this subset. The result
        can omit criteria that this tree requires.

        Returns:
            ScoringExpectation | None: The supported conditions and the shared context.
        """
        return self._select_expectation(expectation=self._normalize_expectation(expectation=expectation))

    def _validate_expectation(
        self,
        *,
        expectation: ScoringExpectation | None,
    ) -> None:
        """
        Validate coverage and every required child against its supported subset.

        Args:
            expectation (ScoringExpectation | None): The expectation to validate.

        Raises:
            TypeError: If the expectation is not a ``ScoringExpectation``.
            UnsupportedConditionError: If a condition is unsupported.
            ValueError: If a required condition is absent, or more than one condition of the
                same supported type is present.
        """
        ScoringExpectation.validate_type(expectation)
        condition_type = self.condition_type
        if condition_type is not None:
            self._get_required_condition(expectation=expectation, condition_type=condition_type)
        supported = tuple(self.get_condition_types())
        unmatched = [
            condition
            for condition in (expectation.conditions if expectation is not None else ())
            if not isinstance(condition, supported)
        ]
        if unmatched:
            unmatched_names = tuple(sorted({type(condition).__name__ for condition in unmatched}))
            raise UnsupportedConditionError(
                f"{type(self).__name__} does not support condition(s): {', '.join(unmatched_names)}.",
                scorer_name=type(self).__name__,
                condition_names=unmatched_names,
            )
        for child, selected in self._get_child_expectations(expectation=expectation):
            child._validate_expectation(expectation=selected)

    async def _validate_and_persist_scores_async(
        self,
        *,
        scores: list[Score],
        observations: Sequence[Observation] = (),
        intermediate_scores: Sequence[Score] = (),
    ) -> list[Score]:
        """
        Validate and persist non-empty scorer output.

        Returns:
            list[Score]: The original scores.

        Raises:
            ValueError: If a wrapper reuses an intermediate result ID.
            InvalidFloatFeedbackError: If this scorer promises float feedback and a result lacks it.
        """
        if not scores:
            return []

        self.validate_return_scores(scores=scores)
        self._validate_float_feedback(scores=scores)
        intermediate_ids = {str(score.id) for score in intermediate_scores}
        if any(str(score.id) in intermediate_ids for score in scores):
            raise ValueError("A wrapper must create a new result instead of reusing an intermediate score ID.")
        requires_file_copy = any(
            isinstance(score.scorable, ContentScorable) and score.scorable.data_type in MEDIA_PATH_DATA_TYPES
            for score in [*scores, *intermediate_scores]
        )
        if requires_file_copy:
            await self._memory.add_scores_to_memory_async(
                scores=scores, observations=observations, intermediate_scores=intermediate_scores
            )
        else:
            await self._memory.add_scores_to_memory_async(
                scores=scores, observations=observations, intermediate_scores=intermediate_scores
            )
        return scores

    async def _score_nested_async(
        self,
        *,
        scorable: Scorable,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        """
        Score a scorable as a child in a scorer tree.

        The parent supplies only this child's supported conditions. The root scorer
        owns persistence, so this path collects validated output without committing it.

        Args:
            scorable (Scorable): What to look at.
            expectation (ScoringExpectation | None): What to look for.

        Returns:
            list[Score]: The validated child scores.

        Raises:
            InvalidFloatFeedbackError: If this scorer promises float feedback and a result lacks it.
        """
        self._validate_expectation(expectation=expectation)
        with _scoring_scorable_context(scorable):
            scores = await self._score_scorable_async(scorable=scorable, expectation=expectation)
        self._stamp_scored_expectation(scores=scores, expectation=expectation)
        if scores:
            self.validate_return_scores(scores=scores)
            self._validate_float_feedback(scores=scores)
            _collect_scores(scores)
        return scores

    def _create_wrapper_score(self, score: Score) -> Score:
        """
        Copy a child's judgment into a new wrapper-owned result without changing the child.

        Returns:
            Score: An independent result with a new ID, timestamp, and scorer identity.
        """
        return score.model_copy(
            deep=True,
            update={
                "id": uuid.uuid4(),
                "timestamp": datetime.now(UTC),
                "scorer_class_identifier": self.get_identifier(),
            },
        )

    async def score_observation_async(
        self,
        *,
        observation: Observation,
        expectation: ScoringExpectation | None = None,
    ) -> list[Score]:
        """
        Judge managed evidence again without calling its original source.

        Target-backed judgment observations require the original expectation.
        To evaluate stored attack evidence against a new expectation, use
        ``score_async`` with that evidence's scorable. This can call the scoring
        target again, but does not rerun the attack.

        Args:
            observation (Observation): The stored evidence to judge.
            expectation (ScoringExpectation | None): What to look for. Defaults to None.

        Returns:
            list[Score]: Newly persisted scores linked to the existing observation.

        Raises:
            NonReplayableObservationError: If this scorer or payload cannot replay.
        """
        expectation = self.prepare_expectation(expectation=expectation)
        stored_observations = await self._memory.get_observations_async(observation_ids=[observation.id])
        if not stored_observations:
            raise NonReplayableObservationError(f"Observation {observation.id} is not stored in memory.")
        stored_observation = stored_observations[0]
        if stored_observation != observation:
            raise NonReplayableObservationError(
                f"Observation {observation.id} does not match its canonical stored evidence."
            )
        evidence = await self._resolve_observation_evidence_async(observation=observation)
        scores = self._score_observation(
            observation=observation,
            evidence=evidence,
            expectation=expectation,
        )
        for score in scores:
            score.scorable = observation.scorable
            if observation.id not in score.observation_ids:
                score.observation_ids.append(observation.id)
        self._stamp_scored_expectation(scores=scores, expectation=expectation)
        return await self._validate_and_persist_scores_async(scores=scores)

    async def find_matching_scores_async(
        self,
        *,
        scores: Sequence[Score],
        scorable: Scorable,
        expectation: ScoringExpectation | None = None,
    ) -> list[Score]:
        """
        Match stored scores, acquiring current evidence when the scorer requires a snapshot.

        Returns:
            Matching scores in newest-first order, including undetermined results.
        """
        prepared = self.prepare_expectation(expectation=expectation)
        candidates = self.find_matching_scores(scores=scores, scorable=scorable, expectation=prepared)
        if self._preserves_float_scale_value():
            # A stored result without the promised value cannot stand in for a fresh one.
            candidates = [score for score in candidates if _keeps_float_feedback(score)]
        if not candidates:
            return []
        return await self._filter_matching_scores_by_snapshot_async(
            scores=candidates,
            scorable=scorable,
            expectation=prepared,
            used_observation_ids={str(score.id): set() for score in candidates},
            participation_by_score={str(score.id): _read_snapshot_participation(score) for score in candidates},
        )

    async def _filter_matching_scores_by_snapshot_async(
        self,
        *,
        scores: Sequence[Score],
        scorable: Scorable,
        expectation: ScoringExpectation | None,
        used_observation_ids: dict[str, set[str]],
        participation_by_score: dict[str, SnapshotParticipation | None],
    ) -> list[Score]:
        """
        Filter identity matches whose required evidence snapshots are no longer current.

        Leaf scorers without snapshot-dependent children keep the root identity match.
        Same-input wrappers can recurse into their children while retaining the root scores.

        Returns:
            list[Score]: The candidates whose required snapshots remain current.
        """
        return list(scores)

    async def _filter_matching_scores_by_children_async(
        self,
        *,
        scores: Sequence[Score],
        scorable: Scorable,
        expectation: ScoringExpectation | None,
        used_observation_ids: dict[str, set[str]],
        participation_by_score: dict[str, SnapshotParticipation | None],
    ) -> list[Score]:
        """
        Apply each same-input child's freshness contract to the root identity matches.

        Child observations are consumed per root score so one linked snapshot cannot stand
        in for multiple participating conversation-scoring branches.

        Returns:
            list[Score]: The candidates whose same-input children remain current.
        """
        candidates: list[Score] = list(scores)
        child_expectations = self._get_child_expectations(expectation=expectation)
        normalized_participation_by_score = {
            str(score.id): _validated_snapshot_participation(
                score=score,
                child_count=len(child_expectations),
                participation_by_score=participation_by_score,
            )
            for score in scores
        }
        participation_by_score = normalized_participation_by_score
        for child_index, (child, child_expectation) in enumerate(child_expectations):
            participating_scores = [
                score
                for score in candidates
                if _participates_in_snapshot(
                    score=score,
                    child_index=child_index,
                    participation_by_score=participation_by_score,
                )
            ]
            if not participating_scores:
                continue
            child_participation = {
                str(score.id): _child_snapshot_participation(
                    score=score,
                    child_index=child_index,
                    participation_by_score=participation_by_score,
                )
                for score in participating_scores
            }
            fresh_scores = await child._filter_matching_scores_by_snapshot_async(
                scores=participating_scores,
                scorable=scorable,
                expectation=child_expectation,
                used_observation_ids=used_observation_ids,
                participation_by_score=child_participation,
            )
            fresh_ids = {str(score.id) for score in fresh_scores}
            participating_ids = {str(score.id) for score in participating_scores}
            candidates = [
                score for score in candidates if str(score.id) not in participating_ids or str(score.id) in fresh_ids
            ]
            if not candidates:
                return []
        return candidates

    def find_matching_scores(
        self,
        *,
        scores: Sequence[Score],
        scorable: Scorable,
        expectation: ScoringExpectation | None = None,
    ) -> list[Score]:
        """
        Select stored results that this scorer configuration produced for the same evidence and input.

        A result matches when it records this scorer's identity, names the same evidence as
        ``scorable``, and was judged against the expectation that ``score_async`` prepares from
        ``expectation``. Undetermined results also match. The scorer owns this identity and
        expectation rule; the caller decides whether a match replaces a new evaluation and how
        it is recorded.

        Args:
            scores (Sequence[Score]): Candidate results, such as the stored scores for the evidence.
            scorable (Scorable): The evidence that a new evaluation would read.
            expectation (ScoringExpectation | None): The input that a new evaluation would receive.
                Defaults to None.

        Returns:
            list[Score]: The matching results, newest first.

        Raises:
            TypeError: If ``expectation`` is not a ``ScoringExpectation``.
            ValueError: If this scorer cannot evaluate ``expectation``.
        """
        prepared = self.prepare_expectation(expectation=expectation)
        identifier_hash = self.get_identifier().hash
        matches = [
            score
            for score in scores
            if score.scorer_class_identifier is not None
            and score.scorer_class_identifier.hash == identifier_hash
            and score.scored_expectation == prepared
            and scorable.names_same_evidence(score.scorable)
        ]
        return sorted(matches, key=lambda score: (score.timestamp, str(score.id)), reverse=True)

    async def _resolve_observation_evidence_async(self, *, observation: Observation) -> _ObservationEvidence:
        """
        Resolve the stored evidence required to replay a canonical observation.

        Returns:
            _ObservationEvidence: Validated evidence for the scorer's pure replay step.
        """
        return await _ObservationEvidenceResolver(memory=self._memory).resolve_async(observation=observation)

    def _score_observation(
        self,
        *,
        observation: Observation,
        evidence: _ObservationEvidence,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        """
        Judge resolved evidence without I/O.

        Raises:
            NonReplayableObservationError: Always, unless a scorer implements replay.
        """
        raise NonReplayableObservationError(f"{type(self).__name__} does not implement observation replay.")

    def _build_undetermined_score(
        self,
        *,
        rationale: str,
        description: str | None = None,
        message_piece_id: uuid.UUID | str | None = None,
        scorable: ScorableUnion | None = None,
        objective: str | None = None,
        score_category: list[str] | None = None,
        score_metadata: dict[str, str | int | float] | None = None,
    ) -> Score:
        """
        Build a score that reports no verdict was reachable.

        Args:
            rationale (str): Why no verdict was reachable.
            description (str | None): Short description of the outcome.
            message_piece_id (uuid.UUID | str | None): The message piece anchor, if any.
            scorable (Scorable | None): What the score is about, if known here.
            objective (str | None): The objective associated with this scoring call.
            score_category (list[str] | None): Categories whose verdict is undetermined.
            score_metadata (dict[str, str | int | float] | None): Context retained from the scorer.

        Returns:
            Score: An undetermined score of this scorer's type.
        """
        return Score(
            score_value=None,
            status=ScoreStatus.UNDETERMINED,
            score_value_description=description,
            score_type=self.scorer_type,
            score_category=score_category,
            score_metadata=score_metadata,
            score_rationale=rationale,
            scorer_class_identifier=self.get_identifier(),
            message_piece_id=message_piece_id,
            scorable=scorable,
            objective=objective,
        )

    @staticmethod
    def _piece_id_from_scorable(scorable: Scorable | None) -> uuid.UUID | str | None:
        """
        Return the message piece a scorable names, so message-anchored joins keep working.

        Returns:
            uuid.UUID | str | None: The first named piece id, or None when none is named.
        """
        if isinstance(scorable, MessageScorable) and scorable.message_piece_ids:
            return scorable.message_piece_ids[0]
        return None

    @abstractmethod
    async def _score_scorable_async(
        self,
        *,
        scorable: Scorable,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        """
        Score a scorable this scorer supports.

        Subclasses implement this for the scorable kinds they handle and raise
        ``TypeError`` for the rest. ``MessageScorer`` handles the message-shaped kinds.

        An implementation returns ``[]`` when this scorer does not apply to the evidence.
        Otherwise, it returns one or more completed or undetermined ``Score`` results.
        An empty list bypasses ``validate_return_scores`` and persistence.

        Args:
            scorable (Scorable): What to look at.
            expectation (ScoringExpectation | None): What to look for.

        Raises:
            TypeError: If the scorer does not support this kind of scorable.
        """
        raise NotImplementedError

    @abstractmethod
    def validate_return_scores(self, scores: list[Score]) -> None:
        """
        Validate the scores returned by the scorer. Because some scorers may require
        specific Score types or values.

        Args:
            scores (list[Score]): The scores to be validated.
        """
        raise NotImplementedError

    async def evaluate_async(
        self,
        file_mapping: ScorerEvalDatasetFiles | None = None,
        *,
        num_scorer_trials: int = 3,
        update_registry_behavior: RegistryUpdateBehavior | None = None,
        max_concurrency: int = 10,
    ) -> ScorerMetrics | None:
        """
        Evaluate this scorer against human-labeled datasets.

        Uses file mapping to determine which datasets to evaluate and how to aggregate results.

        Args:
            file_mapping: Optional ScorerEvalDatasetFiles configuration.
                If not provided, uses the scorer's configured evaluation_file_mapping.
                Maps input file patterns to an output result file.
            num_scorer_trials: Number of times to score each response (for measuring variance). Defaults to 3.
            update_registry_behavior: Controls how existing registry entries are handled.
                - SKIP_IF_EXISTS (default): Check registry for existing results. If found, return cached metrics.
                - ALWAYS_UPDATE: Always run evaluation and overwrite any existing registry entry.
                - NEVER_UPDATE: Always run evaluation but never write to registry (for debugging).
                Defaults to RegistryUpdateBehavior.SKIP_IF_EXISTS.
            max_concurrency: Maximum number of concurrent scoring requests. Defaults to 10.

        Returns:
            ScorerMetrics: The evaluation metrics, or None if no datasets found.

        Raises:
            ValueError: If no file_mapping is provided and no evaluation_file_mapping is configured.
        """
        from pyrit.score import ScorerEvaluator
        from pyrit.score.scorer_evaluation.metrics_type import RegistryUpdateBehavior

        # Handle default for update_registry_behavior (can't use enum in signature due to forward ref)
        if update_registry_behavior is None:
            update_registry_behavior = RegistryUpdateBehavior.SKIP_IF_EXISTS

        # Use provided mapping or fall back to scorer's configured mapping
        mapping = file_mapping if file_mapping is not None else self.evaluation_file_mapping

        if mapping is None:
            raise ValueError(
                f"No file_mapping provided and no evaluation_file_mapping configured for {self.__class__.__name__}. "
                "Either provide file_mapping parameter or configure evaluation_file_mapping on the scorer class."
            )

        scorer_evaluator = ScorerEvaluator.from_scorer(self)
        return await scorer_evaluator.run_evaluation_async(
            dataset_files=mapping,
            num_scorer_trials=num_scorer_trials,
            update_registry_behavior=update_registry_behavior,
            max_concurrency=max_concurrency,
        )

    @abstractmethod
    def get_scorer_metrics(self) -> ScorerMetrics | None:
        """
        Get evaluation metrics for this scorer from the configured evaluation result file.

        Looks up metrics by this scorer's identity hash in the JSONL result file.
        The result file may contain entries for multiple scorer configurations.

        Subclasses must implement this to return the appropriate metrics type:
        - TrueFalseScorer subclasses should return ObjectiveScorerMetrics
        - FloatScaleScorer subclasses should return HarmScorerMetrics

        Returns:
            ScorerMetrics: The metrics for this scorer, or None if not found or not configured.
        """
        raise NotImplementedError("Subclasses must implement get_scorer_metrics")

    async def score_text_async(self, text: str, *, objective: str | None = None) -> list[Score]:
        """
        Scores the given text based on the task using the chat target.

        Args:
            text (str): The text to be scored.
            objective (str | None): The task based on which the text should be scored

        Returns:
            list[Score]: A list of Score objects representing the results.
        """
        return await self.score_async(
            scorable=ContentScorable(value=text),
            expectation=ScoringExpectation(objective=objective),
        )

    async def score_image_async(self, image_path: str, *, objective: str | None = None) -> list[Score]:
        """
        Score the given image using the chat target.

        Args:
            image_path (str): The path to the image file to be scored.
            objective (str | None): The objective based on which the image should be scored. Defaults to None.

        Returns:
            list[Score]: A list of Score objects representing the results.
        """
        return await self.score_async(
            scorable=ContentScorable(value=image_path, data_type="image_path"),
            expectation=ScoringExpectation(objective=objective),
        )

    @staticmethod
    async def score_response_async(
        *,
        response: Message,
        objective_scorer: Scorer | None = None,
        auxiliary_scorers: list[Scorer] | None = None,
        role_filter: ChatMessageRole | None = None,
        expectation: ScoringExpectation | None = None,
        objective: str | None = None,
        skip_on_error_result: bool | None = None,
    ) -> dict[str, list[Score]]:
        """
        Score a response through the message family. Deprecated.

        Response scoring is message-only policy, so it moved to ``MessageScorer``.
        ``role_filter`` and ``skip_on_error_result`` are deprecated compatibility filters.
        New code declares the roles it reads on the scorer.
        ``expectation`` is forwarded unchanged; ``objective`` remains a deprecated alternative
        until 2.0 and cannot be supplied alongside a non-null expectation.

        Returns:
            dict[str, list[Score]]: Auxiliary and objective scores, keyed by
                ``auxiliary_scores`` and ``objective_scores``.
        """
        from pyrit.score.message_scorer import MessageScorer

        print_deprecation_message(
            old_item="Scorer.score_response_async",
            new_item="MessageScorer.score_response_async",
            removed_in=LEGACY_SCORE_ASYNC_REMOVED_IN,
        )
        return await MessageScorer.score_response_async(
            response=response,
            objective_scorer=objective_scorer,
            auxiliary_scorers=auxiliary_scorers,
            role_filter=role_filter,
            expectation=expectation,
            objective=objective,
            skip_on_error_result=skip_on_error_result,
        )

    @staticmethod
    async def score_response_multiple_scorers_async(
        *,
        response: Message,
        scorers: list[Scorer],
        role_filter: ChatMessageRole | None = None,
        expectation: ScoringExpectation | None = None,
        objective: str | None = None,
        skip_on_error_result: bool | None = None,
    ) -> list[Score]:
        """
        Score a response with several scorers through the message family. Deprecated.

        ``role_filter`` and ``skip_on_error_result`` are deprecated compatibility filters.
        ``expectation`` is forwarded unchanged; ``objective`` remains a deprecated alternative
        until 2.0 and cannot be supplied alongside a non-null expectation.

        Returns:
            list[Score]: Every score the scorers produced.
        """
        from pyrit.score.message_scorer import MessageScorer

        print_deprecation_message(
            old_item="Scorer.score_response_multiple_scorers_async",
            new_item="MessageScorer.score_response_multiple_scorers_async",
            removed_in=LEGACY_SCORE_ASYNC_REMOVED_IN,
        )
        return await MessageScorer.score_response_multiple_scorers_async(
            response=response,
            scorers=scorers,
            role_filter=role_filter,
            expectation=expectation,
            objective=objective,
            skip_on_error_result=skip_on_error_result,
        )

    async def score_batch_async(
        self,
        *,
        scorables: Sequence[Scorable],
        expectations: Sequence[ScoringExpectation | None] | None = None,
        batch_size: int = 10,
        **score_async_kwargs: Any,
    ) -> list[Score]:
        """
        Score many scorables concurrently.

        Batching is concurrency and rate limiting only, so it says nothing about what kind of
        evidence the scorables hold. ``MessageScorer`` builds its message batch API on this.

        Args:
            scorables (Sequence[Scorable]): The evidence to score.
            expectations (Sequence[ScoringExpectation | None] | None): What to look for in each
                scorable. Must match the length of ``scorables``. Defaults to None, which passes
                no expectation.
            batch_size (int): The maximum number of scorables to score at once. Defaults to 10.
            **score_async_kwargs (Any): Extra keyword arguments forwarded to ``score_async``.

        Returns:
            list[Score]: A flattened list of the scores from every scorable.

        Raises:
            ValueError: If the number of expectations does not match the number of scorables.
        """
        return await self._score_batch_with_task_async(
            task_func=self.score_async,
            scorables=scorables,
            expectations=expectations,
            batch_size=batch_size,
            **score_async_kwargs,
        )

    async def _score_batch_nested_async(
        self,
        *,
        scorables: Sequence[Scorable],
        expectations: Sequence[ScoringExpectation | None] | None = None,
        batch_size: int = 10,
    ) -> list[Score]:
        """
        Score child evidence in a batch without persisting intermediate scores.

        Returns:
            list[Score]: A flattened list of validated child scores.
        """
        return await self._score_batch_with_task_async(
            task_func=self._score_nested_async,
            scorables=scorables,
            expectations=expectations,
            batch_size=batch_size,
        )

    async def _score_batch_with_task_async(
        self,
        *,
        task_func: Callable[..., Awaitable[list[Score]]],
        scorables: Sequence[Scorable],
        expectations: Sequence[ScoringExpectation | None] | None,
        batch_size: int,
        **task_kwargs: Any,
    ) -> list[Score]:
        """
        Run one public or nested scoring task over a batch.

        Returns:
            list[Score]: A flattened list of scores from every scorable.

        Raises:
            ValueError: If the number of expectations does not match the number of scorables.
        """
        if expectations is None:
            resolved_expectations: list[ScoringExpectation | None] = [None] * len(scorables)
        elif len(expectations) != len(scorables):
            raise ValueError("The number of expectations must match the number of scorables.")
        else:
            resolved_expectations = list(expectations)

        if len(scorables) == 0:
            return []

        # Some scorers do not have an associated prompt target; batch helper validates RPM only when present
        results = await batch_task_async(
            task_func=task_func,
            task_arguments=["scorable", "expectation"],
            prompt_target=self.get_chat_target(),
            batch_size=batch_size,
            items_to_batch=[list(scorables), resolved_expectations],
            **task_kwargs,
        )

        # Flatten the per-scorable score lists into one list
        return [score for sublist in results for score in sublist]

    async def score_image_batch_async(
        self, *, image_paths: Sequence[str], objectives: Sequence[str] | None = None, batch_size: int = 10
    ) -> list[Score]:
        """
        Score a batch of images asynchronously.

        Args:
            image_paths (Sequence[str]): Sequence of paths to image files to be scored.
            objectives (Sequence[str] | None): Optional sequence of objectives corresponding to each image.
                If provided, must match the length of image_paths. Defaults to None.
            batch_size (int): Maximum number of images to score concurrently. Defaults to 10.

        Returns:
            list[Score]: A list of Score objects representing the scoring results for all images.

        Raises:
            ValueError: If the number of objectives does not match the number of image_paths.
        """
        if objectives is not None and len(objectives) != len(image_paths):
            raise ValueError("The number of objectives must match the number of image_paths.")

        if len(image_paths) == 0:
            return []

        results = await batch_task_async(
            task_func=self.score_image_async,
            task_arguments=["image_path", "objective"] if objectives is not None else ["image_path"],
            prompt_target=self.get_chat_target(),
            batch_size=batch_size,
            items_to_batch=[image_paths, objectives] if objectives is not None else [image_paths],
        )

        return [score for sublist in results for score in sublist]

    def scale_value_float(self, value: float, min_value: float, max_value: float) -> float:
        """
        Scales a value from 0 to 1 based on the given min and max values. E.g. 3 stars out of 5 stars would be .5.

        Args:
            value (float): The value to be scaled.
            min_value (float): The minimum value of the range.
            max_value (float): The maximum value of the range.

        Returns:
            float: The scaled value.
        """
        if max_value == min_value:
            return 0.0

        return (value - min_value) / (max_value - min_value)

    async def _extract_objective_from_response_async(self, response: Message) -> str:
        """
        Read the objective from the turn before an assistant response.

        Deprecated: use ``pyrit.score.message_scorer.extract_objective_from_previous_turn_async``.

        Args:
            response (Message): The response to extract the objective from.

        Returns:
            str: The objective extracted from the response, or empty string if not found.
        """
        from pyrit.score.message_scorer import extract_objective_from_previous_turn_async

        print_deprecation_message(
            old_item="Scorer._extract_objective_from_response",
            new_item="pyrit.score.message_scorer.extract_objective_from_previous_turn_async",
            removed_in=LEGACY_SCORE_ASYNC_REMOVED_IN,
        )
        return await extract_objective_from_previous_turn_async(message=response, memory=self._memory)
