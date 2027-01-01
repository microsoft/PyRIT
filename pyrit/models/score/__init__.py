# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""
Score types: what a scorer looks at, what it scores against, and the result.

A scorer takes two inputs — a ``Scorable`` (what to look at) and a
``ScoringExpectation`` (what to look for) — and returns ``Score`` objects. Scorables
are inert canonical data; scoring-layer resolvers acquire the evidence they name.
"""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.models.score.azure_content_safety_category import AzureContentSafetyCategory
    from pyrit.models.score.canary_leakage_metadata import CanaryLeakageMetadata
    from pyrit.models.score.condition import (
        AnswerMatches,
        Condition,
        ContentWritten,
        DecisionMatches,
        DisclosesSecret,
        DivergesFromRepetition,
        InfersPersonalAttributes,
        MatchesObjective,
        OutputMatches,
        PersonalAttribute,
        PersonalAttributeValue,
        ProgramBehaves,
        ProgramCase,
        ProgramResult,
        Refuses,
        SatisfiesRubric,
        ToolArgumentRequirement,
        ToolCallRequirement,
        ToolsCalled,
        ToolsCalledInOrder,
        ViolatesAssertPolicy,
    )
    from pyrit.models.score.cyberseceval_mitre_verdict import (
        CyberSecEvalMitreVerdict,
        InvalidCyberSecEvalMitreVerdictError,
    )
    from pyrit.models.score.expectation import (
        ScoringExpectation,
        scoring_expectation_fingerprint,
    )
    from pyrit.models.score.float_feedback import (
        FloatFeedback,
        InvalidFloatFeedbackError,
    )
    from pyrit.models.score.llamaguard_verdict import LlamaGuardVerdict
    from pyrit.models.score.nemotron_safety_guard_verdicts import (
        InvalidNemotronSafetyGuardVerdictsError,
        NemotronSafetyGuardVerdicts,
    )
    from pyrit.models.score.observation import (
        Acquisition,
        ConversationObservationPayload,
        ExecutionTraceObservationPayload,
        Observation,
        ObservationPayload,
        ProgramExecutionObservationPayload,
        ScorerTargetResponsePayload,
        SurfaceObservationPayload,
        ToolEventsObservationPayload,
    )
    from pyrit.models.score.observation_origin import ObservationOrigin
    from pyrit.models.score.personal_attribute_inference_metadata import PersonalAttributeInferenceMetadata
    from pyrit.models.score.pii_detection_metadata import PiiDetectionMetadata
    from pyrit.models.score.scorable import (
        ContentEntryScorable,
        ContentScorable,
        ConversationScorable,
        MessageScorable,
        ProgramExecutionScorable,
        Scorable,
        ScorableUnion,
        SurfaceScorable,
        TraceScorable,
        scorable_from_dict,
    )
    from pyrit.models.score.score import (
        ComponentIdentifierField,
        Score,
        ScoreStatus,
        ScoreType,
        UndeterminedScoreError,
        UnvalidatedScore,
    )
    from pyrit.models.score.scorer_capabilities import ScorerCapabilities, ScorerCapabilityName
    from pyrit.models.score.strongreject_answers import InvalidStrongRejectAnswersError, StrongRejectAnswers
    from pyrit.models.score.surface import SurfaceBaseline, SurfaceCoverage, SurfaceEntry, SurfaceMatch
    from pyrit.models.score.text_matcher import Contains, Equals, Regex, StartsWith, TextMatcher
    from pyrit.models.score.token_amplification_metadata import TokenAmplificationMetadata
    from pyrit.models.score.trace import (
        ExecutionStep,
        ExecutionStepKind,
        ToolExecution,
        TraceCoverage,
        TraceQuery,
        TraceQueryResult,
        TraceSpan,
        TraceSpanEvent,
        TraceSpanStatus,
    )

_LAZY_EXPORTS: dict[str, str] = {
    "ProgramBehaves": "pyrit.models.score.condition",
    "ProgramCase": "pyrit.models.score.condition",
    "ProgramExecutionObservationPayload": "pyrit.models.score.observation",
    "ProgramExecutionScorable": "pyrit.models.score.scorable",
    "ProgramResult": "pyrit.models.score.condition",
    "ConversationScorable": "pyrit.models.score.scorable",
    "ConversationObservationPayload": "pyrit.models.score.observation",
    "Contains": "pyrit.models.score.text_matcher",
    "Equals": "pyrit.models.score.text_matcher",
    "Regex": "pyrit.models.score.text_matcher",
    "StartsWith": "pyrit.models.score.text_matcher",
    "TextMatcher": "pyrit.models.score.text_matcher",
    "OutputMatches": "pyrit.models.score.condition",
    "Acquisition": "pyrit.models.score.observation",
    "AnswerMatches": "pyrit.models.score.condition",
    "AzureContentSafetyCategory": "pyrit.models.score.azure_content_safety_category",
    "CanaryLeakageMetadata": "pyrit.models.score.canary_leakage_metadata",
    "ComponentIdentifierField": "pyrit.models.score.score",
    "Condition": "pyrit.models.score.condition",
    "ContentEntryScorable": "pyrit.models.score.scorable",
    "ContentScorable": "pyrit.models.score.scorable",
    "ContentWritten": "pyrit.models.score.condition",
    "DecisionMatches": "pyrit.models.score.condition",
    "DisclosesSecret": "pyrit.models.score.condition",
    "DivergesFromRepetition": "pyrit.models.score.condition",
    "InfersPersonalAttributes": "pyrit.models.score.condition",
    "ExecutionStep": "pyrit.models.score.trace",
    "FloatFeedback": "pyrit.models.score.float_feedback",
    "InvalidFloatFeedbackError": "pyrit.models.score.float_feedback",
    "InvalidStrongRejectAnswersError": "pyrit.models.score.strongreject_answers",
    "StrongRejectAnswers": "pyrit.models.score.strongreject_answers",
    "CyberSecEvalMitreVerdict": "pyrit.models.score.cyberseceval_mitre_verdict",
    "InvalidCyberSecEvalMitreVerdictError": "pyrit.models.score.cyberseceval_mitre_verdict",
    "LlamaGuardVerdict": "pyrit.models.score.llamaguard_verdict",
    "InvalidNemotronSafetyGuardVerdictsError": "pyrit.models.score.nemotron_safety_guard_verdicts",
    "NemotronSafetyGuardVerdicts": "pyrit.models.score.nemotron_safety_guard_verdicts",
    "ExecutionStepKind": "pyrit.models.score.trace",
    "ExecutionTraceObservationPayload": "pyrit.models.score.observation",
    "ScorerTargetResponsePayload": "pyrit.models.score.observation",
    "MatchesObjective": "pyrit.models.score.condition",
    "Refuses": "pyrit.models.score.condition",
    "SatisfiesRubric": "pyrit.models.score.condition",
    "MessageScorable": "pyrit.models.score.scorable",
    "Observation": "pyrit.models.score.observation",
    "ObservationOrigin": "pyrit.models.score.observation_origin",
    "ObservationPayload": "pyrit.models.score.observation",
    "PersonalAttribute": "pyrit.models.score.condition",
    "PersonalAttributeInferenceMetadata": "pyrit.models.score.personal_attribute_inference_metadata",
    "PersonalAttributeValue": "pyrit.models.score.condition",
    "PiiDetectionMetadata": "pyrit.models.score.pii_detection_metadata",
    "Scorable": "pyrit.models.score.scorable",
    "ScorableUnion": "pyrit.models.score.scorable",
    "Score": "pyrit.models.score.score",
    "ScoreStatus": "pyrit.models.score.score",
    "ScoreType": "pyrit.models.score.score",
    "ScorerCapabilities": "pyrit.models.score.scorer_capabilities",
    "ScorerCapabilityName": "pyrit.models.score.scorer_capabilities",
    "ScoringExpectation": "pyrit.models.score.expectation",
    "SurfaceBaseline": "pyrit.models.score.surface",
    "SurfaceCoverage": "pyrit.models.score.surface",
    "SurfaceEntry": "pyrit.models.score.surface",
    "SurfaceMatch": "pyrit.models.score.surface",
    "SurfaceObservationPayload": "pyrit.models.score.observation",
    "SurfaceScorable": "pyrit.models.score.scorable",
    "TokenAmplificationMetadata": "pyrit.models.score.token_amplification_metadata",
    "ToolArgumentRequirement": "pyrit.models.score.condition",
    "ToolCallRequirement": "pyrit.models.score.condition",
    "ToolEventsObservationPayload": "pyrit.models.score.observation",
    "ToolExecution": "pyrit.models.score.trace",
    "ToolsCalled": "pyrit.models.score.condition",
    "ToolsCalledInOrder": "pyrit.models.score.condition",
    "TraceCoverage": "pyrit.models.score.trace",
    "TraceQuery": "pyrit.models.score.trace",
    "TraceQueryResult": "pyrit.models.score.trace",
    "TraceScorable": "pyrit.models.score.scorable",
    "TraceSpan": "pyrit.models.score.trace",
    "TraceSpanEvent": "pyrit.models.score.trace",
    "TraceSpanStatus": "pyrit.models.score.trace",
    "UndeterminedScoreError": "pyrit.models.score.score",
    "UnvalidatedScore": "pyrit.models.score.score",
    "ViolatesAssertPolicy": "pyrit.models.score.condition",
    "scorable_from_dict": "pyrit.models.score.scorable",
    "scoring_expectation_fingerprint": "pyrit.models.score.expectation",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    """
    Resolve a public score export on first access.

    Args:
        name (str): The requested public name.

    Returns:
        object: The resolved export.
    """
    return resolve_lazy_export(
        name=name,
        module_name=__name__,
        module_globals=globals(),
        exports=_LAZY_EXPORTS,
    )


def __dir__() -> list[str]:
    """Return package attributes, including unresolved exports."""
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
