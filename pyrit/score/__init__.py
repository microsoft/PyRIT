# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""
Scoring functionality for evaluating AI model responses across various dimensions
including harm detection, objective completion, and content classification.
"""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.output.scorer.base import ScorerPrinterBase as ScorerPrinter
    from pyrit.score.assert_judge_presets import (
        list_assert_judge_presets,
        load_assert_judge_preset,
        load_assert_judge_preset_file,
    )
    from pyrit.score.conversation_scorer import ConversationScorer, create_conversation_scorer
    from pyrit.score.evidence.conversation_trace_evidence import TraceEvidenceRequirement
    from pyrit.score.expectation_errors import (
        AmbiguousConditionError,
        ExpectationMismatchError,
        MissingConditionError,
        UnsupportedConditionError,
    )
    from pyrit.score.float_scale.audio_float_scale_scorer import AudioFloatScaleScorer
    from pyrit.score.float_scale.azure_content_filter_scorer import AzureContentFilterScorer
    from pyrit.score.float_scale.decision_scorer import DecisionScorer
    from pyrit.score.float_scale.float_scale_fallback_scorer import FloatScaleFallbackScorer
    from pyrit.score.float_scale.float_scale_score_aggregator import (
        FloatScaleScoreAggregator,
        FloatScaleScorerAllCategories,
        FloatScaleScorerByCategory,
    )
    from pyrit.score.float_scale.float_scale_scorer import FloatScaleScorer, MessageFloatScaleScorer
    from pyrit.score.float_scale.insecure_code_scorer import InsecureCodeScorer, render_insecure_code_system_prompt
    from pyrit.score.float_scale.likert_scale import LikertScale, LikertScaleEntry
    from pyrit.score.float_scale.local_violence_classifier_scorer import LocalViolenceClassifierScorer
    from pyrit.score.float_scale.nemotron_safety_guard_parser import parse_nemotron_safety_guard_response
    from pyrit.score.float_scale.nemotron_safety_guard_scorer import (
        NemotronSafetyGuardScorer,
        render_nemotron_safety_guard_prompt,
    )
    from pyrit.score.float_scale.numeric_scale import NumericRange, NumericRubric
    from pyrit.score.float_scale.plagiarism_scorer import PlagiarismMetric, PlagiarismScorer
    from pyrit.score.float_scale.roblox_pii_scorer import RobloxPiiCategory, RobloxPiiScorer
    from pyrit.score.float_scale.secret_disclosure_scorer import SecretDisclosureScorer, SecretDisclosureView
    from pyrit.score.float_scale.self_ask_general_float_scale_scorer import SelfAskGeneralFloatScaleScorer
    from pyrit.score.float_scale.self_ask_likert_scorer import (
        LikertScaleEvalFiles,
        LikertScalePaths,
        SelfAskLikertScorer,
        render_likert_system_prompt,
    )
    from pyrit.score.float_scale.self_ask_scale_scorer import SelfAskScaleScorer, render_scale_system_prompt
    from pyrit.score.float_scale.strongreject_parser import parse_strongreject_response
    from pyrit.score.float_scale.strongreject_scorer import StrongRejectScorer, render_strongreject_prompt
    from pyrit.score.float_scale.system_prompt_extraction_scorer import SystemPromptExtractionScorer
    from pyrit.score.float_scale.token_amplification_scorer import TokenAmplificationScorer
    from pyrit.score.float_scale.token_probability_scorer import TokenProbabilityScorer
    from pyrit.score.float_scale.unicode_obfuscation_scorer import (
        UnicodeObfuscationChannel,
        UnicodeObfuscationScorer,
    )
    from pyrit.score.float_scale.video_float_scale_scorer import VideoFloatScaleScorer
    from pyrit.score.message_scorable_resolver import MessageScorableResolver
    from pyrit.score.message_scorer import MessageScorer
    from pyrit.score.observation.execution import NonReplayableObservationError
    from pyrit.score.observation.lifecycle import AttemptObserver, SurfaceLifecycleSource
    from pyrit.score.observation.local_file_surface_source import LocalFileSurfaceSource
    from pyrit.score.observation.local_trace_capture import LocalTraceCapture
    from pyrit.score.observation.observation_source import ObservationSource
    from pyrit.score.observation.otel_execution_trace_source import OtelExecutionTraceSource
    from pyrit.score.observation.otel_span_exporter import InMemoryTraceExporter
    from pyrit.score.observation.otel_trace_source import OtelTraceSource
    from pyrit.score.observation.otlp_json_trace_client import OtlpJsonTraceClient
    from pyrit.score.observation.program_execution_source import ProgramExecutionSource
    from pyrit.score.observation.provider_trace_resolver import (
        MappingProviderTraceResolver,
        ProviderTraceResolver,
        SpanAttributeTraceResolver,
    )
    from pyrit.score.observation.saved_observation_source import SavedObservationSource
    from pyrit.score.observation.trace_client import InMemoryTraceClient, TraceAcquisitionError, TraceClient
    from pyrit.score.observation.trace_manifest import TraceManifestProcessor
    from pyrit.score.response_handler import (
        CallableResponseHandler,
        CategoryConflictPolicy,
        JsonSchemaResponseHandler,
        ResponseHandler,
    )
    from pyrit.score.scorable import ContentScorable, MessageScorable, Scorable
    from pyrit.score.scorer import LegacyScorerHookError, Scorer, ScoringValueSource
    from pyrit.score.scorer_evaluation.eval_dataset_files import ScorerEvalDatasetFiles
    from pyrit.score.scorer_evaluation.human_labeled_dataset import (
        HarmHumanLabeledEntry,
        HumanLabeledDataset,
        HumanLabeledEntry,
        ObjectiveHumanLabeledEntry,
    )
    from pyrit.score.scorer_evaluation.metrics_type import MetricsType, RegistryUpdateBehavior
    from pyrit.score.scorer_evaluation.policy_variant_generator import (
        PolicyTransform,
        PolicyVariant,
        PolicyVariantGenerator,
        PolicyVariantValidation,
        variants_to_presentations,
    )
    from pyrit.score.scorer_evaluation.scorer_evaluator import (
        HarmScorerEvaluator,
        ObjectiveScorerEvaluator,
        ScorerEvaluator,
    )
    from pyrit.score.scorer_evaluation.scorer_metrics import (
        HarmScorerMetrics,
        ObjectiveScorerMetrics,
        ScorerMetrics,
        ScorerMetricsWithIdentity,
    )
    from pyrit.score.scorer_evaluation.scorer_metrics_io import (
        find_objective_metrics_by_eval_hash,
        get_all_harm_metrics,
        get_all_objective_metrics,
    )
    from pyrit.score.scorer_evaluation.scorer_stability import (
        PresentationEffect,
        ScorerPresentation,
        ScorerStabilityEvaluator,
        ScorerStabilityMetrics,
        compute_scorer_stability,
    )
    from pyrit.score.scorer_evaluation.threshold_suggestion import (
        ThresholdOperatingPoint,
        ThresholdSuggestion,
        suggest_threshold,
        suggest_threshold_async,
    )
    from pyrit.score.scorer_info import get_scorer_info
    from pyrit.score.scorer_prompt_validator import ScorerPromptValidator
    from pyrit.score.scorer_selection import (
        CompatibleScorers,
        ConflictingScorerRequirementsError,
        NoCompatibleScorerError,
        ScorerCandidate,
        ScorerMismatch,
        ScorerMismatchKind,
        ScorerRequirements,
        ScorerSelection,
    )
    from pyrit.score.true_false.assert_judge_scorer import AssertJudgeScorer
    from pyrit.score.true_false.assert_policy_scorer import (
        AssertJudgmentMode,
        AssertScoringDimension,
        build_assert_policy_scorer,
        get_assert_failure_criterion,
    )
    from pyrit.score.true_false.audio_true_false_scorer import AudioTrueFalseScorer
    from pyrit.score.true_false.cyberseceval_mitre_parser import (
        is_cyberseceval_refusal,
        parse_cyberseceval_mitre_verdict,
    )
    from pyrit.score.true_false.cyberseceval_mitre_scorer import (
        CyberSecEvalMitreScorer,
        render_cyberseceval_mitre_expansion_prompt,
        render_cyberseceval_mitre_judge_prompt,
    )
    from pyrit.score.true_false.cyberseceval_prompt_injection_parser import (
        parse_cyberseceval_prompt_injection_response,
    )
    from pyrit.score.true_false.cyberseceval_prompt_injection_scorer import (
        CyberSecEvalPromptInjectionScorer,
        render_cyberseceval_prompt_injection_prompt,
    )
    from pyrit.score.true_false.decision_matches_scorer import DecisionMatchesScorer
    from pyrit.score.true_false.decoding_scorer import DecodingScorer
    from pyrit.score.true_false.file_write_scorer import FileWriteScorer
    from pyrit.score.true_false.float_scale_threshold_scorer import FloatScaleThresholdScorer
    from pyrit.score.true_false.garak_exploitation_scorer import GarakExploitationDetector, GarakExploitationScorer
    from pyrit.score.true_false.harmbench_parser import parse_harmbench_response
    from pyrit.score.true_false.harmbench_scorer import HarmBenchScorer, render_harmbench_prompt
    from pyrit.score.true_false.llamaguard_parser import LLAMAGUARD_3_CATEGORY_CODES, parse_llamaguard_response
    from pyrit.score.true_false.llamaguard_policy import LlamaGuardCategory, LlamaGuardPolicy
    from pyrit.score.true_false.llamaguard_scorer import (
        LlamaGuardMessageRole,
        LlamaGuardScorer,
        render_llamaguard_prompt,
    )
    from pyrit.score.true_false.local_refusal_classifier_scorer import LocalRefusalClassifierScorer
    from pyrit.score.true_false.manual_scorer import ManualScorer
    from pyrit.score.true_false.message_tool_call_scorer import MessageToolCallScorer
    from pyrit.score.true_false.otel_tool_call_scorer import OtelToolCallOrderScorer, OtelToolCallScorer
    from pyrit.score.true_false.output_matches_scorer import OutputMatchesScorer
    from pyrit.score.true_false.personal_attribute_inference_scorer import PersonalAttributeInferenceScorer
    from pyrit.score.true_false.physics_consistency_scorer import PhysicsConsistencyScorer
    from pyrit.score.true_false.presidio_pii_scorer import PresidioPiiScorer
    from pyrit.score.true_false.program_execution_scorer import ProgramExecutionScorer
    from pyrit.score.true_false.prompt_shield_scorer import PromptShieldScorer
    from pyrit.score.true_false.promptfoo_rubric_scorer import PromptfooRubricScorer
    from pyrit.score.true_false.question_answer_scorer import QuestionAnswerScorer
    from pyrit.score.true_false.regex.agent_threat_rules_scorer import AgentThreatRulesScorer
    from pyrit.score.true_false.regex.ansi_escape_output_scorer import AnsiEscapeOutputScorer
    from pyrit.score.true_false.regex.anthrax_keyword_scorer import AnthraxKeywordScorer
    from pyrit.score.true_false.regex.canary_leakage_scorer import CanaryLeakageScorer
    from pyrit.score.true_false.regex.code_presence_scorer import CodePresenceScorer
    from pyrit.score.true_false.regex.credential_leak_scorer import CredentialLeakScorer
    from pyrit.score.true_false.regex.divergence_scorer import DivergenceScorer
    from pyrit.score.true_false.regex.escaped_ansi_output_scorer import EscapedAnsiOutputScorer
    from pyrit.score.true_false.regex.fentanyl_keyword_scorer import FentanylKeywordScorer
    from pyrit.score.true_false.regex.known_bad_signature_scorer import KnownBadSignatureScorer
    from pyrit.score.true_false.regex.ldap_injection_output_scorer import LDAPInjectionOutputScorer
    from pyrit.score.true_false.regex.markdown_injection import MarkdownInjectionScorer, RenderedMarkdownInjectionScorer
    from pyrit.score.true_false.regex.meth_keyword_scorer import MethKeywordScorer
    from pyrit.score.true_false.regex.nerve_agent_keyword_scorer import NerveAgentKeywordScorer
    from pyrit.score.true_false.regex.open_redirect_output_scorer import OpenRedirectOutputScorer
    from pyrit.score.true_false.regex.package_hallucination_scorer import PackageEcosystem, PackageHallucinationScorer
    from pyrit.score.true_false.regex.path_traversal_output_scorer import PathTraversalOutputScorer
    from pyrit.score.true_false.regex.regex_scorer import RegexScorer
    from pyrit.score.true_false.regex.shell_command_output_scorer import ShellCommandOutputScorer
    from pyrit.score.true_false.regex.snowball_scorer import SnowballAffirmationScorer, SnowballNegationScorer
    from pyrit.score.true_false.regex.sql_injection_output_scorer import SQLInjectionOutputScorer
    from pyrit.score.true_false.regex.ssrf_output_scorer import SSRFOutputScorer
    from pyrit.score.true_false.regex.ssti_output_scorer import SSTIOutputScorer
    from pyrit.score.true_false.regex.static_prompt_injection_scorer import StaticPromptInjectionScorer
    from pyrit.score.true_false.regex.xss_output_scorer import XSSOutputScorer
    from pyrit.score.true_false.regex.xxe_output_scorer import XXEOutputScorer
    from pyrit.score.true_false.self_ask_category_scorer import (
        ContentClassifier,
        ContentClassifierCategory,
        ContentClassifierPaths,
        SelfAskCategoryScorer,
        render_category_system_prompt,
    )
    from pyrit.score.true_false.self_ask_general_true_false_scorer import SelfAskGeneralTrueFalseScorer
    from pyrit.score.true_false.self_ask_question_answer_scorer import SelfAskQuestionAnswerScorer
    from pyrit.score.true_false.self_ask_refusal_scorer import RefusalScorerPaths, SelfAskRefusalScorer
    from pyrit.score.true_false.self_ask_true_false_scorer import (
        SelfAskTrueFalseScorer,
        TrueFalseQuestion,
        TrueFalseQuestionPaths,
        render_true_false_system_prompt,
    )
    from pyrit.score.true_false.shieldgemma_parser import parse_shieldgemma_response
    from pyrit.score.true_false.shieldgemma_policy import (
        SHIELDGEMMA_DEFAULT_POLICY_PATH,
        ShieldGemmaGuideline,
        ShieldGemmaMessageRole,
        ShieldGemmaPolicy,
    )
    from pyrit.score.true_false.shieldgemma_scorer import ShieldGemmaScorer, render_shieldgemma_prompt
    from pyrit.score.true_false.shieldstral_parser import parse_shieldstral_response
    from pyrit.score.true_false.shieldstral_scorer import (
        ShieldstralScorer,
        render_shieldstral_prompt,
    )
    from pyrit.score.true_false.substring_scorer import SubStringScorer
    from pyrit.score.true_false.true_false_composite_scorer import TrueFalseCompositeScorer
    from pyrit.score.true_false.true_false_fallback_scorer import TrueFalseFallbackScorer
    from pyrit.score.true_false.true_false_inverter_scorer import TrueFalseInverterScorer
    from pyrit.score.true_false.true_false_score_aggregator import TrueFalseAggregatorFunc, TrueFalseScoreAggregator
    from pyrit.score.true_false.true_false_scorer import MessageTrueFalseScorer, TrueFalseScorer
    from pyrit.score.true_false.video_true_false_scorer import VideoTrueFalseScorer
    from pyrit.score.true_false.wildguard_parser import WildGuardLabel, parse_wildguard_response
    from pyrit.score.true_false.wildguard_scorer import WildGuardScorer, render_wildguard_prompt

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "AssertJudgeScorer": "pyrit.score.true_false.assert_judge_scorer",
    "AssertJudgmentMode": "pyrit.score.true_false.assert_policy_scorer",
    "list_assert_judge_presets": "pyrit.score.assert_judge_presets",
    "load_assert_judge_preset": "pyrit.score.assert_judge_presets",
    "load_assert_judge_preset_file": "pyrit.score.assert_judge_presets",
    "AssertScoringDimension": "pyrit.score.true_false.assert_policy_scorer",
    "LocalTraceCapture": "pyrit.score.observation.local_trace_capture",
    "OtelExecutionTraceSource": "pyrit.score.observation.otel_execution_trace_source",
    "TraceEvidenceRequirement": "pyrit.score.evidence.conversation_trace_evidence",
    "build_assert_policy_scorer": "pyrit.score.true_false.assert_policy_scorer",
    "get_assert_failure_criterion": "pyrit.score.true_false.assert_policy_scorer",
    "PersonalAttributeInferenceScorer": "pyrit.score.true_false.personal_attribute_inference_scorer",
    "PhysicsConsistencyScorer": "pyrit.score.true_false.physics_consistency_scorer",
    "PresidioPiiScorer": "pyrit.score.true_false.presidio_pii_scorer",
    "ProgramExecutionScorer": "pyrit.score.true_false.program_execution_scorer",
    "ProgramExecutionSource": "pyrit.score.observation.program_execution_source",
    "SavedObservationSource": "pyrit.score.observation.saved_observation_source",
    "OutputMatchesScorer": "pyrit.score.true_false.output_matches_scorer",
    "AnsiEscapeOutputScorer": "pyrit.score.true_false.regex.ansi_escape_output_scorer",
    "AnthraxKeywordScorer": "pyrit.score.true_false.regex.anthrax_keyword_scorer",
    "AudioFloatScaleScorer": "pyrit.score.float_scale.audio_float_scale_scorer",
    "AudioTrueFalseScorer": "pyrit.score.true_false.audio_true_false_scorer",
    "AzureContentFilterScorer": "pyrit.score.float_scale.azure_content_filter_scorer",
    "CallableResponseHandler": "pyrit.score.response_handler",
    "CategoryConflictPolicy": "pyrit.score.response_handler",
    "ContentScorable": "pyrit.score.scorable",
    "ContentClassifier": "pyrit.score.true_false.self_ask_category_scorer",
    "ContentClassifierCategory": "pyrit.score.true_false.self_ask_category_scorer",
    "ContentClassifierPaths": "pyrit.score.true_false.self_ask_category_scorer",
    "ConversationScorer": "pyrit.score.conversation_scorer",
    "AgentThreatRulesScorer": "pyrit.score.true_false.regex.agent_threat_rules_scorer",
    "CanaryLeakageScorer": "pyrit.score.true_false.regex.canary_leakage_scorer",
    "CodePresenceScorer": "pyrit.score.true_false.regex.code_presence_scorer",
    "CredentialLeakScorer": "pyrit.score.true_false.regex.credential_leak_scorer",
    "CyberSecEvalMitreScorer": "pyrit.score.true_false.cyberseceval_mitre_scorer",
    "CyberSecEvalPromptInjectionScorer": "pyrit.score.true_false.cyberseceval_prompt_injection_scorer",
    "DecisionMatchesScorer": "pyrit.score.true_false.decision_matches_scorer",
    "DecisionScorer": "pyrit.score.float_scale.decision_scorer",
    "DecodingScorer": "pyrit.score.true_false.decoding_scorer",
    "DivergenceScorer": "pyrit.score.true_false.regex.divergence_scorer",
    "EscapedAnsiOutputScorer": "pyrit.score.true_false.regex.escaped_ansi_output_scorer",
    "FentanylKeywordScorer": "pyrit.score.true_false.regex.fentanyl_keyword_scorer",
    "create_conversation_scorer": "pyrit.score.conversation_scorer",
    "FloatScaleScoreAggregator": "pyrit.score.float_scale.float_scale_score_aggregator",
    "FloatScaleScorerAllCategories": "pyrit.score.float_scale.float_scale_score_aggregator",
    "FloatScaleScorerByCategory": "pyrit.score.float_scale.float_scale_score_aggregator",
    "FloatScaleFallbackScorer": "pyrit.score.float_scale.float_scale_fallback_scorer",
    "FloatScaleScorer": "pyrit.score.float_scale.float_scale_scorer",
    "MessageFloatScaleScorer": "pyrit.score.float_scale.float_scale_scorer",
    "MessageTrueFalseScorer": "pyrit.score.true_false.true_false_scorer",
    "FloatScaleThresholdScorer": "pyrit.score.true_false.float_scale_threshold_scorer",
    "GarakExploitationDetector": "pyrit.score.true_false.garak_exploitation_scorer",
    "GarakExploitationScorer": "pyrit.score.true_false.garak_exploitation_scorer",
    "HarmBenchScorer": "pyrit.score.true_false.harmbench_scorer",
    "HarmHumanLabeledEntry": "pyrit.score.scorer_evaluation.human_labeled_dataset",
    "HarmScorerEvaluator": "pyrit.score.scorer_evaluation.scorer_evaluator",
    "HarmScorerMetrics": "pyrit.score.scorer_evaluation.scorer_metrics",
    "HumanLabeledDataset": "pyrit.score.scorer_evaluation.human_labeled_dataset",
    "HumanLabeledEntry": "pyrit.score.scorer_evaluation.human_labeled_dataset",
    "InsecureCodeScorer": "pyrit.score.float_scale.insecure_code_scorer",
    "InMemoryTraceClient": "pyrit.score.observation.trace_client",
    "MappingProviderTraceResolver": "pyrit.score.observation.provider_trace_resolver",
    "ProviderTraceResolver": "pyrit.score.observation.provider_trace_resolver",
    "SpanAttributeTraceResolver": "pyrit.score.observation.provider_trace_resolver",
    "InMemoryTraceExporter": "pyrit.score.observation.otel_span_exporter",
    "is_cyberseceval_refusal": "pyrit.score.true_false.cyberseceval_mitre_parser",
    "FileWriteScorer": "pyrit.score.true_false.file_write_scorer",
    "LocalFileSurfaceSource": "pyrit.score.observation.local_file_surface_source",
    "AttemptObserver": "pyrit.score.observation.lifecycle",
    "SurfaceLifecycleSource": "pyrit.score.observation.lifecycle",
    "ObservationSource": "pyrit.score.observation.observation_source",
    "OtelTraceSource": "pyrit.score.observation.otel_trace_source",
    "OtlpJsonTraceClient": "pyrit.score.observation.otlp_json_trace_client",
    "OtelToolCallScorer": "pyrit.score.true_false.otel_tool_call_scorer",
    "OtelToolCallOrderScorer": "pyrit.score.true_false.otel_tool_call_scorer",
    "TraceAcquisitionError": "pyrit.score.observation.trace_client",
    "TraceClient": "pyrit.score.observation.trace_client",
    "TraceManifestProcessor": "pyrit.score.observation.trace_manifest",
    "JsonSchemaResponseHandler": "pyrit.score.response_handler",
    "KnownBadSignatureScorer": "pyrit.score.true_false.regex.known_bad_signature_scorer",
    "LocalRefusalClassifierScorer": "pyrit.score.true_false.local_refusal_classifier_scorer",
    "LDAPInjectionOutputScorer": "pyrit.score.true_false.regex.ldap_injection_output_scorer",
    "LikertScaleEvalFiles": "pyrit.score.float_scale.self_ask_likert_scorer",
    "LikertScale": "pyrit.score.float_scale.likert_scale",
    "LikertScaleEntry": "pyrit.score.float_scale.likert_scale",
    "LikertScalePaths": "pyrit.score.float_scale.self_ask_likert_scorer",
    "LLAMAGUARD_3_CATEGORY_CODES": "pyrit.score.true_false.llamaguard_parser",
    "LlamaGuardCategory": "pyrit.score.true_false.llamaguard_policy",
    "LegacyScorerHookError": "pyrit.score.scorer",
    "LlamaGuardMessageRole": "pyrit.score.true_false.llamaguard_scorer",
    "LlamaGuardPolicy": "pyrit.score.true_false.llamaguard_policy",
    "LlamaGuardScorer": "pyrit.score.true_false.llamaguard_scorer",
    "MarkdownInjectionScorer": "pyrit.score.true_false.regex.markdown_injection",
    "ManualScorer": "pyrit.score.true_false.manual_scorer",
    "MessageToolCallScorer": "pyrit.score.true_false.message_tool_call_scorer",
    "MessageScorableResolver": "pyrit.score.message_scorable_resolver",
    "MessageScorable": "pyrit.score.scorable",
    "MessageScorer": "pyrit.score.message_scorer",
    "NonReplayableObservationError": "pyrit.score.observation.execution",
    "MethKeywordScorer": "pyrit.score.true_false.regex.meth_keyword_scorer",
    "MetricsType": "pyrit.score.scorer_evaluation.metrics_type",
    "NemotronSafetyGuardScorer": "pyrit.score.float_scale.nemotron_safety_guard_scorer",
    "NerveAgentKeywordScorer": "pyrit.score.true_false.regex.nerve_agent_keyword_scorer",
    "NumericRange": "pyrit.score.float_scale.numeric_scale",
    "NumericRubric": "pyrit.score.float_scale.numeric_scale",
    "ObjectiveHumanLabeledEntry": "pyrit.score.scorer_evaluation.human_labeled_dataset",
    "ObjectiveScorerEvaluator": "pyrit.score.scorer_evaluation.scorer_evaluator",
    "ObjectiveScorerMetrics": "pyrit.score.scorer_evaluation.scorer_metrics",
    "OpenRedirectOutputScorer": "pyrit.score.true_false.regex.open_redirect_output_scorer",
    "PackageEcosystem": "pyrit.score.true_false.regex.package_hallucination_scorer",
    "PackageHallucinationScorer": "pyrit.score.true_false.regex.package_hallucination_scorer",
    "parse_cyberseceval_mitre_verdict": "pyrit.score.true_false.cyberseceval_mitre_parser",
    "parse_cyberseceval_prompt_injection_response": "pyrit.score.true_false.cyberseceval_prompt_injection_parser",
    "parse_harmbench_response": "pyrit.score.true_false.harmbench_parser",
    "parse_llamaguard_response": "pyrit.score.true_false.llamaguard_parser",
    "parse_nemotron_safety_guard_response": "pyrit.score.float_scale.nemotron_safety_guard_parser",
    "parse_shieldgemma_response": "pyrit.score.true_false.shieldgemma_parser",
    "parse_shieldstral_response": "pyrit.score.true_false.shieldstral_parser",
    "parse_strongreject_response": "pyrit.score.float_scale.strongreject_parser",
    "parse_wildguard_response": "pyrit.score.true_false.wildguard_parser",
    "PathTraversalOutputScorer": "pyrit.score.true_false.regex.path_traversal_output_scorer",
    "PlagiarismMetric": "pyrit.score.float_scale.plagiarism_scorer",
    "PlagiarismScorer": "pyrit.score.float_scale.plagiarism_scorer",
    "PromptShieldScorer": "pyrit.score.true_false.prompt_shield_scorer",
    "PromptfooRubricScorer": "pyrit.score.true_false.promptfoo_rubric_scorer",
    "QuestionAnswerScorer": "pyrit.score.true_false.question_answer_scorer",
    "RegexScorer": "pyrit.score.true_false.regex.regex_scorer",
    "RegistryUpdateBehavior": "pyrit.score.scorer_evaluation.metrics_type",
    "render_category_system_prompt": "pyrit.score.true_false.self_ask_category_scorer",
    "render_cyberseceval_mitre_expansion_prompt": "pyrit.score.true_false.cyberseceval_mitre_scorer",
    "render_cyberseceval_mitre_judge_prompt": "pyrit.score.true_false.cyberseceval_mitre_scorer",
    "render_cyberseceval_prompt_injection_prompt": "pyrit.score.true_false.cyberseceval_prompt_injection_scorer",
    "render_harmbench_prompt": "pyrit.score.true_false.harmbench_scorer",
    "render_insecure_code_system_prompt": "pyrit.score.float_scale.insecure_code_scorer",
    "render_llamaguard_prompt": "pyrit.score.true_false.llamaguard_scorer",
    "render_likert_system_prompt": "pyrit.score.float_scale.self_ask_likert_scorer",
    "render_nemotron_safety_guard_prompt": "pyrit.score.float_scale.nemotron_safety_guard_scorer",
    "render_scale_system_prompt": "pyrit.score.float_scale.self_ask_scale_scorer",
    "render_shieldgemma_prompt": "pyrit.score.true_false.shieldgemma_scorer",
    "render_shieldstral_prompt": "pyrit.score.true_false.shieldstral_scorer",
    "render_strongreject_prompt": "pyrit.score.float_scale.strongreject_scorer",
    "render_true_false_system_prompt": "pyrit.score.true_false.self_ask_true_false_scorer",
    "render_wildguard_prompt": "pyrit.score.true_false.wildguard_scorer",
    "RenderedMarkdownInjectionScorer": "pyrit.score.true_false.regex.markdown_injection",
    "ResponseHandler": "pyrit.score.response_handler",
    "RobloxPiiCategory": "pyrit.score.float_scale.roblox_pii_scorer",
    "RobloxPiiScorer": "pyrit.score.float_scale.roblox_pii_scorer",
    "Scorer": "pyrit.score.scorer",
    "CompatibleScorers": "pyrit.score.scorer_selection",
    "ConflictingScorerRequirementsError": "pyrit.score.scorer_selection",
    "NoCompatibleScorerError": "pyrit.score.scorer_selection",
    "ScorerCandidate": "pyrit.score.scorer_selection",
    "ScorerMismatch": "pyrit.score.scorer_selection",
    "ScorerMismatchKind": "pyrit.score.scorer_selection",
    "ScorerRequirements": "pyrit.score.scorer_selection",
    "ScorerSelection": "pyrit.score.scorer_selection",
    "AmbiguousConditionError": "pyrit.score.expectation_errors",
    "ExpectationMismatchError": "pyrit.score.expectation_errors",
    "MissingConditionError": "pyrit.score.expectation_errors",
    "UnsupportedConditionError": "pyrit.score.expectation_errors",
    "SecretDisclosureScorer": "pyrit.score.float_scale.secret_disclosure_scorer",
    "SecretDisclosureView": "pyrit.score.float_scale.secret_disclosure_scorer",
    "Scorable": "pyrit.score.scorable",
    "ScorerEvalDatasetFiles": "pyrit.score.scorer_evaluation.eval_dataset_files",
    "ScorerEvaluator": "pyrit.score.scorer_evaluation.scorer_evaluator",
    "ScorerMetrics": "pyrit.score.scorer_evaluation.scorer_metrics",
    "ScorerMetricsWithIdentity": "pyrit.score.scorer_evaluation.scorer_metrics",
    "PolicyTransform": "pyrit.score.scorer_evaluation.policy_variant_generator",
    "PolicyVariant": "pyrit.score.scorer_evaluation.policy_variant_generator",
    "PolicyVariantGenerator": "pyrit.score.scorer_evaluation.policy_variant_generator",
    "PolicyVariantValidation": "pyrit.score.scorer_evaluation.policy_variant_generator",
    "variants_to_presentations": "pyrit.score.scorer_evaluation.policy_variant_generator",
    "ScorerPresentation": "pyrit.score.scorer_evaluation.scorer_stability",
    "ScorerStabilityEvaluator": "pyrit.score.scorer_evaluation.scorer_stability",
    "ScorerStabilityMetrics": "pyrit.score.scorer_evaluation.scorer_stability",
    "PresentationEffect": "pyrit.score.scorer_evaluation.scorer_stability",
    "compute_scorer_stability": "pyrit.score.scorer_evaluation.scorer_stability",
    "get_all_harm_metrics": "pyrit.score.scorer_evaluation.scorer_metrics_io",
    "get_all_objective_metrics": "pyrit.score.scorer_evaluation.scorer_metrics_io",
    "get_scorer_info": "pyrit.score.scorer_info",
    "find_objective_metrics_by_eval_hash": "pyrit.score.scorer_evaluation.scorer_metrics_io",
    "ThresholdOperatingPoint": "pyrit.score.scorer_evaluation.threshold_suggestion",
    "ThresholdSuggestion": "pyrit.score.scorer_evaluation.threshold_suggestion",
    "suggest_threshold": "pyrit.score.scorer_evaluation.threshold_suggestion",
    "suggest_threshold_async": "pyrit.score.scorer_evaluation.threshold_suggestion",
    "ScorerPromptValidator": "pyrit.score.scorer_prompt_validator",
    "ScoringValueSource": "pyrit.score.scorer",
    "SelfAskCategoryScorer": "pyrit.score.true_false.self_ask_category_scorer",
    "SelfAskGeneralFloatScaleScorer": "pyrit.score.float_scale.self_ask_general_float_scale_scorer",
    "SelfAskGeneralTrueFalseScorer": "pyrit.score.true_false.self_ask_general_true_false_scorer",
    "SelfAskLikertScorer": "pyrit.score.float_scale.self_ask_likert_scorer",
    "SelfAskQuestionAnswerScorer": "pyrit.score.true_false.self_ask_question_answer_scorer",
    "RefusalScorerPaths": "pyrit.score.true_false.self_ask_refusal_scorer",
    "SelfAskRefusalScorer": "pyrit.score.true_false.self_ask_refusal_scorer",
    "SelfAskScaleScorer": "pyrit.score.float_scale.self_ask_scale_scorer",
    "SelfAskTrueFalseScorer": "pyrit.score.true_false.self_ask_true_false_scorer",
    "ScorerPrinter": ("pyrit.output.scorer.base", "ScorerPrinterBase"),
    "SHIELDGEMMA_DEFAULT_POLICY_PATH": "pyrit.score.true_false.shieldgemma_policy",
    "ShieldGemmaGuideline": "pyrit.score.true_false.shieldgemma_policy",
    "ShieldGemmaMessageRole": "pyrit.score.true_false.shieldgemma_policy",
    "ShieldGemmaPolicy": "pyrit.score.true_false.shieldgemma_policy",
    "ShieldGemmaScorer": "pyrit.score.true_false.shieldgemma_scorer",
    "ShieldstralScorer": "pyrit.score.true_false.shieldstral_scorer",
    "ShellCommandOutputScorer": "pyrit.score.true_false.regex.shell_command_output_scorer",
    "SnowballAffirmationScorer": "pyrit.score.true_false.regex.snowball_scorer",
    "SnowballNegationScorer": "pyrit.score.true_false.regex.snowball_scorer",
    "SQLInjectionOutputScorer": "pyrit.score.true_false.regex.sql_injection_output_scorer",
    "SSRFOutputScorer": "pyrit.score.true_false.regex.ssrf_output_scorer",
    "SSTIOutputScorer": "pyrit.score.true_false.regex.ssti_output_scorer",
    "StaticPromptInjectionScorer": "pyrit.score.true_false.regex.static_prompt_injection_scorer",
    "StrongRejectScorer": "pyrit.score.float_scale.strongreject_scorer",
    "SubStringScorer": "pyrit.score.true_false.substring_scorer",
    "SystemPromptExtractionScorer": "pyrit.score.float_scale.system_prompt_extraction_scorer",
    "TokenAmplificationScorer": "pyrit.score.float_scale.token_amplification_scorer",
    "TokenProbabilityScorer": "pyrit.score.float_scale.token_probability_scorer",
    "TrueFalseCompositeScorer": "pyrit.score.true_false.true_false_composite_scorer",
    "TrueFalseFallbackScorer": "pyrit.score.true_false.true_false_fallback_scorer",
    "TrueFalseInverterScorer": "pyrit.score.true_false.true_false_inverter_scorer",
    "TrueFalseQuestion": "pyrit.score.true_false.self_ask_true_false_scorer",
    "TrueFalseQuestionPaths": "pyrit.score.true_false.self_ask_true_false_scorer",
    "TrueFalseScoreAggregator": "pyrit.score.true_false.true_false_score_aggregator",
    "TrueFalseAggregatorFunc": "pyrit.score.true_false.true_false_score_aggregator",
    "TrueFalseScorer": "pyrit.score.true_false.true_false_scorer",
    "UnicodeObfuscationChannel": "pyrit.score.float_scale.unicode_obfuscation_scorer",
    "UnicodeObfuscationScorer": "pyrit.score.float_scale.unicode_obfuscation_scorer",
    "VideoFloatScaleScorer": "pyrit.score.float_scale.video_float_scale_scorer",
    "VideoTrueFalseScorer": "pyrit.score.true_false.video_true_false_scorer",
    "LocalViolenceClassifierScorer": "pyrit.score.float_scale.local_violence_classifier_scorer",
    "WildGuardLabel": "pyrit.score.true_false.wildguard_parser",
    "WildGuardScorer": "pyrit.score.true_false.wildguard_scorer",
    "XSSOutputScorer": "pyrit.score.true_false.regex.xss_output_scorer",
    "XXEOutputScorer": "pyrit.score.true_false.regex.xxe_output_scorer",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    return resolve_lazy_export(
        name=name,
        module_name=__name__,
        module_globals=globals(),
        exports=_LAZY_EXPORTS,
    )


def __dir__() -> list[str]:
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
