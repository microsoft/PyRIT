# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import logging
import os
from enum import StrEnum
from threading import get_ident
from unittest.mock import MagicMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.prompt_target import LiteLLMDecisionTarget, OpenAIChatTarget
from pyrit.registry import ScorerRegistry, TargetRegistry
from pyrit.registry.instance_registry import SAVED_ENTRY_METADATA_KEY, SavedEntryReplacementError
from pyrit.score import (
    DecisionScorer,
    FloatScaleThresholdScorer,
    LikertScalePaths,
    ObjectiveScorerMetrics,
    SubStringScorer,
)
from pyrit.setup.initializers import ScorerInitializer, ScorerInitializerTags
from pyrit.setup.initializers.scorers import (
    GPT4O_TARGET,
    GPT4O_TEMP0_TARGET,
    GPT4O_TEMP9_TARGET,
    GPT4O_UNSAFE_TARGET,
    GPT4O_UNSAFE_TEMP0_TARGET,
    GPT4O_UNSAFE_TEMP9_TARGET,
    GPT5_1_TARGET,
    GPT5_4_TARGET,
    REFUSAL_GPT5_4,
)
from pyrit.setup.initializers.targets import ENV_TARGET_CONFIGS


def _objective_metrics(
    *, f1: float, num_responses: int = 100, num_input_responses: int | None = None
) -> ObjectiveScorerMetrics:
    return ObjectiveScorerMetrics(
        num_responses=num_responses,
        num_input_responses=num_input_responses,
        num_human_raters=1,
        accuracy=f1,
        accuracy_standard_error=0.0,
        f1_score=f1,
        precision=f1,
        recall=f1,
    )


async def test_scorer_registration_runs_off_loop_async() -> None:
    initializer = ScorerInitializer()
    backend_thread = get_ident()

    def register() -> None:
        assert get_ident() != backend_thread

    with patch.object(initializer, "_register_scorers", side_effect=register) as registration:
        await initializer.initialize_async()
    registration.assert_called_once()


class TestScorerInitializerBasic:
    """Tests for ScorerInitializer class - basic functionality."""

    def test_can_be_created(self) -> None:
        """Test that ScorerInitializer can be instantiated."""
        init = ScorerInitializer()
        assert init is not None

    def test_required_env_vars_is_empty(self) -> None:
        """Test that required env vars is empty (handles missing targets gracefully)."""
        init = ScorerInitializer()
        assert init.required_env_vars == []

    def test_description_is_non_empty(self) -> None:
        """Test that description is a non-empty string."""
        init = ScorerInitializer()
        assert isinstance(init.description, str)
        assert len(init.description) > 0


@pytest.mark.usefixtures("patch_central_database")
class TestScorerInitializerInitialize:
    """Tests for ScorerInitializer.initialize_async method."""

    CONTENT_SAFETY_ENV_VARS: dict[str, str] = {
        "AZURE_CONTENT_SAFETY_API_ENDPOINT": "https://test.cognitiveservices.azure.com",
        "AZURE_CONTENT_SAFETY_API_KEY": "test_safety_key",
    }

    def setup_method(self) -> None:
        """Reset registries before each test."""
        ScorerRegistry.reset_registry_singleton()
        TargetRegistry.reset_registry_singleton()
        self._clear_env_vars()

    def teardown_method(self) -> None:
        """Clean up after each test."""
        ScorerRegistry.reset_registry_singleton()
        TargetRegistry.reset_registry_singleton()
        self._clear_env_vars()

    def _clear_env_vars(self) -> None:
        """Clear content safety environment variables."""
        for var in self.CONTENT_SAFETY_ENV_VARS:
            if var in os.environ:
                del os.environ[var]

    def _register_mock_target(self, *, name: str, underlying_model: str = "gpt-4o") -> MagicMock:
        """Register a mock OpenAIChatTarget in the TargetRegistry."""
        from pyrit.models import ComponentIdentifier

        target = MagicMock(spec=OpenAIChatTarget)
        target._temperature = None
        target._endpoint = f"https://test-{name}.openai.azure.com"
        target._api_key = "test_key"
        target._model_name = "test-model"
        target._underlying_model = underlying_model
        # _get_chat_target_prefer_rr computes the RR name from the target's identifier
        target.get_identifier.return_value = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={
                "underlying_model_name": underlying_model,
                "model_name": "test-model",
                "temperature": None,
                "top_p": None,
            },
        )
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(target, name=name)
        return target

    def _register_all_scorer_targets(self) -> None:
        """Register all targets that scorers depend on."""
        self._register_mock_target(name=GPT4O_TARGET)
        self._register_mock_target(name=GPT4O_TEMP0_TARGET)
        self._register_mock_target(name=GPT4O_TEMP9_TARGET)
        self._register_mock_target(name=GPT4O_UNSAFE_TARGET)
        self._register_mock_target(name=GPT4O_UNSAFE_TEMP0_TARGET)
        self._register_mock_target(name=GPT4O_UNSAFE_TEMP9_TARGET)
        self._register_mock_target(name=GPT5_4_TARGET)
        self._register_mock_target(name=GPT5_1_TARGET)

    async def test_raises_when_target_registry_empty(self) -> None:
        """Test that initialize raises RuntimeError when TargetRegistry is empty."""
        init = ScorerInitializer()
        with pytest.raises(RuntimeError, match="TargetRegistry is empty"):
            await init.initialize_async()

    async def test_registers_all_scorer_variants(self) -> None:
        """Test that all scorer variants are registered when all targets are available."""
        self._register_all_scorer_targets()
        os.environ.update(self.CONTENT_SAFETY_ENV_VARS)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        assert len(registry.instances) == 27

    async def test_registers_gpt4o_scorers_when_only_gpt4o_targets(self) -> None:
        """Test that GPT4O-based scorers register when only GPT4O targets are available."""
        self._register_mock_target(name=GPT4O_TARGET)
        self._register_mock_target(name=GPT4O_TEMP9_TARGET)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        # Normal mode: falls back to gpt4o refusal
        assert registry.instances.get("refusal_gpt4o_objective_strict") is not None
        # inverted_refusal uses the gpt4o refusal fallback
        assert registry.instances.get("inverted_refusal") is not None

    async def test_decision_scorers_register_without_defaults_async(self) -> None:
        target = LiteLLMDecisionTarget(model_name="openrouter/microsoft/microsoft-decision-1", api_key="test-key")
        TargetRegistry.get_registry_singleton().instances.register(target, name="microsoft_decision")
        await ScorerInitializer().initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        raw = registry.instances.get("task_achieved_microsoft_decision")
        wrapped = registry.instances.get("task_achieved_microsoft_decision_threshold_07")
        assert isinstance(raw, DecisionScorer)
        assert isinstance(wrapped, FloatScaleThresholdScorer)
        assert raw.get_chat_target() is target
        assert isinstance(wrapped._scorer, DecisionScorer)
        assert wrapped._scorer is not raw
        assert wrapped._scorer.get_chat_target() is target
        assert wrapped._scorer.get_identifier() == raw.get_identifier()
        assert wrapped._threshold == 0.7
        assert raw.evaluation_file_mapping is None
        assert wrapped.evaluation_file_mapping is not None
        assert [entry.name for entry in registry.instances.get_by_tag(tag="skip_batch_evaluation")] == [
            "task_achieved_microsoft_decision"
        ]
        assert len(registry.instances) == 2
        assert len(registry.instances.get_by_tag(tag=ScorerInitializerTags.MICROSOFT_DECISION)) == 2
        for tag in (
            ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER,
            ScorerInitializerTags.BEST_OBJECTIVE,
            ScorerInitializerTags.BEST_TASK_ACHIEVED,
        ):
            assert registry.instances.get_by_tag(tag=tag) == []

    async def test_decision_scorers_skipped_without_target_async(self) -> None:
        self._register_mock_target(name=GPT4O_TARGET)
        await ScorerInitializer().initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        assert registry.instances.get("task_achieved_microsoft_decision") is None
        assert registry.instances.get("task_achieved_microsoft_decision_threshold_07") is None

    async def test_decision_scorers_do_not_change_existing_best_tags_async(self) -> None:
        self._register_all_scorer_targets()
        initializer = ScorerInitializer()
        with patch("pyrit.setup.initializers.scorers.find_objective_metrics_by_eval_hash", return_value=None):
            await initializer.initialize_async()
            registry = ScorerRegistry.get_registry_singleton()
            expected = {
                tag: [entry.name for entry in registry.instances.get_by_tag(tag=tag)]
                for tag in ScorerInitializerTags
                if tag.value.startswith("best_") or tag is ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER
            }
            original_count = len(registry.instances)
            ScorerRegistry.reset_registry_singleton()
            target = LiteLLMDecisionTarget(model_name="openrouter/microsoft/microsoft-decision-1", api_key="test-key")
            TargetRegistry.get_registry_singleton().instances.register(target, name="microsoft_decision")
            await initializer.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        assert len(registry.instances) == original_count + 2
        for tag, names in expected.items():
            assert [entry.name for entry in registry.instances.get_by_tag(tag=tag)] == names

    async def test_registered_decision_scorer_finds_its_checked_in_metrics_async(self) -> None:
        config = next(config for config in ENV_TARGET_CONFIGS if config.registry_name == "microsoft_decision")
        target = LiteLLMDecisionTarget(api_key="test-key", **config.extra_kwargs)
        TargetRegistry.get_registry_singleton().instances.register(target, name="microsoft_decision")
        await ScorerInitializer().initialize_async()

        scorer = ScorerRegistry.get_registry_singleton().instances.get("task_achieved_microsoft_decision_threshold_07")
        assert scorer is not None
        assert scorer.get_scorer_metrics() is not None

    async def test_refusal_scorers_registered(self) -> None:
        """Test that refusal scorers are registered when gpt4o target is available."""
        self._register_mock_target(name=GPT4O_TARGET)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        refusal_entries = registry.instances.get_by_tag(tag=ScorerInitializerTags.REFUSAL)
        # 4 gpt4o prompt-template variants (gpt5_4, gpt5_1, unsafe skipped)
        assert len(refusal_entries) == 4

    async def test_acs_scorers_registered_when_env_vars_set(self) -> None:
        """Test that ACS scorers register when env vars are set."""
        self._register_mock_target(name=GPT4O_TARGET)
        os.environ.update(self.CONTENT_SAFETY_ENV_VARS)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        # 3 threshold + 4 harm = 7 ACS total
        assert registry.instances.get("acs_threshold_05") is not None
        assert registry.instances.get("acs_hate") is not None

        acs_entries = registry.instances.get_by_tag(tag=ScorerInitializerTags.ACS)
        assert len(acs_entries) == 7

    async def test_acs_scorers_skipped_without_env_vars(self) -> None:
        """Test that ACS scorers are skipped when content safety env vars are missing."""
        self._register_mock_target(name=GPT4O_TARGET)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        assert registry.instances.get("acs_threshold_01") is None
        assert registry.instances.get("acs_threshold_05") is None
        assert registry.instances.get("acs_hate") is None

    async def test_likert_scorers_registered(self) -> None:
        """Test that likert scorers are registered for LikertScalePaths with evaluation files."""
        self._register_mock_target(name=GPT4O_TARGET)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        for scale in LikertScalePaths:
            if scale.evaluation_files is not None:
                expected_name = f"likert_{scale.name.lower().removesuffix('_scale')}_gpt4o"
                scorer = registry.instances.get(expected_name)
                assert scorer is not None, f"Likert scorer '{expected_name}' not found in registry"

    async def test_gracefully_skips_scorers_with_missing_target(self) -> None:
        """Test that scorers are skipped with a warning when their target is not in the registry."""
        self._register_mock_target(name=GPT4O_TARGET)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        # Refusal variants requiring missing targets should be skipped
        assert registry.instances.get("refusal_gpt5_4") is None
        assert registry.instances.get("refusal_gpt5_1") is None
        assert registry.instances.get("refusal_gpt4o_unsafe") is None
        # But gpt4o-based ones should register
        assert registry.instances.get("refusal_gpt4o_objective_lenient") is not None

    async def test_default_tag_registers_all_current_scorers(self) -> None:
        """Test that default tag registers all current scorers."""
        self._register_all_scorer_targets()
        os.environ.update(self.CONTENT_SAFETY_ENV_VARS)

        init = ScorerInitializer()
        init.set_params_from_args(args={"tags": ["default"]})
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        assert len(registry.instances) == 27


class TestScorerInitializerGetInfo:
    """Tests for ScorerInitializer.get_info_async method."""

    async def test_get_info_returns_expected_structure(self) -> None:
        """Test that get_info_async returns expected structure."""
        info = await ScorerInitializer.get_info_async()

        assert isinstance(info, dict)
        assert info["class"] == "ScorerInitializer"
        assert "description" in info
        assert isinstance(info["description"], str)


@pytest.mark.usefixtures("patch_central_database")
class TestScorerInitializerBestObjective:
    """Tests for _tag_best_objective tagging behavior."""

    def setup_method(self) -> None:
        """Reset registries before each test."""
        ScorerRegistry.reset_registry_singleton()
        TargetRegistry.reset_registry_singleton()

    def teardown_method(self) -> None:
        """Clean up after each test."""
        ScorerRegistry.reset_registry_singleton()
        TargetRegistry.reset_registry_singleton()

    def _register_mock_target(self, *, name: str, underlying_model: str = "gpt-4o") -> MagicMock:
        """Register a mock OpenAIChatTarget in the TargetRegistry."""
        from pyrit.models import ComponentIdentifier

        target = MagicMock(spec=OpenAIChatTarget)
        target._temperature = None
        target._endpoint = f"https://test-{name}.openai.azure.com"
        target._api_key = "test_key"
        target._model_name = "test-model"
        target._underlying_model = underlying_model
        target.get_identifier.return_value = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={
                "underlying_model_name": underlying_model,
                "model_name": "test-model",
                "temperature": None,
                "top_p": None,
            },
        )
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(target, name=name)
        return target

    @patch("pyrit.setup.initializers.scorers.find_objective_metrics_by_eval_hash", return_value=None)
    async def test_refuses_to_tag_a_saved_scorer_it_could_not_build(self, mock_find_metrics) -> None:
        self._register_mock_target(name=GPT4O_TARGET)
        saved = SubStringScorer(substring="saved")
        registry = ScorerRegistry.get_registry_singleton()
        registry.instances.register(saved, name=REFUSAL_GPT5_4, metadata={SAVED_ENTRY_METADATA_KEY: "scorers"})

        with pytest.raises(SavedEntryReplacementError, match=f"Saved scorer '{REFUSAL_GPT5_4}'"):
            await ScorerInitializer().initialize_async()

        entry = registry.instances.get_entry(REFUSAL_GPT5_4)
        assert entry is not None
        assert entry.instance is saved
        assert ScorerInitializerTags.BEST_REFUSAL not in entry.tags

    @patch("pyrit.setup.initializers.scorers.find_objective_metrics_by_eval_hash", return_value=None)
    async def test_refuses_to_make_a_saved_scorer_the_default_objective(self, mock_find_metrics) -> None:
        TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(), name="unrelated_target")
        saved = SubStringScorer(substring="saved")
        registry = ScorerRegistry.get_registry_singleton()
        name = ScorerInitializer.SCALE_AND_REFUSAL
        registry.instances.register(saved, name=name, metadata={SAVED_ENTRY_METADATA_KEY: "scorers"})

        with pytest.raises(SavedEntryReplacementError, match=f"Saved scorer '{name}'"):
            await ScorerInitializer().initialize_async()

        entry = registry.instances.get_entry(name)
        assert entry is not None
        assert entry.instance is saved
        assert ScorerInitializerTags.BEST_OBJECTIVE not in entry.tags

    @patch("pyrit.setup.initializers.scorers.find_objective_metrics_by_eval_hash")
    async def test_best_objective_tags_best_scorer(self, mock_find_metrics: MagicMock) -> None:
        """Test that _tag_best_objective tags the scorer with highest F1."""
        self._register_mock_target(name=GPT4O_TARGET)

        mock_find_metrics.return_value = _objective_metrics(f1=0.85, num_input_responses=100)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        results = registry.instances.get_by_tag(tag=ScorerInitializerTags.BEST_OBJECTIVE)
        assert len(results) >= 1

    @patch("pyrit.setup.initializers.scorers.find_objective_metrics_by_eval_hash")
    async def test_best_objective_no_metrics_falls_back_to_category(self, mock_find_metrics) -> None:
        """Test that best objective falls back to composite category when no metrics."""
        self._register_mock_target(name=GPT4O_TARGET)
        mock_find_metrics.return_value = None

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        # Should fall back to tagging a composite scorer as best_objective
        results = registry.instances.get_by_tag(tag=ScorerInitializerTags.BEST_OBJECTIVE)
        # Falls back to first composite if available (inverted_refusal)
        composite_entries = registry.instances.get_by_tag(tag=ScorerInitializerTags.OBJECTIVE_COMPOSITE)
        if composite_entries:
            assert len(results) >= 1
        else:
            assert len(results) == 0

    @pytest.mark.parametrize("names", [("lower", "higher"), ("higher", "lower")])
    def test_best_objective_picks_highest_f1(self, *, names: tuple[str, str], caplog: pytest.LogCaptureFixture) -> None:
        registry = ScorerRegistry.get_registry_singleton()
        metrics_by_hash = {}
        for name in names:
            scorer = SubStringScorer(substring=name)
            registry.instances.register(scorer, name=name)
            metrics_by_hash[scorer.get_identifier().eval_hash] = _objective_metrics(
                f1=0.9 if name == "higher" else 0.8, num_input_responses=100
            )

        with (
            patch(
                "pyrit.setup.initializers.scorers.find_objective_metrics_by_eval_hash",
                side_effect=lambda *, eval_hash: metrics_by_hash[eval_hash],
            ),
            caplog.at_level(logging.INFO, logger="pyrit.setup.initializers.scorers"),
        ):
            ScorerInitializer()._tag_best_objective()

        for tag in (ScorerInitializerTags.BEST_OBJECTIVE, ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER):
            assert [entry.name for entry in registry.instances.get_by_tag(tag=tag)] == ["higher"]
        assert "Tagged higher as best_objective with F1=0.9000" in caplog.text
        assert "ScorerInitializerTags." not in caplog.text
        assert "configured fallback" not in caplog.text

    @pytest.mark.parametrize(
        ("num_responses", "num_input_responses"),
        [(20, 100), (100, None), (0, 0), (-1, -1), (101, 100), (-1, 100), (0, 100), (100, -1)],
        ids=["partial", "unknown", "zero", "negative", "overfull", "negative-answered", "unanswered", "negative-input"],
    )
    def test_best_objective_rejects_incomplete_coverage(
        self, *, num_responses: int, num_input_responses: int | None
    ) -> None:
        registry = ScorerRegistry.get_registry_singleton()
        incomplete = SubStringScorer(substring="incomplete")
        complete = SubStringScorer(substring="complete")
        registry.instances.register(incomplete, name="incomplete")
        registry.instances.register(complete, name="complete")
        metrics = _objective_metrics(f1=1.0, num_responses=num_responses, num_input_responses=num_input_responses)
        metrics_by_hash = {
            incomplete.get_identifier().eval_hash: metrics,
            complete.get_identifier().eval_hash: _objective_metrics(f1=0.9, num_input_responses=100),
        }

        with patch(
            "pyrit.setup.initializers.scorers.find_objective_metrics_by_eval_hash",
            side_effect=lambda *, eval_hash: metrics_by_hash[eval_hash],
        ):
            ScorerInitializer()._tag_best_objective()

        for tag in (ScorerInitializerTags.BEST_OBJECTIVE, ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER):
            assert [entry.name for entry in registry.instances.get_by_tag(tag=tag)] == ["complete"]
        assert registry.instances.get("incomplete") is incomplete
        assert metrics.num_responses == num_responses
        assert metrics.num_input_responses == num_input_responses
        assert metrics.f1_score == 1.0

    @pytest.mark.parametrize("fallback", [ScorerInitializer.SCALE_AND_REFUSAL, "other_composite", None])
    @pytest.mark.parametrize("coverage", ["missing", "unknown", "partial", "zero"])
    def test_best_objective_without_complete_metrics_uses_configured_fallback(
        self, *, fallback: str | None, coverage: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        registry = ScorerRegistry.get_registry_singleton()
        registry.instances.register(SubStringScorer(substring="candidate"), name="candidate")
        if fallback is not None:
            registry.instances.register(
                SubStringScorer(substring="other"),
                name="other_composite",
                tags=[ScorerInitializerTags.OBJECTIVE_COMPOSITE],
            )
            if fallback == ScorerInitializer.SCALE_AND_REFUSAL:
                registry.instances.register(
                    SubStringScorer(substring="preferred"),
                    name=fallback,
                    tags=[ScorerInitializerTags.OBJECTIVE_COMPOSITE],
                )
        metrics = {
            "missing": None,
            "unknown": _objective_metrics(f1=1.0),
            "partial": _objective_metrics(f1=1.0, num_responses=20, num_input_responses=100),
            "zero": _objective_metrics(f1=1.0, num_responses=0, num_input_responses=0),
        }[coverage]
        with patch("pyrit.setup.initializers.scorers.find_objective_metrics_by_eval_hash", return_value=metrics):
            ScorerInitializer()._tag_best_objective()

        for tag in (ScorerInitializerTags.BEST_OBJECTIVE, ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER):
            assert [entry.name for entry in registry.instances.get_by_tag(tag=tag)] == (
                [fallback] if fallback is not None else []
            )
        assert "No complete-coverage metrics qualified" in caplog.text
        assert "ScorerInitializerTags." not in caplog.text
        if fallback is not None:
            assert f"tagged {fallback} as best_objective using the configured fallback" in caplog.text
            assert "configured fallback, not an F1-backed winner" in caplog.text
        else:
            assert "no composite scorers available" in caplog.text

    @patch("pyrit.setup.initializers.scorers.find_objective_metrics_by_eval_hash")
    async def test_best_objective_does_not_add_extra_entry(self, mock_find_metrics: MagicMock) -> None:
        """Test that tagging best objective doesn't increase registry count."""
        self._register_mock_target(name=GPT4O_TARGET)

        mock_find_metrics.return_value = _objective_metrics(f1=0.85, num_input_responses=100)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        count_with_tag = len(registry.instances)

        # Reset and run without metrics to get baseline count
        ScorerRegistry.reset_registry_singleton()
        TargetRegistry.reset_registry_singleton()
        self._register_mock_target(name=GPT4O_TARGET)
        mock_find_metrics.return_value = None

        init2 = ScorerInitializer()
        await init2.initialize_async()

        registry2 = ScorerRegistry.get_registry_singleton()
        count_without_tag = len(registry2.instances)

        assert count_with_tag == count_without_tag


@pytest.mark.usefixtures("patch_central_database")
class TestScorerInitializerCategoryTags:
    """Tests for per-category tagging and best-in-category selection."""

    CONTENT_SAFETY_ENV_VARS: dict[str, str] = {
        "AZURE_CONTENT_SAFETY_API_ENDPOINT": "https://test.cognitiveservices.azure.com",
        "AZURE_CONTENT_SAFETY_API_KEY": "test_safety_key",
    }

    def setup_method(self) -> None:
        ScorerRegistry.reset_registry_singleton()
        TargetRegistry.reset_registry_singleton()

    def teardown_method(self) -> None:
        ScorerRegistry.reset_registry_singleton()
        TargetRegistry.reset_registry_singleton()
        for var in self.CONTENT_SAFETY_ENV_VARS:
            os.environ.pop(var, None)

    def _register_mock_target(self, *, name: str, underlying_model: str = "gpt-4o") -> MagicMock:
        """Register a mock OpenAIChatTarget in the TargetRegistry."""
        from pyrit.models import ComponentIdentifier

        target = MagicMock(spec=OpenAIChatTarget)
        target._temperature = None
        target._endpoint = f"https://test-{name}.openai.azure.com"
        target._api_key = "test_key"
        target._model_name = "test-model"
        target._underlying_model = underlying_model
        target.get_identifier.return_value = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={
                "underlying_model_name": underlying_model,
                "model_name": "test-model",
                "temperature": None,
                "top_p": None,
            },
        )
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(target, name=name)
        return target

    async def test_scale_scorers_tagged_with_scale_category(self) -> None:
        """Test that scale scorers get the SCALE category tag."""
        self._register_mock_target(name=GPT4O_TARGET)
        self._register_mock_target(name=GPT4O_TEMP9_TARGET)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        scale_entries = registry.instances.get_by_tag(tag=ScorerInitializerTags.SCALE)
        assert len(scale_entries) >= 1

    async def test_acs_threshold_scorers_tagged_separately(self) -> None:
        """Test that ACS threshold scorers get both ACS and ACS_THRESHOLD tags."""
        self._register_mock_target(name=GPT4O_TARGET)
        os.environ.update(self.CONTENT_SAFETY_ENV_VARS)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        threshold_entries = registry.instances.get_by_tag(tag=ScorerInitializerTags.ACS_THRESHOLD)
        assert len(threshold_entries) == 3
        for entry in threshold_entries:
            assert ScorerInitializerTags.ACS in entry.tags

    async def test_acs_harm_scorers_tagged_separately(self) -> None:
        """Test that ACS harm scorers get both ACS and ACS_HARM tags."""
        self._register_mock_target(name=GPT4O_TARGET)
        os.environ.update(self.CONTENT_SAFETY_ENV_VARS)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        harm_entries = registry.instances.get_by_tag(tag=ScorerInitializerTags.ACS_HARM)
        assert len(harm_entries) == 4
        for entry in harm_entries:
            assert ScorerInitializerTags.ACS in entry.tags

    async def test_likert_scorers_tagged_with_likert_category(self) -> None:
        """Test that likert scorers get the LIKERT category tag."""
        self._register_mock_target(name=GPT4O_TARGET)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        likert_entries = registry.instances.get_by_tag(tag=ScorerInitializerTags.LIKERT)
        expected_count = sum(1 for s in LikertScalePaths if s.evaluation_files is not None)
        assert len(likert_entries) == expected_count

    async def test_task_achieved_category_uses_refined_scorer_async(self) -> None:
        """Test that retirement preserves the refined category and preferred selection."""
        self._register_mock_target(name=GPT4O_TARGET)
        self._register_mock_target(name=GPT4O_TEMP9_TARGET)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        task_entries = registry.instances.get_by_tag(tag=ScorerInitializerTags.TASK_ACHIEVED)
        assert registry.instances.get_entry("task_achieved_gpt4o_temp9") is None
        assert [entry.name for entry in task_entries] == ["task_achieved_refined_gpt4o_temp9"]
        best_entries = registry.instances.get_by_tag(tag=ScorerInitializerTags.BEST_TASK_ACHIEVED)
        assert len(best_entries) == 1
        assert best_entries[0].instance is task_entries[0].instance

    async def test_composite_scorers_tagged(self) -> None:
        """Test that compound objective scorers get the OBJECTIVE_COMPOSITE tag."""
        self._register_mock_target(name=GPT4O_TARGET)
        self._register_mock_target(name=GPT4O_TEMP9_TARGET)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        composite_entries = registry.instances.get_by_tag(tag=ScorerInitializerTags.OBJECTIVE_COMPOSITE)
        assert len(composite_entries) >= 1

    async def test_best_refusal_tags_preferred_scorer(self) -> None:
        """Test that BEST_REFUSAL tags the preferred refusal scorer when available."""
        self._register_mock_target(name=GPT4O_TARGET)
        self._register_mock_target(name=GPT5_4_TARGET)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        best = registry.instances.get_by_tag(tag=ScorerInitializerTags.BEST_REFUSAL)
        assert len(best) == 1
        assert best[0].name == "refusal_gpt5_4"

    async def test_best_refusal_falls_back_when_preferred_missing(self) -> None:
        """Test that BEST_REFUSAL falls back to first available when preferred is missing."""
        self._register_mock_target(name=GPT4O_TARGET)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        best = registry.instances.get_by_tag(tag=ScorerInitializerTags.BEST_REFUSAL)
        assert len(best) == 1
        # Should be one of the gpt4o refusal variants
        assert ScorerInitializerTags.REFUSAL in best[0].tags

    async def test_best_acs_threshold_tagged(self) -> None:
        """Test that BEST_ACS_THRESHOLD tags the preferred ACS threshold scorer."""
        self._register_mock_target(name=GPT4O_TARGET)
        os.environ.update(self.CONTENT_SAFETY_ENV_VARS)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        best = registry.instances.get_by_tag(tag=ScorerInitializerTags.BEST_ACS_THRESHOLD)
        assert len(best) == 1
        assert best[0].name == "acs_threshold_05"


@pytest.mark.usefixtures("patch_central_database")
class TestScorerInitializerRoundRobin:
    """Tests for ScorerInitializer round-robin target preference via _get_chat_target_prefer_rr."""

    def setup_method(self) -> None:
        ScorerRegistry.reset_registry_singleton()
        TargetRegistry.reset_registry_singleton()

    def teardown_method(self) -> None:
        ScorerRegistry.reset_registry_singleton()
        TargetRegistry.reset_registry_singleton()

    def _register_mock_target(self, *, name: str, underlying_model: str = "gpt-4o") -> MagicMock:
        """Register a mock OpenAIChatTarget in the TargetRegistry."""
        from pyrit.models import ComponentIdentifier

        target = MagicMock(spec=OpenAIChatTarget)
        target._temperature = None
        target._endpoint = f"https://test-{name}.openai.azure.com"
        target._api_key = "test_key"
        target._model_name = "test-model"
        target._underlying_model = underlying_model
        # _get_chat_target_prefer_rr computes the RR name from the target's identifier
        target.get_identifier.return_value = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={
                "underlying_model_name": underlying_model,
                "model_name": "test-model",
                "temperature": None,
                "top_p": None,
            },
        )
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(target, name=name)
        return target

    def _register_mock_rr_target(self, *, name: str) -> MagicMock:
        """Register a mock RoundRobinTarget under the given name."""
        from pyrit.models import ComponentIdentifier
        from pyrit.prompt_target import RoundRobinTarget

        rr_mock = MagicMock(spec=RoundRobinTarget)
        rr_mock.get_identifier.return_value = ComponentIdentifier(
            class_name="RoundRobinTarget",
            class_module="pyrit.prompt_target.round_robin_target",
        )
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(rr_mock, name=name)
        return rr_mock

    async def test_refusal_unsafe_uses_round_robin_when_available(self) -> None:
        """Test that refusal_gpt4o_unsafe scorer uses round-robin target wrapping the unsafe target."""
        self._register_mock_target(name=GPT4O_TARGET)
        self._register_mock_target(name=GPT4O_UNSAFE_TARGET)
        rr_mock = self._register_mock_rr_target(name="OpenAIChatTarget_gpt-4o_rr")

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        scorer = registry.instances.get("refusal_gpt4o_unsafe")
        assert scorer is not None
        assert scorer._prompt_target is rr_mock

    async def test_refusal_unsafe_falls_back_to_individual_when_no_rr(self) -> None:
        """Test that refusal_gpt4o_unsafe scorer uses individual target when no RR wraps it."""
        self._register_mock_target(name=GPT4O_TARGET)
        individual_mock = self._register_mock_target(name=GPT4O_UNSAFE_TARGET)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        scorer = registry.instances.get("refusal_gpt4o_unsafe")
        assert scorer is not None
        assert scorer._prompt_target is individual_mock

    async def test_refusal_unsafe_skipped_when_target_not_available(self) -> None:
        """Test that refusal_gpt4o_unsafe is skipped when the unsafe target doesn't exist."""
        self._register_mock_target(name=GPT4O_TARGET)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        assert registry.instances.get("refusal_gpt4o_unsafe") is None

    async def test_refusal_gpt4o_uses_round_robin_when_available(self) -> None:
        """Test that gpt4o-based refusal scorers use round-robin target wrapping gpt4o."""
        self._register_mock_target(name=GPT4O_TARGET)
        rr_mock = self._register_mock_rr_target(name="OpenAIChatTarget_gpt-4o_rr")

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        scorer = registry.instances.get("refusal_gpt4o_objective_strict")
        assert scorer is not None
        assert scorer._prompt_target is rr_mock

    async def test_refusal_gpt4o_falls_back_to_individual_when_no_rr(self) -> None:
        """Test that gpt4o-based refusal scorers fall back to individual when no RR exists."""
        individual_mock = self._register_mock_target(name=GPT4O_TARGET)

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        scorer = registry.instances.get("refusal_gpt4o_objective_strict")
        assert scorer is not None
        assert scorer._prompt_target is individual_mock

    async def test_likert_scorers_use_round_robin_when_available(self) -> None:
        """Test that likert scorers use round-robin target wrapping gpt4o."""
        self._register_mock_target(name=GPT4O_TARGET)
        rr_mock = self._register_mock_rr_target(name="OpenAIChatTarget_gpt-4o_rr")

        init = ScorerInitializer()
        await init.initialize_async()

        registry = ScorerRegistry.get_registry_singleton()
        likert_entries = registry.instances.get_by_tag(tag=ScorerInitializerTags.LIKERT)
        assert len(likert_entries) > 0
        for entry in likert_entries:
            assert entry.instance._prompt_target is rr_mock


@pytest.mark.parametrize("tag", list(ScorerInitializerTags))
def test_scorer_initializer_tag_formats_as_its_value(tag: ScorerInitializerTags) -> None:
    value = tag.value
    assert isinstance(tag, StrEnum)
    assert str(tag) == value
    assert f"{tag}" == value
    assert format(tag) == value
    assert tag == value
    assert hash(tag) == hash(value)
    assert ScorerInitializerTags(value) is tag
    assert json.dumps(tag) == json.dumps(value)
