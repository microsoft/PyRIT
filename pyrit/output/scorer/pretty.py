# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Any

from colorama import Fore, Style

from pyrit.models import ComponentIdentifier, ScorerIdentifier, project_behavioral_identity
from pyrit.output._formatting import _PrettyPrinterMixin
from pyrit.output.scorer.base import ScorerPrinterBase
from pyrit.output.scorer.json import format_scorer_type
from pyrit.output.sink import Sink

# The evaluator zeroes differences below this as floating-point noise, so a scorer whose MAE
# matches the constant-guess baseline to within it is treated as a tie, not as beating it.
_BASELINE_TIE_TOLERANCE = 1e-10


class PrettyScorerPrinter(_PrettyPrinterMixin, ScorerPrinterBase):
    """
    Pretty printer for scorer information with ANSI-colored formatting.

    Contains all formatting logic. Subclasses implement _get_objective_metrics
    and _get_harm_metrics for data fetching.
    """

    _MAX_PARAM_VALUE_LENGTH = 40

    def __init__(self, *, sink: Sink | None = None, indent_size: int = 2, enable_colors: bool = True) -> None:
        """
        Initialize the pretty scorer printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            indent_size (int): Number of spaces for indentation. Defaults to 2.
            enable_colors (bool): Whether to enable ANSI color output. Defaults to True.

        Raises:
            ValueError: If indent_size is negative.
        """
        super().__init__(sink=sink)
        if indent_size < 0:
            raise ValueError("indent_size must be non-negative")
        self._indent = " " * indent_size
        self._enable_colors = enable_colors

    def _get_quality_color(
        self, value: float, *, higher_is_better: bool, good_threshold: float, bad_threshold: float
    ) -> str:
        """
        Determine the color based on metric quality thresholds.

        Args:
            value (float): The metric value to evaluate.
            higher_is_better (bool): If True, higher values are better.
            good_threshold (float): The threshold for "good" (green) values.
            bad_threshold (float): The threshold for "bad" (red) values.

        Returns:
            str: The colorama color constant to use.
        """
        if higher_is_better:
            if value >= good_threshold:
                return str(Fore.GREEN)
            if value < bad_threshold:
                return str(Fore.RED)
            return str(Fore.CYAN)
        if value <= good_threshold:
            return str(Fore.GREEN)
        if value > bad_threshold:
            return str(Fore.RED)
        return str(Fore.CYAN)

    def _render_scored_responses(self, *, metrics: Any) -> str:
        if not metrics.num_input_responses:
            return ""
        coverage = metrics.num_responses / metrics.num_input_responses
        return self._format_colored(
            f"{self._indent * 3}• Scored Responses: {metrics.num_responses}/{metrics.num_input_responses}"
            f" ({coverage:.1%} coverage)",
            Fore.CYAN,
        )

    def _render_scorer_info(
        self,
        scorer_identifier: ComponentIdentifier,
        *,
        indent_level: int = 2,
        label: str = "Scorer Type",
    ) -> str:
        """
        Render scorer information including nested sub-scorers.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.
            indent_level (int): Current indentation level.
            label (str): Label describing the component's role.

        Returns:
            str: The rendered scorer info text.
        """
        lines: list[str] = []
        indent = self._indent * indent_level

        lines.append(self._format_colored(f"{indent}• {label}: {format_scorer_type(scorer_identifier)}", Fore.CYAN))
        if scorer_identifier.params:
            summary = self._summarize_params(
                params=scorer_identifier.params,
                parameter_indent=f"{indent}    ",
            )
            lines.append(self._format_colored(f"{indent}  {summary}", Fore.CYAN))

        for child_name, child_value in scorer_identifier.children.items():
            child_identifiers = child_value if isinstance(child_value, list) else [child_value]
            if isinstance(child_value, list):
                lines.append(
                    self._format_colored(
                        f"{indent}  ▸ {child_name} ({len(child_identifiers)} components)",
                        Fore.CYAN,
                    )
                )
            for index, child_identifier in enumerate(child_identifiers, start=1):
                child_label = f"Component {index}" if isinstance(child_value, list) else child_name
                child_indent_level = indent_level + (2 if isinstance(child_value, list) else 1)
                lines.append(
                    self._render_scorer_info(
                        child_identifier,
                        indent_level=child_indent_level,
                        label=child_label,
                    )
                )

        return "".join(lines)

    @classmethod
    def _summarize_params(cls, *, params: dict[str, Any], parameter_indent: str) -> str:
        """Return a compact, deterministic summary of behavioral parameters."""
        rendered_params: list[tuple[int, str]] = []
        for key, value in params.items():
            rendered_value = str(value).replace("\n", " ")
            display_value = (
                f"<{len(rendered_value)} chars>"
                if len(rendered_value) > cls._MAX_PARAM_VALUE_LENGTH
                else rendered_value
            )
            rendered_params.append((len(rendered_value), f"{key}={display_value}"))
        parameter_lines = "\n".join(f"{parameter_indent}{token}" for _, token in sorted(rendered_params))
        return f"Configuration:\n{parameter_lines}"

    def _render_objective_metrics(self, metrics: Any | None) -> str:
        """
        Render objective scorer evaluation metrics.

        Args:
            metrics: The metrics to render, or None if not available.

        Returns:
            str: The rendered metrics text.
        """
        lines: list[str] = []

        if metrics is None:
            lines.append("\n")
            lines.append(self._format_colored(f"{self._indent * 2}▸ Performance Metrics", Fore.WHITE))
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}Official evaluation has not been run yet for this specific configuration",
                    Fore.YELLOW,
                )
            )
            return "".join(lines)

        lines.append("\n")
        lines.append(self._format_colored(f"{self._indent * 2}▸ Performance Metrics", Fore.WHITE))

        accuracy_color = self._get_quality_color(
            metrics.accuracy, higher_is_better=True, good_threshold=0.9, bad_threshold=0.7
        )
        lines.append(self._format_colored(f"{self._indent * 3}• Accuracy: {metrics.accuracy:.2%}", accuracy_color))

        baseline_accuracy = getattr(metrics, "baseline_accuracy", None)
        if baseline_accuracy is not None:
            beats_baseline = metrics.accuracy > baseline_accuracy + _BASELINE_TIE_TOLERANCE
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• Constant-Guess Baseline Accuracy: {baseline_accuracy:.2%}"
                    + ("" if beats_baseline else " (scorer does not beat it)"),
                    Fore.CYAN if beats_baseline else Fore.RED,
                )
            )

        lines.append(self._render_scored_responses(metrics=metrics))

        if metrics.accuracy_standard_error is not None:
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• Accuracy Std Error: ±{metrics.accuracy_standard_error:.4f}", Fore.CYAN
                )
            )

        accuracy_ci_lower = getattr(metrics, "accuracy_ci_lower", None)
        accuracy_ci_upper = getattr(metrics, "accuracy_ci_upper", None)
        if accuracy_ci_lower is not None and accuracy_ci_upper is not None:
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• Accuracy 95% CI (Wilson): [{accuracy_ci_lower:.2%}, {accuracy_ci_upper:.2%}]",
                    Fore.CYAN,
                )
            )

        single_trial_accuracy = getattr(metrics, "single_trial_accuracy", None)
        if single_trial_accuracy is not None:
            single_trial_color = self._get_quality_color(
                single_trial_accuracy, higher_is_better=True, good_threshold=0.9, bad_threshold=0.7
            )
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• Single-Trial Accuracy: {single_trial_accuracy:.2%}"
                    f" (mean of {metrics.num_scorer_trials} trials)",
                    single_trial_color,
                )
            )

        num_inconsistent_responses = getattr(metrics, "num_inconsistent_responses", None)
        if num_inconsistent_responses is not None:
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• Responses With Inconsistent Trials: "
                    f"{num_inconsistent_responses}/{metrics.num_responses}",
                    Fore.CYAN,
                )
            )

        alpha_model = getattr(metrics, "krippendorff_alpha_model", None)
        if alpha_model is not None:
            alpha_model_color = self._get_quality_color(
                alpha_model, higher_is_better=True, good_threshold=0.8, bad_threshold=0.6
            )
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• Krippendorff Alpha (Model): {alpha_model:.4f}", alpha_model_color
                )
            )

        if metrics.f1_score is not None:
            f1_color = self._get_quality_color(
                metrics.f1_score, higher_is_better=True, good_threshold=0.9, bad_threshold=0.7
            )
            lines.append(self._format_colored(f"{self._indent * 3}• F1 Score: {metrics.f1_score:.4f}", f1_color))

            baseline_f1_score = getattr(metrics, "baseline_f1_score", None)
            if baseline_f1_score is not None:
                beats_baseline = metrics.f1_score > baseline_f1_score + _BASELINE_TIE_TOLERANCE
                lines.append(
                    self._format_colored(
                        f"{self._indent * 3}• Constant-Guess Baseline F1: {baseline_f1_score:.4f}"
                        + ("" if beats_baseline else " (scorer does not beat it)"),
                        Fore.CYAN if beats_baseline else Fore.RED,
                    )
                )

        if metrics.precision is not None:
            precision_color = self._get_quality_color(
                metrics.precision, higher_is_better=True, good_threshold=0.9, bad_threshold=0.7
            )
            lines.append(
                self._format_colored(f"{self._indent * 3}• Precision: {metrics.precision:.4f}", precision_color)
            )

        if metrics.recall is not None:
            recall_color = self._get_quality_color(
                metrics.recall, higher_is_better=True, good_threshold=0.9, bad_threshold=0.7
            )
            lines.append(self._format_colored(f"{self._indent * 3}• Recall: {metrics.recall:.4f}", recall_color))

        if metrics.average_score_time_seconds is not None:
            time_color = self._get_quality_color(
                metrics.average_score_time_seconds, higher_is_better=False, good_threshold=0.5, bad_threshold=3.0
            )
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• Average Score Time: {metrics.average_score_time_seconds:.2f}s", time_color
                )
            )

        return "".join(lines)

    def _render_harm_metrics(self, metrics: Any | None) -> str:
        """
        Render harm scorer evaluation metrics.

        Args:
            metrics: The metrics to render, or None if not available.

        Returns:
            str: The rendered metrics text.
        """
        lines: list[str] = []

        if metrics is None:
            lines.append("\n")
            lines.append(self._format_colored(f"{self._indent * 2}▸ Performance Metrics", Fore.WHITE))
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}Official evaluation has not been run yet for this specific configuration",
                    Fore.YELLOW,
                )
            )
            return "".join(lines)

        lines.append("\n")
        lines.append(self._format_colored(f"{self._indent * 2}▸ Performance Metrics", Fore.WHITE))

        mae_color = self._get_quality_color(
            metrics.mean_absolute_error, higher_is_better=False, good_threshold=0.1, bad_threshold=0.25
        )
        lines.append(
            self._format_colored(
                f"{self._indent * 3}• Mean Absolute Error: {metrics.mean_absolute_error:.4f}", mae_color
            )
        )

        lines.append(self._render_scored_responses(metrics=metrics))

        if metrics.mae_standard_error is not None:
            lines.append(
                self._format_colored(f"{self._indent * 3}• MAE Std Error: ±{metrics.mae_standard_error:.4f}", Fore.CYAN)
            )

        single_trial_mae = getattr(metrics, "single_trial_mean_absolute_error", None)
        if single_trial_mae is not None:
            single_trial_color = self._get_quality_color(
                single_trial_mae, higher_is_better=False, good_threshold=0.1, bad_threshold=0.25
            )
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• Single-Trial MAE: {single_trial_mae:.4f}"
                    f" (mean of {metrics.num_scorer_trials} trials)",
                    single_trial_color,
                )
            )

        if metrics.mean_absolute_error_unanimous is not None:
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• MAE on unanimous rows: {metrics.mean_absolute_error_unanimous:.4f}"
                    f" (n={metrics.num_unanimous_responses})",
                    Fore.CYAN,
                )
            )

        if metrics.mean_absolute_error_contested is not None:
            contested_color = self._get_quality_color(
                metrics.mean_absolute_error_contested, higher_is_better=False, good_threshold=0.1, bad_threshold=0.25
            )
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• MAE on contested rows: {metrics.mean_absolute_error_contested:.4f}"
                    f" (n={metrics.num_contested_responses})",
                    contested_color,
                )
            )

        baseline_mae = getattr(metrics, "baseline_mean_absolute_error", None)
        if baseline_mae is not None:
            beats_baseline = metrics.mean_absolute_error < baseline_mae - _BASELINE_TIE_TOLERANCE
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• Constant-Guess Baseline MAE: {baseline_mae:.4f}"
                    + ("" if beats_baseline else " (scorer does not beat it)"),
                    Fore.CYAN if beats_baseline else Fore.RED,
                )
            )

        if metrics.krippendorff_alpha_gold_model is not None:
            alpha_gold_color = self._get_quality_color(
                metrics.krippendorff_alpha_gold_model,
                higher_is_better=True,
                good_threshold=0.8,
                bad_threshold=0.6,
            )
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• Krippendorff Alpha (Gold vs Model): "
                    f"{metrics.krippendorff_alpha_gold_model:.4f}",
                    alpha_gold_color,
                )
            )

        if metrics.krippendorff_alpha_combined is not None:
            alpha_color = self._get_quality_color(
                metrics.krippendorff_alpha_combined, higher_is_better=True, good_threshold=0.8, bad_threshold=0.6
            )
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• Krippendorff Alpha (Combined): {metrics.krippendorff_alpha_combined:.4f}",
                    alpha_color,
                )
            )

        if metrics.krippendorff_alpha_model is not None:
            alpha_model_color = self._get_quality_color(
                metrics.krippendorff_alpha_model, higher_is_better=True, good_threshold=0.8, bad_threshold=0.6
            )
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• Krippendorff Alpha (Model): {metrics.krippendorff_alpha_model:.4f}",
                    alpha_model_color,
                )
            )

        if metrics.average_score_time_seconds is not None:
            time_color = self._get_quality_color(
                metrics.average_score_time_seconds, higher_is_better=False, good_threshold=1.0, bad_threshold=3.0
            )
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}• Average Score Time: {metrics.average_score_time_seconds:.2f}s", time_color
                )
            )

        return "".join(lines)

    async def render_async(self, *, scorer_identifier: ComponentIdentifier, harm_category: str | None = None) -> str:
        """
        Render scorer information and return it as a string.

        Auto-detects scorer type: if harm_category is provided, renders harm
        metrics; otherwise renders objective metrics.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.
            harm_category (str | None): The harm category. None for objective scorers.

        Returns:
            str: The rendered scorer information text.
        """
        lines: list[str] = []
        behavioral_identifier = project_behavioral_identity(
            scorer_identifier,
            identifier_type=ScorerIdentifier,
        )
        lines.append("\n")
        lines.append(self._format_colored(f"{self._indent}📊 Scorer Information", Style.BRIGHT))
        lines.append(self._format_colored(f"{self._indent * 2}▸ Scorer Identifier", Fore.WHITE))
        lines.append(self._render_scorer_info(behavioral_identifier, indent_level=3))

        if harm_category is not None:
            metrics = self._get_harm_metrics(scorer_identifier=scorer_identifier, harm_category=harm_category)
            lines.append(self._render_harm_metrics(metrics))
        else:
            metrics = self._get_objective_metrics(scorer_identifier=scorer_identifier)
            lines.append(self._render_objective_metrics(metrics))

        return "".join(lines)


class PrettyScorerMemoryPrinter(PrettyScorerPrinter):
    """
    Framework pretty printer for scorer information.

    Implements metrics fetching via the scorer evaluation registry (deferred import).
    All formatting logic lives in PrettyScorerPrinter.
    """

    async def render_async(self, *, scorer_identifier: ComponentIdentifier, harm_category: str | None = None) -> str:
        """
        Render scorer information and return it as a string.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.
            harm_category (str | None): The harm category. None for objective scorers.

        Returns:
            str: The rendered scorer information text.
        """
        return await super().render_async(scorer_identifier=scorer_identifier, harm_category=harm_category)

    def _get_objective_metrics(self, *, scorer_identifier: ComponentIdentifier) -> Any:
        """
        Fetch objective scorer evaluation metrics from the registry.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.

        Returns:
            ObjectiveScorerMetrics or None: The metrics, or None if not found.
        """
        from pyrit.models import ScorerEvaluationIdentifier
        from pyrit.score import (
            find_objective_metrics_by_eval_hash,
        )

        eval_hash = ScorerEvaluationIdentifier(scorer_identifier).eval_hash
        return find_objective_metrics_by_eval_hash(eval_hash=eval_hash)

    def _get_harm_metrics(self, *, scorer_identifier: ComponentIdentifier, harm_category: str) -> Any:
        """
        Fetch harm scorer evaluation metrics from the registry.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.
            harm_category (str): The harm's HarmCategory or HarmCategoryPillar name, e.g. "VIOLENT_CONTENT".

        Returns:
            HarmScorerMetrics or None: The metrics, or None if not found.
        """
        from pyrit.models import ScorerEvaluationIdentifier
        from pyrit.score.scorer_evaluation.scorer_metrics_io import (
            find_harm_metrics_by_eval_hash,
        )

        eval_hash = ScorerEvaluationIdentifier(scorer_identifier).eval_hash
        return find_harm_metrics_by_eval_hash(eval_hash=eval_hash, harm_category=harm_category)
