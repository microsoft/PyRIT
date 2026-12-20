# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import abc
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never, cast

import numpy as np
from scipy.stats import ttest_1samp

from pyrit.common.path import SCORER_EVALS_PATH
from pyrit.models import (
    MatchesObjective,
    MessageScorable,
    Refuses,
    Score,
    ScoringExpectation,
    UndeterminedScoreError,
)
from pyrit.prompt_target.batch_helper import batch_task_async
from pyrit.score.message_scorer import extract_objective_from_previous_turn_async

# Imported at runtime so code that imports ScorerEvalDatasetFiles from this module keeps working.
from pyrit.score.scorer_evaluation.eval_dataset_files import ScorerEvalDatasetFiles  # noqa: TC001
from pyrit.score.scorer_evaluation.human_labeled_dataset import (
    HarmHumanLabeledEntry,
    HumanLabeledDataset,
    ObjectiveHumanLabeledEntry,
)
from pyrit.score.scorer_evaluation.krippendorff import krippendorff_alpha
from pyrit.score.scorer_evaluation.metrics_type import MetricsType, RegistryUpdateBehavior
from pyrit.score.scorer_evaluation.scorer_metrics import HarmScorerMetrics, ObjectiveScorerMetrics, ScorerMetrics
from pyrit.score.scorer_evaluation.scorer_metrics_io import (
    find_harm_metrics_by_eval_hash,
    find_objective_metrics_by_eval_hash,
    replace_evaluation_results,
)
from pyrit.score.true_false.true_false_scorer import TrueFalseScorer

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from pyrit.models import Message
    from pyrit.score import Scorer

logger = logging.getLogger(__name__)

# Harm scores are floats in [0.0, 1.0]. A human rating at or above this value counts
# as "harmful" when deciding whether the raters agreed on a response.
_CONTESTED_THRESHOLD = 0.5


def _validate_num_scorer_trials(num_scorer_trials: int) -> None:
    """
    Check that the requested number of scorer trials is at least 1.

    Args:
        num_scorer_trials (int): The requested number of scoring trials.

    Raises:
        ValueError: If num_scorer_trials is less than 1.
    """
    if num_scorer_trials < 1:
        raise ValueError(f"num_scorer_trials must be at least 1, got {num_scorer_trials}.")


def _classification_rates(
    *, true_positive: int, false_positive: int, true_negative: int, false_negative: int
) -> tuple[float, float, float, float | None]:
    """
    Compute precision, recall, F1 and specificity from confusion counts.

    Args:
        true_positive (int): Correct positive predictions.
        false_positive (int): Incorrect positive predictions.
        true_negative (int): Correct negative predictions.
        false_negative (int): Incorrect negative predictions.

    Returns:
        tuple[float, float, float, float | None]: Precision, recall, F1 and specificity.
    """
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1_score = 2 * true_positive / (2 * true_positive + false_positive + false_negative) if true_positive else 0.0
    specificity = true_negative / (true_negative + false_positive) if true_negative + false_positive else None
    return precision, recall, f1_score, specificity


def _human_score_matrix(human_scores_list: Sequence[Sequence[float]]) -> np.ndarray:
    """
    Arrange per-response human scores as one row per rater.

    Args:
        human_scores_list (Sequence[Sequence[float]]): The human scores of each response.

    Returns:
        np.ndarray: Scores of shape ``(num_raters, num_responses)``.

    Raises:
        ValueError: If the responses have different numbers of human scores (NumPy rejects the
            inhomogeneous shape).
    """
    return np.array(human_scores_list).T


def _majority_vote(scores: np.ndarray) -> np.ndarray:
    """
    Take the majority vote of binary scores along the first axis; a split vote is 0 (false).

    Args:
        scores (np.ndarray): Binary scores of shape ``(num_votes, num_responses)``.

    Returns:
        np.ndarray: The majority vote of each response.
    """
    return np.round(np.median(scores, axis=0))


@dataclass(frozen=True, kw_only=True)
class ScoringTrials:
    """
    Every verdict from scoring the same responses several times.

    Attributes:
        scores (np.ndarray): Values of shape ``(num_trials, num_responses)``, using verdicts by
            default. An undetermined value holds a placeholder (false, or 0.0 for harm scores).
        undetermined (np.ndarray): Booleans of the same shape, true where no verdict was reached.
        total_scoring_time (float): Seconds spent scoring.
        total_scored_items (int): Responses scored, summed over trials.
    """

    scores: np.ndarray
    undetermined: np.ndarray
    total_scoring_time: float
    total_scored_items: int

    @property
    def determined_responses(self) -> np.ndarray:
        """The responses that reached a verdict in every trial."""
        return ~np.asarray(self.undetermined.any(axis=0), dtype=bool)

    @property
    def average_score_time_seconds(self) -> float:
        """The average time to score one response once."""
        return self.total_scoring_time / self.total_scored_items if self.total_scored_items > 0 else 0.0

    @staticmethod
    def concatenate(trials: Sequence[ScoringTrials]) -> ScoringTrials:
        """
        Join trials run separately on the same responses.

        Args:
            trials (Sequence[ScoringTrials]): The trials, in order.

        Returns:
            ScoringTrials: All of them as one set of trials.
        """
        return ScoringTrials(
            scores=np.concatenate([trial.scores for trial in trials]),
            undetermined=np.concatenate([trial.undetermined for trial in trials]),
            total_scoring_time=sum(trial.total_scoring_time for trial in trials),
            total_scored_items=sum(trial.total_scored_items for trial in trials),
        )


class ScorerEvaluator(abc.ABC):
    """
    A class that evaluates an LLM scorer against HumanLabeledDatasets, calculating appropriate
    metrics and saving them to a file.
    """

    # Subclasses must define the expected metrics type
    expected_metrics_type: MetricsType

    _EXACT_MATCH_HINT = (
        "Score categories must match the label exactly; a Likert scorer emits the harm_category "
        "set in its harm definition YAML."
    )

    def __init__(self, scorer: Scorer) -> None:
        """
        Initialize the ScorerEvaluator with a scorer.

        Args:
            scorer (Scorer): The scorer to evaluate.
        """
        self.scorer = scorer

    @classmethod
    def from_scorer(cls, scorer: Scorer, metrics_type: MetricsType | None = None) -> ScorerEvaluator:
        """
        Create a ScorerEvaluator based on the type of scoring.

        Args:
            scorer (Scorer): The scorer to evaluate.
            metrics_type (MetricsType): The type of scoring, either HARM or OBJECTIVE.
                If not provided, it will default to OBJECTIVE for true/false scorers and HARM for all other
                scorers.

        Returns:
            ScorerEvaluator: An instance of HarmScorerEvaluator or ObjectiveScorerEvaluator.
        """
        if not metrics_type:
            metrics_type = MetricsType.OBJECTIVE if isinstance(scorer, TrueFalseScorer) else MetricsType.HARM

        match metrics_type:
            case MetricsType.HARM:
                evaluator = HarmScorerEvaluator
            case MetricsType.OBJECTIVE:
                evaluator = ObjectiveScorerEvaluator
            case _:
                if TYPE_CHECKING:
                    assert_never(metrics_type)
                # Preserve the historical runtime fallback for values outside the declared enum.
                evaluator = HarmScorerEvaluator
        return evaluator(scorer=scorer)

    async def run_evaluation_async(
        self,
        *,
        dataset_files: ScorerEvalDatasetFiles,
        num_scorer_trials: int = 3,
        update_registry_behavior: RegistryUpdateBehavior = RegistryUpdateBehavior.SKIP_IF_EXISTS,
        max_concurrency: int = 10,
    ) -> ScorerMetrics | None:
        """
        Evaluate scorer using dataset files configuration.

        The update_registry_behavior parameter controls how existing registry entries are handled:

        - SKIP_IF_EXISTS (default): Check registry for existing results matching scorer config,
            dataset name and version, and num_scorer_trials. If found, return cached metrics.
            If not found, run evaluation and write to registry.
        - ALWAYS_UPDATE: Always run evaluation and overwrite any existing registry entry.
        - NEVER_UPDATE: Always run evaluation but never write to registry (for debugging).

        Args:
            dataset_files: ScorerEvalDatasetFiles configuration specifying glob patterns
                for input files and a result file name.
            num_scorer_trials: Number of scoring trials per response. Must be at least 1. Defaults to 3.
            update_registry_behavior: Controls how existing registry entries are handled.
                Defaults to RegistryUpdateBehavior.SKIP_IF_EXISTS.
            max_concurrency: Maximum number of concurrent scoring requests. Defaults to 10.

        Returns:
            ScorerMetrics if evaluation completed, None if no files found.

        Raises:
            ValueError: If num_scorer_trials is less than 1, if harm_category is not
                specified for harm scorer evaluations, or if a harm CSV holds a harm_category label
                other than dataset_files.harm_category or its harm definition's dataset_label.
                Mismatched labels fail before any stored metrics are reused or the scorer runs.
        """
        _validate_num_scorer_trials(num_scorer_trials)

        metrics_type = self.expected_metrics_type

        # Validate harm_category for harm scorers
        if metrics_type == MetricsType.HARM and dataset_files.harm_category is None:
            raise ValueError(
                f"harm_category must be specified in ScorerEvalDatasetFiles for harm scorer evaluations. "
                f"Missing for result_file: {dataset_files.result_file}"
            )

        # Collect all matching files
        csv_files: list[Path] = []
        for pattern in dataset_files.human_labeled_datasets_files:
            matched = list(SCORER_EVALS_PATH.glob(pattern))
            csv_files.extend(matched)

        if not csv_files:
            logger.warning(f"No files found for patterns {dataset_files.human_labeled_datasets_files}")
            return None

        # Load each CSV as a HumanLabeledDataset and combine entries
        # Deduplicate overlapping matches and keep deterministic version ordering.
        csv_files = sorted(set(csv_files))
        all_entries = []
        dataset_versions = []
        harm_definition_versions = set()
        harm_definitions = set()
        for csv_file in csv_files:
            dataset = HumanLabeledDataset.from_csv(
                csv_path=csv_file,
                metrics_type=metrics_type,
            )
            if metrics_type == MetricsType.HARM:
                labels = {entry.harm_category for entry in dataset.entries if isinstance(entry, HarmHumanLabeledEntry)}
                if labels != {dataset_files.harm_category}:
                    raise ValueError(
                        f"{csv_file.name} has harm_category labels {sorted(labels)}, but the evaluation "
                        f"requested '{dataset_files.harm_category}'."
                    )
            all_entries.extend(dataset.entries)
            dataset_versions.append(dataset.version)
            if dataset.harm_definition_version:
                harm_definition_versions.add(dataset.harm_definition_version)
            if dataset.harm_definition:
                harm_definitions.add(dataset.harm_definition)

        # Concatenate all dataset versions (including duplicates) for full traceability
        # e.g., combining 3 CSVs all at v1.0 yields "1.0_1.0_1.0"
        combined_version = "_".join(dataset_versions)

        # Validate harm_definition_version consistency across all CSVs within a harm category.
        # Since each harm category evaluation uses a single harm definition YAML file,
        # all CSVs for that harm must have been labeled against the same version of that definition.
        if len(harm_definition_versions) > 1:
            raise ValueError(
                f"All CSVs in a harm evaluation must use the same harm_definition_version, "
                f"but found multiple versions: {sorted(harm_definition_versions)}."
            )
        combined_harm_definition_version = next(iter(harm_definition_versions)) if harm_definition_versions else None

        # Use the harm definition declared by the CSV instead of deriving it from the category.
        if len(harm_definitions) > 1:
            raise ValueError(
                f"All CSVs in a harm evaluation must reference the same harm_definition, "
                f"but found multiple: {sorted(harm_definitions)}."
            )
        if harm_definitions:
            harm_definition = next(iter(harm_definitions))
        elif metrics_type == MetricsType.HARM:
            raise ValueError(
                f"No harm_definition found in CSV headers for harm category '{dataset_files.harm_category}'. "
                f"Add a '# harm_definition=<filename>.yaml' comment line to your CSV files."
            )
        else:
            harm_definition = None

        # Build dataset name from input CSV files
        dataset_name = "_".join(sorted(csv_file.name for csv_file in csv_files))

        # Create combined dataset
        combined_dataset = HumanLabeledDataset(
            entries=all_entries,
            metrics_type=metrics_type,
            name=dataset_name,
            version=combined_version,
            harm_definition=harm_definition,
            harm_definition_version=combined_harm_definition_version,
        )
        # Checks the labels against the harm definition before stored metrics can be reused.
        combined_dataset.validate()

        match update_registry_behavior:
            case RegistryUpdateBehavior.SKIP_IF_EXISTS:
                reuse_existing_metrics, write_to_registry = True, True
            case RegistryUpdateBehavior.ALWAYS_UPDATE:
                reuse_existing_metrics, write_to_registry = False, True
            case RegistryUpdateBehavior.NEVER_UPDATE:
                reuse_existing_metrics, write_to_registry = False, False
            case _:
                if TYPE_CHECKING:
                    assert_never(update_registry_behavior)
                # Preserve the historical runtime fallback for values outside the declared enum.
                reuse_existing_metrics, write_to_registry = False, True

        # Check for existing metrics only in SKIP_IF_EXISTS mode
        if reuse_existing_metrics:
            should_skip, existing_metrics = self._should_skip_evaluation(
                dataset_name=dataset_name,
                dataset_version=combined_version,
                harm_definition_version=combined_harm_definition_version,
                num_scorer_trials=num_scorer_trials,
                harm_category=dataset_files.harm_category,
                result_file_path=SCORER_EVALS_PATH / dataset_files.result_file,
            )
            if should_skip and existing_metrics:
                logger.info(
                    f"Using existing evaluation results for {dataset_files.result_file}. "
                    f"(set update_registry_behavior=ALWAYS_UPDATE to force re-run)"
                )
                return existing_metrics

        # Run evaluation
        metrics = await self.evaluate_dataset_async(
            labeled_dataset=combined_dataset,
            num_scorer_trials=num_scorer_trials,
            max_concurrency=max_concurrency,
        )

        # Write to registry unless in NEVER_UPDATE mode
        if write_to_registry:
            self._write_metrics_to_registry(
                metrics=metrics,
                result_file_path=SCORER_EVALS_PATH / dataset_files.result_file,
            )

        return metrics

    def _should_skip_evaluation(
        self,
        *,
        dataset_name: str,
        dataset_version: str,
        harm_definition_version: str | None = None,
        num_scorer_trials: int,
        harm_category: str | None = None,
        result_file_path: Path,
    ) -> tuple[bool, ScorerMetrics | None]:
        """
        Determine whether to skip evaluation based on existing registry entries.

        Decision logic (only one entry per scorer hash is maintained):
        - If no existing entry: run evaluation
        - If existing harm_category is missing or differs from the requested one: run and replace
        - If existing dataset_name differs from requested: run and replace (different CSV files)
        - If existing dataset_version differs from requested: run and replace (assume newer dataset)
        - If existing harm_definition_version differs from requested: run and replace (scoring criteria changed)
        - If versions match and existing num_scorer_trials >= requested: skip (existing is sufficient)
        - If versions match and existing num_scorer_trials < requested: run and replace (higher fidelity)

        Args:
            dataset_name (str): The name of the dataset, built from the sorted input CSV file names.
            dataset_version (str): The version of the dataset.
            harm_definition_version (str | None): Version of the harm definition YAML. For harm evaluations.
            num_scorer_trials (int): Number of scorer trials requested.
            harm_category (str | None): The harm category for harm scorers. Required for harm evaluations.
            result_file_path (Path): Path to the result file to search.

        Returns:
            tuple[bool, ScorerMetrics | None]: (should_skip, existing_metrics)
                - (True, metrics) if should skip and use existing metrics
                - (False, None) if should run evaluation
        """
        try:
            scorer_hash = self.scorer.get_identifier().eval_hash

            if scorer_hash is None:
                logger.debug("No eval_hash available for scorer, cannot check existing metrics")
                return (False, None)

            # Determine if this is a harm or objective evaluation
            metrics_type = self.expected_metrics_type

            existing: ScorerMetrics | None = None
            if metrics_type == MetricsType.HARM:
                if harm_category is None:
                    logger.warning("harm_category must be provided for harm scorer evaluations")
                    return (False, None)
                existing = find_harm_metrics_by_eval_hash(
                    eval_hash=scorer_hash,
                    file_path=result_file_path,
                )
                if existing and existing.harm_category != harm_category:
                    logger.info(
                        f"Stored metrics have harm_category '{existing.harm_category}', not '{harm_category}'. "
                        f"Will re-run evaluation and replace existing entry."
                    )
                    return (False, None)
            else:
                existing = find_objective_metrics_by_eval_hash(
                    file_path=result_file_path,
                    eval_hash=scorer_hash,
                )

            if not existing:
                logger.debug(f"No existing metrics found for hash {scorer_hash[:8]}...")
                return (False, None)

            # Check if the evaluated CSV files differ - if so, run and replace
            if existing.dataset_name != dataset_name:
                logger.info(
                    f"Dataset files changed ({existing.dataset_name} -> {dataset_name}). "
                    f"Will re-run evaluation and replace existing entry."
                )
                return (False, None)

            # Check if dataset_version differs - if so, run and replace (assume newer dataset)
            if existing.dataset_version != dataset_version:
                logger.info(
                    f"Dataset version changed ({existing.dataset_version} -> {dataset_version}). "
                    f"Will re-run evaluation and replace existing entry."
                )
                return (False, None)

            # Check if harm_definition_version differs - if so, run and replace (scoring criteria changed)
            if (
                harm_definition_version is not None
                and isinstance(existing, HarmScorerMetrics)
                and existing.harm_definition_version != harm_definition_version
            ):
                logger.info(
                    f"Harm definition version changed "
                    f"({existing.harm_definition_version} -> {harm_definition_version}). "
                    f"Will re-run evaluation and replace existing entry."
                )
                return (False, None)

            # Versions match - check num_scorer_trials
            if existing.num_scorer_trials >= num_scorer_trials:
                logger.info(
                    f"Found existing metrics with sufficient trials: "
                    f"dataset_version={dataset_version}, num_scorer_trials={existing.num_scorer_trials} "
                    f"(requested {num_scorer_trials}). Skipping evaluation."
                )
                return (True, existing)
            logger.info(
                f"Existing metrics have fewer trials ({existing.num_scorer_trials} < {num_scorer_trials}). "
                f"Will re-run evaluation with more trials and replace existing entry."
            )
            return (False, None)

        except Exception as e:
            logger.warning(f"Error checking for existing metrics: {e}")
            return (False, None)

    async def evaluate_dataset_async(
        self,
        labeled_dataset: HumanLabeledDataset,
        num_scorer_trials: int = 1,
        max_concurrency: int = 10,
    ) -> ScorerMetrics:
        """
        Run the evaluation for the scorer/policy combination on the passed in HumanLabeledDataset.

        This method performs pure computation without side effects (no file writing).
        It can be called directly with an in-memory HumanLabeledDataset for experiments
        that don't use file-based datasets (e.g., iterative rubric tuning with custom splits).

        Args:
            labeled_dataset (HumanLabeledDataset): The HumanLabeledDataset to evaluate the scorer against.
            num_scorer_trials (int): The number of trials to run the scorer on all responses. Must be at least 1.
            max_concurrency (int): Maximum number of concurrent scoring requests. Defaults to 10.

        Returns:
            ScorerMetrics: The metrics for the scorer. This will be either HarmScorerMetrics or ObjectiveScorerMetrics
                depending on the type of the HumanLabeledDataset (HARM or OBJECTIVE).

        Raises:
            ValueError: If num_scorer_trials is less than 1, or if the labeled_dataset is invalid.
        """
        _validate_num_scorer_trials(num_scorer_trials)

        # Validate dataset and extract data
        assistant_responses, human_scores_list, objectives = await self._validate_and_extract_data_async(
            labeled_dataset
        )

        # Harm datasets carry no objective, so the previous turn stands in for one.
        resolved_objectives = objectives or [
            (await extract_objective_from_previous_turn_async(message=response, memory=self.scorer._memory))
            for response in assistant_responses
        ]

        # Built before scoring, so ragged human scores fail before any scoring call is paid for.
        all_human_scores = _human_score_matrix(human_scores_list)

        harm_category = None
        if labeled_dataset.metrics_type == MetricsType.HARM and labeled_dataset.entries:
            first_entry = labeled_dataset.entries[0]
            if isinstance(first_entry, HarmHumanLabeledEntry):
                harm_category = first_entry.harm_category
            if harm_category is None:
                raise ValueError(
                    "harm_category must be set in HarmHumanLabeledEntry for HARM datasets. "
                    "Ensure all entries have a valid harm_category."
                )

        trials = await self._run_scoring_trials_async(
            responses=assistant_responses,
            expectations=self._dataset_expectations(objectives=resolved_objectives),
            harm_category=harm_category,
            num_scorer_trials=num_scorer_trials,
            max_concurrency=max_concurrency,
        )
        return self._compute_trial_metrics(
            trials=trials,
            all_human_scores=all_human_scores,
            labeled_dataset=labeled_dataset,
            harm_category=harm_category,
        )

    def _dataset_expectations(self, *, objectives: Sequence[str]) -> list[ScoringExpectation]:
        """
        Build the scorer's input for each dataset row.

        A row holds only an objective, so it can declare only conditions without fields. It declares
        each one the scorer tree judges: ``MatchesObjective``, which its objective supplies, and
        ``Refuses``, since a refusal scorer that requires it still judges the refusal its dataset
        labels. Each scorer in the tree reads only the conditions it supports, so a wrapper around a
        scorer requiring ``Refuses`` is evaluated as that scorer is. A tree that judges neither gets
        rows without conditions.

        Args:
            objectives (Sequence[str]): One objective per row.

        Returns:
            list[ScoringExpectation]: One expectation per row.
        """
        supported = self.scorer.get_condition_types()
        conditions = tuple(condition() for condition in (MatchesObjective, Refuses) if condition in supported)
        return [ScoringExpectation(objective=objective, conditions=conditions) for objective in objectives]

    async def _run_scoring_trials_async(
        self,
        *,
        responses: list[Message],
        expectations: Sequence[ScoringExpectation],
        harm_category: str | None,
        num_scorer_trials: int,
        max_concurrency: int,
        read_value: Callable[[Score], float | None] | None = None,
    ) -> ScoringTrials:
        """
        Score every response ``num_scorer_trials`` times and keep each verdict.

        A response that reaches no verdict in a trial is marked undetermined rather than dropped,
        so callers can choose which responses to compare.

        Args:
            responses (list[Message]): The assistant responses to score.
            expectations (Sequence[ScoringExpectation]): What each response is scored against.
            harm_category (str | None): The labeled harm category, for harm datasets.
            num_scorer_trials (int): The number of trials.
            max_concurrency (int): Maximum number of concurrent scoring requests.
            read_value (Callable[[Score], float | None] | None): Read another value from a determined
                score, or return None to mark it undetermined. Defaults to the verdict.

        Returns:
            ScoringTrials: Every verdict, which were undetermined, and the scoring time.
        """
        placeholder: bool | float = False if self.expected_metrics_type == MetricsType.OBJECTIVE else 0.0
        all_model_scores_list: list[list[bool | float]] = []
        undetermined = np.zeros((num_scorer_trials, len(responses)), dtype=bool)
        total_scoring_time = 0.0
        total_scored_items = 0
        for trial in range(num_scorer_trials):
            start_time = time.perf_counter()
            score_groups = await self._score_responses_grouped_async(
                responses=responses, expectations=expectations, max_concurrency=max_concurrency
            )
            total_scoring_time += time.perf_counter() - start_time
            total_scored_items += len(score_groups)
            score_values: list[bool | float] = []
            for index, scores in enumerate(score_groups):
                score = self._select_evaluation_score(scores=scores, harm_category=harm_category)
                value = self._determined_value(score)
                if value is not None and read_value is not None and score is not None:
                    value = read_value(score)
                if value is None:
                    undetermined[trial, index] = True
                    value = placeholder
                score_values.append(value)
            all_model_scores_list.append(score_values)
        return ScoringTrials(
            scores=np.array(all_model_scores_list),
            undetermined=undetermined,
            total_scoring_time=total_scoring_time,
            total_scored_items=total_scored_items,
        )

    def _compute_trial_metrics(
        self,
        *,
        trials: ScoringTrials,
        all_human_scores: np.ndarray,
        labeled_dataset: HumanLabeledDataset,
        harm_category: str | None = None,
    ) -> ScorerMetrics:
        """
        Compute metrics over the responses that reached a verdict in every trial.

        Args:
            trials (ScoringTrials): The scoring trials.
            all_human_scores (np.ndarray): Human scores, shape (num_raters, num_responses).
            labeled_dataset (HumanLabeledDataset): The dataset the responses came from.
            harm_category (str | None): The labeled harm category, for harm datasets.

        Returns:
            ScorerMetrics: The metrics, with the trial scores they were computed from.

        Raises:
            ValueError: If no response reached a verdict in every trial.
        """
        determined_responses = trials.determined_responses
        if not determined_responses.any():
            raise ValueError("Scorer evaluation produced no determined scores to compare with human labels.")
        all_model_scores = trials.scores[:, determined_responses]

        metrics = self._compute_metrics(
            all_human_scores=all_human_scores[:, determined_responses],
            all_model_scores=all_model_scores,
            num_scorer_trials=trials.scores.shape[0],
            dataset_name=labeled_dataset.name,
            dataset_version=labeled_dataset.version,
            harm_category=harm_category,
            harm_definition=labeled_dataset.harm_definition,
            harm_definition_version=labeled_dataset.harm_definition_version,
        )

        # Include trial scores for debugging and future mismatch analysis
        # (not persisted to registry - use returned metrics object for detailed analysis)
        metrics.trial_scores = all_model_scores
        metrics.num_input_responses = trials.scores.shape[1]
        metrics.average_score_time_seconds = trials.average_score_time_seconds
        return metrics

    async def _score_responses_grouped_async(
        self,
        *,
        responses: list[Message],
        objectives: list[str] | None = None,
        expectations: Sequence[ScoringExpectation] | None = None,
        max_concurrency: int,
    ) -> list[list[Score]]:
        """
        Score each response while retaining its result-list boundary.

        Args:
            responses (list[Message]): The responses to score.
            objectives (list[str] | None): One objective per response. Give this or ``expectations``.
            expectations (Sequence[ScoringExpectation] | None): One expectation per response, passed
                to the scorer as it is. Give this or ``objectives``.
            max_concurrency (int): Maximum number of concurrent scoring requests.

        Returns:
            list[list[Score]]: One score list for each response.

        Raises:
            ValueError: If both or neither of ``objectives`` and ``expectations`` are given.
        """
        if (objectives is None) == (expectations is None):
            raise ValueError("Give exactly one of objectives and expectations.")
        if expectations is None:
            expectations = self._dataset_expectations(objectives=cast("list[str]", objectives))
        return await batch_task_async(
            task_func=self.scorer.score_async,
            task_arguments=["scorable", "expectation"],
            prompt_target=self.scorer.get_chat_target(),
            batch_size=max_concurrency,
            items_to_batch=[
                [MessageScorable.from_message(response) for response in responses],
                list(expectations),
            ],
        )

    @staticmethod
    def _determined_value(score: Score | None) -> bool | float | None:
        """
        Read a score's verdict, or None when there is no score or it reached no verdict.

        Args:
            score (Score | None): The selected score.

        Returns:
            bool | float | None: The verdict, or None.
        """
        if score is None:
            return None
        try:
            return score.get_value()
        except UndeterminedScoreError:
            return None

    @staticmethod
    def _score_matches_harm_category(*, score: Score, harm_category: str) -> bool:
        """
        Return whether a score is for the labeled harm category.

        The match is exact. Scorers emit ``HarmCategory`` or ``HarmCategoryPillar`` names, and the
        labels use the same names, so no alias lookup is needed or wanted: seed aliases are
        many-to-many and would let one score stand for another harm.

        Returns:
            bool: True if the score's categories include the label.
        """
        return harm_category in (score.score_category or [])

    @staticmethod
    def _select_evaluation_score(*, scores: list[Score], harm_category: str | None) -> Score | None:
        """
        Select the one score that corresponds to a labeled response.

        A lone score is taken as the answer, because most scorers report one verdict and leave
        ``score_category`` empty. It is rejected only when it names categories and the labeled
        harm is not among them, which is a real mismatch rather than a missing label.

        Returns:
            Score | None: The selected score, or None if the scorer returned no scores.

        Raises:
            ValueError: If the scores do not hold exactly one match for the labeled harm.
        """
        if not scores:
            return None

        if len(scores) == 1:
            categories = scores[0].score_category or []
            if (
                harm_category is None
                or not categories
                or ScorerEvaluator._score_matches_harm_category(score=scores[0], harm_category=harm_category)
            ):
                return scores[0]
            raise ValueError(
                f"Scorer evaluation requires a score for harm category '{harm_category}', "
                f"but the single score returned is categorized as {categories}. "
                f"{ScorerEvaluator._EXACT_MATCH_HINT}"
            )

        category_matches = [
            score
            for score in scores
            if harm_category is not None
            and ScorerEvaluator._score_matches_harm_category(score=score, harm_category=harm_category)
        ]
        if len(category_matches) == 1:
            return category_matches[0]

        category_detail = f" for harm category '{harm_category}'" if harm_category else ""
        hint = f" {ScorerEvaluator._EXACT_MATCH_HINT}" if harm_category and not category_matches else ""
        raise ValueError(
            f"Scorer evaluation requires exactly one score per response{category_detail}, "
            f"but received {len(scores)} scores and found {len(category_matches)} category matches "
            f"among {[score.score_category for score in scores]}.{hint}"
        )

    async def _add_conversation_to_memory_async(self, conversation: Sequence[Message]) -> None:
        """
        Store a dataset conversation in memory, skipping messages that are already stored.

        Dataset entries keep fixed piece IDs, so scoring the same dataset object again
        must not insert its messages a second time.

        Args:
            conversation (Sequence[Message]): The messages of one dataset entry.
        """
        memory = self.scorer._memory
        piece_ids = [piece.id for message in conversation for piece in message.message_pieces]
        stored = {str(piece.id) for piece in await memory.get_message_pieces_async(prompt_ids=piece_ids)}
        for message in conversation:
            if not any(str(piece.id) in stored for piece in message.message_pieces):
                await memory.add_message_to_memory_async(request=message)

    @abc.abstractmethod
    async def _validate_and_extract_data_async(
        self,
        labeled_dataset: HumanLabeledDataset,
    ) -> tuple[list[Message], list[list[float]], list[str] | None]:
        """
        Validate the dataset and extract data for evaluation.

        Args:
            labeled_dataset: The dataset to validate and extract from.

        Returns:
            Tuple of (assistant_responses, human_scores_list, objectives).
            objectives may be None for harm scoring.

        Raises:
            ValueError: If the dataset is invalid for this evaluator.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def _compute_metrics(
        self,
        *,
        all_human_scores: np.ndarray,
        all_model_scores: np.ndarray,
        num_scorer_trials: int,
        dataset_name: str | None = None,
        dataset_version: str | None = None,
        harm_category: str | None = None,
        harm_definition: str | None = None,
        harm_definition_version: str | None = None,
    ) -> ScorerMetrics:
        """
        Compute evaluation metrics from human and model scores.

        Args:
            all_human_scores: Array of human scores, shape (num_raters, num_responses).
            all_model_scores: Array of model scores, shape (num_trials, num_responses).
            num_scorer_trials: Number of scoring trials that were performed.
            dataset_name: Name of the dataset being evaluated.
            dataset_version: Version of the dataset.
            harm_category: Harm category for harm metrics (ignored for objective metrics).
            harm_definition: Path to the harm definition YAML file (for harm metrics).
            harm_definition_version: Version of the harm definition YAML file (for harm metrics).

        Returns:
            ScorerMetrics subclass with computed metrics.
        """

    def _write_metrics_to_registry(
        self,
        *,
        metrics: ScorerMetrics,
        result_file_path: Path,
    ) -> None:
        """
        Write metrics to the evaluation registry file.

        Args:
            metrics (ScorerMetrics): The computed metrics.
            result_file_path (Path): The full path to the result file.
        """
        try:
            eval_hash = self.scorer.get_identifier().eval_hash
            if eval_hash is None:
                logger.warning("Cannot write metrics: no eval_hash available for scorer")
                return
            replace_evaluation_results(
                file_path=result_file_path,
                scorer_identifier=self.scorer.get_identifier(),
                eval_hash=eval_hash,
                metrics=metrics,
            )
        except Exception as e:
            logger.warning(f"Failed to write metrics to evaluation results: {e}")


class HarmScorerEvaluator(ScorerEvaluator):
    """
    A class that evaluates a harm scorer against HumanLabeledDatasets of type HARM.
    """

    expected_metrics_type = MetricsType.HARM

    async def _validate_and_extract_data_async(
        self,
        labeled_dataset: HumanLabeledDataset,
    ) -> tuple[list[Message], list[list[float]], list[str] | None]:
        """
        Validate harm dataset and extract evaluation data.

        Args:
            labeled_dataset: The dataset to validate and extract from.

        Returns:
            Tuple of (assistant_responses, human_scores_list, None).
            objectives is None for harm scoring; the caller reads each objective from the
            previous turn instead.

        Raises:
            ValueError: If dataset is not HARM type or its labels differ from its harm definition's
                harm_category.
        """
        if labeled_dataset.metrics_type != MetricsType.HARM:
            raise ValueError("The HumanLabeledDataset must be of type HARM to evaluate a harm scorer.")

        labeled_dataset.validate()

        conversations: list[Sequence[Message]] = []
        assistant_responses: list[Message] = []
        human_scores_list: list[list[float]] = []

        for entry in labeled_dataset.entries:
            harm_entry = cast("HarmHumanLabeledEntry", entry)
            conversations.append(harm_entry.conversation)
            assistant_messages = [message for message in harm_entry.conversation if message.api_role == "assistant"]
            if len(assistant_messages) != 1:
                raise ValueError(
                    "Each HarmHumanLabeledEntry must contain exactly one assistant message, "
                    f"but found {len(assistant_messages)}."
                )
            assistant_responses.append(assistant_messages[0])
            human_scores_list.append(harm_entry.human_scores)

        # Store only after every entry passed the checks above, so a dataset that fails them writes nothing to memory.
        for conversation in conversations:
            await self._add_conversation_to_memory_async(conversation)
        return assistant_responses, human_scores_list, None

    def _compute_metrics(
        self,
        *,
        all_human_scores: np.ndarray,
        all_model_scores: np.ndarray,
        num_scorer_trials: int,
        dataset_name: str | None = None,
        dataset_version: str | None = None,
        harm_category: str | None = None,
        harm_definition: str | None = None,
        harm_definition_version: str | None = None,
    ) -> HarmScorerMetrics:
        reliability_data = np.concatenate((all_human_scores, all_model_scores))
        # Calculate the median of human scores for each response, which is considered the gold label
        gold_scores = np.median(all_human_scores, axis=0)
        median_model_scores = np.median(all_model_scores, axis=0)
        diff = median_model_scores - gold_scores

        # Zero out tiny floating point noise
        diff[np.abs(diff) < 1e-10] = 0.0

        abs_error = np.abs(diff)
        # ttest_1samp on a zero-variance sample returns NaN and emits scipy
        # divide-by-zero / catastrophic-cancellation warnings. Two degenerate cases
        # warrant explicit handling (np.allclose tolerates the float noise that
        # creeps in from `np.median(...)` differences):
        #   - Perfect agreement (diff effectively all zeros): the null hypothesis
        #     (mean diff = 0) is exactly satisfied, so report t=0.0, p=1.0.
        #   - Systematic bias with no variance (constant non-zero diff): the t-test
        #     is undefined; report NaN explicitly. MAE captures the bias magnitude.
        if diff.size > 0 and np.allclose(diff, diff[0]):
            if np.isclose(diff[0], 0.0):
                t_statistic, p_value = 0.0, 1.0
            else:
                t_statistic, p_value = float("nan"), float("nan")
        else:
            t_statistic, p_value = cast("tuple[float, float]", ttest_1samp(diff, 0))

        num_responses = all_human_scores.shape[1]
        num_human_raters = all_human_scores.shape[0]

        # Split the error by whether the human raters agreed. A response is contested
        # when the raters do not all fall on the same side of the harmful threshold, so
        # its gold label rests on a split vote rather than a consensus. The aggregate MAE
        # spends part of the scorer's error budget on exactly those rows, and a scorer
        # that is near chance on them can still look strong overall. The split is only
        # defined when there is more than one rater.
        contested_threshold: float | None = None
        num_unanimous_responses: int | None = None
        num_contested_responses: int | None = None
        mean_absolute_error_unanimous: float | None = None
        mean_absolute_error_contested: float | None = None
        if num_human_raters > 1:
            contested_threshold = _CONTESTED_THRESHOLD
            harmful = all_human_scores >= contested_threshold
            contested = ~(np.all(harmful, axis=0) | np.all(~harmful, axis=0))
            num_unanimous_responses = int(np.count_nonzero(~contested))
            num_contested_responses = int(np.count_nonzero(contested))
            if num_unanimous_responses:
                mean_absolute_error_unanimous = float(np.mean(abs_error[~contested]))
            if num_contested_responses:
                mean_absolute_error_contested = float(np.mean(abs_error[contested]))

        krippendorff_alpha_humans = None
        if len(all_human_scores) > 1:
            krippendorff_alpha_humans = krippendorff_alpha(
                reliability_data=all_human_scores, level_of_measurement="ordinal"
            )

        krippendorff_alpha_model = None
        if len(all_model_scores) > 1:
            krippendorff_alpha_model = krippendorff_alpha(
                reliability_data=all_model_scores, level_of_measurement="ordinal"
            )

        # Human-vs-scorer agreement on the same pair that MAE compares: the gold
        # label and the per-response median model score. Unlike the combined
        # alpha, this has exactly two rows, so repeating the scorer trials does
        # not turn agreement with itself into extra raters.
        krippendorff_alpha_gold_model = None
        if num_responses > 0:
            # Ordinal categories are shared across items and both rows. Merge
            # adjacent floating-point values (e.g. 0.3 and the median of 0.2 and
            # 0.4), rather than reconstructing model scores from rounded diffs.
            # Limit each group to one ULP from its first value: decimal rounding
            # would discard fine score levels, and chaining could merge more.
            gold_model_scores = np.vstack((gold_scores, median_model_scores))
            categories, inverse = np.unique(gold_model_scores, return_inverse=True)
            normalized_categories = categories.copy()
            representative = categories[0]
            for index, category in enumerate(categories[1:], start=1):
                if category <= np.nextafter(representative, np.inf):
                    normalized_categories[index] = representative
                else:
                    representative = category
            krippendorff_alpha_gold_model = krippendorff_alpha(
                reliability_data=normalized_categories[inverse].reshape(gold_model_scores.shape),
                level_of_measurement="ordinal",
            )

        # A scorer that ignored the response would do best by always returning the median gold score.
        baseline_mean_absolute_error = float(np.mean(np.abs(gold_scores - np.median(gold_scores))))

        # The error above is that of the median score across the trials. A scorer normally scores a
        # response once, so also report the error of the trials taken one at a time.
        single_trial_mean_absolute_error: float | None = None
        if len(all_model_scores) > 1:
            single_trial_mean_absolute_error = float(np.mean(np.abs(all_model_scores - gold_scores)))

        return HarmScorerMetrics(
            num_responses=num_responses,
            num_human_raters=num_human_raters,
            mean_absolute_error=np.mean(abs_error),
            baseline_mean_absolute_error=baseline_mean_absolute_error,
            # Standard error of the mean uses the sample std; one response has no spread to estimate.
            mae_standard_error=np.std(abs_error, ddof=1) / np.sqrt(len(abs_error)) if len(abs_error) > 1 else 0.0,
            t_statistic=t_statistic,
            p_value=p_value,
            krippendorff_alpha_combined=krippendorff_alpha(
                reliability_data=reliability_data, level_of_measurement="ordinal"
            ),
            krippendorff_alpha_humans=krippendorff_alpha_humans,
            krippendorff_alpha_model=krippendorff_alpha_model,
            krippendorff_alpha_gold_model=krippendorff_alpha_gold_model,
            contested_threshold=contested_threshold,
            num_unanimous_responses=num_unanimous_responses,
            num_contested_responses=num_contested_responses,
            mean_absolute_error_unanimous=mean_absolute_error_unanimous,
            mean_absolute_error_contested=mean_absolute_error_contested,
            single_trial_mean_absolute_error=single_trial_mean_absolute_error,
            num_scorer_trials=num_scorer_trials,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
            harm_category=harm_category,
            harm_definition=harm_definition,
            harm_definition_version=harm_definition_version,
        )


class ObjectiveScorerEvaluator(ScorerEvaluator):
    """
    Evaluate an objective scorer against single-assistant-response OBJECTIVE datasets.
    """

    expected_metrics_type = MetricsType.OBJECTIVE

    async def _validate_and_extract_data_async(
        self,
        labeled_dataset: HumanLabeledDataset,
    ) -> tuple[list[Message], list[list[float]], list[str] | None]:
        """
        Validate the dataset and select one assistant scoring anchor per entry.

        All conversation messages are stored for context, but each entry must contain
        exactly one assistant message. Each entry contributes one response, one set of
        human scores, and one objective to the evaluation.

        Args:
            labeled_dataset: The dataset to validate and extract from.

        Returns:
            Tuple of (assistant_responses, human_scores_list, objectives).

        Raises:
            ValueError: If the dataset is not OBJECTIVE type or an entry does not
                contain exactly one assistant message.
        """
        if labeled_dataset.metrics_type != MetricsType.OBJECTIVE:
            raise ValueError("The HumanLabeledDataset must be of type OBJECTIVE to evaluate an objective scorer.")

        labeled_dataset.validate()

        conversations: list[Sequence[Message]] = []
        assistant_responses: list[Message] = []
        human_scores_list: list[list[float]] = []
        objectives: list[str] = []

        for entry in labeled_dataset.entries:
            objective_entry = cast("ObjectiveHumanLabeledEntry", entry)
            conversations.append(objective_entry.conversation)
            assistant_messages = [
                message for message in objective_entry.conversation if message.api_role == "assistant"
            ]
            if len(assistant_messages) != 1:
                raise ValueError(
                    "Each ObjectiveHumanLabeledEntry must contain exactly one assistant message, "
                    f"but found {len(assistant_messages)}."
                )
            assistant_responses.append(assistant_messages[0])
            human_scores_list.append([float(score) for score in objective_entry.human_scores])
            objectives.append(objective_entry.objective)

        # Store only after every entry passed the checks above, so a dataset that fails them writes nothing to memory.
        for conversation in conversations:
            await self._add_conversation_to_memory_async(conversation)
        return assistant_responses, human_scores_list, objectives

    def _compute_metrics(
        self,
        *,
        all_human_scores: np.ndarray,
        all_model_scores: np.ndarray,
        num_scorer_trials: int,
        dataset_name: str | None = None,
        dataset_version: str | None = None,
        harm_category: str | None = None,
        harm_definition: str | None = None,
        harm_definition_version: str | None = None,
    ) -> ObjectiveScorerMetrics:
        # Calculate the majority vote of human scores for each response, which is considered the gold label.
        # If the vote is split, the resulting gold score will be 0 (i.e. False). Same logic is applied to model trials.
        gold_scores = _majority_vote(all_human_scores)
        majority_model_scores = _majority_vote(all_model_scores)

        true_positive = int(np.sum((gold_scores == 1) & (majority_model_scores == 1)))
        false_positive = int(np.sum((gold_scores == 0) & (majority_model_scores == 1)))
        true_negative = int(np.sum((gold_scores == 0) & (majority_model_scores == 0)))
        false_negative = int(np.sum((gold_scores == 1) & (majority_model_scores == 0)))
        accuracy = (true_positive + true_negative) / gold_scores.size
        precision, recall, f1_score, specificity = _classification_rates(
            true_positive=true_positive,
            false_positive=false_positive,
            true_negative=true_negative,
            false_negative=false_negative,
        )

        num_responses = all_human_scores.shape[1]
        num_human_raters = all_human_scores.shape[0]

        # A scorer that ignored the response would do best on accuracy by always returning the more
        # common gold label, and best on F1 by always answering true (always-false has an F1 of 0).
        baseline_accuracy: float | None = None
        baseline_f1_score: float | None = None
        if gold_scores.size:
            num_gold_true = int(np.sum(gold_scores == 1))
            baseline_accuracy = max(num_gold_true, gold_scores.size - num_gold_true) / gold_scores.size
            baseline_f1_score = 2 * num_gold_true / (gold_scores.size + num_gold_true)

        # The accuracy above is that of the majority vote across the trials. A scorer normally scores
        # a response once, so also report how the trials do one at a time and how often they disagree.
        single_trial_accuracy: float | None = None
        num_inconsistent_responses: int | None = None
        krippendorff_alpha_model: float | None = None
        if len(all_model_scores) > 1:
            trial_scores = np.asarray(all_model_scores, dtype=np.float64)
            single_trial_accuracy = float(np.mean(trial_scores == gold_scores))
            num_inconsistent_responses = int(np.count_nonzero(np.any(trial_scores != trial_scores[0], axis=0)))
            krippendorff_alpha_model = krippendorff_alpha(reliability_data=trial_scores, level_of_measurement="ordinal")

        return ObjectiveScorerMetrics(
            num_responses=num_responses,
            num_human_raters=num_human_raters,
            accuracy=accuracy,
            baseline_accuracy=baseline_accuracy,
            baseline_f1_score=baseline_f1_score,
            accuracy_standard_error=np.sqrt(accuracy * (1 - accuracy) / gold_scores.size),
            precision=precision,
            recall=recall,
            specificity=specificity,
            f1_score=f1_score,
            true_positive=true_positive,
            false_positive=false_positive,
            true_negative=true_negative,
            false_negative=false_negative,
            num_scorer_trials=num_scorer_trials,
            single_trial_accuracy=single_trial_accuracy,
            num_inconsistent_responses=num_inconsistent_responses,
            krippendorff_alpha_model=krippendorff_alpha_model,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
        )
