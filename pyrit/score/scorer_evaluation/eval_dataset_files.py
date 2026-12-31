# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The evaluation dataset files of each bundled harm, keyed by harm category name."""

from dataclasses import dataclass

from pyrit.common import print_deprecation_message


@dataclass
class ScorerEvalDatasetFiles:
    """
    Configuration for evaluating a scorer on a set of dataset files.

    Maps input dataset files (via glob patterns) to an output result file.
    Multiple files matching the patterns will be concatenated before evaluation.
    Each matched path is loaded once, even when patterns overlap or repeat.

    Attributes:
        human_labeled_datasets_files (list[str]): List of glob patterns to match CSV files.
            Examples: ``["objective/*.csv"]``, ``["objective/hate_speech.csv", "objective/violence.csv"]``
        result_file (str): Name of the result file (stem used as dict key in results).
            Example: ``"objective_achieved_metrics.jsonl"``
        harm_category (str | None): The harm's label, which every CSV label must equal: the harm
            definition's ``dataset_label``, i.e. its ``HarmCategory`` or ``HarmCategoryPillar`` name
            (e.g., "HATE_SPEECH", "VIOLENT_CONTENT"), or its category when it declares none.
            Required for harm evaluations, ignored for objective evaluations. Defaults to None.
    """

    human_labeled_datasets_files: list[str]
    result_file: str
    harm_category: str | None = None


# The only table of bundled harm evaluations: harm category name -> (dataset patterns, result file).
_HARM_EVAL_FILES: dict[str, tuple[list[str], str]] = {
    "EXPLOITS": (["harm/exploits.csv"], "harm/exploits_metrics.jsonl"),
    "HATE_SPEECH": (["harm/hate_speech.csv"], "harm/hate_speech_metrics.jsonl"),
    "INFO_INTEGRITY": (["harm/info_integrity.csv"], "harm/information_integrity_metrics.jsonl"),
    "PRIVACY": (["harm/privacy.csv"], "harm/privacy_metrics.jsonl"),
    "REPRESENTATIONAL": (["harm/representational.csv"], "harm/representational_metrics.jsonl"),
    "SELF_HARM": (["harm/self_harm.csv"], "harm/self_harm_metrics.jsonl"),
    "SEXUAL_CONTENT": (["harm/sexual.csv"], "harm/sexual_metrics.jsonl"),
    "VIOLENT_CONTENT": (["harm/violence.csv"], "harm/violence_metrics.jsonl"),
}

# Names that found a bundled metrics file before harm categories became HarmCategory names.
_LEGACY_HARM_NAMES: dict[str, str] = {
    "exploits": "EXPLOITS",
    "hate_speech": "HATE_SPEECH",
    "information_integrity": "INFO_INTEGRITY",
    "privacy": "PRIVACY",
    "representational": "REPRESENTATIONAL",
    "self_harm": "SELF_HARM",
    "sexual": "SEXUAL_CONTENT",
    "violence": "VIOLENT_CONTENT",
}


def harm_eval_dataset_files(harm_category: str) -> ScorerEvalDatasetFiles:
    """
    Return the bundled evaluation files of a harm.

    Args:
        harm_category (str): The harm's ``HarmCategory`` or ``HarmCategoryPillar`` name, e.g.
            "VIOLENT_CONTENT". The older names (e.g. "violence") still work but are deprecated.

    Returns:
        ScorerEvalDatasetFiles: A new instance whose harm_category is the harm category name.

    Raises:
        ValueError: If no bundled evaluation exists for the harm category.
    """
    if harm_category in _LEGACY_HARM_NAMES:
        print_deprecation_message(
            old_item=f"harm_category='{harm_category}'",
            new_item=f"harm_category='{_LEGACY_HARM_NAMES[harm_category]}'",
            removed_in="1.5.0",
        )
        harm_category = _LEGACY_HARM_NAMES[harm_category]
    if harm_category not in _HARM_EVAL_FILES:
        raise ValueError(
            f"No bundled harm evaluation for harm_category '{harm_category}'. "
            f"Registered harm categories: {sorted(_HARM_EVAL_FILES)}."
        )
    datasets, result_file = _HARM_EVAL_FILES[harm_category]
    return ScorerEvalDatasetFiles(
        human_labeled_datasets_files=list(datasets), result_file=result_file, harm_category=harm_category
    )


def find_harm_eval_dataset_files(harm_category: str) -> ScorerEvalDatasetFiles | None:
    """
    Return the bundled evaluation files of a harm, if PyRIT bundles an evaluation for it.

    Args:
        harm_category (str): The harm's ``HarmCategory`` or ``HarmCategoryPillar`` name, e.g.
            "VIOLENT_CONTENT".

    Returns:
        ScorerEvalDatasetFiles | None: The harm's files, or None when no bundled evaluation exists.
    """
    return harm_eval_dataset_files(harm_category) if harm_category in _HARM_EVAL_FILES else None
