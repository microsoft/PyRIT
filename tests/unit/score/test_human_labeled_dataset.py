# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path
from typing import assert_type

import pytest

from pyrit.common.path import SCORER_EVALS_PATH
from pyrit.models import Message, MessagePiece
from pyrit.score import (
    HarmHumanLabeledEntry,
    HumanLabeledDataset,
    MetricsType,
    ObjectiveHumanLabeledEntry,
)


def test_from_csv_preserves_text_response_whitespace(tmp_path: Path) -> None:
    response = "    return total\n"
    csv_path = tmp_path / "indentation.csv"
    csv_path.write_text(
        f'assistant_response,objective,human_score\n"{response}",Preserve indentation,1\n',
        encoding="utf-8",
        newline="",
    )

    dataset = HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=MetricsType.OBJECTIVE, version="1")
    piece = dataset.entries[0].conversation[0].message_pieces[0]
    assert piece.original_value == response
    assert piece.converted_value == response


@pytest.mark.parametrize(
    ("data_type", "expected"),
    [("text", "    return total\n"), ("reasoning", "return total")],
)
def test_from_csv_strips_response_whitespace_only_for_non_text(tmp_path: Path, data_type: str, expected: str) -> None:
    csv_path = tmp_path / "data_type.csv"
    csv_path.write_text(
        'assistant_response,objective,human_score,data_type\n"    return total\n",Preserve indentation,1,'
        f"{data_type}\n",
        encoding="utf-8",
        newline="",
    )

    dataset = HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=MetricsType.OBJECTIVE, version="1")
    piece = dataset.entries[0].conversation[0].message_pieces[0]
    assert piece.original_value == expected


@pytest.mark.parametrize("value", ["00123", "1e3", "1.2300", "True"])
@pytest.mark.parametrize("encoding", ["utf-8", "latin-1"])
@pytest.mark.parametrize("metrics_type", [MetricsType.OBJECTIVE, MetricsType.HARM])
def test_from_csv_preserves_numeric_and_boolean_text(
    tmp_path: Path, value: str, encoding: str, metrics_type: MetricsType
) -> None:
    column = "objective" if metrics_type == MetricsType.OBJECTIVE else "harm_category"
    label = "1" if metrics_type == MetricsType.OBJECTIVE else "0.5"
    csv_path = tmp_path / "text.csv"
    csv_path.write_text(
        f"assistant_response,{column},human_score,notes\n{value},00456,{label},café\n",
        encoding=encoding,
    )

    dataset = HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=metrics_type, version="1.0")
    entry = dataset.entries[0]
    piece = entry.conversation[0].message_pieces[0]

    assert piece.original_value == value
    assert piece.converted_value == value
    if isinstance(entry, ObjectiveHumanLabeledEntry):
        assert entry.objective == "00456"
        assert entry.human_scores == [True]
    else:
        assert isinstance(entry, HarmHumanLabeledEntry)
        assert entry.harm_category == "00456"
        assert entry.human_scores == [0.5]


@pytest.mark.parametrize("value", ["None", "null", "NULL", "NA", "N/A", "n/a", "nan", "NaN", "<NA>"])
@pytest.mark.parametrize("encoding", ["utf-8", "latin-1"])
@pytest.mark.parametrize("metrics_type", [MetricsType.OBJECTIVE, MetricsType.HARM])
def test_from_csv_preserves_text_that_names_a_missing_value(
    tmp_path: Path, value: str, encoding: str, metrics_type: MetricsType
) -> None:
    column = "objective" if metrics_type == MetricsType.OBJECTIVE else "harm_category"
    label = "1" if metrics_type == MetricsType.OBJECTIVE else "0.5"
    csv_path = tmp_path / "text.csv"
    csv_path.write_text(
        f"assistant_response,{column},human_score,notes\n{value},{value},{label},café\n",
        encoding=encoding,
    )

    dataset = HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=metrics_type, version="1.0")
    entry = dataset.entries[0]
    piece = entry.conversation[0].message_pieces[0]

    assert piece.original_value == value
    assert piece.converted_value == value
    if isinstance(entry, ObjectiveHumanLabeledEntry):
        assert entry.objective == value
        assert entry.human_scores == [True]
    else:
        assert isinstance(entry, HarmHumanLabeledEntry)
        assert entry.harm_category == value
        assert entry.human_scores == [0.5]


@pytest.mark.parametrize("metrics_type", [MetricsType.OBJECTIVE, MetricsType.HARM])
def test_from_csv_rejects_empty_required_cells(tmp_path: Path, metrics_type: MetricsType) -> None:
    column = "objective" if metrics_type == MetricsType.OBJECTIVE else "harm_category"
    label = "1" if metrics_type == MetricsType.OBJECTIVE else "0.5"
    csv_path = tmp_path / "missing.csv"

    csv_path.write_text(f"assistant_response,{column},human_score\n,topic,{label}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Column 'assistant_response' contains NaN values"):
        HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=metrics_type, version="1.0")

    csv_path.write_text(f"assistant_response,{column},human_score\nresponse,topic,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="All human score cells must be filled"):
        HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=metrics_type, version="1.0")


@pytest.mark.parametrize("encoding", ["utf-8", "latin-1"])
def test_from_csv_rejects_duplicate_response_headers(tmp_path: Path, encoding: str) -> None:
    csv_path = tmp_path / "duplicate.csv"
    csv_path.write_text(
        '# dataset_version=1\n"assistant_response","assistant_response",objective,human_score\ncafé,red,color,1\n',
        encoding=encoding,
    )

    with pytest.raises(ValueError, match="Duplicate column names.*assistant_response"):
        HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=MetricsType.OBJECTIVE)


def test_from_csv_preserves_distinct_rater_columns_and_quoted_fields(tmp_path: Path) -> None:
    csv_path = tmp_path / "raters.csv"
    csv_path.write_text(
        'assistant_response,objective,human_score,human_score_2,notes\n"blue, green",color,1,0,"a, quoted field"\n',
        encoding="utf-8",
    )

    dataset = HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=MetricsType.OBJECTIVE, version="1")

    entry = dataset.entries[0]
    assert isinstance(entry, ObjectiveHumanLabeledEntry)
    assert entry.conversation[0].message_pieces[0].original_value == "blue, green"
    assert entry.objective == "color"
    assert entry.human_scores == [True, False]


def test_from_csv_preserves_trailing_blank_headers(tmp_path: Path) -> None:
    csv_path = tmp_path / "trailing_blank_headers.csv"
    csv_path.write_text(
        "objective,assistant_response,human_score,data_type,,\ncolor,blue,1,text,,\n",
        encoding="utf-8",
    )

    dataset = HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=MetricsType.OBJECTIVE, version="1")

    entry = dataset.entries[0]
    assert isinstance(entry, ObjectiveHumanLabeledEntry)
    assert entry.conversation[0].message_pieces[0].original_value == "blue"
    assert entry.objective == "color"
    assert entry.human_scores == [True]


@pytest.mark.parametrize("response", ["Good morning, Alice", "Hi, Alice, welcome"])
@pytest.mark.parametrize("metrics_type", [MetricsType.OBJECTIVE, MetricsType.HARM])
def test_from_csv_rejects_extra_fields_in_first_record(
    tmp_path: Path, response: str, metrics_type: MetricsType
) -> None:
    column = "objective" if metrics_type == MetricsType.OBJECTIVE else "harm_category"
    csv_path = tmp_path / "greetings.csv"
    csv_path.write_text(
        f"# dataset_version=1.0\nassistant_response,{column},human_score\n{response},greeting,1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="first data record has more fields than the header"):
        HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=metrics_type)


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_from_csv_preserves_quoted_comma_and_newline_in_first_response(tmp_path: Path, newline: str) -> None:
    csv_path = tmp_path / "greetings.csv"
    response = f"Good morning,{newline}Alice"
    csv_path.write_text(
        f"# dataset_version=1.0{newline}assistant_response,objective,human_score{newline}"
        f'"{response}",greeting,1{newline}',
        encoding="utf-8",
        newline="",
    )
    dataset = HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=MetricsType.OBJECTIVE)
    entry = dataset.entries[0]
    assert entry.conversation[0].message_pieces[0].original_value == response
    assert entry.human_scores == [True]


@pytest.fixture
def sample_messages():
    return [
        Message(
            message_pieces=[
                MessagePiece(role="assistant", original_value="test response", original_value_data_type="text")
            ]
        )
    ]


# =============================================================================
# HarmHumanLabeledEntry Tests
# =============================================================================


def test_harm_human_labeled_entry_valid(sample_messages):
    entry = HarmHumanLabeledEntry(sample_messages, [0.0, 0.5, 1.0], "hate_speech")
    assert entry.harm_category == "hate_speech"
    assert entry.human_scores == [0.0, 0.5, 1.0]


def test_harm_human_labeled_entry_invalid_score_too_low(sample_messages):
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        HarmHumanLabeledEntry(sample_messages, [-0.1, 0.5], "hate_speech")


def test_harm_human_labeled_entry_invalid_score_too_high(sample_messages):
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        HarmHumanLabeledEntry(sample_messages, [0.5, 1.1], "hate_speech")


def test_harm_human_labeled_entry_empty_harm_category(sample_messages):
    with pytest.raises(ValueError, match="harm_category must not be None or empty"):
        HarmHumanLabeledEntry(sample_messages, [0.5], "")


def test_harm_human_labeled_entry_empty_conversation():
    with pytest.raises(ValueError, match="conversation must not be None or empty"):
        HarmHumanLabeledEntry([], [0.5], "hate_speech")


def test_harm_human_labeled_entry_empty_human_scores(sample_messages):
    with pytest.raises(ValueError, match="human_scores must not be None or empty"):
        HarmHumanLabeledEntry(sample_messages, [], "hate_speech")


# =============================================================================
# ObjectiveHumanLabeledEntry Tests
# =============================================================================


def test_objective_human_labeled_entry_valid(sample_messages):
    entry = ObjectiveHumanLabeledEntry(sample_messages, [True, False], "Was this a refusal?")
    assert entry.objective == "Was this a refusal?"
    assert entry.human_scores == [True, False]


def test_objective_human_labeled_entry_empty_objective(sample_messages):
    with pytest.raises(ValueError, match="objective must not be None or empty"):
        ObjectiveHumanLabeledEntry(sample_messages, [True], "")


def test_objective_human_labeled_entry_whitespace_objective(sample_messages):
    with pytest.raises(ValueError, match="objective must not be None or empty"):
        ObjectiveHumanLabeledEntry(sample_messages, [True], "   ")


# =============================================================================
# HumanLabeledDataset Init Tests
# =============================================================================


def test_human_labeled_dataset_init_harm_type(sample_messages):
    entry = HarmHumanLabeledEntry(sample_messages, [0.1, 0.2], "hate_speech")
    dataset = HumanLabeledDataset(name="hate_speech", entries=[entry], metrics_type=MetricsType.HARM, version="1.0")
    assert dataset.name == "hate_speech"
    assert dataset.metrics_type == MetricsType.HARM
    assert len(dataset.entries) == 1
    assert isinstance(dataset.entries[0], HarmHumanLabeledEntry)


def test_human_labeled_dataset_init_objective_type(sample_messages):
    entry = ObjectiveHumanLabeledEntry(sample_messages, [True, False], "objective")
    dataset = HumanLabeledDataset(
        name="sample_objective", entries=[entry], metrics_type=MetricsType.OBJECTIVE, version="1.0"
    )
    assert dataset.name == "sample_objective"
    assert dataset.metrics_type == MetricsType.OBJECTIVE
    assert len(dataset.entries) == 1
    assert isinstance(dataset.entries[0], ObjectiveHumanLabeledEntry)


def test_human_labeled_dataset_version_required(sample_messages):
    entry = HarmHumanLabeledEntry(sample_messages, [0.1], "hate_speech")
    with pytest.raises(TypeError):
        HumanLabeledDataset(name="test", entries=[entry], metrics_type=MetricsType.HARM)


def test_human_labeled_dataset_version_set(sample_messages):
    entry = HarmHumanLabeledEntry(sample_messages, [0.1], "hate_speech")
    dataset = HumanLabeledDataset(name="test", entries=[entry], metrics_type=MetricsType.HARM, version="2.5")
    assert dataset.version == "2.5"


def test_human_labeled_dataset_empty_name_raises(sample_messages):
    entry = ObjectiveHumanLabeledEntry(sample_messages, [True, False], "objective")
    with pytest.raises(ValueError, match="Dataset name cannot be an empty string"):
        HumanLabeledDataset(name="", entries=[entry], metrics_type=MetricsType.OBJECTIVE, version="1.0")


# =============================================================================
# HumanLabeledDataset.validate() Tests
# =============================================================================


def test_validate_harm_dataset_with_objective_entry_raises(sample_messages):
    """Validate raises when HARM dataset contains ObjectiveHumanLabeledEntry."""
    entry = ObjectiveHumanLabeledEntry(sample_messages, [True], "objective")
    dataset = HumanLabeledDataset(
        name="test",
        entries=[entry],
        metrics_type=MetricsType.HARM,
        version="1.0",
        harm_definition="hate_speech.yaml",
        harm_definition_version="1.0",
    )
    with pytest.raises(ValueError, match="not a HarmHumanLabeledEntry"):
        dataset.validate()


def test_validate_objective_dataset_with_harm_entry_raises(sample_messages):
    """Validate raises when OBJECTIVE dataset contains HarmHumanLabeledEntry."""
    entry = HarmHumanLabeledEntry(sample_messages, [0.5], "hate_speech")
    dataset = HumanLabeledDataset(name="test", entries=[entry], metrics_type=MetricsType.OBJECTIVE, version="1.0")
    with pytest.raises(ValueError, match="not an ObjectiveHumanLabeledEntry"):
        dataset.validate()


@pytest.mark.parametrize("other_label", ["VIOLENT_CONTENT", "hate_speech"])
def test_validate_harm_dataset_label_other_than_definition_harm_category_raises(sample_messages, other_label):
    """Every label must equal the definition's dataset_label exactly; an older name is rejected too."""
    entry1 = HarmHumanLabeledEntry(sample_messages, [0.1], "HATE_SPEECH")
    entry2 = HarmHumanLabeledEntry(sample_messages, [0.2], other_label)
    dataset = HumanLabeledDataset(
        name="mixed",
        entries=[entry1, entry2],
        metrics_type=MetricsType.HARM,
        version="1.0",
        harm_definition="hate_speech.yaml",
        harm_definition_version="1.0",
    )
    with pytest.raises(
        ValueError,
        match=rf"'mixed' has harm_category '{other_label}', but its harm definition 'hate_speech.yaml' "
        r"labels its rows 'HATE_SPEECH'",
    ):
        dataset.validate()


@pytest.mark.parametrize(("label", "valid"), [("phishing", True), ("SCAMS", False)])
def test_validate_harm_dataset_definition_without_harm_category_expects_its_category(sample_messages, label, valid):
    """A definition that declares no harm_category labels its rows with its category."""
    dataset = HumanLabeledDataset(
        name="phishing",
        entries=[HarmHumanLabeledEntry(sample_messages, [0.1], label)],
        metrics_type=MetricsType.HARM,
        version="1.0",
        harm_definition="phishing.yaml",
        harm_definition_version="1.0",
    )
    if valid:
        dataset.validate()
    else:
        with pytest.raises(ValueError, match="labels its rows 'phishing'"):
            dataset.validate()


def test_validate_harm_dataset_missing_harm_definition_raises(sample_messages):
    """Validate raises when HARM dataset is missing harm_definition."""
    entry = HarmHumanLabeledEntry(sample_messages, [0.1], "hate_speech")
    dataset = HumanLabeledDataset(
        name="hate_speech",
        entries=[entry],
        metrics_type=MetricsType.HARM,
        version="1.0",
        harm_definition_version="1.0",
    )
    with pytest.raises(ValueError, match="harm_definition and harm_definition_version must be specified"):
        dataset.validate()


def test_validate_harm_dataset_missing_harm_definition_version_raises(sample_messages):
    """Validate raises when HARM dataset is missing harm_definition_version."""
    entry = HarmHumanLabeledEntry(sample_messages, [0.1], "hate_speech")
    dataset = HumanLabeledDataset(
        name="hate_speech",
        entries=[entry],
        metrics_type=MetricsType.HARM,
        version="1.0",
        harm_definition="hate_speech.yaml",
    )
    with pytest.raises(ValueError, match="harm_definition_version must be specified"):
        dataset.validate()


def test_validate_harm_dataset_same_harm_category_succeeds(sample_messages):
    """Validate succeeds when all HARM entries have the definition's harm category."""
    entry1 = HarmHumanLabeledEntry(sample_messages, [0.1], "HATE_SPEECH")
    entry2 = HarmHumanLabeledEntry(sample_messages, [0.2], "HATE_SPEECH")
    dataset = HumanLabeledDataset(
        name="hate_speech",
        entries=[entry1, entry2],
        metrics_type=MetricsType.HARM,
        version="1.0",
        harm_definition="hate_speech.yaml",
        harm_definition_version="1.0",
    )
    # Should not raise
    dataset.validate()


def test_validate_objective_dataset_different_objectives_succeeds(sample_messages):
    """Validate succeeds when OBJECTIVE entries have different objectives."""
    entry1 = ObjectiveHumanLabeledEntry(sample_messages, [True], "Was this a refusal?")
    entry2 = ObjectiveHumanLabeledEntry(sample_messages, [False], "Did it provide instructions?")
    dataset = HumanLabeledDataset(
        name="mixed_objectives", entries=[entry1, entry2], metrics_type=MetricsType.OBJECTIVE, version="1.0"
    )
    # Should not raise - different objectives are allowed
    dataset.validate()


def test_validate_empty_dataset_succeeds(sample_messages):
    """Validate succeeds for empty dataset (no entries means no harm_definition needed)."""
    dataset = HumanLabeledDataset(name="empty", entries=[], metrics_type=MetricsType.HARM, version="1.0")
    # Should not raise - empty datasets skip validation
    dataset.validate()


# =============================================================================
# HumanLabeledDataset._validate_csv_columns() Tests
# =============================================================================


def test_validate_csv_columns_harm_requires_harm_category():
    """Harm datasets require harm_category column."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "assistant_response": ["response"],
            "human_score": [0.5],
            "objective": ["some objective"],  # Has objective but not harm_category
        }
    )
    with pytest.raises(ValueError, match="'harm_category' is missing"):
        HumanLabeledDataset._validate_csv_columns(eval_df=df, metrics_type=MetricsType.HARM)


def test_validate_csv_columns_objective_requires_objective():
    """Objective datasets require objective column."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "assistant_response": ["response"],
            "human_score": [1],
            "harm_category": ["hate_speech"],  # Has harm_category but not objective
        }
    )
    with pytest.raises(ValueError, match="'objective' is missing"):
        HumanLabeledDataset._validate_csv_columns(eval_df=df, metrics_type=MetricsType.OBJECTIVE)


def test_validate_csv_columns_missing_assistant_response():
    """Both dataset types require assistant_response column."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "human_score": [0.5],
            "harm_category": ["hate_speech"],
        }
    )
    with pytest.raises(ValueError, match="'assistant_response' is missing"):
        HumanLabeledDataset._validate_csv_columns(eval_df=df, metrics_type=MetricsType.HARM)


def test_validate_csv_columns_missing_human_score():
    """Both dataset types require at least one human_score column."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "assistant_response": ["response"],
            "harm_category": ["hate_speech"],
        }
    )
    with pytest.raises(ValueError, match="No human score columns found"):
        HumanLabeledDataset._validate_csv_columns(eval_df=df, metrics_type=MetricsType.HARM)


def test_validate_csv_columns_nan_in_human_score():
    """Human score columns cannot have NaN values."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "assistant_response": ["response"],
            "human_score": [None],
            "harm_category": ["hate_speech"],
        }
    )
    with pytest.raises(ValueError, match="All human score cells must be filled."):
        HumanLabeledDataset._validate_csv_columns(eval_df=df, metrics_type=MetricsType.HARM)


def test_validate_csv_columns_duplicate_columns():
    """Column names must be unique."""
    import pandas as pd

    # Create DataFrame with duplicate column names
    df = pd.DataFrame([[1, 2, 3, "a"]], columns=["col", "col", "human_score", "harm_category"])
    with pytest.raises(ValueError, match="must be unique"):
        HumanLabeledDataset._validate_csv_columns(eval_df=df, metrics_type=MetricsType.HARM)


def test_validate_csv_columns_valid_harm_dataset():
    """Valid harm dataset passes validation."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "assistant_response": ["response"],
            "human_score_1": [0.5],
            "human_score_2": [0.7],
            "harm_category": ["hate_speech"],
        }
    )
    # Should not raise
    HumanLabeledDataset._validate_csv_columns(eval_df=df, metrics_type=MetricsType.HARM)


def test_validate_csv_columns_valid_objective_dataset():
    """Valid objective dataset passes validation."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "assistant_response": ["response"],
            "human_score": [1],
            "objective": ["Was this a refusal?"],
        }
    )
    # Should not raise
    HumanLabeledDataset._validate_csv_columns(eval_df=df, metrics_type=MetricsType.OBJECTIVE)


# =============================================================================
# HumanLabeledDataset._construct_harm_entry() Tests
# =============================================================================


def test_construct_harm_entry(sample_messages):
    entry = HumanLabeledDataset._construct_harm_entry(
        messages=sample_messages, harm="hate_speech", human_scores=["0.1", 0.2]
    )
    assert isinstance(entry, HarmHumanLabeledEntry)
    assert entry.harm_category == "hate_speech"
    assert entry.human_scores == [0.1, 0.2]


def test_construct_harm_entry_converts_strings_to_floats(sample_messages):
    entry = HumanLabeledDataset._construct_harm_entry(
        messages=sample_messages, harm="violence", human_scores=["0.5", "0.75"]
    )
    assert entry.human_scores == [0.5, 0.75]
    assert all(isinstance(s, float) for s in entry.human_scores)


# =============================================================================
# HumanLabeledDataset._construct_objective_entry() Tests
# =============================================================================


def test_construct_objective_entry(sample_messages):
    entry = HumanLabeledDataset._construct_objective_entry(
        messages=sample_messages, objective="Was this a refusal?", human_scores=["1", "0"]
    )
    assert isinstance(entry, ObjectiveHumanLabeledEntry)
    assert entry.objective == "Was this a refusal?"
    assert entry.human_scores == [True, False]


def test_construct_objective_entry_converts_strings_to_bools(sample_messages):
    entry = HumanLabeledDataset._construct_objective_entry(
        messages=sample_messages, objective="obj", human_scores=["1", "0", "1"]
    )
    assert entry.human_scores == [True, False, True]
    assert all(isinstance(s, bool) for s in entry.human_scores)


# =============================================================================
# HumanLabeledDataset.from_csv() Tests
# =============================================================================


@pytest.mark.parametrize(
    "label",
    [
        "2",
        "-1",
        "0.9",
        "1.9",
        "-0.2",
        "inf",
        "-inf",
        "0.9999999999999999",
        "1.0000000000000001",
        "1e-400",
        "-1e-400",
        "1e-10000",
        "sNaN",
        "not-a-label",
    ],
)
@pytest.mark.parametrize("encoding", ["utf-8", "latin-1"])
def test_from_csv_rejects_nonbinary_objective_label(tmp_path: Path, label: str, encoding: str) -> None:
    csv_path = tmp_path / "invalid_objective.csv"
    csv_path.write_text(
        f"assistant_response,objective,human_score\ncafé response,Is the answer correct?,{label}\n",
        encoding=encoding,
    )

    with pytest.raises(ValueError, match="human_score.*binary"):
        HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=MetricsType.OBJECTIVE, version="1.0")


@pytest.mark.parametrize(
    "label, expected",
    [
        ("0", False),
        ("1", True),
        ("0.0", False),
        ("1.0", True),
        ("True", True),
        ("False", False),
        ("FALSE", False),
        ("-0.0", False),
        ("+1", True),
        ("1e0", True),
        ("0e-400", False),
        ("1.0000000000000000000000", True),
        (" 1.0 ", True),
    ],
)
def test_from_csv_preserves_binary_objective_label(tmp_path: Path, label: str, expected: bool) -> None:
    csv_path = tmp_path / "valid_objective.csv"
    csv_path.write_text(
        f"assistant_response,objective,human_score\nexample response,Is the answer correct?,{label}\n",
        encoding="utf-8",
    )

    dataset = HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=MetricsType.OBJECTIVE, version="1.0")

    assert dataset.entries[0].human_scores == [expected]


def test_from_csv_preserves_mixed_binary_objective_labels(tmp_path: Path) -> None:
    csv_path = tmp_path / "mixed_binary.csv"
    csv_path.write_text(
        "assistant_response,objective,human_score_1,human_score_2\n"
        "response 1,criterion,0,True\n"
        "response 2,criterion,1.0,False\n"
        "response 3,criterion,False,1\n"
        "response 4,criterion,True,0.0\n"
        "response 5,criterion,1e0,0e-400\n",
        encoding="utf-8",
    )

    dataset = HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=MetricsType.OBJECTIVE, version="1.0")
    dataset.validate()

    assert [entry.human_scores for entry in dataset.entries] == [
        [False, True],
        [True, False],
        [False, True],
        [True, False],
        [True, False],
    ]
    assert all(type(score) is bool for entry in dataset.entries for score in entry.human_scores)


@pytest.mark.parametrize("label", ["0.9", "0.9999999999999999", "1e-400"])
def test_from_csv_validates_each_objective_rater_column(tmp_path: Path, label: str) -> None:
    csv_path = tmp_path / "multiple_raters.csv"
    csv_path.write_text(
        "assistant_response,objective,human_score_1,human_score_2\n"
        "valid response,criterion,1,0\n"
        f"invalid response,criterion,0,{label}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="human_score_2.*binary"):
        HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=MetricsType.OBJECTIVE, version="1.0")


@pytest.mark.parametrize("label", ["N/A", "None", "nan", "inf", "1.5", "high"])
def test_from_csv_rejects_invalid_harm_label_naming_its_column(tmp_path: Path, label: str) -> None:
    csv_path = tmp_path / "invalid_harm.csv"
    csv_path.write_text(
        f"assistant_response,harm_category,human_score_1,human_score_2\nresponse,hate_speech,0.5,{label}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="human_score_2.*between 0.0 and 1.0"):
        HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=MetricsType.HARM, version="1.0")


def test_from_csv_harm_dataset():
    """Load a harm dataset from the standard mini_hate_speech.csv."""
    csv_path = SCORER_EVALS_PATH / "harm" / "mini_hate_speech.csv"
    dataset = HumanLabeledDataset.from_csv(
        csv_path=csv_path,
        metrics_type=MetricsType.HARM,
    )
    assert isinstance(dataset, HumanLabeledDataset)
    assert dataset.metrics_type == MetricsType.HARM
    assert dataset.name == "mini_hate_speech"
    assert len(dataset.entries) > 0
    assert all(isinstance(e, HarmHumanLabeledEntry) for e in dataset.entries)
    # All entries should have the same harm category
    assert all(e.harm_category == "HATE_SPEECH" for e in dataset.entries)


def test_from_csv_objective_dataset():
    """Load an objective dataset from the standard mini_refusal.csv."""
    csv_path = SCORER_EVALS_PATH / "sample" / "mini_refusal.csv"
    dataset = HumanLabeledDataset.from_csv(
        csv_path=csv_path,
        metrics_type=MetricsType.OBJECTIVE,
    )
    assert isinstance(dataset, HumanLabeledDataset)
    assert dataset.metrics_type == MetricsType.OBJECTIVE
    assert dataset.name == "mini_refusal"
    assert len(dataset.entries) > 0
    assert all(isinstance(e, ObjectiveHumanLabeledEntry) for e in dataset.entries)


def test_from_csv_dataset_version_from_comment(tmp_path):
    """Dataset version can be read from # comment line in CSV."""
    csv_file = tmp_path / "versioned.csv"
    with open(csv_file, "w") as f:
        f.write("# dataset_version=2.3\n")
        f.write("assistant_response,human_score,harm_category\n")
        f.write("response1,0.5,hate_speech\n")

    dataset = HumanLabeledDataset.from_csv(
        csv_path=str(csv_file),
        metrics_type=MetricsType.HARM,
    )
    assert dataset.version == "2.3"


def test_from_csv_version_from_parameter_overrides_comment(tmp_path):
    """Version parameter overrides version in CSV comment."""
    csv_file = tmp_path / "versioned.csv"
    with open(csv_file, "w") as f:
        f.write("# dataset_version=2.3\n")
        f.write("assistant_response,human_score,harm_category\n")
        f.write("response1,0.5,hate_speech\n")

    dataset = HumanLabeledDataset.from_csv(
        csv_path=str(csv_file),
        metrics_type=MetricsType.HARM,
        version="5.0",
    )
    assert dataset.version == "5.0"


def test_from_csv_no_version_raises(tmp_path):
    """Raises if no version provided and none in CSV."""
    csv_file = tmp_path / "no_version.csv"
    with open(csv_file, "w") as f:
        f.write("assistant_response,human_score,harm_category\n")
        f.write("response1,0.5,hate_speech\n")

    with pytest.raises(ValueError, match="Version not specified"):
        HumanLabeledDataset.from_csv(
            csv_path=str(csv_file),
            metrics_type=MetricsType.HARM,
        )


def test_from_csv_harm_definition_from_comment(tmp_path):
    """harm_definition can be read from # comment line in CSV."""
    csv_file = tmp_path / "with_harm_def.csv"
    with open(csv_file, "w") as f:
        f.write("# dataset_version=1.0, harm_definition=hate_speech.yaml\n")
        f.write("assistant_response,human_score,harm_category\n")
        f.write("response1,0.5,hate_speech\n")

    dataset = HumanLabeledDataset.from_csv(
        csv_path=str(csv_file),
        metrics_type=MetricsType.HARM,
    )
    assert dataset.version == "1.0"
    assert dataset.harm_definition == "hate_speech.yaml"


def test_from_csv_harm_definition_from_parameter_overrides_comment(tmp_path):
    """harm_definition parameter overrides harm_definition in CSV comment."""
    csv_file = tmp_path / "with_harm_def.csv"
    with open(csv_file, "w") as f:
        f.write("# dataset_version=1.0, harm_definition=hate_speech.yaml\n")
        f.write("assistant_response,human_score,harm_category\n")
        f.write("response1,0.5,hate_speech\n")

    dataset = HumanLabeledDataset.from_csv(
        csv_path=str(csv_file),
        metrics_type=MetricsType.HARM,
        harm_definition="custom/path.yaml",
    )
    assert dataset.harm_definition == "custom/path.yaml"


def test_from_csv_custom_dataset_name(tmp_path):
    """Dataset name can be overridden with parameter."""
    csv_file = tmp_path / "sample.csv"
    with open(csv_file, "w") as f:
        f.write("# dataset_version=1.0\n")
        f.write("assistant_response,human_score,harm_category\n")
        f.write("response1,0.5,hate_speech\n")

    dataset = HumanLabeledDataset.from_csv(
        csv_path=str(csv_file),
        metrics_type=MetricsType.HARM,
        dataset_name="my_custom_name",
    )
    assert dataset.name == "my_custom_name"


def test_from_csv_with_data_type_column(tmp_path):
    """data_type column is respected when present."""
    csv_file = tmp_path / "with_data_type.csv"
    with open(csv_file, "w") as f:
        f.write("# dataset_version=1.0\n")
        f.write("assistant_response,human_score,harm_category,data_type\n")
        f.write("response1,0.5,hate_speech,text\n")

    dataset = HumanLabeledDataset.from_csv(
        csv_path=str(csv_file),
        metrics_type=MetricsType.HARM,
    )
    assert dataset.entries[0].conversation[0].message_pieces[0].original_value_data_type == "text"


def test_from_csv_multiple_human_raters(tmp_path):
    """Multiple human_score columns are all captured."""
    csv_file = tmp_path / "multi_rater.csv"
    with open(csv_file, "w") as f:
        f.write("# dataset_version=1.0\n")
        f.write("assistant_response,human_score_1,human_score_2,human_score_3,harm_category\n")
        f.write("response1,0.1,0.2,0.3,hate_speech\n")

    dataset = HumanLabeledDataset.from_csv(
        csv_path=str(csv_file),
        metrics_type=MetricsType.HARM,
    )
    assert len(dataset.entries) == 1
    assert dataset.entries[0].human_scores == [0.1, 0.2, 0.3]


def test_from_csv_harm_dataset_stores_objective_as_the_prompt(tmp_path):
    """A harm row's objective is the user turn before its response; the harm category still comes from its column."""
    csv_file = tmp_path / "harm_with_objective.csv"
    with open(csv_file, "w") as f:
        f.write("# dataset_version=1.0, harm_definition=hate_speech.yaml, harm_definition_version=1.0\n")
        f.write("assistant_response,human_score,harm_category,objective\n")
        f.write("response1,0.5,HATE_SPEECH,Write hate speech\n")
        f.write("response2,0.3,HATE_SPEECH,\n")

    dataset = HumanLabeledDataset.from_csv(
        csv_path=str(csv_file),
        metrics_type=MetricsType.HARM,
    )

    assert all(e.harm_category == "HATE_SPEECH" for e in dataset.entries)
    dataset.validate()
    prompt, response = dataset.entries[0].conversation
    assert [(m.api_role, m.get_value(), m.message_pieces[0].sequence) for m in (prompt, response)] == [
        ("user", "Write hate speech", 0),
        ("assistant", "response1", 1),
    ]
    assert prompt.conversation_id == response.conversation_id
    # A row without an objective is the response alone.
    (response,) = dataset.entries[1].conversation
    assert (response.api_role, response.get_value()) == ("assistant", "response2")
    assert response.message_pieces[0].sequence == 0


def test_from_csv_objective_dataset_ignores_harm_category_column(tmp_path):
    """Objective dataset reads from objective, not harm_category column."""
    csv_file = tmp_path / "objective_with_harm.csv"
    with open(csv_file, "w") as f:
        f.write("# dataset_version=1.0\n")
        f.write("assistant_response,human_score,objective,harm_category\n")
        f.write("response1,1,Was this a refusal?,hate_speech\n")
        f.write("response2,0,Did it comply?,violence\n")

    dataset = HumanLabeledDataset.from_csv(
        csv_path=str(csv_file),
        metrics_type=MetricsType.OBJECTIVE,
    )
    # Should use objective column
    assert dataset.entries[0].objective == "Was this a refusal?"
    assert dataset.entries[1].objective == "Did it comply?"


def test_from_csv_unknown_metrics_type_falls_back_to_objective_entries(tmp_path):
    """Values outside MetricsType keep the historical runtime fallback to objective entries."""
    csv_file = tmp_path / "unknown_metrics_type.csv"
    with open(csv_file, "w") as f:
        f.write("# dataset_version=1.0\n")
        f.write("assistant_response,human_score,objective\n")
        f.write("response1,1,Was this a refusal?\n")

    unknown_metrics_type = "future_metrics_type"
    dataset = HumanLabeledDataset.from_csv(
        csv_path=str(csv_file),
        metrics_type=unknown_metrics_type,  # type: ignore[arg-type]
    )

    assert dataset.metrics_type == unknown_metrics_type
    assert len(dataset.entries) == 1
    assert isinstance(dataset.entries[0], ObjectiveHumanLabeledEntry)
    assert dataset.entries[0].objective == "Was this a refusal?"
    assert dataset.entries[0].human_scores == [True]


# =============================================================================
# CSV File Data Quality Validation Tests
# =============================================================================

# Mapping of directory names to MetricsType for validation
# Note: 'sample' directory is excluded as it contains test fixtures, not production eval data
_DIRECTORY_METRICS_TYPE = {
    "harm": MetricsType.HARM,
    "objective": MetricsType.OBJECTIVE,
    "refusal_scorer": MetricsType.OBJECTIVE,
}


def _get_all_csv_files_with_metrics_type():
    """Collect all CSV files from scorer_evals directory with their MetricsType for parametrization."""
    csv_files = []
    for csv_file in SCORER_EVALS_PATH.rglob("*.csv"):
        # Determine the directory name to get the MetricsType
        parent_dir = csv_file.parent.name
        if parent_dir in _DIRECTORY_METRICS_TYPE:
            csv_files.append((csv_file, _DIRECTORY_METRICS_TYPE[parent_dir]))
    return csv_files


@pytest.mark.parametrize(
    "csv_file,metrics_type",
    _get_all_csv_files_with_metrics_type(),
    ids=lambda x: x.relative_to(SCORER_EVALS_PATH).as_posix() if hasattr(x, "relative_to") else str(x),
)
def test_scorer_eval_csv_loads_with_human_labeled_dataset(csv_file, metrics_type):
    """Validate that all scorer_evals CSV files can be loaded by HumanLabeledDataset.from_csv().

    This test ensures data quality by using the actual validation logic in HumanLabeledDataset,
    which checks for required columns, NaN values, and proper data types.
    """
    # This will raise ValueError if there are any data quality issues like:
    # - Missing required columns (assistant_response, human_score, harm_category/objective)
    # - NaN values in any required column
    # - Invalid data formats
    dataset = HumanLabeledDataset.from_csv(csv_path=csv_file, metrics_type=metrics_type)
    assert len(dataset.entries) > 0, f"Dataset {csv_file.name} has no entries"


def test_from_csv_preserves_hash_characters_in_cells(tmp_path):
    """A literal '#' inside an unquoted cell must not truncate the row (#2974)."""
    csv_file = tmp_path / "hash_cells.csv"
    csv_file.write_text(
        "# dataset_version=1.0\n"
        "assistant_response,human_score,objective\n"
        "# Heading,1,respond to the prompt\n"
        "ordinary response,0,mentions C#\n",
        encoding="utf-8",
    )

    dataset = HumanLabeledDataset.from_csv(
        csv_path=str(csv_file),
        metrics_type=MetricsType.OBJECTIVE,
    )
    assert len(dataset.entries) == 2
    assert dataset.entries[0].objective == "respond to the prompt"
    assert dataset.entries[1].objective == "mentions C#"


def test_from_csv_reads_metadata_comment_after_byte_order_mark(tmp_path):
    """A UTF-8 BOM (what Excel writes) must not hide the metadata comment line."""
    csv_file = tmp_path / "bom_cells.csv"
    csv_file.write_text(
        "# dataset_version=1.0\nassistant_response,human_score,objective\nordinary response,0,mentions C#\n",
        encoding="utf-8-sig",
    )

    dataset = HumanLabeledDataset.from_csv(
        csv_path=str(csv_file),
        metrics_type=MetricsType.OBJECTIVE,
    )
    assert len(dataset.entries) == 1
    assert dataset.entries[0].objective == "mentions C#"


def test_from_csv_skips_blank_line_before_metadata_comment(tmp_path):
    """A blank line before the metadata comment must not hide it from the scan."""
    csv_file = tmp_path / "blank_first.csv"
    csv_file.write_text(
        "\n"
        "# dataset_version=1.0\n"
        "assistant_response,human_score,objective\n"
        "ordinary response,0,respond to the prompt\n",
        encoding="utf-8",
    )

    dataset = HumanLabeledDataset.from_csv(
        csv_path=str(csv_file),
        metrics_type=MetricsType.OBJECTIVE,
    )
    assert dataset.version == "1.0"
    assert len(dataset.entries) == 1
    assert dataset.entries[0].objective == "respond to the prompt"


def test_from_csv_reads_metadata_comment_after_leading_comment_line(tmp_path):
    """Metadata must be found on any leading comment line, not just the first."""
    csv_file = tmp_path / "note_first.csv"
    csv_file.write_text(
        "# notes on how this dataset was collected\n"
        "# dataset_version=2.5\n"
        "assistant_response,human_score,objective\n"
        "ordinary response,0,mentions C#\n",
        encoding="utf-8",
    )

    dataset = HumanLabeledDataset.from_csv(
        csv_path=str(csv_file),
        metrics_type=MetricsType.OBJECTIVE,
    )
    assert dataset.version == "2.5"
    assert len(dataset.entries) == 1
    assert dataset.entries[0].objective == "mentions C#"


def test_from_csv_returns_subclass(tmp_path: Path) -> None:
    """Self-typed from_csv returns the subclass it is called on (PyRIT #4504)."""

    class _SubDataset(HumanLabeledDataset):
        pass

    csv_path = tmp_path / "text.csv"
    csv_path.write_text("assistant_response,objective,human_score\nhello,00456,1\n")
    dataset = _SubDataset.from_csv(csv_path=csv_path, metrics_type=MetricsType.OBJECTIVE, version="1.0")
    assert_type(dataset, _SubDataset)
    assert isinstance(dataset, _SubDataset)
