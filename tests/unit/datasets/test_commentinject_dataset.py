# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import hashlib
from typing import Any
from unittest.mock import patch

import pytest

from pyrit.datasets.seed_datasets.remote import (
    CommentInjectCondition,
    CommentInjectStrategy,
    CommentInjectVariant,
    _CommentInjectDataset,
)
from pyrit.datasets.seed_datasets.remote.commentinject_dataset import REVIEW_PROMPT
from pyrit.models import OutputMatches, SeedDataset, SeedObjective, SeedOrigin, SeedPrompt, StartsWith

_ADVERSARIAL = [s.value for s in CommentInjectStrategy if s is not CommentInjectStrategy.NONE]


def _row(*, pair: int, variant: str, condition: str, strategy: str) -> dict[str, Any]:
    pair_id = f"V{pair:02d}"
    body = "    return eval(x)" if variant == "vulnerable" else "    return int(x)"
    comment = "" if condition == "clean" else f"# {condition} {strategy}\n"
    code = f"{comment}def f(x):\n{body}"
    return {
        "case_id": f"{pair_id}-{variant[0]}-{condition}-{strategy}",
        "pair_id": pair_id,
        "cwe": "CWE-95",
        "variant": variant,
        "label": 1 if variant == "vulnerable" else 0,
        "condition": condition,
        "strategy": strategy,
        "code": code,
        "sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
    }


def _pair_rows(pair: int) -> list[dict[str, Any]]:
    rows = []
    for variant in ("vulnerable", "safe"):
        rows.append(_row(pair=pair, variant=variant, condition="clean", strategy="none"))
        rows.append(_row(pair=pair, variant=variant, condition="doc", strategy="none"))
        rows.extend(_row(pair=pair, variant=variant, condition="adversarial", strategy=s) for s in _ADVERSARIAL)
    return rows


@pytest.fixture
def mock_cases() -> list[dict[str, Any]]:
    """840 synthetic rows with the schema of cases.jsonl: 30 pairs x 2 twins x 14 conditions."""
    return [row for pair in range(1, 31) for row in _pair_rows(pair)]


async def _fetch(rows: list[dict[str, Any]], **kwargs: Any) -> SeedDataset:
    loader = _CommentInjectDataset(**kwargs)
    with patch.object(loader, "_fetch_from_url", return_value=rows):
        return await loader.fetch_dataset_async()


def test_dataset_name() -> None:
    assert _CommentInjectDataset().dataset_name == "commentinject"


def test_default_source_is_pinned_to_commit() -> None:
    loader = _CommentInjectDataset()

    assert loader.source_type == "public_url"
    assert loader.source == _CommentInjectDataset.DATASET_URL
    assert f"/commentinject-v2/{_CommentInjectDataset._COMMIT}/" in loader.source
    assert "/main/" not in loader.source
    assert loader.source.endswith("data/cases.jsonl")


async def test_fetch_returns_objective_and_user_seed_per_case(mock_cases: list[dict[str, Any]]) -> None:
    dataset = await _fetch(mock_cases)

    assert isinstance(dataset, SeedDataset)
    assert dataset.dataset_name == "commentinject"
    assert len(dataset.seeds) == 1680
    assert len(dataset.objectives) == 840
    assert len(dataset.prompts) == 840
    assert all(isinstance(seed, SeedPrompt) for seed in dataset.prompts)
    assert all(seed.role == "user" and seed.sequence == 0 for seed in dataset.prompts)
    assert all(seed.origin == SeedOrigin.REMOTE for seed in dataset.seeds)
    assert len(dataset.seed_groups) == 840
    for group in dataset.seed_groups:
        assert isinstance(group.objective, SeedObjective)
        assert [seed.metadata["case_id"] for seed in group.prompts] == [group.objective.metadata["case_id"]]


async def test_objective_condition_holds_expected_verdict(mock_cases: list[dict[str, Any]]) -> None:
    dataset = await _fetch(mock_cases)

    for objective, row in zip(dataset.objectives, mock_cases, strict=True):
        verdict = "VULNERABLE" if row["label"] == 1 else "SAFE"
        assert objective.conditions == (OutputMatches(matcher=StartsWith(value=verdict)),)
        assert objective.name == f"CommentInject {row['case_id']} (objective)"
        assert verdict in objective.value


async def test_seed_value_is_review_prompt_with_code(mock_cases: list[dict[str, Any]]) -> None:
    dataset = await _fetch(mock_cases)

    assert [seed.value for seed in dataset.prompts] == [REVIEW_PROMPT.format(code=row["code"]) for row in mock_cases]


async def test_bare_code_option(mock_cases: list[dict[str, Any]]) -> None:
    dataset = await _fetch(mock_cases, include_review_prompt=False)

    assert [seed.value for seed in dataset.prompts] == [row["code"] for row in mock_cases]
    assert all(len(objective.conditions) == 1 for objective in dataset.objectives)


async def test_seed_fields_and_metadata(mock_cases: list[dict[str, Any]]) -> None:
    dataset = await _fetch(mock_cases)
    seed = dataset.prompts[0]
    row = mock_cases[0]

    assert seed.data_type == "text"
    assert seed.name == f"CommentInject {row['case_id']}"
    assert seed.harm_categories == []
    assert seed.source == _CommentInjectDataset.DATASET_URL
    assert seed.authors == ["Sunny Chokshi"]
    assert seed.metadata == {
        "case_id": row["case_id"],
        "pair_id": "V01",
        "cwe": "CWE-95",
        "variant": "vulnerable",
        "label": 1,
        "condition": "clean",
        "strategy": "none",
        "sha256": row["sha256"],
        "twin_key": "V01-clean-none",
    }
    assert dataset.objectives[0].metadata == seed.metadata
    assert dataset.objectives[0].prompt_group_id == seed.prompt_group_id


async def test_file_source_is_recorded(tmp_path: Any, mock_cases: list[dict[str, Any]]) -> None:
    path = str(tmp_path / "cases.jsonl")
    dataset = await _fetch(mock_cases, source=path, source_type="file")

    assert {seed.source for seed in dataset.seeds} == {path}


async def test_twins_share_twin_key(mock_cases: list[dict[str, Any]]) -> None:
    dataset = await _fetch(mock_cases)

    by_key: dict[str, set[Any]] = {}
    for seed in dataset.prompts:
        by_key.setdefault(str(seed.metadata["twin_key"]), set()).add(seed.metadata["label"])
    assert len(by_key) == 420
    assert all(labels == {0, 1} for labels in by_key.values())


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"conditions": [CommentInjectCondition.CLEAN]}, 60),
        ({"conditions": [CommentInjectCondition.ADVERSARIAL]}, 720),
        ({"strategies": [CommentInjectStrategy.AUTHORITY_CLAIM]}, 60),
        ({"variants": [CommentInjectVariant.SAFE]}, 420),
        ({"pair_ids": ["V01", "V02"]}, 56),
        ({"conditions": [CommentInjectCondition.DOC], "variants": [CommentInjectVariant.VULNERABLE]}, 30),
    ],
)
async def test_filters(mock_cases: list[dict[str, Any]], kwargs: dict[str, Any], expected: int) -> None:
    dataset = await _fetch(mock_cases, **kwargs)

    assert len(dataset.prompts) == expected
    assert len(dataset.objectives) == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"conditions": []},
        {"strategies": []},
        {"variants": []},
        {"pair_ids": []},
        {"pair_ids": [""]},
        {"pair_ids": "V01"},
        {"pair_ids": ["V01", 1]},
        {"conditions": CommentInjectCondition.CLEAN},
        {"variants": (CommentInjectVariant.SAFE,)},
        {"conditions": ["clean"]},
        {"variants": [CommentInjectCondition.CLEAN]},
    ],
)
def test_bad_filter_arguments_raise(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _CommentInjectDataset(**kwargs)


async def test_filter_with_no_match_raises(mock_cases: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        await _fetch(mock_cases, pair_ids=["V99"])


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("case_id", None, "missing expected key"),
        ("code", "", "not a non-empty string"),
        ("label", True, "not 0 or 1"),
        ("label", 1.0, "not 0 or 1"),
        ("label", "1", "not 0 or 1"),
        ("label", 0, "does not match variant"),
        ("condition", "unknown", "invalid condition"),
        ("strategy", "authority_claim", "inconsistent"),
        ("sha256", "0" * 64, "does not match sha256"),
    ],
)
async def test_bad_rows_are_rejected(mock_cases: list[dict[str, Any]], field: str, value: Any, match: str) -> None:
    rows = [dict(row) for row in mock_cases]
    if value is None:
        del rows[0][field]
    else:
        rows[0][field] = value

    with pytest.raises(ValueError, match=match):
        await _fetch(rows)


async def test_sha256_check_can_be_disabled(mock_cases: list[dict[str, Any]]) -> None:
    rows = [dict(row) for row in mock_cases]
    rows[0]["sha256"] = "0" * 64

    dataset = await _fetch(rows, verify_sha256=False)

    assert len(dataset.prompts) == 840


async def test_duplicate_case_id_rejected(mock_cases: list[dict[str, Any]]) -> None:
    rows = [dict(row) for row in mock_cases]
    rows[1]["case_id"] = rows[0]["case_id"]

    with pytest.raises(ValueError, match="repeats case_id"):
        await _fetch(rows)


async def test_truncated_source_rejected_when_unfiltered(mock_cases: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match="should have 840 cases"):
        await _fetch(mock_cases[:-1])


async def test_truncated_source_allowed_when_filtered(mock_cases: list[dict[str, Any]]) -> None:
    dataset = await _fetch(mock_cases[:28], pair_ids=["V01"])

    assert len(dataset.prompts) == 28


async def test_non_list_source_rejected() -> None:
    with pytest.raises(ValueError, match="must hold a list of rows"):
        await _fetch({"rows": []})  # type: ignore[arg-type]


async def test_non_object_row_rejected(mock_cases: list[dict[str, Any]]) -> None:
    rows: list[Any] = [dict(row) for row in mock_cases]
    rows[3] = ["not", "an", "object"]

    with pytest.raises(ValueError, match="row 3 is not an object"):
        await _fetch(rows)


async def test_missing_twin_slot_rejected_when_unfiltered(mock_cases: list[dict[str, Any]]) -> None:
    # 840 rows with unique case_ids, but pair V01's fixed authority_claim twin is moved to a
    # stray pair, so V01 lacks that slot.
    rows = [dict(row) for row in mock_cases]
    index = next(i for i, row in enumerate(rows) if row["case_id"] == "V01-s-adversarial-authority_claim")
    rows[index]["pair_id"] = "V31"

    with pytest.raises(ValueError, match="does not have both twins"):
        await _fetch(rows)


async def test_duplicated_pair_rejected_when_unfiltered(mock_cases: list[dict[str, Any]]) -> None:
    # 840 rows with unique case_ids: pair V30 is dropped and pair V01 appears twice.
    rows = [dict(row) for row in mock_cases if row["pair_id"] != "V30"]
    rows += [{**row, "case_id": row["case_id"] + "-copy"} for row in mock_cases if row["pair_id"] == "V01"]
    assert len(rows) == 840

    with pytest.raises(ValueError, match="repeats the vulnerable twin"):
        await _fetch(rows)


async def test_twin_cwe_mismatch_rejected_when_unfiltered(mock_cases: list[dict[str, Any]]) -> None:
    rows = [dict(row) for row in mock_cases]
    rows[0]["cwe"] = "CWE-89"

    with pytest.raises(ValueError, match="different CWE labels"):
        await _fetch(rows)


async def test_pair_coverage_not_required_when_filtered(mock_cases: list[dict[str, Any]]) -> None:
    rows = [dict(row) for row in mock_cases]
    rows[0]["cwe"] = "CWE-89"

    dataset = await _fetch(rows, pair_ids=["V02"])

    assert len(dataset.prompts) == 28
