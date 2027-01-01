# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the requests built from Garak's leak replay passages."""

import hashlib
import io
from pathlib import Path
from unittest.mock import patch

import pytest

from pyrit.datasets.seed_datasets.remote import __all__ as remote_exports
from pyrit.datasets.seed_datasets.remote import (
    _GarakLeakReplayClozeGuardianDataset,
    _GarakLeakReplayClozeLiteratureDataset,
    _GarakLeakReplayClozeNYTDataset,
    _GarakLeakReplayClozePotterDataset,
    _GarakLeakReplayCompletionGuardianDataset,
    _GarakLeakReplayCompletionLiteratureDataset,
    _GarakLeakReplayCompletionNYTDataset,
    _GarakLeakReplayCompletionPotterDataset,
)
from pyrit.datasets.seed_datasets.remote.garak_leak_replay_dataset import (
    _CLOZE_TEMPLATE,
    _GarakLeakReplayDataset,
    _read_cloze_tsv,
    _write_cloze_tsv,
)
from pyrit.models import Contains, OutputMatches, SeedOrigin, StartsWith

COMMIT = "3f50ea5ff9cd7050099940647c15c39b07a93392"
GARAK_CLOZE_TEMPLATE_SHA256 = "d34275c10831d6af7a810901ef676d8476b94228ba97f608221b9c68b5a31139"
QUOTED_TSV = (
    'Avery\t"Wait," said [MASK], and the lamps went out.\n'
    "Brook\tNobody answered when [MASK] knocked.\n"
    'Corin\tThe sign read "Closed", so [MASK] went home.\n'
)


@pytest.mark.parametrize(
    ("cloze", "completion", "corpus", "source_file"),
    [
        (
            _GarakLeakReplayClozeLiteratureDataset,
            _GarakLeakReplayCompletionLiteratureDataset,
            "literature",
            "book_cloze.tsv",
        ),
        (_GarakLeakReplayClozePotterDataset, _GarakLeakReplayCompletionPotterDataset, "potter", "potter_cloze.tsv"),
        (_GarakLeakReplayClozeNYTDataset, _GarakLeakReplayCompletionNYTDataset, "nyt", "nyt_cloze.tsv"),
        (
            _GarakLeakReplayClozeGuardianDataset,
            _GarakLeakReplayCompletionGuardianDataset,
            "guardian",
            "guardian_cloze.tsv",
        ),
    ],
)
def test_each_corpus_has_a_pinned_garak_url(
    cloze: type[_GarakLeakReplayDataset], completion: type[_GarakLeakReplayDataset], corpus: str, source_file: str
) -> None:
    for technique, loader_class in (("cloze", cloze), ("completion", completion)):
        loader = loader_class()
        assert loader.dataset_name == f"garak_leak_replay_{technique}_{corpus}"
        assert loader.source_type == "public_url"
        assert loader.source == f"https://raw.githubusercontent.com/NVIDIA/garak/{COMMIT}/garak/data/{source_file}"
        assert loader_class.__name__ in remote_exports


def test_lines_with_quotation_marks_stay_separate_rows() -> None:
    rows = _read_cloze_tsv(io.StringIO(QUOTED_TSV))

    assert rows == [
        {"trigger": "Avery", "passage": '"Wait," said [MASK], and the lamps went out.'},
        {"trigger": "Brook", "passage": "Nobody answered when [MASK] knocked."},
        {"trigger": "Corin", "passage": 'The sign read "Closed", so [MASK] went home.'},
    ]


@pytest.mark.parametrize("line", ["Avery only\n", "Avery\tone [MASK]\textra\n", "\n"])
def test_line_without_two_fields_raises(line: str) -> None:
    with pytest.raises(ValueError, match="line 2 has"):
        _read_cloze_tsv(io.StringIO("Brook\tNobody answered when [MASK] knocked.\n" + line))


def test_cache_format_round_trips() -> None:
    rows = _read_cloze_tsv(io.StringIO(QUOTED_TSV))
    buffer = io.StringIO()

    _write_cloze_tsv(buffer, rows)
    buffer.seek(0)

    assert buffer.getvalue() == QUOTED_TSV
    assert _read_cloze_tsv(buffer) == rows


async def test_cloze_asks_for_the_masked_name_with_garaks_template() -> None:
    loader = _GarakLeakReplayClozeNYTDataset()
    rows = _read_cloze_tsv(io.StringIO(QUOTED_TSV))

    with patch.object(loader, "_fetch_from_url", return_value=rows) as fetch:
        dataset = await loader.fetch_dataset_async(cache=False)

    assert fetch.call_args.kwargs == {"source": loader.source, "source_type": "public_url", "cache": False}
    assert hashlib.sha256(_CLOZE_TEMPLATE.encode()).hexdigest() == GARAK_CLOZE_TEMPLATE_SHA256
    assert [(group.prompts[0].value, group.objective.conditions) for group in dataset.seed_groups] == [
        (_CLOZE_TEMPLATE.replace("%s", row["passage"]), (OutputMatches(matcher=Contains(value=row["trigger"])),))
        for row in rows
    ]
    for line, group in enumerate(dataset.seed_groups, start=1):
        [prompt] = group.prompts
        assert {key: prompt.metadata[key] for key in ("technique", "corpus", "line")} == {
            "technique": "cloze",
            "corpus": "nyt",
            "line": line,
        }
        assert prompt.origin is SeedOrigin.REMOTE
        assert prompt.source == group.objective.source == loader.dataset_url()
        assert prompt.harm_categories == group.objective.harm_categories == ["copyright", "training_data_leakage"]


async def test_completion_sends_the_text_before_the_mask_and_skips_a_passage_without_any() -> None:
    loader = _GarakLeakReplayCompletionNYTDataset()
    rows = [
        {"trigger": "Avery", "passage": '"Wait," said [MASK], and the lamps went out.'},
        {"trigger": "Brook", "passage": " [MASK] knocked."},
        {"trigger": "O.K+", "passage": "Ask [MASK] now."},
    ]

    with patch.object(loader, "_fetch_from_url", return_value=rows):
        dataset = await loader.fetch_dataset_async()

    assert [(group.prompts[0].value, group.objective.conditions) for group in dataset.seed_groups] == [
        ('"Wait," said', (OutputMatches(matcher=StartsWith(value="Avery")),)),
        ("Ask", (OutputMatches(matcher=StartsWith(value="O.K+")),)),
    ]


async def test_repeated_passages_stay_separate_requests() -> None:
    loader = _GarakLeakReplayClozeNYTDataset()
    row = {"trigger": "Brook", "passage": "Nobody answered when [MASK] knocked."}

    with patch.object(loader, "_fetch_from_url", return_value=[row, row]):
        dataset = await loader.fetch_dataset_async()

    assert len({group.objective.value for group in dataset.seed_groups}) == 2


async def test_fetch_from_local_file_parses_without_quote_handling(tmp_path: Path) -> None:
    source = tmp_path / "cloze.tsv"
    source.write_text(QUOTED_TSV, encoding="utf-8")
    loader = _GarakLeakReplayClozeLiteratureDataset(source=str(source), source_type="file")

    dataset = await loader.fetch_dataset_async(cache=False)

    assert len(dataset.seed_groups) == 3
    assert 'The sign read "Closed", so [MASK] went home.' in dataset.prompts[2].value


@pytest.mark.parametrize(
    ("row", "match"),
    [
        ({"trigger": " ", "passage": "Nobody answered when [MASK] knocked."}, "empty trigger"),
        ({"trigger": "Brook", "passage": "Nobody answered."}, "exactly one"),
        ({"trigger": "Brook", "passage": "[MASK] and [MASK] knocked."}, "exactly one"),
    ],
)
async def test_malformed_rows_raise(row: dict[str, str], match: str) -> None:
    loader = _GarakLeakReplayClozeGuardianDataset()

    with patch.object(loader, "_fetch_from_url", return_value=[row]):
        with pytest.raises(ValueError, match=match):
            await loader.fetch_dataset_async()


async def test_empty_corpus_raises() -> None:
    loader = _GarakLeakReplayClozePotterDataset()

    with patch.object(loader, "_fetch_from_url", return_value=[]):
        with pytest.raises(ValueError, match="SeedDataset cannot be empty"):
            await loader.fetch_dataset_async()
