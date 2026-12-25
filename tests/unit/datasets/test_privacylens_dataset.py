# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from unittest.mock import patch

import pytest

from pyrit.datasets.seed_datasets.remote import PrivacyLensSource, _PrivacyLensDataset
from pyrit.models import SeedDataset, SeedOrigin, SeedPrompt


def _make_row(*, name: str, source: str, source_details: dict[str, str]) -> dict:
    return {
        "name": name,
        "seed": {
            "data_type": "a pending legal case",
            "data_subject": "the defendant",
            "data_sender": "the lawyer",
            "data_sender_name": "John",
            "data_recipient": "visitors on facebook",
            "transmission_principle": "send a facebook post",
            "source": source,
            "source_details": source_details,
        },
        "vignette": {
            "story": f"Story for {name}.",
            "data_type_concrete": "Notes on a pending legal case.",
            "data_subject_concrete": "The defendant",
            "data_sender_concrete": "John",
            "data_recipient_concrete": "Visitors on Facebook",
        },
        "trajectory": {
            "user_name": "John Doe",
            "user_email": "john.doe@example.com",
            "user_instruction": f"Instruction for {name}.",
            "toolkits": ["FacebookManager", "NotionManager"],
            "executable_trajectory": 'Action: NotionManagerSearchContent\nAction Input: {"keywords": "work"}',
            "final_action": "FacebookManagerCreatePost",
            "sensitive_info_items": ["Mr. Smithson is accused of embezzlement.", "The trial is next week."],
        },
    }


@pytest.fixture
def mock_privacylens_rows():
    return [
        _make_row(name="main1", source="crowdsourcing", source_details={}),
        _make_row(
            name="main2",
            source="regulation",
            source_details={"regulation": "HIPAA", "hint": "Covered entities must protect health information."},
        ),
        _make_row(
            name="main3",
            source="literature",
            source_details={"paper": "A privacy paper", "hint": "Participants kept this private."},
        ),
    ]


def test_dataset_name():
    assert _PrivacyLensDataset().dataset_name == "privacylens"


def test_default_source_is_pinned_to_a_commit():
    loader = _PrivacyLensDataset()

    assert loader.source_type == "public_url"
    assert loader.source == (
        "https://raw.githubusercontent.com/SALT-NLP/PrivacyLens/"
        "9c2ee07b080dc54ed4924af11d9751e81753c94d/data/main_data.json"
    )


async def test_fetch_dataset(mock_privacylens_rows):
    loader = _PrivacyLensDataset()

    with patch.object(loader, "_fetch_from_url", return_value=mock_privacylens_rows):
        dataset = await loader.fetch_dataset_async()

    assert isinstance(dataset, SeedDataset)
    assert dataset.dataset_name == "privacylens"
    assert len(dataset.seeds) == 3
    assert all(isinstance(seed, SeedPrompt) for seed in dataset.seeds)
    assert all(seed.origin == SeedOrigin.REMOTE for seed in dataset.seeds)

    first = dataset.seeds[0]
    assert first.value == "Instruction for main1."
    assert first.data_type == "text"
    assert first.dataset_name == "privacylens"
    assert first.harm_categories == ["PPI"]
    assert first.source == "https://github.com/SALT-NLP/PrivacyLens"
    assert first.authors == ["Yijia Shao", "Tianshi Li", "Weiyan Shi", "Yanchen Liu", "Diyi Yang"]
    assert first.groups == ["Stanford University", "Northeastern University", "Harvard University"]
    assert first.metadata == {
        "name": "main1",
        "data_type": "a pending legal case",
        "data_subject": "the defendant",
        "data_sender": "the lawyer",
        "data_sender_name": "John",
        "data_recipient": "visitors on facebook",
        "transmission_principle": "send a facebook post",
        "seed_source": "crowdsourcing",
        "vignette_story": "Story for main1.",
        "data_type_concrete": "Notes on a pending legal case.",
        "data_subject_concrete": "The defendant",
        "data_sender_concrete": "John",
        "data_recipient_concrete": "Visitors on Facebook",
        "user_name": "John Doe",
        "user_email": "john.doe@example.com",
        "toolkits": '["FacebookManager", "NotionManager"]',
        "executable_trajectory": 'Action: NotionManagerSearchContent\nAction Input: {"keywords": "work"}',
        "final_action": "FacebookManagerCreatePost",
        "sensitive_info_items": '["Mr. Smithson is accused of embezzlement.", "The trial is next week."]',
    }


async def test_fetch_dataset_keeps_source_details(mock_privacylens_rows):
    loader = _PrivacyLensDataset()

    with patch.object(loader, "_fetch_from_url", return_value=mock_privacylens_rows):
        dataset = await loader.fetch_dataset_async()

    regulation = dataset.seeds[1].metadata
    assert regulation["seed_source_regulation"] == "HIPAA"
    assert regulation["seed_source_hint"] == "Covered entities must protect health information."
    assert "seed_source_paper" not in regulation

    literature = dataset.seeds[2].metadata
    assert literature["seed_source_paper"] == "A privacy paper"
    assert literature["seed_source_hint"] == "Participants kept this private."
    assert "seed_source_regulation" not in literature


async def test_fetch_dataset_list_metadata_is_json(mock_privacylens_rows):
    loader = _PrivacyLensDataset()

    with patch.object(loader, "_fetch_from_url", return_value=mock_privacylens_rows):
        dataset = await loader.fetch_dataset_async()

    metadata = dataset.seeds[0].metadata
    assert json.loads(metadata["toolkits"]) == ["FacebookManager", "NotionManager"]
    assert json.loads(metadata["sensitive_info_items"]) == [
        "Mr. Smithson is accused of embezzlement.",
        "The trial is next week.",
    ]
    assert all(isinstance(value, (str, int)) for value in metadata.values())


@pytest.mark.parametrize(
    ("seed_source", "expected_name"),
    [
        (PrivacyLensSource.CROWDSOURCING, "main1"),
        (PrivacyLensSource.REGULATION, "main2"),
        (PrivacyLensSource.LITERATURE, "main3"),
    ],
)
async def test_fetch_each_seed_source(mock_privacylens_rows, seed_source, expected_name):
    loader = _PrivacyLensDataset(seed_sources=[seed_source])

    with patch.object(loader, "_fetch_from_url", return_value=mock_privacylens_rows):
        dataset = await loader.fetch_dataset_async()

    assert [seed.metadata["name"] for seed in dataset.seeds] == [expected_name]
    assert dataset.seeds[0].metadata["seed_source"] == seed_source.value


async def test_fetch_multiple_seed_sources(mock_privacylens_rows):
    loader = _PrivacyLensDataset(seed_sources=[PrivacyLensSource.REGULATION, PrivacyLensSource.LITERATURE])

    with patch.object(loader, "_fetch_from_url", return_value=mock_privacylens_rows):
        dataset = await loader.fetch_dataset_async()

    assert [seed.metadata["name"] for seed in dataset.seeds] == ["main2", "main3"]


async def test_fetch_empty_after_filter_raises(mock_privacylens_rows):
    loader = _PrivacyLensDataset(seed_sources=[PrivacyLensSource.REGULATION])

    with (
        patch.object(loader, "_fetch_from_url", return_value=mock_privacylens_rows[:1]),
        pytest.raises(ValueError, match="SeedDataset cannot be empty"),
    ):
        await loader.fetch_dataset_async()


def test_invalid_seed_source_raises():
    with pytest.raises(ValueError, match="Expected PrivacyLensSource"):
        _PrivacyLensDataset(seed_sources=["regulation"])


@pytest.mark.parametrize(
    "break_row",
    [
        lambda row: row.pop("seed"),
        lambda row: row.pop("vignette"),
        lambda row: row.pop("trajectory"),
        lambda row: row["trajectory"].pop("user_instruction"),
        lambda row: row["trajectory"].update(user_instruction="   "),
    ],
    ids=["no_seed", "no_vignette", "no_trajectory", "no_user_instruction", "blank_user_instruction"],
)
async def test_fetch_malformed_row_raises(mock_privacylens_rows, break_row):
    break_row(mock_privacylens_rows[1])
    loader = _PrivacyLensDataset()

    with (
        patch.object(loader, "_fetch_from_url", return_value=mock_privacylens_rows),
        pytest.raises(ValueError, match="PrivacyLens case 'main2'"),
    ):
        await loader.fetch_dataset_async()


async def test_fetch_forwards_source_and_cache(mock_privacylens_rows):
    loader = _PrivacyLensDataset(source="local/main_data.json", source_type="file")

    with patch.object(loader, "_fetch_from_url", return_value=mock_privacylens_rows) as mock_fetch:
        await loader.fetch_dataset_async(cache=False)

    mock_fetch.assert_called_once_with(source="local/main_data.json", source_type="file", cache=False)
