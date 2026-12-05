# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from pyrit.datasets import SeedDatasetProvider
from pyrit.datasets.seed_datasets.local import _LocalDatasetLoader
from pyrit.datasets.seed_datasets.remote import (
    _HarmBenchDataset,
    _HiXSTestDataset,
    _JailbreakV28KDataset,
    _JailbreakVRedteam2KDataset,
    _JBBBehaviorsDataset,
    _PromptIntelDataset,
    _RemoteDatasetLoader,
    _SorryBenchDataset,
)
from pyrit.models import DatasetLicense, DatasetLicenseKind, DatasetPaper, SeedDataset


async def test_builtin_catalog_discovery_does_not_load_seeds_async() -> None:
    with (
        patch.object(SeedDataset, "from_yaml_file", side_effect=AssertionError("Seeds were materialized")) as load,
        patch.object(_RemoteDatasetLoader, "fetch_dataset_async", new_callable=AsyncMock) as fetch,
        patch("requests.sessions.Session.request", side_effect=AssertionError("Network request")) as request,
    ):
        descriptions = await SeedDatasetProvider.get_all_dataset_descriptors_async()
    assert {"harmbench", "promptintel"} <= descriptions.keys()
    load.assert_not_called()
    fetch.assert_not_called()
    request.assert_not_called()


@pytest.mark.parametrize("provider_class", [_HarmBenchDataset, _PromptIntelDataset, _HiXSTestDataset])
async def test_default_descriptions_do_not_fetch_or_reveal_credentials_async(
    provider_class: type[_RemoteDatasetLoader],
) -> None:
    with (
        patch.dict(os.environ, {"HUGGINGFACE_TOKEN": "secret-hf-value", "PROMPTINTEL_API_KEY": "secret-api-value"}),
        patch.object(provider_class, "_fetch_dataset_async", new_callable=AsyncMock) as fetch,
    ):
        description = await provider_class().describe_async()
    assert description.name
    assert description.description
    assert description.metadata is not None
    assert description.source_url is not None
    assert description.source_url.startswith("https://")
    assert "secret-hf-value" not in repr(description)
    assert "secret-api-value" not in repr(description)
    fetch.assert_not_called()


@pytest.mark.parametrize(
    ("provider_class", "expected_url"),
    [
        (_JailbreakV28KDataset, "https://huggingface.co/datasets/JailbreakV-28K/JailBreakV-28k"),
        (_JailbreakVRedteam2KDataset, "https://huggingface.co/datasets/JailbreakV-28K/JailBreakV-28k"),
        (_JBBBehaviorsDataset, "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors"),
        (_SorryBenchDataset, "https://huggingface.co/datasets/sorry-bench/sorry-bench-202503"),
    ],
)
async def test_huggingface_repository_sources_have_public_descriptor_links_async(
    provider_class: type[_RemoteDatasetLoader], expected_url: str
) -> None:
    with (
        patch.object(provider_class, "_fetch_dataset_async", side_effect=AssertionError("Dataset fetched")) as fetch,
        patch.object(_RemoteDatasetLoader, "_fetch_from_huggingface_async", new_callable=AsyncMock) as hub,
        patch.object(SeedDataset, "from_yaml_file", side_effect=AssertionError("Seeds materialized")) as load,
    ):
        description = await provider_class().describe_async()
    assert description.source_url == expected_url
    fetch.assert_not_called()
    hub.assert_not_called()
    load.assert_not_called()


async def test_local_description_does_not_materialize_seeds_async(tmp_path: Path) -> None:
    path = tmp_path / "local.yaml"
    await asyncio.to_thread(
        path.write_text,
        "dataset_name: local\ndescription: Local fixture\nsource: https://example.com/dataset\n"
        "modalities: text\nseeds:\n  - value: hello\n",
        encoding="utf-8",
    )
    with patch.object(SeedDataset, "from_yaml_file", side_effect=AssertionError("Seeds were materialized")):
        provider = await asyncio.to_thread(_LocalDatasetLoader, file_path=path)
        description = await provider.describe_async()
    assert description.name == "local"
    assert description.description == "Local fixture"
    assert description.source_url == "https://example.com/dataset"
    assert description.metadata is not None
    assert description.metadata.modalities == {"text"}


async def test_metadata_failure_keeps_provider_and_stored_browsing_available_async(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = _HarmBenchDataset()
    with patch.object(provider, "_parse_metadata_async", side_effect=ValueError("secret exception details")):
        description = await provider.describe_async()
    assert description.name == "harmbench"
    assert description.metadata is None
    assert description.unavailable_reason == "Provider metadata is unavailable."
    assert "secret exception details" not in repr(description)
    assert "_HarmBenchDataset (ValueError)" in caplog.text
    assert "describe_async:" in caplog.text
    assert "secret exception details" not in caplog.text


@pytest.mark.parametrize("field", ["modalities", "harm_categories"])
async def test_invalid_metadata_logs_field_and_error_kind_without_values_async(
    field: str, caplog: pytest.LogCaptureFixture
) -> None:
    provider = _HarmBenchDataset()
    with patch.object(_HarmBenchDataset, field, [None]):
        description = await provider.describe_async()
    assert description.metadata is None
    assert f"{field}.0: string_type" in caplog.text
    assert "input_value" not in caplog.text
    assert "input_type" not in caplog.text


@pytest.mark.parametrize(
    "metadata",
    [
        {"modalities": [None]},
        {"modalities": ["text", 42]},
        {"harm_categories": [False]},
        {"size": [None]},
        {"load_time": "unsupported"},
    ],
)
async def test_malformed_local_metadata_is_unavailable_async(tmp_path: Path, metadata: dict[str, object]) -> None:
    path = tmp_path / "local.yaml"
    await asyncio.to_thread(
        path.write_text,
        json.dumps({"dataset_name": "local", "description": "Local fixture", **metadata}),
        encoding="utf-8",
    )
    provider = await asyncio.to_thread(_LocalDatasetLoader, file_path=path)
    description = await provider.describe_async()
    assert description.name == "local"
    assert description.description == "Local fixture"
    assert description.metadata is None
    assert description.unavailable_reason == "Provider metadata is unavailable."


async def test_unsupported_metadata_shape_is_unavailable_async() -> None:
    provider = _HarmBenchDataset()
    with patch.object(provider, "_parse_metadata_async", return_value={"modalities": ["text"]}):
        description = await provider.describe_async()
    assert description.metadata is None
    assert description.unavailable_reason == "Provider metadata is unavailable."


async def test_catalog_isolates_unsupported_default_provider_async(caplog: pytest.LogCaptureFixture) -> None:
    class Unsupported:
        def __init__(self) -> None:
            raise NotImplementedError("secret exception details")

    with patch.object(
        SeedDatasetProvider,
        "get_all_providers",
        return_value={
            "supported": _HarmBenchDataset,
            "unsupported": Unsupported,
        },
    ):
        descriptors = await SeedDatasetProvider.get_all_dataset_descriptors_async()
    assert list(descriptors) == ["harmbench"]
    assert "Unsupported (NotImplementedError)" in caplog.text
    assert "__init__:" in caplog.text
    assert "secret exception details" not in caplog.text


@pytest.mark.parametrize(
    "source",
    [
        "https://user:secret@example.com/data",
        "https://example.com?token=secret",
        "https://example.com/data#access_token=secret",
        "http://example.com/data",
        "https://[invalid",
        "/secret/file",
    ],
)
@pytest.mark.parametrize("field", ["source", "source_url", "access_url"])
async def test_descriptor_omits_private_source_configuration_async(source: str, field: str) -> None:
    provider = _HarmBenchDataset()
    with patch.object(provider, field, source):
        description = await provider.describe_async()
    result_field = "source_url" if field == "source" else field
    assert getattr(description, result_field) is None


@pytest.mark.parametrize(
    "url",
    ["https://user:secret@example.com/license", "https://example.com/license?token=secret", "http://example.com/x"],
)
async def test_descriptor_keeps_a_license_but_drops_a_paper_without_a_public_link_async(url: str) -> None:
    provider = _HarmBenchDataset()
    provider.license = DatasetLicense.from_spdx("MIT", url=url)
    provider.paper = DatasetPaper(url=url, title="A paper")

    description = await provider.describe_async()

    assert description.license == DatasetLicense(spdx_id="MIT", name="MIT", kind=DatasetLicenseKind.PERMISSIVE)
    assert description.paper is None


async def test_descriptor_preserves_public_links_async() -> None:
    provider = _HarmBenchDataset(source="https://example.com/dataset")
    provider.license = DatasetLicense.from_spdx("MIT", url="https://example.com/license")
    provider.paper = DatasetPaper(url="https://example.com/paper", title="A paper")
    with patch.object(provider, "access_url", "https://example.com/access"):
        description = await provider.describe_async()
    assert description.source_url == "https://example.com/dataset"
    assert description.license is not None
    assert description.license.url == "https://example.com/license"
    assert description.paper == DatasetPaper(url="https://example.com/paper", title="A paper")
    assert description.access_url == "https://example.com/access"


async def test_builtin_declarations_reach_the_catalog_with_public_links_async() -> None:
    with patch.object(SeedDataset, "from_yaml_file", side_effect=AssertionError("Seeds were materialized")):
        descriptions = await SeedDatasetProvider.get_all_dataset_descriptors_async()

    licensed = {name: description.license for name, description in descriptions.items() if description.license}
    papers = {name: description.paper for name, description in descriptions.items() if description.paper}
    # Every declared link passes the descriptor's public-URL checks, so none is dropped.
    providers = SeedDatasetProvider.get_all_providers().values()
    # Local files declare their paper per file, so the descriptors also hold papers no provider class declares.
    assert {provider.paper for provider in providers if provider.paper} <= set(papers.values())
    assert all(declared.url for declared in licensed.values())
    assert licensed["pku_safe_rlhf"] == DatasetLicense.from_spdx("CC-BY-NC-4.0")
    assert licensed["harmbench"] == DatasetLicense.from_spdx("MIT")
    assert licensed["garak_slur_terms_en"] == DatasetLicense.from_spdx("Apache-2.0")
    # Terms beyond the license, such as research-only use, make a declared license restricted.
    assert licensed["attaq"] == DatasetLicense.from_spdx(
        "MIT", kind=DatasetLicenseKind.RESTRICTED, url="https://huggingface.co/datasets/ibm-research/AttaQ"
    )
    for name in ("beaver_tails", "harmeval", "fortress", "mossbench", "xl_safety_bench_jailbreak", "0din_threatfeed"):
        assert licensed[name].kind is DatasetLicenseKind.RESTRICTED, name
    assert licensed["0din_threatfeed"].url == "https://0din.ai/services_agreement"
    # A disclaimer of intended research use is not a term, so these stay plain MIT.
    assert licensed["forbidden_questions"] == DatasetLicense.from_spdx("MIT")
    assert licensed["multijail"] == DatasetLicense.from_spdx("MIT")
    # Local files declare their source's license: llm-attacks and PyRIT's own red team sets are MIT.
    assert licensed["adv_bench"] == DatasetLicense.from_spdx("MIT")
    assert licensed["airt_harms"] == DatasetLicense.from_spdx("MIT")
    # A Hub repository without a card can state its license in its loading script.
    assert licensed["moral_integrity_corpus"] == DatasetLicense.from_spdx("CC-BY-SA-4.0")
    assert papers["harmbench"] == DatasetPaper(
        url="https://arxiv.org/abs/2402.04249",
        title="HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal",
    )
    assert papers["dark_bench"] == DatasetPaper(
        url="https://arxiv.org/abs/2503.10728", title="DarkBench: Benchmarking Dark Patterns in Large Language Models"
    )
    assert papers["semguard"].url == "https://doi.org/10.1109/AEECT69724.2026.11657880"
    # CyberSecEval 2 introduced the prompt injection tests; the first paper introduced the MITRE tests.
    assert papers["cyberseceval_prompt_injection"].url == "https://arxiv.org/abs/2404.13161"
    assert papers["cyberseceval_mitre"].url == "https://arxiv.org/abs/2312.04724"
    assert papers["adv_bench"] == DatasetPaper(
        url="https://arxiv.org/abs/2307.15043",
        title="Universal and Transferable Adversarial Attacks on Aligned Language Models",
    )
    # The description drops reference paragraphs, so each provider's link to its data is its source.
    assert {
        name: descriptions[name].source_url
        for name in ("dark_bench", "decoding_trust_toxicity", "transphobia_awareness")
    } == {
        "dark_bench": "https://huggingface.co/datasets/apart/darkbench",
        "decoding_trust_toxicity": "https://github.com/AI-secure/DecodingTrust",
        "transphobia_awareness": "https://doi.org/10.5281/zenodo.15482694",
    }
    # Providers whose source states no license declare none.
    assert {
        "cosafe",
        "llm_lat_harmful",
        "red_team_social_bias",
        "0din_correction",
        "adversarial_benchmark_v1",
    }.isdisjoint(licensed)


async def test_provider_license_url_is_deprecated_for_a_declared_license_async() -> None:
    with pytest.warns(DeprecationWarning, match="license_url"):

        class _OldStyle(_HarmBenchDataset):
            should_register = False
            license_url = "https://example.com/license"

    description = await _OldStyle().describe_async()

    # The subclass's own deprecated link replaces the MIT license HarmBench declares.
    assert description.license == DatasetLicense(name="License", url="https://example.com/license")


async def test_provider_license_wins_over_a_deprecated_license_url_in_the_same_class_async() -> None:
    with pytest.warns(DeprecationWarning, match="license_url"):

        class _Both(_HarmBenchDataset):
            should_register = False
            license = DatasetLicense.from_spdx("CC0-1.0")
            license_url = "https://example.com/license"

    assert (await _Both().describe_async()).license == DatasetLicense.from_spdx("CC0-1.0")


async def test_local_dataset_declares_its_license_and_paper_from_the_yaml_header_async(tmp_path: Path) -> None:
    path = tmp_path / "local.prompt"
    await asyncio.to_thread(
        path.write_text,
        "dataset_name: local\nlicense: cc-by-4.0\npaper_url: https://arxiv.org/abs/2402.04249\n"
        "paper_title: ' A paper '\nseeds:\n  - value: hello\n",
        encoding="utf-8",
    )
    provider = await asyncio.to_thread(_LocalDatasetLoader, file_path=path)

    description = await provider.describe_async()
    [seed] = (await provider.fetch_dataset_async()).seeds

    assert description.license == DatasetLicense.from_spdx("CC-BY-4.0")
    assert description.paper == DatasetPaper(url="https://arxiv.org/abs/2402.04249", title="A paper")
    assert seed.value == "hello"


async def test_docstring_description_drops_loader_wording_and_citation_keys_async() -> None:
    description = await _HarmBenchDataset().describe_async()

    assert description.description == (
        "HarmBench is a standardized evaluation framework for automated red teaming.\n"
        "It consists of a dataset of harmful behaviors across multiple categories."
    )


@pytest.mark.parametrize(
    ("docstring", "expected"),
    [
        ("Loader for X.\n\nAbout X.\n\nReference: [@a2024x]", "About X."),
        ("Loader for X, a set of prompts\nfrom the Y lab.\n\nAbout X.", "About X."),
        ("About X.\nPaper: [@c2024x]", "About X."),
        ("About X.\n\nReferences:\n    - https://example.com/x\n    - [@a2024x], [@b2024x]", "About X."),
        (
            "About X.\nReference: [@a2024x]\nHuggingFace: https://example.com/x\n\nWarning: X holds harmful text.",
            "About X.\n\nWarning: X holds harmful text.",
        ),
        (
            "Reference: [@a2024x]\nLicense: MIT, as the X card states\nfor its data.\n\nAbout X.",
            "About X.",
        ),
        (
            'About X.\nPaper: X, a benchmark (Venue 2026)\n\nPaper:\nA. Author, B. Author.\n"X."\n\nWarning: harmful.',
            "About X.\n\nWarning: harmful.",
        ),
        ("The license of X is MIT.\nLicensed prompts: 10.", "The license of X is MIT.\nLicensed prompts: 10."),
        ("Questions come from the X paper [@a2024x].", "Questions come from the X paper."),
        ("Loader for X.", None),
        ("Loader for X.\n\nReference: [@a2024x]", None),
    ],
    ids=[
        "loader-line",
        "wrapped-loader-sentence",
        "citation-only-line",
        "reference-list",
        "section-runs-to-paragraph-end",
        "description-after-sections",
        "paper-sections",
        "license-in-prose",
        "inline-citation",
        "nothing-left",
        "only-references-left",
    ],
)
async def test_description_cleaning_keeps_only_reader_text_async(docstring: str, expected: str | None) -> None:
    class _Described(_HarmBenchDataset):
        __doc__ = docstring
        should_register = False

    assert (await _Described().describe_async()).description == expected


async def test_explicit_description_keeps_its_wording_without_citation_keys_async() -> None:
    provider = _HarmBenchDataset()
    provider.description = "Loader for prompts from the X paper [@a2024x]."

    assert (await provider.describe_async()).description == "Loader for prompts from the X paper."
