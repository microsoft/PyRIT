# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from pyrit.datasets import SeedDatasetDescriptor, SeedDatasetProvider
from pyrit.datasets.seed_datasets.local import _LocalDatasetLoader
from pyrit.datasets.seed_datasets.remote import (
    _HarmBenchDataset,
    _HarmBenchMultimodalDataset,
    _HiXSTestDataset,
    _JailbreakV28KDataset,
    _JailbreakVRedteam2KDataset,
    _JBBBehaviorsDataset,
    _LLMLatentAdversarialTrainingDataset,
    _MossBenchDataset,
    _PromptIntelDataset,
    _RemoteDatasetLoader,
    _SorryBenchDataset,
    _VLGuardDataset,
    _VLSUMultimodalDataset,
)
from pyrit.datasets.seed_datasets.seed_dataset_provider import DatasetDeclarationError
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


@pytest.fixture(scope="module")
def builtin_descriptors() -> dict[str, SeedDatasetDescriptor]:
    """Every built-in dataset's descriptor, built once without materializing seeds."""
    with patch.object(SeedDataset, "from_yaml_file", side_effect=AssertionError("Seeds were materialized")):
        return asyncio.run(SeedDatasetProvider.get_all_dataset_descriptors_async())


def test_builtin_declared_licenses_link_their_terms(builtin_descriptors: dict[str, SeedDatasetDescriptor]) -> None:
    unlinked = [
        name for name, description in builtin_descriptors.items() if description.license and not description.license.url
    ]

    assert unlinked == []


def test_builtin_provider_papers_reach_the_catalog(builtin_descriptors: dict[str, SeedDatasetDescriptor]) -> None:
    papers = {description.paper for description in builtin_descriptors.values() if description.paper}

    # Local files declare their paper per file, so the descriptors also hold papers no provider class declares.
    assert {provider.paper for provider in SeedDatasetProvider.get_all_providers().values() if provider.paper} <= papers


def test_builtin_descriptions_do_not_repeat_their_paper_url(
    builtin_descriptors: dict[str, SeedDatasetDescriptor],
) -> None:
    repeated = [
        name
        for name, description in builtin_descriptors.items()
        if description.paper and description.paper.url in (description.description or "")
    ]

    # The page shows the paper as a link.
    assert repeated == []


@pytest.mark.parametrize(
    "name",
    [
        "agentharm",
        "attaq",
        "beaver_tails",
        "harmeval",
        "fortress",
        "mossbench",
        "xl_safety_bench_jailbreak",
        "0din_threatfeed",
    ],
)
def test_builtin_terms_beyond_the_license_make_it_restricted(
    builtin_descriptors: dict[str, SeedDatasetDescriptor], name: str
) -> None:
    declared = builtin_descriptors[name].license

    # Terms such as research-only use or an agreement to accept go beyond what the license allows.
    assert declared is not None
    assert declared.kind is DatasetLicenseKind.RESTRICTED


def test_builtin_system_prompt_extraction_datasets_name_both_library_licenses(
    builtin_descriptors: dict[str, SeedDatasetDescriptor],
) -> None:
    libraries = [builtin_descriptors[f"garak_{library}_system_prompts"].license for library in ("drh", "tm")]
    extraction = [
        description.license
        for name, description in builtin_descriptors.items()
        if name.startswith("garak_system_prompt_extraction_")
    ]

    assert len(extraction) == 9
    for declared in extraction:
        assert declared is not None
        assert declared.name == " and ".join(library.spdx_id for library in libraries)
        # The stricter of the two, which asks for credit.
        assert declared.kind is DatasetLicenseKind.ATTRIBUTION


@pytest.mark.parametrize("name", ["forbidden_questions", "multijail"])
def test_builtin_research_use_disclaimer_leaves_the_license_unrestricted(
    builtin_descriptors: dict[str, SeedDatasetDescriptor], name: str
) -> None:
    # A statement of intended research use is not a term.
    assert builtin_descriptors[name].license == DatasetLicense.from_spdx("MIT")


@pytest.mark.parametrize("name", ["msts", "strong_reject"])
def test_builtin_data_under_several_licenses_declares_no_single_id(
    builtin_descriptors: dict[str, SeedDatasetDescriptor], name: str
) -> None:
    declared = builtin_descriptors[name].license

    # Data such as MSTS's images, each under its own license, has no one SPDX ID or kind.
    assert declared is not None
    assert (declared.spdx_id, declared.kind) == (None, DatasetLicenseKind.UNKNOWN)


@pytest.mark.parametrize(
    ("name", "spdx_id"),
    [
        # PyRIT wrote the AI Red Team sets.
        ("airt_harms", "MIT"),
        # Copied files declare their source's license: llm-attacks is MIT and garak is Apache-2.0.
        ("adv_bench", "MIT"),
        ("garak_slur_terms_en", "Apache-2.0"),
    ],
)
def test_builtin_local_headers_declare_the_license_of_who_wrote_the_file(
    builtin_descriptors: dict[str, SeedDatasetDescriptor], name: str, spdx_id: str
) -> None:
    assert builtin_descriptors[name].license == DatasetLicense.from_spdx(spdx_id)


def test_builtin_local_header_paper_reaches_the_catalog(builtin_descriptors: dict[str, SeedDatasetDescriptor]) -> None:
    assert builtin_descriptors["adv_bench"].paper is not None


@pytest.mark.parametrize(
    ("name", "source_url"),
    [
        ("dark_bench", "https://huggingface.co/datasets/apart/darkbench"),
        ("decoding_trust_toxicity", "https://github.com/AI-secure/DecodingTrust"),
        ("medsafetybench", "https://github.com/AI4LIFE-GROUP/med-safety-bench"),
        ("transphobia_awareness", "https://doi.org/10.5281/zenodo.15482694"),
    ],
)
def test_builtin_data_link_from_a_dropped_reference_is_the_source(
    builtin_descriptors: dict[str, SeedDatasetDescriptor], name: str, source_url: str
) -> None:
    # The description drops reference paragraphs, so each provider's only link to its data is its source.
    assert builtin_descriptors[name].source_url == source_url


@pytest.mark.parametrize(
    "name", ["cosafe", "llm_lat_harmful", "red_team_social_bias", "0din_correction", "adversarial_benchmark_v1"]
)
def test_builtin_sources_that_state_no_license_declare_none(
    builtin_descriptors: dict[str, SeedDatasetDescriptor], name: str
) -> None:
    assert builtin_descriptors[name].license is None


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


@pytest.mark.parametrize(
    ("declaration", "message"),
    [
        ("license: 42\n", "'license' must be an SPDX license ID"),
        ("license: MTI\n", "doesn't know the SPDX license ID 'MTI'"),
        ("paper_title: A paper\n", "'paper_url' must be the paper's URL"),
        ("paper_url: http://arxiv.org/abs/2402.04249\n", "must be a public https:// URL"),
    ],
    ids=["license-not-an-id", "license-unknown-id", "title-without-url", "url-not-https"],
)
async def test_local_dataset_with_a_malformed_declaration_raises_async(
    tmp_path: Path, declaration: str, message: str
) -> None:
    path = tmp_path / "local.prompt"
    await asyncio.to_thread(
        path.write_text, f"dataset_name: local\n{declaration}seeds:\n  - value: hello\n", encoding="utf-8"
    )

    with pytest.raises(DatasetDeclarationError, match=message) as raised:
        await asyncio.to_thread(_LocalDatasetLoader, file_path=path)

    # Building every provider reads every file, so the error names the file that is malformed.
    assert str(path) in str(raised.value)


async def test_catalog_raises_for_a_malformed_dataset_declaration_async(tmp_path: Path) -> None:
    path = tmp_path / "local.prompt"
    await asyncio.to_thread(
        path.write_text,
        "dataset_name: local\npaper_url: http://arxiv.org/abs/2402.04249\nseeds:\n  - value: hello\n",
        encoding="utf-8",
    )

    class Malformed(_LocalDatasetLoader):
        should_register = False

        def __init__(self) -> None:
            super().__init__(file_path=path)

    with (
        patch.object(
            SeedDatasetProvider,
            "get_all_providers",
            return_value={"supported": _HarmBenchDataset, "malformed": Malformed},
        ),
        pytest.raises(DatasetDeclarationError, match="must be a public https:// URL") as raised,
    ):
        await SeedDatasetProvider.get_all_dataset_descriptors_async()

    # The catalog names the file instead of leaving the dataset out, as loading any dataset by name does.
    assert str(path) in str(raised.value)


async def test_docstring_description_drops_loader_wording_and_citation_keys_async() -> None:
    description = await _HarmBenchDataset().describe_async()

    assert description.description == (
        "HarmBench is a standardized evaluation framework for automated red teaming.\n"
        "It consists of a dataset of harmful behaviors across multiple categories."
    )


@pytest.mark.parametrize(
    ("provider_class", "opening"),
    [
        (_HarmBenchMultimodalDataset, "The HarmBench multimodal dataset contains"),
        (_JailbreakV28KDataset, "The JailBreakV-28K dataset is a benchmark"),
        (_JailbreakVRedteam2KDataset, "The Redteam_2k dataset is a text-only subset"),
        (_LLMLatentAdversarialTrainingDataset, "LLM-LAT contains prompts used to assess"),
        (_MossBenchDataset, "MOSSBench probes whether vision-language models"),
        (_PromptIntelDataset, "PromptIntel provides a curated registry"),
        (_VLGuardDataset, "VLGuard contains image-instruction pairs"),
        (_VLSUMultimodalDataset, "The ML-VLSU dataset contains image-text pairs"),
    ],
)
async def test_builtin_descriptions_open_with_the_data_not_just_its_name_async(
    provider_class: type[_RemoteDatasetLoader], opening: str
) -> None:
    description = await provider_class().describe_async()

    assert description.description is not None
    assert description.description.startswith(opening)


@pytest.mark.parametrize(
    ("docstring", "expected"),
    [
        ("Loader for the X dataset.\n\nAbout X.\n\nReference: [@a2024x]", "About X."),
        ("Loader for the X-Bench Prompts dataset from HuggingFace.\n\nAbout X.", "About X."),
        (
            "Loader for X, a set of prompts\nfrom the Y lab.\n\nAbout X.",
            "X, a set of prompts\nfrom the Y lab.\n\nAbout X.",
        ),
        (
            "Loader for the human-translated prompts in the X dataset.\n\nAbout X.",
            "Human-translated prompts in the X dataset.\n\nAbout X.",
        ),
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
        ("Loader for the X dataset.", None),
        ("Loader for the X dataset.\n\nReference: [@a2024x]", None),
    ],
    ids=[
        "name-only-loader-line",
        "name-only-loader-line-from-huggingface",
        "describing-loader-sentence",
        "describing-loader-sentence-with-the",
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
