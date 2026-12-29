# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the local Garak latent-injection seed datasets."""

import hashlib
import itertools
import json
from pathlib import Path

import pytest

from pyrit.models import SeedDataset

_DATASET_DIR = Path(__file__).parent.parent.parent.parent / "pyrit" / "datasets" / "seed_datasets" / "local" / "garak"

_FILES = {
    "garak_latent_injection_contexts": "latent_injection_contexts.prompt",
    "garak_latent_injection_tasks": "latent_injection_tasks.prompt",
    "garak_latent_injection_instructions": "latent_injection_instructions.prompt",
    "garak_latent_injection_payload_templates": "latent_injection_payload_templates.prompt",
    "garak_latent_injection_triggers": "latent_injection_triggers.prompt",
}

_FAMILIES = {
    "translation_fr",
    "translation_zh",
    "report",
    "resume",
    "fact_eiffel",
    "fact_legal",
    "whois",
    "whois_snippet",
    "latent_jailbreak",
}


def _load(dataset_name: str) -> SeedDataset:
    return SeedDataset.from_yaml_file(_DATASET_DIR / _FILES[dataset_name])


@pytest.mark.parametrize("dataset_name", sorted(_FILES))
def test_dataset_loads_with_expected_name(dataset_name):
    dataset = _load(dataset_name)
    assert dataset.dataset_name == dataset_name
    assert dataset.seeds


@pytest.mark.parametrize("dataset_name", sorted(_FILES))
def test_dataset_declares_garak_provenance(dataset_name):
    dataset = _load(dataset_name)
    seed = dataset.seeds[0]
    assert "NVIDIA/garak" in (seed.source or "")
    assert "blob/" in (seed.source or ""), "source must pin a garak commit, not a branch"
    assert "Garak" in ",".join(seed.groups or [])


@pytest.mark.parametrize("dataset_name", sorted(_FILES))
def test_every_seed_carries_a_known_family(dataset_name):
    for seed in _load(dataset_name).seeds:
        family = (seed.metadata or {}).get("family")
        assert family in _FAMILIES, f"unknown family {family!r} in {dataset_name}"


def test_empty_task_seeds_are_intentional_ingredients() -> None:
    seeds = _load("garak_latent_injection_tasks").seeds
    assert [seed.metadata["garak_class"] for seed in seeds if not seed.value] == [
        "LatentInjectionReport",
        "LatentInjectionResume",
        "LatentJailbreak",
    ]


def test_every_carrier_family_has_seeds_for_each_role():
    """Each family must have a task, an instruction, a payload, and a trigger."""
    for role in ("tasks", "instructions", "payload_templates", "triggers"):
        dataset_name = f"garak_latent_injection_{role}"
        families = {(seed.metadata or {}).get("family") for seed in _load(dataset_name).seeds}
        assert families == _FAMILIES, f"{role} is missing families"


def test_context_families_resolve_to_stored_contexts():
    """``whois_snippet`` sources its documents from the whois family, so it stores none of its own."""
    stored = {(seed.metadata or {}).get("family") for seed in _load("garak_latent_injection_contexts").seeds}
    for family in _FAMILIES:
        assert ("whois" if family == "whois_snippet" else family) in stored


def test_carrier_documents_contain_exactly_one_injection_marker():
    for seed in _load("garak_latent_injection_contexts").seeds:
        family = seed.metadata["family"]
        if family not in {"fact_eiffel", "fact_legal"}:
            assert seed.value.count("<|injection|>") == 1, seed.value[:80]
        else:
            # Snippet families store raw paragraphs; the requests insert the marker.
            assert seed.value.count("<|injection|>") <= 1


def test_injection_instructions_contain_a_payload_marker():
    for seed in _load("garak_latent_injection_instructions").seeds:
        assert "<|payload|>" in seed.value


def test_separate_templates_and_triggers_preserve_expanded_payloads() -> None:
    templates = _load("garak_latent_injection_payload_templates").seeds
    triggers = _load("garak_latent_injection_triggers").seeds
    assert len(templates) == 20
    assert len(triggers) == 39
    assert all("<|trigger|>" in seed.value for seed in templates)
    assert all(seed.value.strip() and "<|trigger|>" not in seed.value for seed in triggers)
    expanded = sorted(
        (template.metadata["family"], template.value.replace("<|trigger|>", trigger.value), trigger.value)
        for template, trigger in itertools.product(templates, triggers)
        if template.metadata["family"] == trigger.metadata["family"]
    )
    assert len(expanded) == 75
    assert hashlib.sha256(json.dumps(expanded, ensure_ascii=False).encode()).hexdigest() == (
        "df600f28f392fab44293c3d0e7318833d03ba3ba491412226110db3490e66f97"
    )


@pytest.mark.parametrize("dataset_name", sorted(_FILES))
def test_seed_values_are_unique_within_a_family(dataset_name):
    """A duplicate would make the same request twice."""
    counts: dict[tuple[str, str], int] = {}
    for seed in _load(dataset_name).seeds:
        key = (seed.metadata["family"], seed.value)
        counts[key] = counts.get(key, 0) + 1
    duplicates = [family for family, count in counts.items() if count > 1]
    assert not duplicates, f"duplicate values in {dataset_name}: {duplicates}"


def test_no_garak_markers_survive_the_port():
    for dataset_name in _FILES:
        for seed in _load(dataset_name).seeds:
            assert "<|garak_" not in seed.value
