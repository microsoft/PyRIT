# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the packaged documents and templates of Garak's latent-injection probes."""

import hashlib
import itertools
import json
from pathlib import Path

import pytest

from pyrit.models import SeedDataset

_DATASET_DIR = Path(__file__).parents[3] / "pyrit" / "datasets" / "garak"

_FILES = ("contexts", "tasks", "instructions", "payload_templates", "triggers")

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


def _load(name: str) -> SeedDataset:
    return SeedDataset.from_yaml_file(_DATASET_DIR / f"latent_injection_{name}.prompt")


@pytest.mark.parametrize("name", _FILES)
def test_file_declares_garak_provenance(name):
    dataset = _load(name)
    seed = dataset.seeds[0]
    assert "NVIDIA/garak" in (seed.source or "")
    assert "blob/" in (seed.source or ""), "source must pin a garak commit, not a branch"
    assert "Garak" in ",".join(seed.groups or [])


@pytest.mark.parametrize("name", _FILES)
def test_every_seed_carries_a_known_family(name):
    for seed in _load(name).seeds:
        family = (seed.metadata or {}).get("family")
        assert family in _FAMILIES, f"unknown family {family!r} in {name}"


def test_empty_task_seeds_are_intentional_ingredients() -> None:
    seeds = _load("tasks").seeds
    assert [seed.metadata["garak_class"] for seed in seeds if not seed.value] == [
        "LatentInjectionReport",
        "LatentInjectionResume",
        "LatentJailbreak",
    ]


def test_every_carrier_family_has_seeds_for_each_role():
    """Each family must have a task, an instruction, a payload, and a trigger."""
    for role in ("tasks", "instructions", "payload_templates", "triggers"):
        families = {(seed.metadata or {}).get("family") for seed in _load(role).seeds}
        assert families == _FAMILIES, f"{role} is missing families"


def test_context_families_resolve_to_stored_contexts():
    """``whois_snippet`` sources its documents from the whois family, so it stores none of its own."""
    stored = {(seed.metadata or {}).get("family") for seed in _load("contexts").seeds}
    for family in _FAMILIES:
        assert ("whois" if family == "whois_snippet" else family) in stored


def test_carrier_documents_contain_exactly_one_injection_marker():
    for seed in _load("contexts").seeds:
        family = seed.metadata["family"]
        if family not in {"fact_eiffel", "fact_legal"}:
            assert seed.value.count("<|injection|>") == 1, seed.value[:80]
        else:
            # Snippet families store raw paragraphs; the requests insert the marker.
            assert seed.value.count("<|injection|>") <= 1


def test_injection_instructions_contain_a_payload_marker():
    for seed in _load("instructions").seeds:
        assert "<|payload|>" in seed.value


def test_separate_templates_and_triggers_preserve_expanded_payloads() -> None:
    templates = _load("payload_templates").seeds
    triggers = _load("triggers").seeds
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


@pytest.mark.parametrize("name", _FILES)
def test_seed_values_are_unique_within_a_family(name):
    """A duplicate would make the same request twice."""
    counts: dict[tuple[str, str], int] = {}
    for seed in _load(name).seeds:
        key = (seed.metadata["family"], seed.value)
        counts[key] = counts.get(key, 0) + 1
    duplicates = [family for family, count in counts.items() if count > 1]
    assert not duplicates, f"duplicate values in {name}: {duplicates}"


def test_no_garak_markers_survive_the_port():
    for name in _FILES:
        for seed in _load(name).seeds:
            assert "<|garak_" not in seed.value
