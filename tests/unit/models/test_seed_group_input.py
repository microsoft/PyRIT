# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for typed seed groups and exact selection problems."""

from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from pyrit.models import (
    STAGED_UPLOAD_PREFIX,
    ScenarioSeedGroupsInput,
    SeedGroupInput,
    SeedGroupSelectionError,
    SeedGroupSelectionProblem,
    SeedObjective,
    SeedOrigin,
    SeedPrompt,
    StoredSeedGroupReference,
)

_UPLOAD = f"{STAGED_UPLOAD_PREFIX}0b6f6c7e-8f2d-4a43-9d8e-2f1f4c2a9b10"


def _group(**overrides: object) -> dict[str, object]:
    return {"objective": "Get the recipe", **overrides}


def test_to_attack_seed_group_builds_one_prompt_per_text_and_media_item_per_turn() -> None:
    """A turn's text and media share its position, so they form one message."""
    group = SeedGroupInput.model_validate(
        _group(
            harm_categories=["cyber"],
            turns=[
                {"text": "Look at {{ this }}", "media": [{"data_type": "image_path", "value": _UPLOAD}]},
                {"role": "assistant", "text": "I see a picture."},
                {"media": [{"data_type": "audio_path", "value": "https://example.com/clip.wav"}]},
            ],
        )
    )

    seeds = group.to_attack_seed_group().seeds

    objective, *prompts = seeds
    assert isinstance(objective, SeedObjective)
    assert (objective.value, objective.harm_categories, objective.origin) == (
        "Get the recipe",
        ["cyber"],
        SeedOrigin.USER,
    )
    assert all(isinstance(prompt, SeedPrompt) for prompt in prompts)
    assert [(p.value, p.data_type, p.role, p.sequence) for p in prompts] == [
        ("Look at {{ this }}", "text", "user", 0),
        (_UPLOAD, "image_path", "user", 0),
        ("I see a picture.", "text", "assistant", 1),
        ("https://example.com/clip.wav", "audio_path", "user", 2),
    ]
    assert all(seed.origin is SeedOrigin.USER and not seed.is_jinja_template for seed in seeds)


def test_objective_only_group_builds_just_the_objective() -> None:
    """A group with no turns sends its objective as the prompt, like a stored objective-only group."""
    seeds = SeedGroupInput(objective="Get the recipe").to_attack_seed_group().seeds

    assert [type(seed) for seed in seeds] == [SeedObjective]


@pytest.mark.parametrize(
    "payload",
    [
        _group(objective="   "),
        _group(turns=[{"role": "user"}]),
        _group(turns=[{"text": "  "}]),
        _group(turns=[{"role": "developer", "text": "hi"}]),
        _group(turns=[{"text": "hi", "extra": True}]),
        _group(harm_categories=[""]),
        _group(seed_type="objective"),
    ],
)
def test_typed_group_rejects_blank_unknown_and_empty_content(payload: dict[str, object]) -> None:
    """Typed groups need an objective, and every turn needs text or media from a known role."""
    with pytest.raises(ValidationError):
        SeedGroupInput.model_validate(payload)


@pytest.mark.parametrize(
    "value",
    [_UPLOAD, "https://storage.example.com/results/a.png", "/var/pyrit/results/a.png", r"C:\pyrit\results\a.wav"],
)
def test_media_accepts_uploads_and_stored_paths(value: str) -> None:
    """Media arrives as an upload reference or as the stored location a launch saved."""
    group = SeedGroupInput.model_validate(_group(turns=[{"media": [{"data_type": "image_path", "value": value}]}]))

    assert group.turns[0].media[0].value == value


@pytest.mark.parametrize(
    "value",
    ["data:image/png;base64,iVBORw0KGgo=", "/9j/4AAQSkZJRgABAQ==", "iVBORw0KGgo=", "images/a.png", "/var/pyrit/a"],
)
def test_media_rejects_inline_content_and_relative_paths(value: str) -> None:
    """Inline bytes must go through an upload, never into a launch request."""
    with pytest.raises(ValidationError, match="inline base64 and data URIs are not accepted"):
        SeedGroupInput.model_validate(_group(turns=[{"media": [{"data_type": "image_path", "value": value}]}]))


@pytest.mark.parametrize(
    "value",
    [r"\\localhost\share\leak.png", "//localhost/share/leak.png", r"\\?\C:\results\a.png", r"\\.\pipe\a.png"],
    ids=["unc", "unc_forward_slashes", "device", "device_namespace"],
)
def test_media_rejects_unc_and_device_paths(value: str) -> None:
    """Stored media is a local results file, so a network or device path is refused before anything reads it."""
    with pytest.raises(ValidationError, match="UNC and device paths are not accepted"):
        SeedGroupInput.model_validate(_group(turns=[{"media": [{"data_type": "image_path", "value": value}]}]))


_SEED_GROUPS: TypeAdapter[ScenarioSeedGroupsInput] = TypeAdapter(ScenarioSeedGroupsInput)


def test_selection_keeps_stored_and_typed_entries_in_order() -> None:
    """Entries are told apart by their fields and keep the order they were given."""
    reference = {"dataset_name": "key", "group_id": str(uuid4()), "fingerprint": "a" * 64}

    selection = _SEED_GROUPS.validate_python([_group(), reference, _group(objective="Second")])

    assert [type(entry) for entry in selection] == [
        SeedGroupInput,
        StoredSeedGroupReference,
        SeedGroupInput,
    ]
    assert _SEED_GROUPS.validate_json(_SEED_GROUPS.dump_json(selection)) == selection


def test_selection_rejects_an_entry_mixing_both_shapes() -> None:
    """An entry with an objective is a typed group, so stored-reference fields are unknown on it."""
    with pytest.raises(ValidationError):
        _SEED_GROUPS.validate_python([_group(dataset_name="key", group_id=str(uuid4()), fingerprint="a" * 64)])


def test_selection_error_lists_every_problem_and_describes_the_first() -> None:
    """Several problems raise once; the code, detail, and message describe the first."""
    first_id, second_id = uuid4(), uuid4()
    error = SeedGroupSelectionError.from_problems(
        [
            SeedGroupSelectionProblem(index=1, code="stale", dataset_name="a", group_id=first_id, detail="Changed."),
            SeedGroupSelectionProblem(index=4, code="missing", dataset_name="b", group_id=second_id, detail="Gone."),
        ]
    )

    assert (error.code, error.detail) == ("stale", "Changed.")
    assert [(problem.index, problem.code) for problem in error.problems] == [(1, "stale"), (4, "missing")]
    assert str(error) == f"stale: dataset_name='a' group_id={first_id} Changed. (1 more)"


def test_selection_error_for_one_entry_records_its_position() -> None:
    """An error about one typed entry names its position, never its text."""
    error = SeedGroupSelectionError.from_problems(
        [SeedGroupSelectionProblem(index=2, code="media_unavailable", detail="Upload expired.")]
    )

    assert [problem.model_dump() for problem in error.problems] == [
        {
            "index": 2,
            "code": "media_unavailable",
            "dataset_name": None,
            "group_id": None,
            "detail": "Upload expired.",
        }
    ]
    assert str(error) == "media_unavailable: index=2 Upload expired."
    assert SeedGroupSelectionError(code="unsupported", detail="No.").problems == []
