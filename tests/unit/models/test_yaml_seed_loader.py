# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re
from pathlib import Path

import pytest
import yaml

from pyrit.common.path import DATASETS_PATH
from pyrit.models import (
    DatasetLicense,
    DatasetPaper,
    SeedDataset,
    SeedObjective,
    SeedOrigin,
    SeedPrompt,
)
from pyrit.models.seeds import (
    load_seed_dataset_from_yaml,
    load_seed_from_yaml,
    load_seed_prompt_from_yaml_with_required_parameters,
    read_yaml_dataset_license,
    read_yaml_dataset_paper,
)
from pyrit.models.seeds.yaml_seed_loader import load_seed_dataset_from_untrusted_yaml


def _write(tmp_path, name, content):
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return p


def test_load_seed_from_yaml_returns_typed_seed(tmp_path):
    yaml_file = _write(tmp_path, "p.yaml", "value: hello world\ndata_type: text\n")

    loaded = load_seed_from_yaml(yaml_file, cls=SeedPrompt)

    assert isinstance(loaded, SeedPrompt)
    assert loaded.value == "hello world"
    # Loader is the trust boundary — it sets the jinja-template marker exactly once.
    assert loaded.is_jinja_template is True


def test_load_seed_from_yaml_supports_objective(tmp_path):
    yaml_file = _write(tmp_path, "o.yaml", "value: stop the attacker\n")

    loaded = load_seed_from_yaml(yaml_file, cls=SeedObjective)

    assert isinstance(loaded, SeedObjective)
    assert loaded.value == "stop the attacker"
    assert loaded.is_jinja_template is True


@pytest.mark.parametrize("origin", [None, "local"])
@pytest.mark.parametrize("seed_type", [SeedPrompt, SeedObjective])
def test_yaml_seed_accepts_local_or_missing_origin(
    *, tmp_path: Path, origin: str | None, seed_type: type[SeedPrompt] | type[SeedObjective]
) -> None:
    content = "value: hello\n"
    if origin is not None:
        content += f"origin: {origin}\n"
    path = _write(tmp_path, "seed.yaml", content)

    seed = load_seed_from_yaml(path, cls=seed_type)

    assert seed.origin is SeedOrigin.LOCAL
    assert seed.is_jinja_template


@pytest.mark.parametrize("origin", [origin for origin in SeedOrigin if origin is not SeedOrigin.LOCAL])
@pytest.mark.parametrize("seed_type", [SeedPrompt, SeedObjective])
def test_yaml_seed_rejects_conflicting_origin(
    *, tmp_path: Path, origin: SeedOrigin, seed_type: type[SeedPrompt] | type[SeedObjective]
) -> None:
    path = _write(tmp_path, "seed.yaml", f"value: hello\norigin: {origin.value}\n")

    with pytest.raises(ValueError, match=f"declares origin '{origin.value}'") as error:
        load_seed_from_yaml(path, cls=seed_type)
    assert str(path) in str(error.value)


@pytest.mark.parametrize("origin", [None, "local", "remote", "generated", "user", "unknown"])
@pytest.mark.parametrize("seed_type", ["prompt", "objective", "simulated_conversation"])
def test_yaml_dataset_validates_each_seed_origin(*, tmp_path: Path, origin: str | None, seed_type: str) -> None:
    content = f"seeds:\n  - value: first\n  - seed_type: {seed_type}\n"
    if seed_type == "simulated_conversation":
        content += "    adversarial_chat_system_prompt:\n      value: Generate a conversation.\n"
    else:
        content += "    value: second\n"
    if origin is not None:
        content += f"    origin: {origin}\n"
    path = _write(tmp_path, "dataset.yaml", content)

    if origin not in (None, "local"):
        with pytest.raises(ValueError, match=f"declares origin '{origin}'"):
            load_seed_dataset_from_yaml(path)
    else:
        dataset = load_seed_dataset_from_yaml(path)
        assert len(dataset.seeds) == 2
        assert all(seed.origin is SeedOrigin.LOCAL for seed in dataset.seeds)


def test_load_seed_from_yaml_overrides_in_file_value(tmp_path):
    # An ``is_jinja_template: false`` in the YAML must not let the file claim it is untrusted —
    # the loader's trust claim wins.
    yaml_file = _write(tmp_path, "p.yaml", "value: x\nis_jinja_template: false\n")

    loaded = load_seed_from_yaml(yaml_file, cls=SeedPrompt)

    assert loaded.is_jinja_template is True


def test_load_seed_from_yaml_accepts_string_path(tmp_path):
    yaml_file = _write(tmp_path, "p.yaml", "value: x\n")

    loaded = load_seed_from_yaml(str(yaml_file), cls=SeedPrompt)

    assert loaded.value == "x"


def test_load_seed_from_yaml_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_seed_from_yaml(tmp_path / "missing.yaml", cls=SeedPrompt)


def test_load_seed_from_yaml_empty_file_raises(tmp_path):
    yaml_file = _write(tmp_path, "empty.yaml", "")

    with pytest.raises(ValueError, match="is empty"):
        load_seed_from_yaml(yaml_file, cls=SeedPrompt)


def test_load_seed_from_yaml_top_level_list_raises(tmp_path):
    yaml_file = _write(tmp_path, "list.yaml", "- a\n- b\n")

    with pytest.raises(ValueError, match="must contain a mapping"):
        load_seed_from_yaml(yaml_file, cls=SeedPrompt)


def test_load_seed_from_yaml_invalid_yaml_raises(tmp_path):
    yaml_file = _write(tmp_path, "bad.yaml", "value: [unterminated\n")

    with pytest.raises(ValueError, match="Invalid YAML file"):
        load_seed_from_yaml(yaml_file, cls=SeedPrompt)


def test_load_seed_dataset_from_yaml_marks_seeds_as_trusted(tmp_path):
    yaml_file = _write(
        tmp_path,
        "ds.yaml",
        "name: tiny\nseeds:\n  - value: a\n  - value: b\n",
    )

    dataset = load_seed_dataset_from_yaml(yaml_file)

    assert isinstance(dataset, SeedDataset)
    assert [s.value for s in dataset.seeds] == ["a", "b"]
    # Trust marker propagates from the loader to each nested seed.
    assert all(s.is_jinja_template for s in dataset.seeds)


def test_load_seed_dataset_from_yaml_empty_raises(tmp_path):
    yaml_file = _write(tmp_path, "empty.yaml", "")

    with pytest.raises(ValueError, match="is empty"):
        load_seed_dataset_from_yaml(yaml_file)


def test_load_seed_dataset_from_yaml_default_dataset_name_fills_only_unnamed_seeds(tmp_path: Path) -> None:
    yaml_file = _write(
        tmp_path,
        "ds.yaml",
        "seeds:\n  - value: a\n  - value: b\n    dataset_name: per_seed\n",
    )

    dataset = load_seed_dataset_from_yaml(yaml_file, default_dataset_name="fallback")

    assert dataset.dataset_name == "fallback"
    assert [s.dataset_name for s in dataset.seeds] == ["fallback", "per_seed"]


@pytest.mark.parametrize("name_key", ["dataset_name", "name"])
def test_load_seed_dataset_from_yaml_declared_name_wins_over_default(tmp_path: Path, name_key: str) -> None:
    yaml_file = _write(tmp_path, "ds.yaml", f"{name_key}: declared\nseeds:\n  - value: a\n")

    dataset = load_seed_dataset_from_yaml(yaml_file, default_dataset_name="fallback")

    assert dataset.seeds[0].dataset_name == "declared"


def test_load_seed_dataset_from_yaml_without_default_leaves_unnamed_seeds(tmp_path: Path) -> None:
    yaml_file = _write(tmp_path, "ds.yaml", "seeds:\n  - value: a\n")

    dataset = load_seed_dataset_from_yaml(yaml_file)

    assert dataset.dataset_name is None
    assert dataset.seeds[0].dataset_name is None


def test_load_seed_dataset_from_untrusted_yaml_keeps_values_literal() -> None:
    text = (
        "is_jinja_template: true\n"
        "authors: Jane Doe\n"
        "seeds:\n"
        "  - value: 'Read {{ datasets_path }} and {{ 7 * 6 }}'\n"
        "    is_jinja_template: true\n"
        "  - value: Objective\n"
        "    seed_type: objective\n"
    )

    dataset = load_seed_dataset_from_untrusted_yaml(text, source="team.yaml", default_dataset_name="team")

    assert [seed.value for seed in dataset.seeds] == ["Read {{ datasets_path }} and {{ 7 * 6 }}", "Objective"]
    assert not any(seed.is_jinja_template for seed in dataset.seeds)
    assert all(seed.origin is SeedOrigin.LOCAL and seed.dataset_name == "team" for seed in dataset.seeds)
    assert dataset.seeds[0].authors == ["Jane Doe"]


def test_load_seed_prompt_from_yaml_with_required_parameters_succeeds(tmp_path):
    yaml_file = _write(
        tmp_path,
        "t.yaml",
        "value: hello {{ name }}\nparameters:\n  - name\n",
    )

    loaded = load_seed_prompt_from_yaml_with_required_parameters(yaml_file, ["name"])

    assert isinstance(loaded, SeedPrompt)
    assert loaded.parameters == ["name"]


def test_load_seed_prompt_from_yaml_with_required_parameters_missing_raises(tmp_path):
    yaml_file = _write(
        tmp_path,
        "t.yaml",
        "value: hello {{ name }}\nparameters:\n  - name\n",
    )

    with pytest.raises(ValueError, match="Template must have these parameters: name, age"):
        load_seed_prompt_from_yaml_with_required_parameters(yaml_file, ["name", "age"])


def test_load_seed_prompt_from_yaml_with_required_parameters_custom_error(tmp_path):
    yaml_file = _write(tmp_path, "t.yaml", "value: no params here\n")

    with pytest.raises(ValueError, match="bespoke"):
        load_seed_prompt_from_yaml_with_required_parameters(yaml_file, ["foo"], error_message="bespoke")


def test_classmethod_shims_delegate_to_loader(tmp_path):
    # Verifies the public classmethod surface (Seed.from_yaml_file et al.)
    # produces the same result as the loader functions — i.e. the shims are honest.
    yaml_file = _write(tmp_path, "p.yaml", "value: x\n")

    via_classmethod = SeedPrompt.from_yaml_file(yaml_file)
    via_function = load_seed_from_yaml(yaml_file, cls=SeedPrompt)

    assert via_classmethod.value == via_function.value
    assert via_classmethod.is_jinja_template == via_function.is_jinja_template is True


@pytest.mark.parametrize(
    "seed_class, document, key, line",
    [
        (SeedPrompt, "value: first\nvalue: replacement\n", "value", 2),
        (SeedDataset, "seeds: [{value: first}]\nseeds: [{value: replacement}]\n", "seeds", 2),
        (SeedDataset, "seeds:\n  - value: first\n    value: replacement\n", "value", 3),
        (SeedPrompt, "value: first\nmetadata:\n  source: first\n  source: second\n", "source", 4),
    ],
)
def test_public_seed_yaml_import_rejects_duplicate_keys(tmp_path, seed_class, document, key, line):
    path = _write(tmp_path, "duplicate.yaml", document)
    with pytest.raises(ValueError, match=f"duplicate key '{key}'") as error:
        seed_class.from_yaml_file(path)
    assert str(path) in str(error.value)
    assert f"line {line}" in str(error.value)


def test_public_seed_yaml_import_preserves_merge_overrides(tmp_path):
    path = _write(
        tmp_path,
        "merged.yaml",
        "seeds:\n  - &base\n    value: first\n    authors: [Original]\n  - <<: *base\n    value: second\n",
    )
    dataset = SeedDataset.from_yaml_file(path)
    assert [seed.value for seed in dataset.seeds] == ["first", "second"]
    assert all(seed.authors == ["Original"] for seed in dataset.seeds)


def test_public_single_seed_yaml_import_preserves_merge_override(tmp_path):
    path = _write(tmp_path, "merged.yaml", "<<: {value: base, authors: [Original]}\nvalue: explicit\n")
    seed = SeedPrompt.from_yaml_file(path)
    assert seed.value == "explicit"
    assert seed.authors == ["Original"]


# ----- Scalar-to-list canonicalization (loader-side YAML accommodation) -----


def test_load_seed_from_yaml_canonicalizes_scalar_authors_to_list(tmp_path):
    yaml_file = _write(tmp_path, "p.yaml", "value: hi\nauthors: Jane Doe\n")

    loaded = load_seed_from_yaml(yaml_file, cls=SeedPrompt)

    assert loaded.authors == ["Jane Doe"]


def test_load_seed_from_yaml_canonicalizes_scalar_parameters(tmp_path):
    yaml_file = _write(
        tmp_path,
        "p.yaml",
        "value: hello {{ name }}\nparameters: name\n",
    )

    loaded = load_seed_from_yaml(yaml_file, cls=SeedPrompt)

    assert loaded.parameters == ["name"]


def test_load_seed_from_yaml_passes_through_list_authors_unchanged(tmp_path):
    yaml_file = _write(
        tmp_path,
        "p.yaml",
        "value: hi\nauthors:\n  - Alice\n  - Bob\n",
    )

    loaded = load_seed_from_yaml(yaml_file, cls=SeedPrompt)

    assert loaded.authors == ["Alice", "Bob"]


def test_load_seed_dataset_from_yaml_canonicalizes_top_level_and_nested(tmp_path):
    yaml_file = _write(
        tmp_path,
        "ds.yaml",
        (
            "name: tiny\n"
            "authors: Top Author\n"
            "harm_categories: harm-1\n"
            "seeds:\n"
            "  - value: a\n"
            "    authors: Seed Author\n"
            "    groups: g1\n"
            "  - value: b\n"
        ),
    )

    dataset = load_seed_dataset_from_yaml(yaml_file)

    # Top-level scalars wrapped; dataset-level harm_categories propagates to seeds.
    assert dataset.harm_categories == ["harm-1"]
    # Per-seed scalar authors is wrapped before dataset-level merge with ["Top Author"].
    assert sorted(dataset.seeds[0].authors or []) == sorted(["Top Author", "Seed Author"])
    assert dataset.seeds[0].groups == ["g1"]
    # Pure inheritance from dataset defaults still works for the second seed.
    assert dataset.seeds[1].authors == ["Top Author"]


def test_model_now_rejects_programmatic_scalar_string():
    """The wrap-scalar accommodation has moved to the loader; the model is strict."""
    import pydantic

    with pytest.raises(pydantic.ValidationError):
        SeedPrompt(value="hi", authors="not a list")  # type: ignore[arg-type]


def test_dataset_header_license_and_paper_are_read_and_left_out_of_the_dataset(tmp_path: Path) -> None:
    yaml_file = _write(
        tmp_path,
        "ds.prompt",
        "dataset_name: tiny\nlicense: apache-2.0\npaper_url: https://arxiv.org/abs/2402.04249\n"
        "paper_title: ' HarmBench '\nseeds:\n  - value: a\n",
    )

    dataset = SeedDataset.from_yaml_file(yaml_file)
    header = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))

    assert [seed.value for seed in dataset.seeds] == ["a"]
    assert read_yaml_dataset_license(header) == DatasetLicense.from_spdx("Apache-2.0")
    assert read_yaml_dataset_paper(header) == DatasetPaper(url="https://arxiv.org/abs/2402.04249", title="HarmBench")


def test_dataset_header_without_declarations_declares_nothing() -> None:
    assert read_yaml_dataset_license({"dataset_name": "tiny"}) is None
    assert read_yaml_dataset_paper({"dataset_name": "tiny"}) is None
    assert read_yaml_dataset_paper({"paper_url": "https://example.com/paper"}) == DatasetPaper(
        url="https://example.com/paper"
    )


def test_dataset_header_reads_a_blank_paper_title_as_no_title() -> None:
    assert read_yaml_dataset_paper({"paper_url": "https://example.com/paper", "paper_title": "  "}) == DatasetPaper(
        url="https://example.com/paper"
    )


@pytest.mark.parametrize(
    ("header", "message"),
    [
        ("license: ''", "'license' must be an SPDX license ID"),
        ("license: [MIT]", "'license' must be an SPDX license ID"),
        ("license: MTI", "doesn't know the SPDX license ID 'MTI'"),
        ("paper_title: Only a title", "'paper_url' must be the paper's URL"),
        ("paper_url: 42", "'paper_url' must be the paper's URL"),
        ("paper_url: arxiv.org/abs/2307.15043", "must be a public https:// URL"),
        ("paper_url: http://arxiv.org/abs/2307.15043", "must be a public https:// URL"),
        ("paper_url: 'https://openreview.net/forum?id=odjMSBSWRt'", "must be a public https:// URL"),
        ("paper_url: ' https://arxiv.org/abs/2307.15043'", "must be a public https:// URL"),
        ("paper_url: https://example.com/paper\npaper_title: [A, B]", "'paper_title' must be text"),
    ],
)
def test_dataset_header_rejects_malformed_declarations(tmp_path: Path, header: str, message: str) -> None:
    yaml_file = _write(tmp_path, "ds.yaml", f"{header}\nseeds:\n  - value: a\n")

    with pytest.raises(ValueError, match=message):
        load_seed_dataset_from_yaml(yaml_file)


def _packaged_seed_dataset_files() -> list[Path]:
    """Every packaged .prompt and .yaml file whose top-level mapping holds a list of seeds."""
    files = sorted([*DATASETS_PATH.glob("**/*.prompt"), *DATASETS_PATH.glob("**/*.yaml")])
    candidates = [path for path in files if re.search(r"^seeds:", path.read_text(encoding="utf-8"), re.MULTILINE)]
    return [path for path in candidates if isinstance(yaml.safe_load(path.read_text(encoding="utf-8"))["seeds"], list)]


@pytest.mark.parametrize(
    "path", _packaged_seed_dataset_files(), ids=lambda path: path.relative_to(DATASETS_PATH).as_posix()
)
def test_every_packaged_seed_dataset_loads_through_from_yaml_file(path: Path) -> None:
    """Header declarations stay out of every reader's way, including scorers and converters that load these files."""
    header = yaml.safe_load(path.read_text(encoding="utf-8"))

    dataset = SeedDataset.from_yaml_file(path)

    assert dataset.seeds
    read_yaml_dataset_license(header)
    read_yaml_dataset_paper(header)


def test_packaged_seed_datasets_include_every_local_dataset() -> None:
    local = DATASETS_PATH / "seed_datasets" / "local"
    local_files = {*local.glob("**/*.prompt"), *local.glob("**/*.yaml")}

    assert local_files
    assert local_files <= set(_packaged_seed_dataset_files())
