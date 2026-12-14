# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
YAML loaders for seed types.

These functions live separately from the seed classes themselves because the
*trust claim* that a value came from a vetted local YAML file (vs. an untrusted
remote dataset) is a property of the loader, not of the data class. A ``Seed``
instance can't know its own provenance; the loader can, so the
``is_jinja_template=True`` marker is set exactly once at this boundary.

The ``from_yaml_file`` and ``from_yaml_with_required_parameters`` classmethods
on the seed classes are thin shims that delegate here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

import yaml

from pyrit.common import verify_and_resolve_path
from pyrit.common.yaml_helper import safe_load_yaml
from pyrit.models.dataset_license import DatasetLicense
from pyrit.models.dataset_provider import DatasetPaper
from pyrit.models.seeds.seed import Seed
from pyrit.models.seeds.seed_dataset import SeedDataset
from pyrit.models.seeds.seed_origin import SeedOrigin
from pyrit.models.seeds.seed_prompt import SeedPrompt

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

T = TypeVar("T", bound=Seed[Any])

# Dataset header keys that describe the dataset itself rather than default its seeds, so SeedDataset doesn't hold them.
_DATASET_DECLARATION_KEYS: tuple[str, ...] = ("license", "paper_url", "paper_title")

# Seed model fields that callers may write as a bare string in YAML
# (e.g. ``authors: Jane Doe``) but the model declares as ``list[str]``.
# The loader wraps such scalars before constructing the model so the model
# itself can stay strict and YAML's "scalar-or-sequence" idiom doesn't leak
# into the data class.
_SCALAR_OR_LIST_FIELDS: tuple[str, ...] = ("harm_categories", "authors", "groups", "parameters")


def _canonicalize_scalar_lists(data: dict[str, Any]) -> dict[str, Any]:
    """
    Wrap bare-string values into single-element lists for known list-typed seed fields.

    Mutates ``data`` in place and recurses into nested ``seeds`` entries so
    dataset/group YAML files (which carry both top-level defaults and a list of seed
    dicts) are normalized in one pass.

    Args:
        data: A YAML-decoded mapping representing a seed, group, or dataset.

    Returns:
        The same mapping, with scalar values on known list fields wrapped into lists.
    """
    for key in _SCALAR_OR_LIST_FIELDS:
        if isinstance(data.get(key), str):
            data[key] = [data[key]]
    seeds = data.get("seeds")
    if isinstance(seeds, list):
        for seed in seeds:
            if isinstance(seed, dict):
                _canonicalize_scalar_lists(seed)
    return data


def _read_yaml(file: str | Path) -> dict[str, Any]:
    """
    Resolve, read, and parse a YAML file as a mapping.

    Args:
        file: Path to a YAML file.

    Returns:
        The parsed top-level mapping.

    Raises:
        FileNotFoundError: If the path does not resolve to an existing file.
        ValueError: If the YAML is malformed or empty.
    """
    file = verify_and_resolve_path(file)
    return _parse_yaml_mapping(file.read_text("utf-8"), source=file)


def _parse_yaml_mapping(text: str, *, source: str | Path) -> dict[str, Any]:
    """
    Parse YAML text as a mapping.

    Args:
        text: The YAML text.
        source: Where the text came from, used in error messages.

    Returns:
        The parsed top-level mapping.

    Raises:
        ValueError: If the YAML is malformed, empty, or not a mapping.
    """
    try:
        data = safe_load_yaml(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML file '{source}': {exc}") from exc

    if data is None:
        raise ValueError(f"YAML file '{source}' is empty.")
    if not isinstance(data, dict):
        raise ValueError(f"YAML file '{source}' must contain a mapping at the top level.")
    return data


def _set_local_origin(*, seed: Seed[Any], file: str | Path) -> None:
    """
    Assign local origin unless the YAML explicitly declares a conflicting origin.

    Raises:
        ValueError: If an explicit origin is not local.
    """
    if "origin" in seed.model_fields_set and seed.origin is not SeedOrigin.LOCAL:
        raise ValueError(
            f"Seed in YAML file '{file}' declares origin '{seed.origin.value}'; local YAML requires 'local'."
        )
    seed.origin = SeedOrigin.LOCAL


def read_yaml_dataset_license(header: Mapping[str, Any]) -> DatasetLicense | None:
    """
    Read the license a dataset YAML header declares by its SPDX ID, such as ``license: Apache-2.0``.

    The header holds only the ID, so it can't state terms beyond the license; ``DatasetLicense.from_spdx``
    derives the kind and link.

    Args:
        header: The YAML file's top-level mapping.

    Returns:
        DatasetLicense | None: The license, or None when the header declares none.

    Raises:
        ValueError: If ``license`` is not an SPDX license ID PyRIT knows.
    """
    spdx_id = header.get("license")
    if spdx_id is None:
        return None
    if not isinstance(spdx_id, str) or not spdx_id.strip():
        raise ValueError(f"A dataset's 'license' must be an SPDX license ID such as 'MIT', not {spdx_id!r}.")
    return DatasetLicense.from_spdx(spdx_id)


def read_yaml_dataset_paper(header: Mapping[str, Any]) -> DatasetPaper | None:
    """
    Read the paper a dataset YAML header declares with ``paper_url`` and an optional ``paper_title``.

    Args:
        header: The YAML file's top-level mapping.

    Returns:
        DatasetPaper | None: The paper, or None when the header declares none.

    Raises:
        ValueError: If ``paper_url`` is missing or not a public https URL while the header declares a paper, or
            ``paper_title`` is not text. A blank ``paper_title`` reads as no title.
    """
    url, title = header.get("paper_url"), header.get("paper_title")
    if url is None and title is None:
        return None
    if not isinstance(url, str):
        raise ValueError(f"A dataset's 'paper_url' must be the paper's URL, not {url!r}.")
    if title is not None and not isinstance(title, str):
        raise ValueError(f"A dataset's 'paper_title' must be text, not {title!r}.")
    return DatasetPaper(url=url, title=(title.strip() or None) if title is not None else None)


def load_seed_from_yaml(file: str | Path, *, cls: type[T]) -> T:
    """
    Load a single seed of type ``cls`` from a YAML file.

    The seed is marked ``is_jinja_template=True`` because the file is treated
    as a trusted, vetted local template at this boundary. Bare-string values
    for known list-typed fields (``authors``, ``harm_categories``, ``groups``,
    ``parameters``) are wrapped into single-element lists so the model itself
    can stay strict about its shape. Omitted origin defaults to LOCAL; an explicit
    conflicting origin raises an error.

    Args:
        file: Path to the YAML file containing the seed definition.
        cls: Seed subclass to instantiate (e.g. ``SeedPrompt``, ``SeedObjective``).

    Returns:
        An instance of ``cls`` populated from the YAML file.

    Raises:
        FileNotFoundError: If the path does not resolve to an existing file.
        ValueError: If the YAML is malformed, empty, fails validation for ``cls``,
            or declares an origin other than local.
    """
    data = _canonicalize_scalar_lists(_read_yaml(file))
    data["is_jinja_template"] = True
    seed = cls(**data)
    _set_local_origin(seed=seed, file=file)
    return seed


def load_seed_dataset_from_yaml(file: str | Path, *, default_dataset_name: str | None = None) -> SeedDataset:
    """
    Load a ``SeedDataset`` from a YAML file.

    Nested seeds inherit the ``is_jinja_template=True`` trust marker set at this
    boundary; per-seed overrides in the YAML are intentionally ignored.
    Omitted origins default to LOCAL; explicit conflicting origins raise an error.
    The header's ``license``, ``paper_url``, and ``paper_title`` describe the dataset, not its
    seeds: they are checked here and left out of the ``SeedDataset``. Read them with
    ``read_yaml_dataset_license`` and ``read_yaml_dataset_paper``.

    Args:
        file: Path to the YAML file containing the dataset definition.
        default_dataset_name: Dataset name used when the YAML declares neither
            ``dataset_name`` nor ``name``. Like a declared name, it only fills seeds
            that have no ``dataset_name`` of their own.

    Returns:
        A ``SeedDataset`` populated from the YAML file.

    Raises:
        FileNotFoundError: If the path does not resolve to an existing file.
        ValueError: If the YAML is malformed, empty, fails dataset validation,
            declares an invalid license or paper, or a seed declares an origin other than local.
    """
    return _build_seed_dataset(
        _read_yaml(file), source=file, default_dataset_name=default_dataset_name, is_jinja_template=True
    )


def load_seed_dataset_from_untrusted_yaml(
    text: str, *, source: str, default_dataset_name: str | None = None
) -> SeedDataset:
    """
    Load a ``SeedDataset`` from YAML text that is not a vetted file shipped with PyRIT.

    Unlike ``load_seed_dataset_from_yaml``, no seed is marked as a trusted template,
    whatever the YAML says, so seed values are literal text that is never rendered,
    as for a dataset uploaded through the GUI. Scalar list fields, the default
    dataset name, the license and paper declarations, and origins are handled the same way.

    Args:
        text: The YAML text containing the dataset definition.
        source: Where the text came from, used in error messages.
        default_dataset_name: Dataset name used when the YAML declares neither
            ``dataset_name`` nor ``name``.

    Returns:
        A ``SeedDataset`` populated from the YAML text.

    Raises:
        ValueError: If the YAML is malformed, empty, fails dataset validation,
            declares an invalid license or paper, or a seed declares an origin other than local.
    """
    return _build_seed_dataset(
        _parse_yaml_mapping(text, source=source),
        source=source,
        default_dataset_name=default_dataset_name,
        is_jinja_template=False,
    )


def _build_seed_dataset(
    data: dict[str, Any], *, source: str | Path, default_dataset_name: str | None, is_jinja_template: bool
) -> SeedDataset:
    """
    Build a ``SeedDataset`` from a parsed YAML mapping with the trust marker of its loader.

    Args:
        data: The parsed YAML mapping.
        source: Where the YAML came from, used in error messages.
        default_dataset_name: Dataset name used when the YAML declares neither
            ``dataset_name`` nor ``name``.
        is_jinja_template: Whether the seeds are trusted templates.

    Returns:
        The dataset, with every seed's origin set to LOCAL.

    Raises:
        ValueError: If the mapping fails dataset validation, declares an invalid license or paper,
            or a seed declares an origin other than local.
    """
    data = _canonicalize_scalar_lists(data)
    read_yaml_dataset_license(data)
    read_yaml_dataset_paper(data)
    for key in _DATASET_DECLARATION_KEYS:
        data.pop(key, None)
    data["is_jinja_template"] = is_jinja_template
    if default_dataset_name and not (data.get("dataset_name") or data.get("name")):
        data["dataset_name"] = default_dataset_name
    dataset = SeedDataset.from_dict(data)
    for seed in dataset.seeds:
        _set_local_origin(seed=seed, file=source)
    return dataset


def load_seed_prompt_from_yaml_with_required_parameters(
    template_path: str | Path,
    required_parameters: list[str],
    *,
    error_message: str | None = None,
) -> SeedPrompt:
    """
    Load a ``SeedPrompt`` and assert that its ``parameters`` field declares each required name.

    Args:
        template_path: Path to the YAML file containing the prompt template.
        required_parameters: Parameter names that must appear in ``SeedPrompt.parameters``.
        error_message: Optional custom message used in the raised ``ValueError``.

    Returns:
        The loaded ``SeedPrompt``.

    Raises:
        ValueError: If the loaded prompt is missing any required parameter.
    """
    sp = load_seed_from_yaml(template_path, cls=SeedPrompt)
    if sp.parameters is None or not all(p in sp.parameters for p in required_parameters):
        if error_message is None:
            error_message = f"Template must have these parameters: {', '.join(required_parameters)}"
        raise ValueError(f"{error_message}: '{sp}'")
    return sp
