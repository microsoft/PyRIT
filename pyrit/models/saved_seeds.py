# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Read the dataset settings of runs and presets saved before requests had ``seeds``."""

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter

from pyrit.models.dataset_limit import normalize_dataset_limit
from pyrit.models.scenario_dataset import ScenarioDatasetSettings

_SavedLimit = Annotated[
    Annotated[int, Field(ge=1, strict=True)] | Literal["all", "default"], BeforeValidator(normalize_dataset_limit)
]
_SAVED_NAMES = TypeAdapter(list[str])
# These limited each dataset but had no total, so a saved limit for each dataset was the only one.
_HAD_NO_TOTAL = frozenset(
    {
        "adaptive.image_technique_adaptive",
        "adaptive.text_adaptive",
        "airt.biosafety",
        "airt.psychosocial",
        "airt.rapid_response",
        "garak.doctor",
        "garak.suffix",
        "technique.sweep",
    }
)
# The default datasets of scenarios whose default has changed since.
_OLD_DEFAULT_DATASETS = {"benchmark.adversarial": ["harmbench"]}
_SAVED_FIELDS = ("datasets", "dataset_names", "max_dataset_size", "dataset_filters", "seed_group_selection")


class _SavedSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    max_size: _SavedLimit = "default"
    # Scans no longer refresh stored datasets.
    fetch: Any = None


class _SavedDatasets(BaseModel):
    """The ``datasets`` field as v1.2.1 and later builds saved it."""

    model_config = ConfigDict(extra="forbid")

    sources: list[_SavedSource] | None = None
    max_per_dataset: _SavedLimit = "default"
    max_total: _SavedLimit = "default"
    filters: dict[Literal["harm_categories", "data_types"], list[str]] | None = None
    fetch: Any = None


class _SavedSelection(BaseModel):
    """The ``seed_group_selection`` field; the request validates each entry."""

    seed_groups: list[Any]


def has_saved_dataset_fields(document: Mapping[str, Any]) -> bool:
    """
    Report whether a stored run request or preset sets a field that ``seeds`` replaced.

    Args:
        document (Mapping[str, Any]): The stored JSON.

    Returns:
        bool: Whether ``convert_saved_seeds`` has something to convert.
    """
    return any(document.get(name) is not None for name in _SAVED_FIELDS)


def convert_saved_seeds(document: Mapping[str, Any], *, defaults: ScenarioDatasetSettings) -> dict[str, Any]:
    """
    Turn a stored run request or preset into today's shape, with its dataset settings under ``seeds``.

    Call this only on a stored document. A new request in an old shape is refused.

    Args:
        document (Mapping[str, Any]): The stored JSON.
        defaults (ScenarioDatasetSettings): The scenario's default settings. A limit for each dataset needs its
            default datasets when the document names none.

    Returns:
        dict[str, Any]: A copy with ``seeds`` in place of the fields it replaced.

    Raises:
        ValueError: If the stored dataset settings are invalid.
    """
    result = {key: value for key, value in document.items() if key not in _SAVED_FIELDS}
    if (selection := document.get("seed_group_selection")) is not None:
        result["seeds"] = _SavedSelection.model_validate(selection).seed_groups
    elif saved := _read_saved_datasets(document):
        result["seeds"] = _to_query(saved=saved, defaults=defaults, scenario_name=document.get("scenario_name"))
    return result


def _read_saved_datasets(document: Mapping[str, Any]) -> _SavedDatasets | None:
    if document.get("datasets") is not None:
        return _SavedDatasets.model_validate(document["datasets"])
    names, filters = document.get("dataset_names"), document.get("dataset_filters")
    limit = document.get("max_dataset_size")
    if not (names or filters or limit is not None):
        return None
    return _SavedDatasets.model_validate(
        {
            "sources": [{"name": name} for name in _SAVED_NAMES.validate_python(names)] if names else None,
            "max_total": limit,
            "filters": filters or None,
        }
    )


def _to_query(
    *, saved: _SavedDatasets, defaults: ScenarioDatasetSettings, scenario_name: str | None
) -> dict[str, Any] | None:
    # The draw never picks from a dataset the scenario reads in full, so it isn't one of the chosen names.
    sources = [source for source in saved.sources or [] if source.name not in defaults.required_datasets]
    query: dict[str, Any] = {**(saved.filters or {})}
    if sources:
        query["dataset_names"] = [source.name for source in sources]
    limits = [
        saved.max_per_dataset if source.max_size == "default" else source.max_size
        for source in sources or [_SavedSource(name=name) for name in defaults.dataset_names]
    ]
    total = _sum_limits(limits=limits, default=defaults.max_total)
    if saved.max_total != "default":
        total = _smaller(saved.max_total, second=total)
    elif total != "default" and scenario_name not in _HAD_NO_TOTAL:
        # A saved limit for each dataset left the scenario's own total in place.
        total = _smaller(defaults.max_total, second=total)
    if total != "default":
        query["max_total"] = total
    if query and not sources and scenario_name in _OLD_DEFAULT_DATASETS:
        query["dataset_names"] = _OLD_DEFAULT_DATASETS[scenario_name]
    return query or None


def _sum_limits(*, limits: list[int | Literal["all", "default"]], default: int | Literal["all"]) -> _SavedLimit:
    """
    Add up the limits of each dataset.

    A dataset saved without a limit had the scenario's old one, which is gone, so the scenario's new maximum
    stands in for the whole sum when it's larger.

    Returns:
        int | Literal["all", "default"]: The sum, ``all`` if any dataset had no limit, or ``default`` if none was set.
    """
    known = [limit for limit in limits if limit != "default"]
    if not known:
        return "default"
    if "all" in known:
        return "all"
    total = sum(limit for limit in known if limit != "all")
    if len(known) == len(limits):
        return total
    return "all" if default == "all" else max(total, default)


def _smaller(first: _SavedLimit, *, second: _SavedLimit) -> _SavedLimit:
    numbers = [limit for limit in (first, second) if isinstance(limit, int)]
    if numbers:
        return min(numbers)
    return "all" if "all" in (first, second) else "default"
