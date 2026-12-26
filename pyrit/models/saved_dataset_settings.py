# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Read the dataset settings of runs and presets saved before requests had ``seed_groups``."""

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter

from pyrit.models.dataset_limit import normalize_dataset_limit
from pyrit.models.scenario_dataset import ScenarioDatasetSettings

_SavedDatasetLimit = Annotated[
    Annotated[int, Field(ge=1, strict=True)] | Literal["all", "default"], BeforeValidator(normalize_dataset_limit)
]
_DATASET_NAMES_ADAPTER = TypeAdapter(list[str])
# These scenarios limited each dataset and had no total. A dataset got this limit when the request set none.
_OLD_LIMIT_PER_DATASET_BY_SCENARIO = {
    "adaptive.image_technique_adaptive": 4,
    "adaptive.text_adaptive": 4,
    "airt.biosafety": 10,
    "airt.psychosocial": 5,
    "airt.rapid_response": 4,
    "garak.doctor": 5,
    "garak.suffix": 5,
    "technique.sweep": 5,
}
# The default datasets of scenarios whose default has changed since.
_OLD_DEFAULT_DATASETS_BY_SCENARIO = {"benchmark.adversarial": ["harmbench"]}
_SAVED_DATASET_FIELDS = ("datasets", "dataset_names", "max_dataset_size", "dataset_filters", "seed_group_selection")


class _SavedDatasetSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    max_size: _SavedDatasetLimit = "default"
    # Scans no longer refresh stored datasets.
    fetch: Any = None


class _SavedDatasetSettings(BaseModel):
    """The ``datasets`` field as v1.2.1 and later builds saved it."""

    model_config = ConfigDict(extra="forbid")

    sources: list[_SavedDatasetSource] | None = None
    max_per_dataset: _SavedDatasetLimit = "default"
    max_total: _SavedDatasetLimit = "default"
    filters: dict[Literal["harm_categories", "data_types"], list[str]] | None = None
    fetch: Any = None


class _SavedSeedGroupSelection(BaseModel):
    """The ``seed_group_selection`` field; the request validates each entry."""

    seed_groups: list[Any]


def has_saved_dataset_fields(document: Mapping[str, Any]) -> bool:
    """
    Report whether a stored run request or preset sets a field that ``seed_groups`` replaced.

    Args:
        document (Mapping[str, Any]): The stored JSON.

    Returns:
        bool: Whether ``convert_saved_dataset_settings`` has something to convert.
    """
    return any(document.get(name) is not None for name in _SAVED_DATASET_FIELDS)


def convert_saved_dataset_settings(document: Mapping[str, Any], *, defaults: ScenarioDatasetSettings) -> dict[str, Any]:
    """
    Turn a stored run request or preset into today's shape, with its dataset settings under ``seed_groups``.

    Call this only on a stored document. A new request in an old shape is refused.

    Args:
        document (Mapping[str, Any]): The stored JSON.
        defaults (ScenarioDatasetSettings): The scenario's default settings. A limit for each dataset needs its
            default datasets when the document names none.

    Returns:
        dict[str, Any]: A copy with ``seed_groups`` in place of the fields it replaced.

    Raises:
        ValueError: If the stored dataset settings are invalid.
    """
    result = {key: value for key, value in document.items() if key not in _SAVED_DATASET_FIELDS}
    if (selection := document.get("seed_group_selection")) is not None:
        result["seed_groups"] = _SavedSeedGroupSelection.model_validate(selection).seed_groups
    elif saved := _read_saved_datasets(document):
        result["seed_groups"] = _to_seed_group_query(
            saved=saved, defaults=defaults, scenario_name=document.get("scenario_name")
        )
    return result


def _read_saved_datasets(document: Mapping[str, Any]) -> _SavedDatasetSettings | None:
    if document.get("datasets") is not None:
        return _SavedDatasetSettings.model_validate(document["datasets"])
    names, filters = document.get("dataset_names"), document.get("dataset_filters")
    limit = document.get("max_dataset_size")
    if not (names or filters or limit is not None):
        return None
    return _SavedDatasetSettings.model_validate(
        {
            "sources": [{"name": name} for name in _DATASET_NAMES_ADAPTER.validate_python(names)] if names else None,
            "max_total": limit,
            "filters": filters or None,
        }
    )


def _to_seed_group_query(
    *, saved: _SavedDatasetSettings, defaults: ScenarioDatasetSettings, scenario_name: str | None
) -> dict[str, Any] | None:
    # The draw never picks from a dataset the scenario reads in full, so it isn't one of the chosen names.
    sources = [source for source in saved.sources or [] if source.name not in defaults.required_datasets]
    query: dict[str, Any] = {**(saved.filters or {})}
    if sources:
        query["dataset_names"] = [source.name for source in sources]
    # A dataset's own limit came first, then the request's limit for each dataset, then the scenario's.
    old_limit = _OLD_LIMIT_PER_DATASET_BY_SCENARIO.get(scenario_name or "")
    fallback = saved.max_per_dataset if saved.max_per_dataset != "default" else old_limit or "all"
    names = query.get("dataset_names", defaults.dataset_names)
    sizes = {source.name: source.max_size for source in sources if source.max_size != "default"}
    limited = saved.max_per_dataset != "default" or sizes or (sources and old_limit)
    if saved.max_total != "default" or (names and limited):
        # An unset total meant the scenario's, if it had one.
        old_total = "all" if old_limit else defaults.max_seed_groups
        total = old_total if saved.max_total == "default" else saved.max_total
        query["max_seed_groups"] = _get_smallest_limit(
            total, _sum_limits([sizes.get(name, fallback) for name in names])
        )
    if query and not sources and scenario_name in _OLD_DEFAULT_DATASETS_BY_SCENARIO:
        query["dataset_names"] = _OLD_DEFAULT_DATASETS_BY_SCENARIO[scenario_name]
    return query or None


def _sum_limits(limits: list[_SavedDatasetLimit]) -> _SavedDatasetLimit:
    numbers = [limit for limit in limits if isinstance(limit, int)]
    return sum(numbers) if numbers and len(numbers) == len(limits) else "all"


def _get_smallest_limit(*limits: _SavedDatasetLimit) -> _SavedDatasetLimit:
    return min((limit for limit in limits if isinstance(limit, int)), default="all")
