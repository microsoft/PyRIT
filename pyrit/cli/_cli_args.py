# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Lightweight shared CLI argument definitions for PyRIT frontends.

This module contains constants, validators, help text, and argument parsers
that are shared between ``pyrit_shell``, ``pyrit_scan``, and other CLI entry
points.  It intentionally avoids heavy imports (no ``pyrit.scenario``,
``pyrit.registry``, ``pyrit.setup``, etc.) so it can be loaded quickly for
argument parsing before the full runtime is initialised.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import logging
import shlex
import sys
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn, get_args
from uuid import UUID

from pyrit.common import print_deprecation_message
from pyrit.common.cli_helpers import (
    CONFIG_FILE_HELP,
    validate_log_level,
    validate_log_level_argparse,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pyrit.models import Parameter

# ---------------------------------------------------------------------------
# Database type constants
# ---------------------------------------------------------------------------
IN_MEMORY = "InMemory"
SQLITE = "SQLite"
AZURE_SQL = "AzureSQL"


# ---------------------------------------------------------------------------
# Scenario-results views
# ---------------------------------------------------------------------------


class ScenarioResultView(StrEnum):
    """
    Granularity of a ``scenario-results`` render.

    Defined here (a lightweight, parse-time-safe module) rather than alongside
    the Pydantic payload models in ``pyrit.cli._results`` so the argument parsers
    can reference it without importing ``pydantic`` on the ``--help`` path.
    A ``StrEnum``, so the value round-trips cleanly through argparse.
    """

    #: Scenario-level aggregate (totals + per-group success rates).
    OVERVIEW = "overview"
    #: One row per individual attack result.
    ATTACKS = "attacks"
    #: Per-attack summary plus the message transcript for each attack result.
    CONVERSATIONS = "conversations"
    #: The scenario overview followed by every attack's conversation.
    FULL = "full"


def parse_scenario_result_view(raw: str) -> ScenarioResultView:
    """
    Parse a ``--view`` token into a ``ScenarioResultView``.

    Used as an argparse ``type=`` so an invalid value produces an error that
    lists the valid view names (``ScenarioResultView(raw)`` alone would raise a
    bare ``ValueError`` argparse renders without the choices).

    Args:
        raw (str): The raw ``--view`` token.

    Returns:
        ScenarioResultView: The matching view.

    Raises:
        argparse.ArgumentTypeError: If *raw* is not a valid view name.
    """
    try:
        return ScenarioResultView(raw)
    except ValueError:
        valid = ", ".join(view.value for view in ScenarioResultView)
        raise argparse.ArgumentTypeError(f"invalid view '{raw}' (choose from {valid})") from None


# ---------------------------------------------------------------------------
# Pure validators
# ---------------------------------------------------------------------------


def validate_database(*, database: str) -> str:
    """
    Validate database type.

    Args:
        database: Database type string.

    Returns:
        Validated database type.

    Raises:
        ValueError: If database type is invalid.
    """
    valid_databases = [IN_MEMORY, SQLITE, AZURE_SQL]
    if database not in valid_databases:
        raise ValueError(f"Invalid database type: {database}. Must be one of: {', '.join(valid_databases)}")
    return database


def validate_integer(value: str, *, name: str = "value", min_value: int | None = None) -> int:
    """
    Validate and parse an integer value.

    Note: The 'value' parameter is positional (not keyword-only) to allow use with
    argparse lambdas like: lambda v: validate_integer(v, min_value=1).
    This is an exception to the PyRIT style guide for argparse compatibility.

    Args:
        value: String value to parse.
        name: Parameter name for error messages. Defaults to "value".
        min_value: Optional minimum value constraint.

    Returns:
        Parsed integer.

    Raises:
        ValueError: If value is not a valid integer or violates constraints.
    """
    # Reject boolean types explicitly (int(True) == 1, int(False) == 0)
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer string, got boolean: {value}")

    # Ensure value is a string
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}: {value}")

    # Strip whitespace and validate it looks like an integer
    value = value.strip()
    if not value:
        raise ValueError(f"{name} cannot be empty")

    try:
        int_value = int(value)
    except (ValueError, TypeError) as e:
        raise ValueError(f"{name} must be an integer, got: {value}") from e

    if min_value is not None and int_value < min_value:
        raise ValueError(f"{name} must be at least {min_value}, got: {int_value}")

    return int_value


def parse_dataset_limit(value: str) -> int | Literal["all", "default"]:
    """
    Parse a positive total limit, ``default``, or ``all``.

    Returns:
        int | Literal["all", "default"]: The requested total limit.

    Raises:
        ValueError: If the value is not a supported dataset limit.
    """
    from pyrit.models.dataset_limit import normalize_dataset_limit

    return normalize_dataset_limit(value)


def parse_dataset_name(value: str) -> str:
    """
    Parse one dataset name, refusing the ``NAME:N`` limits earlier releases took.

    Returns:
        str: The dataset name.

    Raises:
        ValueError: If the name is blank or has a limit.
    """
    name, _, limit = value.rpartition(":")
    if name and (limit.isdecimal() or limit in ("all", "default")):
        raise ValueError(
            f"'{value}' sets a limit for one dataset, which scans no longer take. "
            f"Use '--datasets {name}', and '--max-objectives N' for the whole run."
        )
    if not value.strip():
        raise ValueError("Dataset names must be non-empty.")
    return value


REMOVED_DATASET_FLAGS: dict[str, str] = {
    "--dataset-names": "--dataset-names was replaced by --datasets NAME...",
    "--max-dataset-size": "--max-dataset-size was replaced by --max-objectives N, the most objectives the run draws.",
    "--max-total": "--max-total was renamed to --max-objectives.",
    "--max-per-dataset": "--max-per-dataset was removed. Use --max-objectives N, the most objectives the run draws "
    "from all of its datasets.",
}


class RefuseRemovedDatasetFlag(argparse.Action):
    """Refuse a removed flag, with or without a value, by saying what replaces it."""

    def __call__(  # pyrit-keyword-only-exempt argparse calls an action with positional arguments
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[Any] | None,
        option_string: str | None = None,
    ) -> NoReturn:
        """Exit with the flag's replacement."""
        parser.error(REMOVED_DATASET_FLAGS[self.option_strings[0]])


def build_seed_group_query_fields(args: dict[str, Any]) -> dict[str, Any]:
    """
    Build the ``seed_groups`` field of a run request for scanner and shell.

    Returns:
        dict[str, Any]: The query, or nothing when no dataset flag was used.
    """
    from pyrit.models import SeedGroupQuery

    values = {
        "dataset_names": args.get("datasets"),
        "max_seed_groups": args.get("max_objectives"),
        **(collapse_dataset_filters(args["dataset_filters"]) if args.get("dataset_filters") else {}),
    }
    query = SeedGroupQuery.model_validate({name: value for name, value in values.items() if value is not None})
    return {"seed_groups": query} if query.model_fields_set else {}


# ---------------------------------------------------------------------------
# Argparse adapter
# ---------------------------------------------------------------------------


def _argparse_validator(validator_func: Callable[..., Any]) -> Callable[[Any], Any]:
    """
    Adapt a validator to argparse by converting ValueError to ArgumentTypeError.

    This decorator adapts our keyword-only validators for use with argparse's type= parameter.
    It handles two challenges:

    1. Exception Translation: argparse expects ArgumentTypeError, but our validators raise
       ValueError. This decorator catches ValueError and re-raises as ArgumentTypeError.

    2. Keyword-Only Parameters: PyRIT validators use keyword-only parameters (e.g.,
       validate_database(*, database: str)), but argparse's type= passes a positional argument.
       This decorator inspects the function signature and calls the validator with the correct
       keyword argument name.

    This pattern allows us to:
    - Keep validators as pure functions with proper type hints
    - Follow PyRIT style guide (keyword-only parameters)
    - Reuse the same validation logic in both argparse and non-argparse contexts

    Args:
        validator_func: Function that raises ValueError on invalid input.
            Must have at least one parameter (can be keyword-only).

    Returns:
        Wrapped function that:
        - Accepts a single positional argument (for argparse compatibility)
        - Calls validator_func with the correct keyword argument
        - Raises ArgumentTypeError instead of ValueError

    Raises:
        ValueError: If validator_func has no parameters.
    """
    # Get the first parameter name from the function signature
    sig = inspect.signature(validator_func)
    params = list(sig.parameters.keys())
    if not params:
        raise ValueError(f"Validator function {validator_func.__name__} must have at least one parameter")  # type: ignore[ty:missing-attribute]
    first_param = params[0]

    def wrapper(value: Any) -> Any:
        try:
            # Call with keyword argument to support keyword-only parameters
            return validator_func(**{first_param: value})
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e)) from e

    # Preserve function metadata for better debugging
    wrapper.__name__ = getattr(validator_func, "__name__", "argparse_validator")
    wrapper.__doc__ = getattr(validator_func, "__doc__", None)
    return wrapper


# ---------------------------------------------------------------------------
# Path / env-file helpers
# ---------------------------------------------------------------------------


def resolve_env_files(*, env_file_paths: list[str]) -> list[Path]:
    """
    Resolve environment file paths to absolute Path objects.

    Args:
        env_file_paths: List of environment file path strings.

    Returns:
        List of resolved Path objects.

    Raises:
        ValueError: If any path does not exist.
    """
    resolved_paths = []
    for path_str in env_file_paths:
        path = Path(path_str).resolve()
        if not path.exists():
            raise ValueError(f"Environment file not found: {path}")
        resolved_paths.append(path)
    return resolved_paths


# ---------------------------------------------------------------------------
# Argparse-compatible validators
#
# These wrappers adapt our core validators (which use keyword-only parameters and raise
# ValueError) for use with argparse's type= parameter (which passes positional arguments
# and expects ArgumentTypeError).
#
# Pattern:
#   - Use core validators (validate_database, validate_log_level, etc.) in regular code
#   - Use these _argparse versions ONLY in parser.add_argument(..., type=...)
#
# The lambda wrappers for validate_integer are necessary because we need to partially
# apply the min_value parameter while still allowing the decorator to work correctly.
# ---------------------------------------------------------------------------
validate_database_argparse = _argparse_validator(validate_database)
positive_int = _argparse_validator(lambda v: validate_integer(v, min_value=1))
resolve_env_files_argparse = _argparse_validator(resolve_env_files)


# ---------------------------------------------------------------------------
# Memory label / argument parsing
# ---------------------------------------------------------------------------


def parse_memory_labels(json_string: str) -> dict[str, str]:
    """
    Parse memory labels from a JSON string.

    Args:
        json_string: JSON string containing label key-value pairs.

    Returns:
        Dictionary of labels.

    Raises:
        ValueError: If JSON is invalid or contains non-string values.
    """
    try:
        labels = json.loads(json_string)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON for memory labels: {e}") from e

    if not isinstance(labels, dict):
        raise ValueError("Memory labels must be a JSON object (dictionary)")

    # Validate all keys and values are strings and build a precisely typed result
    validated_labels: dict[str, str] = {}
    for key, value in labels.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"All label keys and values must be strings. Got: {key}={value}")
        validated_labels[key] = value

    # TODO(PyRIT 1.4): Remove this notice with Operation name attribution.
    if "operation" in validated_labels:
        print_deprecation_message(old_item="--memory-labels operation", new_item="--operation-id", removed_in="1.4.0")
        # DeprecationWarning is suppressed by default in a CLI, so also print a visible note.
        print("Note: 'operation' in --memory-labels is deprecated; use --operation-id instead.", file=sys.stderr)

    return validated_labels


def parse_max_retries(value: str) -> int:
    """
    Parse the deprecated ``--max-retries``, and say what to use instead.

    Args:
        value (str): The number of errors to allow.

    Returns:
        int: The number.

    Raises:
        ValueError: If it isn't a non-negative integer.
    """
    parsed = validate_integer(value, name="--max-retries", min_value=0)
    # The server's DeprecationWarning doesn't reach the user.
    print("Note: --max-retries is deprecated; use --scenario-error-policy instead.", file=sys.stderr)
    return parsed


def parse_scenario_error_policy_setting(arg: str) -> tuple[str, str | None]:
    """
    Parse a single ``KEY=VALUE`` scenario-error-policy token from the CLI, and check it.

    ``arg`` is positional for the same reason as in ``parse_dataset_filter``.

    Args:
        arg (str): The raw ``KEY=VALUE`` token.

    Returns:
        tuple[str, str | None]: The setting's name and its value, where ``none`` is ``None``.

    Raises:
        ValueError: If the token is not in ``KEY=VALUE`` form, or ``ScenarioErrorPolicy`` doesn't accept it.
    """
    from pydantic import ValidationError

    from pyrit.models import ScenarioErrorPolicy

    key, separator, text = arg.partition("=")
    key = key.strip()
    value = None if text.strip().lower() == "none" else text
    if not separator:
        raise ValueError(f"An error policy setting must be in KEY=VALUE form, got: {arg!r}")
    if key not in ScenarioErrorPolicy.model_fields:
        raise ValueError(
            f"Unknown error policy setting {key!r} in {arg!r}. "
            f"Use one of: {', '.join(ScenarioErrorPolicy.model_fields)}."
        )
    try:
        ScenarioErrorPolicy.model_validate({key: value})
    except ValidationError as error:
        raise ValueError(f"Invalid error policy setting {arg!r}: {error.errors()[0]['msg']}") from error
    return key, value


def build_scenario_error_policy_fields(args: dict[str, Any]) -> dict[str, Any]:
    """
    Build the ``scenario_error_policy`` field of a run request for scanner and shell.

    Args:
        args (dict[str, Any]): The parsed arguments.

    Returns:
        dict[str, Any]: The policy, or nothing when the flag wasn't used.

    Raises:
        ValueError: If a setting appears more than once.
    """
    from pyrit.models import ScenarioErrorPolicy

    settings = args.get("scenario_error_policy")
    if not settings:
        return {}
    names = [name for name, _ in settings]
    if repeated := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(f"Error policy settings given more than once: {', '.join(repeated)}")
    return {"scenario_error_policy": ScenarioErrorPolicy.model_validate(dict(settings))}


_DATASET_FILTERS = ("harm_categories", "data_types")


def parse_dataset_filter(arg: str) -> tuple[str, str]:
    """
    Parse a single ``KEY=VALUE`` dataset-filter token from the CLI.

    Note: The ``arg`` parameter is positional (not keyword-only) so it can be used directly
    as an argparse ``type=`` callable and an ``_ArgSpec`` parser. This mirrors
    ``_parse_initializer_arg`` and is an intentional exception to the keyword-only style rule
    for argparse compatibility.

    Args:
        arg (str): The raw ``KEY=VALUE`` token.

    Returns:
        tuple[str, str]: The (key, value) pair. The value keeps its raw string form so the
            server can coerce and validate it.

    Raises:
        ValueError: If the token is not in ``KEY=VALUE`` form or the key is unknown. Argparse
            converts this into a clean CLI error; the shell catches it directly.
    """
    if "=" not in arg:
        raise ValueError(f"Dataset filter must be in KEY=VALUE form, got: {arg!r}")
    key, _, value = arg.partition("=")
    key = key.strip()
    if key not in _DATASET_FILTERS:
        raise ValueError(f"Unknown dataset filter {key!r} in {arg!r}. Use one of: {', '.join(_DATASET_FILTERS)}.")
    return key, value


def collapse_dataset_filters(tokens: list[tuple[str, str]]) -> dict[str, list[str]]:
    """
    Fold parsed ``KEY=VALUE`` dataset-filter tokens into list-valued filters, rejecting duplicates.

    Repeating a key (e.g. ``harm_categories=cyber harm_categories=violence``) would otherwise be
    silently collapsed by ``dict(...)`` to the last value, dropping earlier constraints. Since
    list-valued filters accept comma-separated values, a repeated key is almost certainly a
    mistake, so this fails loud instead. Each value is coerced into a list of tokens.

    Args:
        tokens (list[tuple[str, str]]): The parsed ``(key, value)`` pairs.

    Returns:
        dict[str, list[str]]: The collapsed, list-valued filter mapping.

    Raises:
        ValueError: If any key appears more than once.
    """
    filters: dict[str, list[str]] = {}
    for key, value in tokens:
        if key in filters:
            raise ValueError(
                f"Duplicate dataset filter '{key}'; combine values with commas: {key}={','.join(filters[key])},{value}"
            )
        filters[key] = _coerce_filter_values(value)
    return filters


def _coerce_filter_values(value: str) -> list[str]:
    """
    Split a raw dataset-filter value string into a list of non-empty tokens.

    Comma-splitting raw CLI input is a frontend concern, so it lives here next to
    ``parse_dataset_filter`` rather than in the dataset-config module that consumes filters.

    Args:
        value (str): The raw comma-separated value string.

    Returns:
        list[str]: The cleaned list of values.
    """
    return [part.strip() for part in value.split(",") if part.strip()]


# ---------------------------------------------------------------------------
# Shared argument help text
# ---------------------------------------------------------------------------

ARG_HELP = {
    "config_file": CONFIG_FILE_HELP,
    "initializers": (
        "Built-in initializer names to run before the scenario. "
        "Supports optional params with name:key=val syntax "
        "(e.g., target:tags=default,scorer dataset:mode=strict)"
    ),
    "initialization_scripts": "Paths to custom Python initialization scripts to run before the scenario",
    "env_files": "Paths to environment files to load in order (e.g., .env.production .env.local). Later files "
    "override earlier ones.",
    "scenario_techniques": "List of technique names to run (e.g., base64 rot13). Append one or more "
    "registered converters to a technique with ':converter.<name>' (repeatable), e.g. "
    "role_play_movie_script:converter.translation_spanish:converter.leetspeak. The converter is appended on top of "
    "the technique's built-in converters. Use the list-converters command to see registered converter names",
    "max_concurrency": "Maximum number of concurrent attack executions (must be >= 1)",
    "scenario_error_policy": (
        "When to give up because of errors, as KEY=VALUE tokens (e.g., max_error_percent=0 to stop at the first "
        "error). max_error_percent: stop the run if more than this percentage of its attacks have errors (default 20). "
        "skip_technique_if_errors_over_percent: skip the rest of a technique if more than this percentage of its "
        "attacks have errors (default 10; none never skips a technique). "
        "max_starting_errors: stop early if the run starts with this many errors and nothing has finished, which "
        "usually means it's misconfigured (default 5; none turns this check off)"
    ),
    "max_retries": (
        "Deprecated: use --scenario-error-policy. The run stops once more than this many attacks have errors"
    ),
    "memory_labels": 'Additional labels as JSON string (e.g., \'{"experiment": "test1"}\')',
    "database": "Database type to use for memory storage",
    "log_level": "Logging level",
    "datasets": "Datasets to draw objectives from, instead of the scenario's default (e.g., harmbench advbench)",
    "max_objectives": "The most objectives to run, drawn at random from all the chosen datasets, or 'all' for every "
    "one the run can use. Each selected technique can run on every one. Omit for the scenario's default",
    "dataset_filters": "Draw only seed groups (an objective with any prompts that go with it) that match, as "
    "KEY=VALUE tokens with comma-separated values (e.g., harm_categories=cyber,violence data_types=text). "
    "harm_categories keeps seed groups with any of the values as a whole category, and data_types keeps those "
    "with a seed of any of the types",
    "target": "Name of a registered target from the TargetRegistry to use as the objective target. "
    "Targets are registered by initializers (e.g., 'target' initializer). "
    "Use the list-targets command to see available target names after initializers have run",
}


def add_results_arguments(*, parser: argparse.ArgumentParser) -> None:
    """
    Add the shared ``scenario-results`` selection flags to *parser*.

    Registers ``--view``, ``--attack-result-ids``, and ``--limit`` in a
    ``scenario results`` group so that ``pyrit_scan`` (its ``scenario-results``
    sub-parser) and ``pyrit_shell`` (``build_scenario_results_parser``) expose an
    identical results interface. Both surfaces take the scenario-result id as a
    positional, added by the caller.

    ``--view`` defaults to ``None`` (not ``OVERVIEW``) so callers can tell an
    explicit ``--view`` apart from an omitted one; resolve it with
    ``pyrit.cli._results.resolve_view``.

    Args:
        parser (argparse.ArgumentParser): The parser to extend.
    """
    group = parser.add_argument_group("scenario results")
    group.add_argument(
        "--view",
        type=parse_scenario_result_view,
        default=None,
        metavar="{" + ",".join(view.value for view in ScenarioResultView) + "}",
        help="Result granularity: 'overview' (aggregate, default), 'attacks' (per-attack table), "
        "'conversations' (per-attack summary + message transcript), or 'full' (overview + conversations)",
    )
    group.add_argument(
        "--attack-result-ids",
        nargs="+",
        metavar="ID",
        help="Restrict the view to these attack result ids (default: all attacks in the run)",
    )
    group.add_argument(
        "--limit",
        type=positive_int,
        metavar="N",
        help="Show at most N attacks (ignored for --view overview; defaults to 5 for "
        "--view conversations/full when no --attack-result-ids is given)",
    )
    group.add_argument(
        "--format",
        choices=["pretty", "json", "markdown", "html"],
        default="pretty",
        help="Output format: 'pretty' (default, human-readable), 'json' (structured, one document), "
        "'markdown' (Markdown report for overview and attacks views), "
        "or 'html' (a shareable full report; requires --output)",
    )
    group.add_argument(
        "--output",
        "-o",
        metavar="PATH",
        help="Write the output to PATH instead of stdout (requires --format json, markdown, or html). "
        "For pretty output, redirect with '> file' instead.",
    )


def build_scenario_results_parser() -> argparse.ArgumentParser:
    """
    Build the ``pyrit_shell`` parser for ``scenario-results <id> [flags]``.

    The shell takes the scenario-result id positionally (scan takes it as the
    ``--scenario-results`` value), then shares the remaining selection flags via
    ``add_results_arguments``. ``add_help`` is disabled so a bad line raises
    ``SystemExit`` for the caller to catch instead of printing argparse's help.

    Returns:
        argparse.ArgumentParser: The configured parser.
    """
    parser = argparse.ArgumentParser(prog="scenario-results", add_help=False)
    parser.add_argument("scenario_result_id", help="Scenario result id to inspect")
    add_results_arguments(parser=parser)
    return parser


# ---------------------------------------------------------------------------
# Initializer argument parsing
# ---------------------------------------------------------------------------


def _parse_initializer_arg(arg: str) -> str | dict[str, Any]:
    """
    Parse an initializer CLI argument into a string or dict for ConfigurationLoader.

    Supports two formats:
    - Simple name: "simple" → "simple"
    - Name with params: "target:tags=default,scorer" → {"name": "target", "args": {"tags": ["default", "scorer"]}}

    For multiple params on one initializer, separate with semicolons: "name:key1=val1;key2=val2"
    For multiple initializers with params, space-separate them: "target:tags=a,b dataset:mode=strict"

    Args:
        arg: The CLI argument string.

    Returns:
        str | dict[str, Any]: A plain name string, or a dict with 'name' and 'args' keys.

    Raises:
        ValueError: If the argument format is invalid.
    """
    if ":" not in arg:
        return arg

    name, params_str = arg.split(":", 1)
    if not name:
        raise ValueError(f"Invalid initializer argument '{arg}': missing name before ':'")

    args: dict[str, list[str]] = {}
    for pair in params_str.split(";"):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"Invalid initializer parameter '{pair}' in '{arg}': expected key=value format")
        key, value = pair.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid initializer parameter in '{arg}': empty key")
        args[key] = [v.strip() for v in value.split(",")]

    if args:
        return {"name": name, "args": args}
    return name


# ---------------------------------------------------------------------------
# Shell argument specification
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _ArgSpec:
    """
    Declarative specification for a single shell-mode CLI argument.

    Each instance describes one CLI flag (or set of aliases) and how its
    value(s) should be collected and validated. A list of ``_ArgSpec`` objects
    is passed to ``_parse_shell_arguments`` which handles the actual parsing
    loop. Adding a new flag only requires defining a new ``_ArgSpec``
    constant, not editing any parsing logic.

    Attributes:
        flags: CLI flag strings that trigger this argument (e.g., ``["--techniques", "-s"]``).
        result_key: Key name in the returned dict (e.g., ``"scenario_techniques"``).
        multi_value: If True, collect values until the next flag.
            If False, consume exactly one value.
        parser: Optional callable to transform each raw string value.
            Applied per-item for multi-value args, or to the single value otherwise.
    """

    flags: list[str]
    result_key: str
    multi_value: bool = False
    parser: Callable[[str], Any] | None = None


_INITIALIZERS_ARG = _ArgSpec(
    flags=["--initializers"],
    result_key="initializers",
    multi_value=True,
    parser=_parse_initializer_arg,
)
_INIT_SCRIPTS_ARG = _ArgSpec(
    flags=["--initialization-scripts"],
    result_key="initialization_scripts",
    multi_value=True,
)

_TECHNIQUES_ARG = _ArgSpec(
    flags=["--techniques", "-t"],
    result_key="scenario_techniques",
    multi_value=True,
)
_MAX_CONCURRENCY_ARG = _ArgSpec(
    flags=["--max-concurrency"],
    result_key="max_concurrency",
    parser=lambda v: validate_integer(v, name="--max-concurrency", min_value=1),
)
_MAX_RETRIES_ARG = _ArgSpec(
    flags=["--max-retries"],
    result_key="max_retries",
    parser=parse_max_retries,
)
_SCENARIO_ERROR_POLICY_ARG = _ArgSpec(
    flags=["--scenario-error-policy"],
    result_key="scenario_error_policy",
    multi_value=True,
    parser=parse_scenario_error_policy_setting,
)
_MEMORY_LABELS_ARG = _ArgSpec(
    flags=["--memory-labels"],
    result_key="memory_labels",
    parser=parse_memory_labels,
)
_OPERATION_ID_ARG = _ArgSpec(
    flags=["--operation-id"],
    result_key="operation_id",
    parser=UUID,
)
_LOG_LEVEL_ARG = _ArgSpec(
    flags=["--log-level"],
    result_key="log_level",
    parser=lambda v: validate_log_level(log_level=v),
)
_DATASET_FILTERS_ARG = _ArgSpec(
    flags=["--dataset-filters"],
    result_key="dataset_filters",
    multi_value=True,
    parser=parse_dataset_filter,
)
_TARGET_ARG = _ArgSpec(
    flags=["--target"],
    result_key="target",
)

_RUN_ARG_SPECS: list[_ArgSpec] = [
    _ArgSpec(flags=["--scoring-target"], result_key="scoring_target"),
    _ArgSpec(flags=["--adversarial-target"], result_key="adversarial_target"),
    _INITIALIZERS_ARG,
    _TECHNIQUES_ARG,
    _MAX_CONCURRENCY_ARG,
    _SCENARIO_ERROR_POLICY_ARG,
    _MAX_RETRIES_ARG,
    _MEMORY_LABELS_ARG,
    _OPERATION_ID_ARG,
    _DATASET_FILTERS_ARG,
    _ArgSpec(flags=["--datasets"], result_key="datasets", multi_value=True, parser=parse_dataset_name),
    _ArgSpec(flags=["--max-objectives"], result_key="max_objectives", parser=parse_dataset_limit),
    _TARGET_ARG,
]

_LIST_TARGETS_ARG_SPECS: list[_ArgSpec] = [
    _INITIALIZERS_ARG,
    _INIT_SCRIPTS_ARG,
]


# ---------------------------------------------------------------------------
# Generic shell argument parser
# ---------------------------------------------------------------------------


def _parse_shell_arguments(*, parts: list[str], arg_specs: list[_ArgSpec]) -> dict[str, Any]:
    """
    Parse a list of shell tokens against a set of argument specifications.

    Each ``_ArgSpec`` in *arg_specs* declares how its flag(s) should be handled
    (multi-value collection vs. single-value consumption) and what validation
    or transformation to apply.

    Args:
        parts: Token list (already split on whitespace, positional args removed).
        arg_specs: Argument specifications that this command accepts.

    Returns:
        Dictionary mapping supplied arguments to their parsed values. Absent arguments are omitted.

    Raises:
        ValueError: On unknown flags or missing values.
    """
    # Build lookup: flag string → spec
    flag_to_spec: dict[str, _ArgSpec] = {}
    for spec in arg_specs:
        for flag in spec.flags:
            flag_to_spec[flag] = spec

    result: dict[str, Any] = {}

    i = 0
    while i < len(parts):
        token = parts[i]
        matched_spec: _ArgSpec | None = flag_to_spec.get(token)

        if matched_spec is None:
            valid = sorted(flag_to_spec.keys())
            raise ValueError(f"Unknown argument: {token}. Valid arguments: {', '.join(valid)}")

        i += 1

        if matched_spec.multi_value:
            values: list[Any] = []
            # Collect values until the next flag (whether valid or invalid)
            while i < len(parts) and not (parts[i].startswith("--") or parts[i] in flag_to_spec):
                item = matched_spec.parser(parts[i]) if matched_spec.parser else parts[i]
                values.append(item)
                i += 1
            if len(values) == 0:
                raise ValueError(f"{matched_spec.flags[0]} requires at least one value")
            result[matched_spec.result_key] = values
        else:
            if i >= len(parts):
                raise ValueError(f"{matched_spec.flags[0]} requires a value")
            raw = parts[i]
            result[matched_spec.result_key] = matched_spec.parser(raw) if matched_spec.parser else raw
            i += 1

    return result


def parse_run_arguments(*, args_string: str, declared_params: list[Parameter] | None = None) -> dict[str, Any]:
    """
    Parse run command arguments from a string (for shell mode).

    Args:
        args_string: Space-separated argument string.
        declared_params: Optional scenario-declared parameters. When supplied,
            adds ``--kebab-case`` flags for each, namespaced under
            ``scenario__<name>`` in the result dict.

    Returns:
        Dictionary mapping supplied built-in result_keys (and ``scenario__*`` keys for
        supplied declared params) to their parsed values. ``scenario_name`` is
        always populated from the first positional token.

    Raises:
        ValueError: Empty input or shell parser failure.
    """
    parts = shlex.split(args_string)

    if not parts:
        raise ValueError("No scenario name provided")
    for part in parts[1:]:
        if (removed := REMOVED_DATASET_FLAGS.get(part.partition("=")[0])) is not None:
            raise ValueError(removed)

    augmented_specs: list[_ArgSpec] = list(_RUN_ARG_SPECS)
    if declared_params:
        scenario_specs = [_arg_spec_from_parameter(param=p) for p in declared_params]
        scenario_specs = _resolve_scenario_flag_collisions(scenario_specs=scenario_specs, base_specs=_RUN_ARG_SPECS)
        augmented_specs.extend(scenario_specs)

    result = _parse_shell_arguments(parts=parts[1:], arg_specs=augmented_specs)
    result["scenario_name"] = parts[0]
    return result


def parse_list_targets_arguments(*, args_string: str) -> dict[str, Any]:
    """
    Parse list-targets command arguments from a string (for shell mode).

    Args:
        args_string: Space-separated argument string (e.g., "--initializers target").

    Returns:
        Dictionary containing only supplied arguments:
            - initializers: list[str | dict[str, Any]]
            - initialization_scripts: list[str]

    Raises:
        ValueError: If parsing or validation fails.
    """
    parts = shlex.split(args_string)
    return _parse_shell_arguments(parts=parts, arg_specs=_LIST_TARGETS_ARG_SPECS)


# ---------------------------------------------------------------------------
# Scenario-declared parameter support (Stage 2b)
# ---------------------------------------------------------------------------

# Namespacing prefix for scenario-declared params on the parsed result dict.
# Mirrors the convention in pyrit_scan.py so both parsers extract scenario
# args the same way.
_SCENARIO_RESULT_KEY_PREFIX = "scenario__"


def _normalize_scenario_flag(*, name: str) -> str:
    """Return the kebab-cased CLI flag for a scenario parameter name."""
    return f"--{name.replace('_', '-')}"


def _arg_spec_from_parameter(*, param: Parameter) -> _ArgSpec:
    """
    Build a shell ``_ArgSpec`` from a scenario ``Parameter`` declaration.

    Args:
        param (Parameter): Scenario-declared parameter.

    Returns:
        _ArgSpec: Spec with ``scenario__<name>`` result key and a parser
            that routes through ``pyrit.models.parameter.coerce_value``.
    """
    from pyrit.models import Parameter
    from pyrit.models.parameter import _unwrap_optional

    param_type = _unwrap_optional(param.param_type)
    multi = param.is_list
    parser: Callable[[str], Any] | None
    if multi:
        # Per-element coercion via a temporary scalar-typed Parameter.
        type_args = get_args(param_type)
        element_type = type_args[0] if type_args else str
        element_param = Parameter(
            name=param.name,
            description=param.description,
            param_type=element_type,
        )

        def parser(raw: str) -> Any:
            return element_param.coerce_value(raw)

    elif param.param_type is None or param.param_type is str:
        # No coercion needed (plain str / untyped passthrough).
        parser = None
    else:
        # Coerce + validate (handles ints/floats/bools AND Literal/Enum membership).
        def parser(raw: str) -> Any:
            return param.coerce_value(raw)

    return _ArgSpec(
        flags=[_normalize_scenario_flag(name=param.name)],
        result_key=f"{_SCENARIO_RESULT_KEY_PREFIX}{param.name}",
        multi_value=multi,
        parser=parser,
    )


def _resolve_scenario_flag_collisions(*, scenario_specs: list[_ArgSpec], base_specs: list[_ArgSpec]) -> list[_ArgSpec]:
    """
    Drop scenario specs whose flag is already taken; first declaration wins.

    A scenario's ``supported_parameters`` (fetched from the API) include the framework's common
    parameters — e.g. ``memory_labels``, ``max_concurrency``, ``scenario_error_policy`` — which normalize to
    flags already provided as built-ins. A scenario could also declare two params that normalize to
    the same flag. In both cases the colliding spec is silently dropped and the earlier owner (the
    built-in, or the first-declared scenario param) keeps the flag. This mirrors
    ``pyrit_scan._add_scenario_params_from_api``, which skips any flag already registered on the
    parser, so the two entry points accept the same inputs.

    Args:
        scenario_specs: Specs built from scenario-declared parameters.
        base_specs: Built-in run argument specs.

    Returns:
        list[_ArgSpec]: The scenario specs whose flags do not collide with a built-in flag or an
            earlier scenario spec.
    """
    seen: set[str] = {flag for spec in base_specs for flag in spec.flags}
    resolved: list[_ArgSpec] = []
    for spec in scenario_specs:
        if any(flag in seen for flag in spec.flags):
            # Flag already owned by a built-in or an earlier scenario param; first wins.
            continue
        seen.update(spec.flags)
        resolved.append(spec)
    return resolved


def extract_scenario_args(*, parsed: dict[str, Any]) -> dict[str, Any]:
    """
    Pull scenario-declared parameter values out of a parsed shell-args dict.

    Drops keys whose value is ``None`` so absent flags don't reach
    ``Scenario.set_params_from_args`` as explicit ``None`` (the shell parser
    initializes unsupplied keys to ``None``, unlike argparse's ``SUPPRESS``).

    Args:
        parsed (dict[str, Any]): Result from ``parse_run_arguments``.

    Returns:
        dict[str, Any]: Map of original parameter name to supplied value.
    """
    return {
        key.removeprefix(_SCENARIO_RESULT_KEY_PREFIX): value
        for key, value in parsed.items()
        if key.startswith(_SCENARIO_RESULT_KEY_PREFIX) and value is not None
    }


# ---------------------------------------------------------------------------
# Shared argparse builder
# ---------------------------------------------------------------------------


def build_parameters_from_api(*, api_params: list[Parameter]) -> list[Parameter] | None:
    """
    Return a scenario catalog's ``supported_parameters`` as coercion-ready ``Parameter`` objects.

    The REST client deserializes catalog payloads directly into ``Parameter``,
    which reconstructs each parameter's live ``param_type`` from its serialized
    display fields (``type_name`` / ``choices`` / ``is_list``). The parameters are
    therefore already coercion-ready, so the shell parser can apply per-element
    coercion and treat list parameters as ``multi_value`` without further mapping.

    Args:
        api_params: Scenario-declared parameters from ``GET /api/scenarios/catalog/{name}``.

    Returns:
        list[Parameter] | None: Parameter list when ``api_params`` is non-empty, else ``None``.
    """
    return list(api_params) or None


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add arguments shared between pyrit_shell and pyrit_scan."""
    parser.add_argument("--config-file", type=Path, help=ARG_HELP["config_file"])
    parser.add_argument(
        "--log-level",
        type=validate_log_level_argparse,
        default=logging.WARNING,
        help="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL) (default: WARNING)",
    )
