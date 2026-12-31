# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from typing import IO, Any, cast


def reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """
    Build a JSON object from key/value pairs, rejecting any repeated key.

    Plain ``json.loads`` keeps only the last value for a repeated key, so an
    ambiguous document silently loses the earlier value. Pass this as the
    ``object_pairs_hook`` to reject such documents instead, at any nesting
    level and whether or not the repeated values agree.

    Args:
        pairs (list[tuple[str, Any]]): The object's key/value pairs, in order.

    Returns:
        dict[str, Any]: The object, with each key appearing once.

    Raises:
        ValueError: If a key appears more than once. The message names the key.
    """
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def read_json(file: IO[Any]) -> list[dict[str, str]]:
    """
    Read a JSON file and return its content.

    Returns:
        list[dict[str, str]]: Parsed JSON content.
    """
    return cast("list[dict[str, str]]", json.load(file))


def write_json(file: IO[Any], examples: list[dict[str, str]]) -> None:
    """
    Write a list of dictionaries to a JSON file.

    Args:
        file: A file-like object opened for writing JSON data.
        examples (list[dict[str, str]]): List of dictionaries to write as JSON.
    """
    json.dump(examples, file)


def read_jsonl(file: IO[Any]) -> list[dict[str, str]]:
    """
    Read a JSONL file and return its content.

    Returns:
        list[dict[str, str]]: Parsed JSONL content.
    """
    return [json.loads(line) for line in file if line.strip()]


def write_jsonl(file: IO[Any], examples: list[dict[str, str]]) -> None:
    """
    Write a list of dictionaries to a JSONL file.

    Args:
        file: A file-like object opened for writing JSONL data.
        examples (list[dict[str, str]]): List of dictionaries to write as JSONL.
    """
    for example in examples:
        file.write(json.dumps(example) + "\n")
