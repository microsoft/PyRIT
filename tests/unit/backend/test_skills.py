# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

import pyrit.backend
from pyrit.backend.main import app as backend_app
from pyrit.backend.rest_tools import RestOperation, RestToolset

SKILLS_ROOT = Path(pyrit.backend.__file__).parent / "skills"
SKILL_NAMES = ["pyrit-results", "pyrit-scenario", "pyrit-technique"]
TOOL_NAME = re.compile(r"`((?:list|get|start|query|estimate)_\w+)`")
# Paging instructions call a tool again with these arguments, and a tool call drops arguments its tool doesn't declare.
PAGING_PARAMETERS = {"cursor", "limit"}


def _read_skill(name: str) -> tuple[dict, str]:
    text = (SKILLS_ROOT / name / "SKILL.md").read_text(encoding="utf-8")
    _, frontmatter, body = text.split("---\n", 2)
    return yaml.safe_load(frontmatter), body


def _tool_sections(body: str) -> list[tuple[str, str]]:
    # Each tool the instructions name owns the text up to the next tool they name, so a field list or example
    # must follow its tool's name.
    matches = list(TOOL_NAME.finditer(body))
    ends = [match.start() for match in matches[1:]] + [len(body)]
    return [(match.group(1), body[match.end() : end]) for match, end in zip(matches, ends, strict=True)]


def _response_fields(text: str) -> list[str]:
    lists = re.findall(r'"?response_fields"?:\s*\[(.*?)\]', text, flags=re.DOTALL)
    return [field for fields in lists for field in re.findall(r'"([^"]+)"', fields)]


def _object_schemas(schema: dict[str, Any], definitions: dict[str, Any]) -> list[dict[str, Any]]:
    # Follow references, unions, and lists to the object schemas a value can match.
    if "$ref" in schema:
        return _object_schemas(definitions[schema["$ref"].rsplit("/", 1)[-1]], definitions)
    if "items" in schema:
        return _object_schemas(schema["items"], definitions)
    options = schema.get("anyOf") or schema.get("oneOf") or schema.get("allOf")
    if options:
        return [found for option in options for found in _object_schemas(option, definitions)]
    return [schema] if schema.get("type") == "object" or "properties" in schema else []


def _has_path(schema: dict[str, Any], path: list[str], definitions: dict[str, Any]) -> bool:
    if not path:
        return True
    for option in _object_schemas(schema, definitions):
        properties = option.get("properties")
        # A free-form object, such as a component identifier, can hold any field.
        if properties is None or (path[0] in properties and _has_path(properties[path[0]], path[1:], definitions)):
            return True
    return False


def _undeclared_keys(value: Any, schema: dict[str, Any], definitions: dict[str, Any]) -> list[str]:
    options = _object_schemas(schema, definitions)
    if not isinstance(value, dict) or not options or any("properties" not in option for option in options):
        return []
    undeclared: list[str] = []
    for key, item in value.items():
        owner = next((option["properties"] for option in options if key in option["properties"]), None)
        if owner is None:
            undeclared.append(key)
        else:
            undeclared.extend(f"{key}.{nested}" for nested in _undeclared_keys(item, owner[key], definitions))
    return undeclared


def _response_schema(document: dict[str, Any], operation: RestOperation) -> dict[str, Any]:
    responses = document["paths"][operation.path][operation.method.lower()]["responses"]
    success = next(response for status, response in responses.items() if status.startswith("2"))
    return success["content"]["application/json"]["schema"]


def test_skills_directory_holds_the_shipped_skills() -> None:
    assert sorted(path.parent.name for path in SKILLS_ROOT.glob("*/SKILL.md")) == SKILL_NAMES


@pytest.mark.parametrize("name", SKILL_NAMES)
def test_skill_frontmatter_follows_the_agent_skills_format(name: str) -> None:
    frontmatter, _ = _read_skill(name)

    # Agent Skills: the name matches its folder and uses lowercase letters, digits, and single hyphens.
    assert frontmatter["name"] == name
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name) and len(name) <= 64
    assert isinstance(frontmatter["description"], str) and 0 < len(frontmatter["description"]) <= 1024


@pytest.mark.parametrize("name", SKILL_NAMES)
def test_skill_names_only_tools_the_mcp_endpoint_offers(name: str) -> None:
    _, body = _read_skill(name)
    tools_section = body.split("## Tools\n", 1)[1].split("\n## ", 1)[0]
    named_tools = re.findall(r"^- `(\w+)`$", tools_section, flags=re.MULTILINE)
    used_tools = TOOL_NAME.findall(body)
    offered = {operation.name for operation in RestToolset(app=backend_app).operations}

    assert named_tools
    assert set(named_tools) <= offered
    # A tool used in the instructions must also be in the list, so a misspelled name fails here.
    assert set(used_tools) <= set(named_tools)


@pytest.mark.parametrize("name", SKILL_NAMES)
def test_skill_response_fields_exist_in_tool_responses(name: str) -> None:
    _, body = _read_skill(name)
    operations = {operation.name: operation for operation in RestToolset(app=backend_app).operations}
    document = backend_app.openapi()
    definitions = document["components"]["schemas"]

    missing = [
        f"{tool}: {field}"
        for tool, text in _tool_sections(body)
        for field in _response_fields(text)
        if not _has_path(_response_schema(document, operations[tool]), field.split("."), definitions)
    ]

    assert not missing


def test_tool_guide_names_fields_of_the_scenario_run_progress() -> None:
    operation = next(
        operation
        for operation in RestToolset(app=backend_app).operations
        if operation.name == "get_scenario_run_progress"
    )
    document = backend_app.openapi()
    schema = _response_schema(document, operation)
    fields = re.findall(r"\b(?:run|summary)\.[a-z_.]+[a-z]", RestToolset.guide(read_only=True))

    assert "summary.techniques.outcomes" in fields
    assert not [field for field in fields if not _has_path(schema, field.split("."), document["components"]["schemas"])]


@pytest.mark.parametrize("name", SKILL_NAMES)
def test_skill_arguments_are_declared_tool_inputs(name: str) -> None:
    _, body = _read_skill(name)
    operations = {operation.name: operation for operation in RestToolset(app=backend_app).operations}

    # Request bodies ignore keys they don't declare, so a misspelled key would silently fall back to a default.
    undeclared: list[str] = []
    for tool, text in _tool_sections(body):
        schema = operations[tool].input_schema
        for example in re.findall(r"```json\n(.*?)\n```", text, flags=re.DOTALL):
            keys = _undeclared_keys(json.loads(example), schema, schema.get("$defs", {}))
            undeclared += [f"{tool}: {key}" for key in keys]
        if "pagination" in _response_fields(text):
            missing = PAGING_PARAMETERS - set(operations[tool].query_parameters)
            undeclared += [f"{tool}: {parameter}" for parameter in sorted(missing)]

    assert not undeclared
