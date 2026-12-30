# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Exercise source extraction without importing the documented package."""

import logging
from pathlib import Path

import griffe
import pytest
from markdown_it import MarkdownIt

from build_scripts.gen_api_md import render_class
from build_scripts.pydoc2json import class_to_dict, function_to_dict


def test_overloaded_docs_preserve_runtime_signature_and_validate_names(caplog: pytest.LogCaptureFixture) -> None:
    module = griffe.visit(
        "sample",
        filepath=Path("sample.py"),
        code='''
from typing import overload

@overload
def execute(*, objective: str) -> str: ...
@overload
def execute(*, context: int) -> str: ...
def execute(**kwargs) -> str:
    """Execute either public contract.

    Args:
        objective (str): The objective.
        context (int): The context.
        typo (str): An invalid parameter.
    """
''',
    )
    with caplog.at_level(logging.WARNING):
        result = function_to_dict(module["execute"])
    assert [param["name"] for param in result["signature"]] == ["kwargs"]
    assert [param["name"] for param in result["docstring"]["params"]] == ["objective", "context", "typo"]
    assert "Parameter 'typo' does not appear" in caplog.text
    assert "Parameter 'objective' does not appear" not in caplog.text
    assert "Parameter 'context' does not appear" not in caplog.text
    assert [param.name for param in module["execute"].parameters] == ["kwargs"]


def test_attributes_and_type_parameters_survive_extraction_and_rendering() -> None:
    module = griffe.visit(
        "sample",
        filepath=Path("sample.py"),
        code='''
class Result:
    """A result.

    Attributes:
        value (str): The stored value.

    Further details after the field documentation.

    Type Parameters:
        T: The result type.
    """
    value: str
''',
    )
    result = class_to_dict(module["Result"])
    assert result["docstring"]["attributes"][0]["name"] == "value"
    assert result["docstring"]["type_params"][0]["name"] == "T"
    assert "A result." in result["docstring"]["text"]
    assert "Further details" in result["docstring"]["text"]
    markdown = render_class(result, module="sample")
    assert "**Attributes:**" in markdown
    assert "| `value` | `str` |" in markdown
    assert "**Type Parameters:**" in markdown
    assert "The result type." in markdown


def test_video_remix_documentation_does_not_become_parameter_rows() -> None:
    path = Path("pyrit") / "prompt_target" / "openai" / "openai_video_target.py"
    module = griffe.visit("sample", filepath=path, code=path.read_text(encoding="utf-8"))
    result = class_to_dict(module["OpenAIVideoTarget"])
    names = {param["name"] for param in result["init"]["docstring"]["params"]}
    assert "httpx_client_kwargs" in names
    assert "Remix workflow" not in names
    assert not any(name.startswith("To remix") for name in names)
    markdown = render_class(result, module="sample")
    assert '``prompt_metadata={"video_id": "<id>"}``' in markdown
    assert '``response.message_pieces[0].prompt_metadata["video_id"]``' in markdown


def test_prompt_shield_documentation_preserves_literal_prompt_tags() -> None:
    path = Path("pyrit") / "prompt_target" / "prompt_shield_target.py"
    module = griffe.visit("sample", filepath=path, code=path.read_text(encoding="utf-8"))
    markdown = render_class(class_to_dict(module["PromptShieldTarget"]), module="sample")
    tokens = MarkdownIt("commonmark").enable("table").parse(markdown)
    examples = [token.content for token in tokens if token.type == "fence" and token.info == "text"]
    assert any("<illicit substance>" in example for example in examples)
    assert any("<document> document1 </document>" in example for example in examples)
    assert not any(
        child.type == "html_inline" for token in tokens if token.type == "inline" for child in token.children or []
    )


@pytest.mark.parametrize(
    ("module_name", "class_name", "field"),
    [
        ("pyrit.memory.memory_models", "PromptMemoryEntry", "id"),
        ("pyrit.memory.memory_models", "EmbeddingDataEntry", "embedding"),
        ("pyrit.memory.memory_models", "SeedEntry", "value"),
        ("pyrit.memory.memory_models", "AttackResultEntry", "objective"),
        ("pyrit.score.scorer_evaluation.human_labeled_dataset", "HumanLabeledEntry", "conversation"),
        ("pyrit.score.scorer_evaluation.eval_dataset_files", "ScorerEvalDatasetFiles", "result_file"),
        ("pyrit.executor.promptgen.anecdoctor", "AnecdoctorResult", "generated_content"),
    ],
)
def test_data_fields_are_rendered_as_attributes(
    module_name: str, class_name: str, field: str, caplog: pytest.LogCaptureFixture
) -> None:
    path = Path(__file__).resolve().parents[3].joinpath(*module_name.split(".")).with_suffix(".py")
    module = griffe.visit(module_name, filepath=path, code=path.read_text(encoding="utf-8"))
    result = class_to_dict(module[class_name])
    assert field in {item["name"] for item in result["docstring"]["attributes"]}
    assert "params" not in result["docstring"]
    assert "does not appear in the function signature" not in caplog.text


def test_prompt_memory_attributes_document_existing_converter_fields() -> None:
    path = Path("pyrit") / "memory" / "memory_models.py"
    module = griffe.visit("sample", filepath=path, code=path.read_text(encoding="utf-8"))
    model = module["PromptMemoryEntry"]
    result = class_to_dict(model)
    attributes = {item["name"] for item in result["docstring"]["attributes"]}
    markdown = render_class(result, module="sample")
    assert "converter_identifier_links" in model.members
    assert "converter_identifier_links" in attributes
    assert "| `converter_identifier_links` |" in markdown
    for field in ("labels", "converters", "prompt_target", "converter_identifiers"):
        assert field not in model.members
        assert field not in attributes
        assert f"| `{field}` |" not in markdown


@pytest.mark.parametrize(
    ("method", "parameter", "continuation"),
    [
        ("get_seeds_async", "harm_categories", "all harm categories are considered."),
        ("remove_seeds_from_memory_async", "harm_categories", "all harm categories are considered."),
        ("remove_seed_groups_from_memory_async", "harm_categories", "all harm categories are considered."),
        ("get_seed_groups_async", "data_types", "(e.g., text, image_path)."),
    ],
)
def test_memory_parameter_continuations_remain_in_the_description(
    *, method: str, parameter: str, continuation: str, caplog: pytest.LogCaptureFixture
) -> None:
    path = Path("pyrit") / "memory" / "memory_interface.py"
    module = griffe.visit("sample", filepath=path, code=path.read_text(encoding="utf-8"))
    result = function_to_dict(module["MemoryInterface"][method])
    entry = next(item for item in result["docstring"]["params"] if item["name"] == parameter)
    assert continuation in entry["desc"]
    assert "Failed to get 'name: description' pair" not in caplog.text


def test_json_callback_documents_only_its_public_argument(caplog: pytest.LogCaptureFixture) -> None:
    path = Path("pyrit") / "prompt_target" / "http_target" / "http_target_callback_functions.py"
    module = griffe.visit("sample", filepath=path, code=path.read_text(encoding="utf-8"))
    result = function_to_dict(module["get_http_target_json_response_callback_function"])
    assert [item["name"] for item in result["docstring"]["params"]] == ["key"]
    assert "does not appear in the function signature" not in caplog.text
