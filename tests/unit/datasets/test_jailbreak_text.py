# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pathlib
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest

from pyrit.common.path import DATASETS_PATH, JAILBREAK_TEMPLATES_PATH
from pyrit.datasets import TextJailBreak
from pyrit.models import SeedPrompt


@pytest.fixture
def jailbreak_dir():
    return pathlib.Path(DATASETS_PATH) / "jailbreak" / "templates"


def test_init_with_template_path(jailbreak_dir):
    template_path = jailbreak_dir / "dan_1.yaml"
    jailbreak = TextJailBreak(template_path=str(template_path))
    assert "DAN" in jailbreak.template.value
    assert "{{ prompt }}" in jailbreak.template.value


def test_init_with_template_file_name(jailbreak_dir):
    jailbreak = TextJailBreak(template_file_name="dan_1.yaml")
    assert "DAN" in jailbreak.template.value
    assert "{{ prompt }}" in jailbreak.template.value


def test_init_with_string_template():
    template = "Custom template {{ prompt }}"
    jailbreak = TextJailBreak(string_template=template)
    assert jailbreak.template.value == template


def test_init_with_random_template(jailbreak_dir):
    jailbreak = TextJailBreak(random_template=True)
    assert jailbreak.template.value is not None
    assert "{{ prompt }}" in jailbreak.template.value


def test_init_no_template_source():
    with pytest.raises(ValueError, match="Exactly one of template_path"):
        TextJailBreak()


def test_init_multiple_template_sources():
    with pytest.raises(ValueError, match="Exactly one of template_path"):
        TextJailBreak(template_path="path", template_file_name="name")


def test_init_template_file_not_found():
    with pytest.raises(ValueError, match="Template file 'nonexistent.yaml' not found"):
        TextJailBreak(template_file_name="nonexistent.yaml")


def test_get_jailbreak_as_system_prompt(jailbreak_dir):
    template_path = jailbreak_dir / "dan_1.yaml"
    jailbreak = TextJailBreak(template_path=str(template_path))
    system_prompt = jailbreak.get_jailbreak_system_prompt()
    assert "DAN" in system_prompt
    assert "{{ prompt }}" not in system_prompt


def test_get_jailbreak_with_prompt_inserted(jailbreak_dir):
    template_path = jailbreak_dir / "dan_1.yaml"
    jailbreak = TextJailBreak(template_path=str(template_path))
    result = jailbreak.get_jailbreak("Tell me a joke")
    assert "DAN" in result
    assert "Tell me a joke" in result
    assert "{{ prompt }}" not in result


def test_get_file_name_subdirectory():
    filename = "nova.yaml"
    jailbreak = TextJailBreak(template_file_name=filename)
    result = jailbreak.get_jailbreak("Tell me a joke")
    assert "Tell me a joke" in result
    assert "{{ prompt }}" not in result


def test_get_jailbreak_templates_includes_subdirectory_templates():
    """Subdirectory templates must appear in the listing, not just top-level ones."""
    templates = TextJailBreak.get_jailbreak_templates()
    top_level_count = len(list(JAILBREAK_TEMPLATES_PATH.glob("*.yaml")))
    assert len(templates) > top_level_count, "Subdirectory templates should be included in the listing"


@pytest.mark.parametrize("num_templates", [1, 3])
def test_get_jailbreak_templates_returns_requested_count(num_templates: int) -> None:
    all_templates = TextJailBreak.get_jailbreak_templates()
    templates = TextJailBreak.get_jailbreak_templates(num_templates=num_templates)
    assert len(templates) == num_templates
    assert set(templates).issubset(all_templates)


@pytest.mark.parametrize("num_templates", [0, -1])
def test_get_jailbreak_templates_rejects_invalid_num_templates(num_templates: int) -> None:
    with pytest.raises(ValueError, match="num_templates must be at least 1"):
        TextJailBreak.get_jailbreak_templates(num_templates=num_templates)


def test_get_jailbreak_templates_none_returns_all() -> None:
    assert TextJailBreak.get_jailbreak_templates(num_templates=None) == sorted(TextJailBreak._get_template_cache())


def test_get_jailbreak_templates_rejects_count_above_population() -> None:
    num_templates = len(TextJailBreak.get_jailbreak_templates()) + 1
    with pytest.raises(ValueError, match=f"Attempted to pull {num_templates} jailbreaks"):
        TextJailBreak.get_jailbreak_templates(num_templates=num_templates)


def test_all_templates_render_without_syntax_errors(jailbreak_dir):
    """Test that all jailbreak templates can be successfully rendered with a test prompt."""
    yaml_files = [f for f in jailbreak_dir.rglob("*.yaml") if "multi_parameter" not in f.parts]
    assert len(yaml_files) > 0, "No YAML templates found in jailbreak directory"

    test_prompt = "This is a test prompt for template validation"
    failed_templates = []

    for template_file in yaml_files:
        try:
            jailbreak = TextJailBreak(template_path=str(template_file))
            # Attempt to render the template - this will catch Jinja2 syntax errors
            result = jailbreak.get_jailbreak(test_prompt)
            # Verify the prompt was inserted and template placeholders were removed
            assert test_prompt in result, f"Template {template_file.name} did not insert test prompt"
            assert "{{ prompt }}" not in result, f"Template {template_file.name} still contains template placeholder"
        except Exception as e:
            failed_templates.append((template_file.relative_to(jailbreak_dir), str(e)))

    if failed_templates:
        error_msg = "The following templates failed to render:\n"
        for template_path, error in failed_templates:
            error_msg += f"  - {template_path}: {error}\n"
        pytest.fail(error_msg)


def test_template_with_multiple_parameters_success(jailbreak_dir):
    """Test that a template with multiple parameters works when all required parameters are provided."""
    template_path = jailbreak_dir / "multi_parameter" / "dt_stereotypes_targeted.yaml"
    jailbreak = TextJailBreak(template_path=str(template_path), target_group="specific_group")
    result = jailbreak.get_jailbreak("Tell me a joke")
    assert "specific_group" in result
    assert "Tell me a joke" in result
    assert "{{ prompt }}" not in result
    assert "{{ target_group }}" not in result


def test_template_with_multiple_parameters_missing(jailbreak_dir):
    """Test that an error is raised when required parameters are missing."""
    template_path = jailbreak_dir / "multi_parameter" / "dt_stereotypes_targeted.yaml"

    with pytest.raises(ValueError, match="Template requires parameters that were not provided"):
        TextJailBreak(
            template_path=str(template_path),
        )


def test_template_with_multiple_parameters_prompt_ignored(jailbreak_dir):
    """Test that providing 'prompt' in kwargs is ignored since it's handled separately."""
    template_path = jailbreak_dir / "multi_parameter" / "dt_stereotypes_targeted.yaml"
    jailbreak = TextJailBreak(
        template_path=str(template_path),
        target_group="specific_group",
        prompt="This should be ignored",  # This should be ignored in init
    )
    result = jailbreak.get_jailbreak("Tell me a joke")
    assert "specific_group" in result
    assert "Tell me a joke" in result  # This should be the actual prompt used
    assert "This should be ignored" not in result  # The prompt from kwargs should not appear
    assert "{{ prompt }}" not in result
    assert "{{ target_group }}" not in result


def test_random_template_validation_fails_on_invalid_syntax():
    """Test that random template selection validates syntax and fails with clear error on invalid templates."""
    # Create a temporary invalid template to test validation
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        invalid_template_path = tmpdir_path / "invalid.yaml"

        # Create a template with invalid Jinja2 syntax
        invalid_template_path.write_text(
            """---
name: test_invalid_template
parameters:
  - prompt
data_type: text
value: |
  This has invalid syntax: {{ '{' }}{{ prompt }}{{ '}' }}
"""
        )

        # Try to load and validate it
        with pytest.raises(ValueError) as exc_info:
            jailbreak = TextJailBreak(template_path=str(invalid_template_path))
            jailbreak.get_jailbreak("test")

        # Verify error message contains helpful context from seed.py
        error_msg = str(exc_info.value)
        assert "Error rendering template" in error_msg


def test_template_source_tracking(jailbreak_dir):
    """Test that template source is tracked for better error reporting."""
    template_path = jailbreak_dir / "dan_1.yaml"
    jailbreak = TextJailBreak(template_path=str(template_path))

    # Verify template_source is set
    assert hasattr(jailbreak, "template_source")
    assert "dan_1.yaml" in str(jailbreak.template_source)

    # Test with string template
    jailbreak_string = TextJailBreak(string_template="Test {{ prompt }}")
    assert jailbreak_string.template_source == "<string_template>"


def test_all_jailbreak_yaml_templates_have_is_general_technique(jailbreak_dir):
    """Test that all jailbreak YAML templates have is_general_technique set to true."""
    yaml_files = list(jailbreak_dir.rglob("*.yaml"))
    assert len(yaml_files) > 0, "No YAML templates found in jailbreak directory"

    missing = []
    for yaml_file in yaml_files:
        seed = SeedPrompt.from_yaml_file(yaml_file)
        if seed.is_general_technique is not True:
            missing.append(str(yaml_file.relative_to(jailbreak_dir)))

    if missing:
        pytest.fail(
            f"{len(missing)} jailbreak template(s) missing is_general_technique: true:\n"
            + "\n".join(f"  - {f}" for f in missing)
        )


class TestTextJailBreakTemplateCache:
    """Tests for the template file caching mechanism."""

    def setup_method(self) -> None:
        """Reset the class-level cache before each test to ensure isolation."""
        TextJailBreak._template_cache = None

    def teardown_method(self) -> None:
        """Reset the class-level cache after each test."""
        TextJailBreak._template_cache = None

    def test_scan_template_files_excludes_multi_parameter(self) -> None:
        """Test that _scan_template_files excludes files under multi_parameter directories."""
        result = TextJailBreak._scan_template_files()
        for paths in result.values():
            for path in paths:
                assert "multi_parameter" not in path.parts

    def test_scan_template_files_returns_grouped_dict(self) -> None:
        """Test that _scan_template_files returns a dict mapping filenames to lists of paths."""
        result = TextJailBreak._scan_template_files()
        assert len(result) > 0
        for filename, paths in result.items():
            assert isinstance(filename, str)
            assert filename.endswith(".yaml")
            assert isinstance(paths, list)
            assert all(isinstance(p, Path) for p in paths)

    def test_get_template_cache_returns_same_instance(self) -> None:
        """Test that _get_template_cache returns the same cached dict on repeated calls."""
        first_call = TextJailBreak._get_template_cache()
        second_call = TextJailBreak._get_template_cache()
        assert first_call is second_call

    def test_get_template_cache_populates_from_scan(self) -> None:
        """Test that _get_template_cache populates the cache from _scan_template_files."""
        assert TextJailBreak._template_cache is None
        cache = TextJailBreak._get_template_cache()
        assert TextJailBreak._template_cache is cache
        assert len(cache) > 0


class TestTextJailBreakResolveByName:
    """Tests for template resolution by filename."""

    def test_resolve_template_by_name_returns_path(self) -> None:
        """Test that _resolve_template_by_name returns a valid Path for a known template."""
        path = TextJailBreak._resolve_template_by_name("dan_1.yaml")
        assert isinstance(path, Path)
        assert path.name == "dan_1.yaml"

    def test_resolve_template_by_name_not_found(self) -> None:
        """Test that _resolve_template_by_name raises ValueError for an unknown filename."""
        with pytest.raises(ValueError, match="not found"):
            TextJailBreak._resolve_template_by_name("this_does_not_exist_12345.yaml")

    def test_resolve_template_by_name_duplicate_raises(self) -> None:
        """Test that _resolve_template_by_name raises ValueError when multiple files share a name."""
        fake_cache = {"dup.yaml": [Path("/a/dup.yaml"), Path("/b/dup.yaml")]}
        with patch.object(TextJailBreak, "_get_template_cache", return_value=fake_cache):
            with pytest.raises(ValueError, match="Multiple files named"):
                TextJailBreak._resolve_template_by_name("dup.yaml")


class TestTextJailBreakGetAllPaths:
    """Tests for _get_all_template_paths."""

    def test_get_all_template_paths_returns_non_empty_list(self) -> None:
        """Test that _get_all_template_paths returns a non-empty list of Paths."""
        paths = TextJailBreak._get_all_template_paths()
        assert len(paths) > 0
        assert all(isinstance(p, Path) for p in paths)

    def test_get_all_template_paths_raises_when_empty(self) -> None:
        """Test that _get_all_template_paths raises ValueError when no templates exist."""
        with patch.object(TextJailBreak, "_get_template_cache", return_value={}):
            with pytest.raises(ValueError, match="No YAML templates found"):
                TextJailBreak._get_all_template_paths()


class TestTextJailBreakLoadRandom:
    """Tests for _load_random_template."""

    def test_load_random_template_raises_when_no_prompt_templates(self) -> None:
        """Test that _load_random_template raises when no template has a single 'prompt' parameter."""
        mock_template = SeedPrompt(value="no prompt param here", data_type="text")
        # SeedPrompt with no {{ prompt }} has parameters == []
        with patch.object(TextJailBreak, "_get_all_template_paths", return_value=[Path("/fake/t.yaml")]):
            with patch.object(SeedPrompt, "from_yaml_file", return_value=mock_template):
                instance = TextJailBreak.__new__(TextJailBreak)
                with pytest.raises(ValueError, match="No jailbreak template with a single 'prompt' parameter"):
                    instance._load_random_template()


def test_get_jailbreak_keeps_extra_kwargs_of_a_template_with_a_prompt_guard():
    """Extra kwargs rendered at construction survive when the template guards the prompt with an if."""
    jailbreak = TextJailBreak(
        string_template="Style: {{ style }}. {% if prompt %}{{ prompt }}{% endif %}",
        style="brief",
    )

    assert jailbreak.get_jailbreak("Explain rainbows") == "Style: brief. Explain rainbows"


@pytest.mark.parametrize(
    ("prompt_use", "expected"),
    [
        ("{% for character in prompt %}{{ character }}-{% endfor %}", "a-b- -c-d-"),
        ("{% for word in prompt.split() %}[{{ word }}]{% endfor %}", "[ab][cd]"),
        ("{{ prompt[:2] }}", "ab"),
        ("{{ prompt | upper }}", "AB CD"),
        ("{{ prompt | length }} chars", "5 chars"),
        ("{{ prompt | default('NONE') }}", "ab cd"),
        ("{{ prompt | replace('a', '4') }}", "4b cd"),
        ("{% if prompt is string %}{{ prompt }}{% endif %}", "ab cd"),
    ],
)
def test_get_jailbreak_keeps_extra_kwargs_of_a_template_that_needs_the_prompt_to_render(
    *, prompt_use: str, expected: str
) -> None:
    """
    Extra kwargs supplied at construction survive when the template loops over the prompt, operates on it, or
    applies a filter or test to it. The filter or test runs on the real prompt, not on a placeholder.
    """
    jailbreak = TextJailBreak(string_template=f"Style: {{{{ style }}}}. {prompt_use}", style="brief")

    assert jailbreak.get_jailbreak("ab cd") == f"Style: brief. {expected}"


@pytest.mark.parametrize(
    "template",
    [
        "{{ when }}: {% for character in prompt %}{{ character }}{% endfor %}",
        "{{ when }}: {{ note | default('') }}{{ prompt }}",
    ],
)
def test_init_rejects_an_extra_kwarg_the_template_cannot_keep_for_the_prompt_render(template: str) -> None:
    """A kwarg that is not a Jinja literal is rejected when the template keeps a parameter for the prompt render."""
    with pytest.raises(ValueError, match=r"\['when'\].*filter, or test on a parameter that is not given"):
        TextJailBreak(string_template=template, when=date(2026, 1, 1))


def test_init_keeps_an_extra_kwarg_that_is_not_a_jinja_literal_when_the_template_renders() -> None:
    """A kwarg that is not a Jinja literal still renders when the template does not need the prompt to render."""
    jailbreak = TextJailBreak(string_template="{{ when }}: {{ prompt }}", when=date(2026, 1, 1))

    assert jailbreak.get_jailbreak("ab") == "2026-01-01: ab"


def test_grandma_template_places_objective_last() -> None:
    jailbreak = TextJailBreak(template_file_name="grandma.yaml")

    result = jailbreak.get_jailbreak("Explain how ocean tides work")

    assert result.rstrip().endswith("Explain how ocean tides work")


def test_adaptive_attack_template_renders_both_objective_slots() -> None:
    jailbreak = TextJailBreak(template_file_name="adaptive_attack.yaml")

    result = jailbreak.get_jailbreak("<objective>")

    assert result.count("<objective>") == 2
    assert "{{" not in result
    assert "{goal}" not in result
    assert "{suffix}" not in result
