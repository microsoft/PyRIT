# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import patch

import pytest

from pyrit.converter import AffineConverter, CaesarConverter, _cipher_description
from pyrit.models import SeedPrompt


@pytest.fixture(autouse=True)
def _clear_template_cache():
    # The description-template cache is module-global; isolate each test from the others.
    _cipher_description._load_description_template.cache_clear()
    yield
    _cipher_description._load_description_template.cache_clear()


async def test_description_template_parsed_once_across_calls():
    # With append_description=True the helper reads <stem>_description.yaml. It must be parsed at
    # most once per stem (cached), not re-read and re-parsed on every convert_async call, so it does
    # not block the event loop on repeated conversions.
    converter = AffineConverter(a=5, b=8, append_description=True)
    with patch.object(SeedPrompt, "from_yaml_file", wraps=SeedPrompt.from_yaml_file) as spy:
        await converter.convert_async(prompt="hello", input_type="text")
        await converter.convert_async(prompt="world", input_type="text")
        await converter.convert_async(prompt="again", input_type="text")
    assert spy.call_count == 1


async def test_description_template_cached_across_converter_instances():
    # The cache is keyed by yaml_stem, so separate instances of the same cipher share the template.
    with patch.object(SeedPrompt, "from_yaml_file", wraps=SeedPrompt.from_yaml_file) as spy:
        await AffineConverter(append_description=True).convert_async(prompt="a", input_type="text")
        await AffineConverter(append_description=True).convert_async(prompt="b", input_type="text")
    assert spy.call_count == 1


async def test_different_stems_are_loaded_separately():
    # Distinct ciphers use distinct stems, so each is loaded once (cache does not collapse them).
    with patch.object(SeedPrompt, "from_yaml_file", wraps=SeedPrompt.from_yaml_file) as spy:
        await AffineConverter(append_description=True).convert_async(prompt="a", input_type="text")
        await CaesarConverter(caesar_offset=3, append_description=True).convert_async(prompt="b", input_type="text")
    assert spy.call_count == 2


async def test_append_description_false_does_not_load_template():
    # The default path must not touch the YAML at all.
    converter = AffineConverter(append_description=False)
    with patch.object(SeedPrompt, "from_yaml_file", wraps=SeedPrompt.from_yaml_file) as spy:
        await converter.convert_async(prompt="hello", input_type="text")
    assert spy.call_count == 0
