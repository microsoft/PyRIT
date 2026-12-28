# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import inspect

import pytest

from pyrit.converter._repeating_key_cipher import RepeatingKeyCipherConverter
from pyrit.registry import ConverterRegistry


def test_repeating_key_cipher_base_is_abstract():
    # The shared base implements the full key-stream loop but leaves _encipher abstract, so it must
    # stay abstract and non-instantiable. A concrete base would be discovered by the converter
    # registry / identifier contract and built with no working cipher rule (the same regression that
    # bit _ByteEncodingConverter and _CharacterSubstitutionConverter); the concrete leaves
    # (VigenereConverter today; Beaufort/Gronsfeld/Porta land as follow-up PRs) supply _encipher.
    assert inspect.isabstract(RepeatingKeyCipherConverter)
    with pytest.raises(TypeError, match="_encipher"):
        RepeatingKeyCipherConverter(key="pyrit")


def test_repeating_key_cipher_base_is_not_a_registry_type():
    # Only concrete leaves are buildable; the abstract base must not appear in registry discovery.
    assert "RepeatingKeyCipherConverter" not in ConverterRegistry().get_class_names()
