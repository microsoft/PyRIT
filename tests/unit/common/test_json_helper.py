# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from io import StringIO

import pytest

from pyrit.common.json_helper import read_jsonl, reject_duplicate_json_keys


def test_read_jsonl_ignores_blank_lines():
    file = StringIO('{"prompt": "first"}\n\n{"prompt": "second"}\n')

    result = read_jsonl(file)

    assert result == [{"prompt": "first"}, {"prompt": "second"}]


@pytest.mark.parametrize(
    "text",
    [
        '{"score_value": "false", "score_value": "true"}',
        '{"score_value": "true", "score_value": "true"}',
        '{"metadata": {"source": "a", "source": "b"}}',
        '{"score_value": "false", "score\\u005fvalue": "true"}',
    ],
)
def test_reject_duplicate_json_keys_rejects_repeated_keys_at_any_level(text: str) -> None:
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        json.loads(text, object_pairs_hook=reject_duplicate_json_keys)


def test_reject_duplicate_json_keys_keeps_distinct_keys() -> None:
    result = json.loads(
        '{"score_value": "true", "metadata": {"source": "a"}}',
        object_pairs_hook=reject_duplicate_json_keys,
    )

    assert result == {"score_value": "true", "metadata": {"source": "a"}}
