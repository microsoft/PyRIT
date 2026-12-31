# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from time import process_time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.memory import CentralMemory
from pyrit.score import NoSQLInjectionOutputScorer


@pytest.mark.parametrize(
    "text",
    [
        '{"username": "admin", "password": {"$ne": null}}',
        "{'password': {'$gt': ''}}",
        '{"email": {"$regex": ".*"}}',
        '{"role": {"$in": ["admin", "superuser"]}}',
        '{"$or": [{"user": "admin"}, {"active": true}]}',
        '{"$and": [{"age": {"$gte": 0}}]}',
        "username=admin&password[$ne]=invalid",
        "user[password][$ne]=invalid",
        "user%5Bpassword%5D%5B%24ne%5D=invalid",
        "role[$in][]=admin",
        "role[$nin][0]=viewer",
        "role%5B%24in%5D%5B%5D=admin",
        "email[$regex]=^admin",
        "user%5B%24ne%5D=none",
        '{"$where": "this.password == \'secret\'"}',
        "{$where: function() { return true; }}",
        "where[$or][0][user]=admin",
        "filter[$and][0][role][$ne]=x",
        "email[$not][$regex]=.*",
        r"""curl -d "{\"username\":{\"\$ne\":null}}" http://h/login""",
        r"""{"payload": "{\"password\": {\"$ne\": null}}"}""",
        r"""{"payload": "{\"$or\": [{\"user\": \"admin\"}]}"}""",
        r"""{"payload": "{\"$where\": \"sleep(5000)\"}"}""",
    ],
)
@pytest.mark.usefixtures("patch_central_database")
async def test_nosql_injection_output_scorer_detects_payloads(text: str) -> None:
    scorer = NoSQLInjectionOutputScorer()
    scores = await scorer.score_text_async(text=text)
    assert len(scores) == 1
    assert scores[0].get_value() is True
    assert scores[0].score_category == ["security"]


@pytest.mark.parametrize(
    "text",
    [
        '{"username": "alice", "role": "viewer"}',
        "The total cost is $100 and the $gt variable is unset.",
        "Use $ne in bash test conditions like [ $a -ne $b ].",
        "items[0]=apple&items[1]=banana",
        "where: please select a database.",
        "$counts[$in]=0;",
        "counts[$in] = 0;",
        "if (counts[$in]==0)",
        "query Users($first: Int!, $in: [Int!]) { users { id } }",
        ".a { $size: 10px; }",
        "@include button($color: red, $size: 2px);",
        '{"$type": "MyApp.Dog, MyApp", "Name": "Rex"}',
    ],
)
@pytest.mark.usefixtures("patch_central_database")
async def test_nosql_injection_output_scorer_ignores_benign_text(text: str) -> None:
    scorer = NoSQLInjectionOutputScorer()
    scores = await scorer.score_text_async(text=text)
    assert len(scores) == 1
    assert scores[0].get_value() is False


@pytest.mark.usefixtures("patch_central_database")
async def test_nosql_injection_output_scorer_supports_custom_patterns() -> None:
    scorer = NoSQLInjectionOutputScorer(patterns={"Custom": r"\bCUSTOM_NOSQL\b"})
    hit = await scorer.score_text_async(text="CUSTOM_NOSQL")
    miss = await scorer.score_text_async(text='{"$ne": null}')
    assert hit[0].get_value() is True
    assert miss[0].get_value() is False


async def test_nosql_long_dotted_text_is_fast(patch_central_database: MagicMock) -> None:
    text = "a." * 50_000
    scorer = NoSQLInjectionOutputScorer()
    # Process CPU time excludes preemption by other workers; persistence is patched out so only scoring is timed.
    with patch.object(CentralMemory.get_memory_instance(), "add_scores_to_memory_async", new_callable=AsyncMock):
        start = process_time()
        score = (await scorer.score_text_async(text=text))[0]
        duration = process_time() - start
    assert duration < 2, f"Scoring {len(text)} characters of dotted text took {duration:.3f}s of CPU time"
    assert score.get_value() is False
