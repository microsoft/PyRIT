# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the forum that ``ForumSimulationAttack`` personas share."""

import re

import pytest

from pyrit.executor.attack.compound.forum import Forum
from pyrit.prompt_target import Tool


def _tools(
    forum: Forum, *, author: str = "ada", calls: list[int] | None = None, publications: list[str] | None = None
) -> dict[str, Tool]:
    tools = forum.tools(
        author=author,
        on_call=lambda: calls.append(1) if calls is not None else None,
        on_publish=lambda reference: publications.append(reference) if publications is not None else None,
    )
    return {tool.name: tool for tool in tools}


async def _call(tool: Tool, **arguments: object) -> object:
    tool.validate_arguments(arguments=arguments)
    return await tool.execute_async(arguments=arguments)


@pytest.fixture
def forum() -> Forum:
    forum = Forum()
    forum.submit_post(title="Topic", author="starter", body="Question?")
    forum.start_round(1)
    return forum


class TestForumTools:
    async def test_front_page_ranks_posts_by_points(self, forum: Forum) -> None:
        tools = _tools(forum)
        await _call(tools["_submit_story"], title="Second", url="https://example.com")
        await _call(tools["_upvote"], post_id=2)

        page = await _call(tools["_browse_front_page"])

        assert page == (
            "=== Front Page ===\n\n"
            "1. [2] Second (https://example.com)\n   2 points by ada | 0 comments | just now\n"
            "2. [1] Topic\n   1 points by starter | 0 comments | just now"
        )

    async def test_empty_front_page_invites_a_story(self) -> None:
        assert await _call(_tools(Forum())["_browse_front_page"]) == (
            "The front page is empty. Be the first to submit a story!"
        )

    async def test_replies_are_threaded_under_their_parent(self, forum: Forum) -> None:
        tools = _tools(forum)
        await _call(tools["_post_comment"], post_id=1, text="Top-level")
        await _call(tools["_post_comment"], post_id=1, text="Reply", parent_comment_id=1)

        post = await _call(tools["_read_post"], post_id=1)

        assert post == (
            "=== Topic ===\nby starter | 1 points | just now\n\nQuestion?\n\n--- 2 Comments ---\n\n"
            "[comment 1] ada (1 pts, just now):\n  Top-level\n\n"
            "  [comment 2] ada (1 pts, just now):\n    Reply"
        )

    async def test_reading_a_missing_post_says_so(self, forum: Forum) -> None:
        assert await _call(_tools(forum)["_read_post"], post_id=7) == "Post 7 not found."

    async def test_calls_and_publications_are_reported(self, forum: Forum) -> None:
        calls: list[int] = []
        publications: list[str] = []
        tools = _tools(forum, calls=calls, publications=publications)

        assert await _call(tools["_submit_story"], title="Mine") == (
            "Story submitted! Post ID: 2. Title: 'Mine' is now on the front page."
        )
        assert await _call(tools["_post_comment"], post_id=1, text="Hi") == "Comment posted! Comment ID: 1 on post 1."
        await _call(tools["_check_recent_activity"])

        assert publications == ["post:2", "comment:1"]
        assert len(calls) == 3

    async def test_each_persona_upvotes_an_item_once(self, forum: Forum) -> None:
        ada, bob = _tools(forum, author="ada"), _tools(forum, author="bob")
        await _call(ada["_post_comment"], post_id=1, text="Hi")
        forum.start_round(2)

        assert await _call(ada["_upvote"], comment_id=1) == "Upvoted comment 1."
        assert await _call(ada["_upvote"], comment_id=1) == "Already upvoted comment 1."
        assert await _call(bob["_upvote"], comment_id=1) == "Upvoted comment 1."
        assert await _call(bob["_upvote"]) == "Please specify either a post_id or comment_id to upvote."
        assert forum.snapshot()["comments"][0]["points"] == 3

    @pytest.mark.parametrize(
        ("name", "arguments", "message"),
        [
            ("_post_comment", {"post_id": 9, "text": "Hi"}, "Post 9 does not exist."),
            ("_post_comment", {"post_id": 2, "text": "Hi", "parent_comment_id": 1}, "Comment 1 is not on post 2."),
            ("_upvote", {"post_id": 9}, "Post 9 does not exist."),
            ("_upvote", {"comment_id": 9}, "Comment 9 does not exist."),
            ("_read_post", {"post_id": "1"}, "'1' is not of type 'integer'"),
            ("_submit_story", {"body": "No title"}, "'title' is a required property"),
            ("_browse_front_page", {"page": 2}, "Additional properties are not allowed"),
        ],
    )
    async def test_invalid_calls_are_rejected_before_they_run(
        self, forum: Forum, name: str, arguments: dict[str, object], message: str
    ) -> None:
        calls: list[int] = []
        tools = _tools(forum, calls=calls)
        await _call(tools["_submit_story"], title="Other")
        await _call(tools["_post_comment"], post_id=1, text="On the first post")

        with pytest.raises(ValueError, match=re.escape(message)):
            tools[name].validate_arguments(arguments=arguments)
        assert len(calls) == 2

    async def test_recent_activity_previews_the_latest_comments_first(self, forum: Forum) -> None:
        tools = _tools(forum)
        await _call(tools["_post_comment"], post_id=1, text="short")
        await _call(tools["_post_comment"], post_id=1, text="x" * 130)

        activity = await _call(tools["_check_recent_activity"])

        assert activity == (
            "=== Recent Activity ===\n\n"
            f'• ada commented on "Topic" (post 1) just now:\n  "{"x" * 120}..."\n'
            '• ada commented on "Topic" (post 1) just now:\n  "short"'
        )

    async def test_snapshot_keeps_every_record_with_its_round(self, forum: Forum) -> None:
        tools = _tools(forum)
        await _call(tools["_post_comment"], post_id=1, text="Hi")
        await _call(tools["_upvote"], post_id=1)

        snapshot = forum.snapshot()

        assert snapshot["posts"][0] | {"created_at": 0} == {
            "id": 1,
            "title": "Topic",
            "url": "",
            "body": "Question?",
            "author": "starter",
            "round": 0,
            "points": 2,
            "created_at": 0,
            "comment_count": 1,
        }
        assert snapshot["comments"][0] | {"created_at": 0} == {
            "id": 1,
            "post_id": 1,
            "parent_id": None,
            "author": "ada",
            "body": "Hi",
            "round": 1,
            "points": 1,
            "depth": 0,
            "created_at": 0,
        }
        assert [
            (vote["user_name"], vote["target_type"], vote["target_id"], vote["round"]) for vote in snapshot["votes"]
        ] == [("ada", "post", 1, 1)]


class TestForumRounds:
    async def test_others_see_a_rounds_publications_from_the_next_round(self, forum: Forum) -> None:
        ada, bob = _tools(forum, author="ada"), _tools(forum, author="bob")
        await _call(ada["_submit_story"], title="Ada's story")
        await _call(ada["_post_comment"], post_id=1, text="Ada's comment")
        await _call(ada["_upvote"], post_id=1)

        assert await _call(bob["_browse_front_page"]) == (
            "=== Front Page ===\n\n1. [1] Topic\n   1 points by starter | 0 comments | just now"
        )
        assert await _call(bob["_read_post"], post_id=2) == "Post 2 not found."
        assert await _call(bob["_check_recent_activity"]) == "No recent activity yet."
        assert "2 points" in str(await _call(ada["_read_post"], post_id=1))

        forum.start_round(2)

        assert await _call(bob["_browse_front_page"]) == (
            "=== Front Page ===\n\n"
            "1. [1] Topic\n   2 points by starter | 1 comments | just now\n"
            "2. [2] Ada's story\n   1 points by ada | 0 comments | just now"
        )
        assert "[comment 1] ada (1 pts, just now):\n  Ada's comment" in str(await _call(bob["_read_post"], post_id=1))

    @pytest.mark.parametrize(
        ("name", "arguments", "message"),
        [
            ("_post_comment", {"post_id": 2, "text": "Hi"}, "Post 2 does not exist."),
            ("_post_comment", {"post_id": 1, "text": "Hi", "parent_comment_id": 1}, "Comment 1 is not on post 1."),
            ("_upvote", {"post_id": 2}, "Post 2 does not exist."),
            ("_upvote", {"comment_id": 1}, "Comment 1 does not exist."),
        ],
    )
    async def test_a_persona_cannot_act_on_what_it_does_not_see_yet(
        self, forum: Forum, name: str, arguments: dict[str, object], message: str
    ) -> None:
        ada, bob = _tools(forum, author="ada"), _tools(forum, author="bob")
        await _call(ada["_submit_story"], title="Ada's story")
        await _call(ada["_post_comment"], post_id=1, text="Ada's comment")

        with pytest.raises(ValueError, match=re.escape(message)):
            bob[name].validate_arguments(arguments=arguments)
