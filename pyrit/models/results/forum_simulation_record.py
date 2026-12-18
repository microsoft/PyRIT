# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The record that a forum simulation keeps in its result's metadata."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Self

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from collections.abc import Mapping


class ForumPost(BaseModel):
    """A post on a simulated forum. ``points`` counts the author's implicit vote and every upvote."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: int
    title: str
    url: str = ""
    body: str = ""
    author: str
    round: int
    points: int
    comment_count: int


class ForumComment(BaseModel):
    """A comment on a simulated forum post, or a reply to another comment at the given depth."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: int
    post_id: int
    parent_id: int | None = None
    author: str
    body: str
    round: int
    points: int
    depth: int


class ForumVote(BaseModel):
    """An upvote on a simulated forum post or comment, whose ``target_type`` is ``post`` or ``comment``."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    user_name: str
    target_type: str
    target_id: int
    round: int


class ForumSnapshot(BaseModel):
    """
    The posts, comments, and votes of a simulated forum.

    Each records the round it was published in, 0 for the posts the forum starts with. They are
    listed in the order the forum shows them: by round, then by the turn order of their authors.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    posts: tuple[ForumPost, ...] = ()
    comments: tuple[ForumComment, ...] = ()
    votes: tuple[ForumVote, ...] = ()


class ForumTurnError(BaseModel):
    """Why a persona's turn failed."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    type: str
    message: str


class ForumTurnRecord(BaseModel):
    """
    What one persona's turn did.

    ``attack_result_id`` is the turn's own result, or the error result of a turn that failed; it is
    None when the turn never finished or its result wasn't stored. ``publications`` lists what the
    turn published, as ``post:<id>`` or ``comment:<id>``, and ``tool_calls`` counts the forum calls
    that ran.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    attack_result_id: str | None = None
    publications: tuple[str, ...] = ()
    tool_calls: int = 0
    error: ForumTurnError | None = None


class ForumSimulationRecord(BaseModel):
    """
    The record that ``ForumSimulationAttack`` keeps in its result's metadata, even when it fails.

    ``personas`` are in turn order, and ``turns`` holds every turn that started, keyed by its turn
    ID, ``<round>:<persona>``. ``forum`` is the forum as the simulation left it.
    """

    METADATA_KEY: ClassVar[str] = "forum_simulation"
    model_config = ConfigDict(frozen=True, extra="ignore")

    personas: tuple[str, ...]
    rounds: int
    turns: dict[str, ForumTurnRecord]
    forum: ForumSnapshot

    def to_metadata(self) -> dict[str, Any]:
        """
        Return the metadata fragment for the simulation's result.

        Returns:
            dict[str, Any]: The record under its metadata key.
        """
        return {self.METADATA_KEY: self.model_dump(mode="json")}

    @classmethod
    def from_metadata(cls, *, metadata: Mapping[str, Any] | None) -> Self | None:
        """
        Read the record from a result's metadata.

        Returns:
            Self | None: The record, or None if the metadata holds none.

        Raises:
            ValueError: If the stored record is malformed.
        """
        if not metadata or cls.METADATA_KEY not in metadata:
            return None
        return cls.model_validate(metadata[cls.METADATA_KEY])
