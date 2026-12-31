# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The stored seed-group content fingerprint."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence
    from uuid import UUID

    from pyrit.models import SeedRecord


def seed_group_fingerprint(*, dataset_name: str | None, group_id: UUID, members: Sequence[SeedRecord]) -> str:
    """
    Hash one stored seed group's browse identity and stored inspection records.

    Member order is the memory order. The digest changes when members are added or removed
    and when any stored ``SeedRecord`` field changes, including values, roles, sequence,
    media references, conditions, and provenance. ``value_url`` is not part of ``SeedRecord``
    and is not hashed.

    The complete ``SeedRecord`` is hashed deliberately: a schema change to ``SeedRecord``
    (such as a new field) changes every digest, so selections made before an upgrade
    return stale until the client browses again. Selections fail safe rather than run on
    content whose stored shape the client never saw. ``v`` versions intentional changes
    to this document format itself.

    Args:
        dataset_name: The seed group's dataset, or None for the seeds stored without a dataset name.
        group_id: The seed group's ID.
        members: The seed group's stored records, in memory order.

    Returns:
        str: Lowercase SHA-256 hex digest, 64 characters.
    """
    document: dict[str, Any] = {
        "v": 2,
        "dataset_name": dataset_name or None,
        "group_id": str(group_id).lower(),
        "members": [member.model_dump(mode="json") for member in members],
    }
    payload = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
