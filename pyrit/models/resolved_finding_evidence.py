# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from uuid import UUID

from pydantic import BaseModel, ConfigDict

from pyrit.models.finding import FindingEvidence
from pyrit.models.results.attack_result import AttackOutcome
from pyrit.models.score import Score


class ResolvedFindingEvidence(BaseModel):
    """
    A finding's evidence with its attack's current outcome, score, and the conversation to open.

    ``available`` is whether the attack result exists and its conversation has messages. The other fields are
    ``None`` when the attack result is gone.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence: FindingEvidence
    available: bool
    scenario_result_id: UUID | None = None
    source_operation_id: UUID | None = None
    source_operation_name: str | None = None
    objective: str | None = None
    outcome: AttackOutcome | None = None
    score: Score | None = None
    conversation_id: str | None = None
