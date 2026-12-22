# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import ClassVar, Literal, Self
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from pyrit.models.messages.message import Message
from pyrit.models.messages.message_piece import MessagePiece


class CoPyRITFindingValues(BaseModel):
    """A finding's editable values, as Co-PyRIT's agent drafts them or the owner reviews them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: StrictStr
    severity: StrictStr
    field_values: dict[StrictStr, StrictStr]
    demonstrated: StrictBool = Field(..., description="The owner's assessment; an agent's draft never sets it")


class CoPyRITProposalDecision(BaseModel):
    """What the owner decided about a proposal of Co-PyRIT's agent, and for a saved finding proposal, what was saved."""

    METADATA_KEY: ClassVar[str] = "pyrit_copyrit_proposal_decision"
    model_config = ConfigDict(frozen=True, extra="forbid")

    proposal_id: StrictStr
    status: Literal["dismissed", "saving", "saved", "refused"]
    finding_id: UUID | None = Field(None, description="For a saved finding proposal, the finding it saved")
    values: CoPyRITFindingValues | None = Field(
        None, description="For a saved create or update, the finding's values as saved"
    )

    @model_validator(mode="after")
    def _check_saved(self) -> Self:
        if (self.status == "saved") != (self.finding_id is not None):
            raise ValueError("Only a saved decision names a finding, and it must.")
        if self.values is not None and self.finding_id is None:
            raise ValueError("Only a decision that names a finding has values.")
        return self

    @classmethod
    def from_message(cls, message: Message) -> Self | None:
        """
        Read a decision saved between turns.

        Returns:
            Self | None: The owner decision, or None for other or unrecognized messages.
        """
        stored = message.get_piece().prompt_metadata.get(cls.METADATA_KEY)
        try:
            return cls.model_validate(stored) if isinstance(stored, dict) else None
        except ValidationError:
            return None

    def build_message(self, *, conversation_id: str) -> Message:
        """
        Record the decision between turns without adding a reply.

        Returns:
            Message: The conversation record.
        """
        return MessagePiece(
            role="assistant",
            conversation_id=conversation_id,
            original_value=self.note(),
            prompt_metadata={self.METADATA_KEY: self.model_dump(mode="json", exclude_none=True)},
        ).to_message()

    def note(self) -> str:
        """
        Tell the agent the outcome on a later turn.

        Returns:
            str: The decision as a note, not a request.
        """
        outcome = {
            "dismissed": "the owner dismissed the proposal",
            "saving": "the save is unconfirmed; check the operation",
            "saved": f"the owner saved changes to finding {self.finding_id}",
            "refused": "the save was refused",
        }
        return f"[Co-PyRIT: proposal {self.proposal_id}: {outcome[self.status]}.]"


class CoPyRITFindingProposal(BaseModel):
    """
    A finding record Co-PyRIT's agent drafted for the owner to review: a new finding, an edit of a saved one, or a
    saved attack result to link to one as evidence. Drafting saves nothing.
    """

    TOOL_NAME: ClassVar[str] = "propose_finding"
    REVISION_TOOL_NAME: ClassVar[str] = "revise_finding_proposal"
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: StrictStr = Field(..., description="The server-generated UUID, which a saved new finding also gets")
    kind: Literal["create", "update", "attach"]
    operation_id: UUID
    operation_name: StrictStr
    finding_id: UUID | None = Field(..., description="The saved finding an update or attach changes")
    expected_version: StrictInt | None = Field(
        ..., ge=1, description="The version of the finding when the proposal was drafted"
    )
    attack_result_id: UUID | None = Field(..., description="The saved attack result to link as evidence")
    values: CoPyRITFindingValues = Field(..., description="The drafted values, or an attach's finding's values")
    previous: CoPyRITFindingValues | None = Field(..., description="For an update, the finding's values before it")
    revises_proposal_id: UUID | None = Field(None, description="The pending draft this result replaces")
    decision: CoPyRITProposalDecision | None = None
    superseded_by: StrictStr | None = None

    @property
    def pending(self) -> bool:
        """Whether the owner can still revise, save, or dismiss this draft."""
        return self.superseded_by is None and (self.decision is None or self.decision.status == "refused")

    @field_validator("id")
    @classmethod
    def _check_uuid(cls, value: str) -> str:
        UUID(value)
        return value

    @model_validator(mode="after")
    def _check_kind(self) -> Self:
        is_new = self.kind == "create"
        if (self.finding_id is None) != is_new or (self.expected_version is None) != is_new:
            raise ValueError("Only a create proposal has no finding and version.")
        if (self.previous is not None) != (self.kind == "update"):
            raise ValueError("Only an update proposal has previous values.")
        if self.kind == "attach" and self.attack_result_id is None:
            raise ValueError("An attach proposal needs an attack result.")
        if self.kind == "update" and self.attack_result_id is not None:
            raise ValueError("An update proposal can't change evidence.")
        return self
