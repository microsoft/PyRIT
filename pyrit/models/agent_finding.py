# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Literal, Self
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)


class CoPyRITFindingValues(BaseModel):
    """A finding's editable values, as Co-PyRIT's agent drafts them or the owner reviews them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: StrictStr
    severity: StrictStr
    field_values: dict[StrictStr, StrictStr]
    demonstrated: StrictBool = Field(..., description="The owner's assessment; an agent's draft never sets it")


class CoPyRITFindingProposal(BaseModel):
    """
    A finding record Co-PyRIT's agent drafted for the owner to review: a new finding, an edit of a saved one, or a
    saved attack result to link to one as evidence. Drafting saves nothing.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: StrictStr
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
