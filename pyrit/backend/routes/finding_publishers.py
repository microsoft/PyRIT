# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from fastapi import APIRouter

from pyrit.backend.models.finding_publishers import FindingPublisherListResponse
from pyrit.backend.services.finding_publish import list_finding_publishers

router = APIRouter(prefix="/finding-publishers", tags=["finding-publishers"])


@router.get("", response_model=FindingPublisherListResponse)
async def list_finding_publishers_async() -> FindingPublisherListResponse:
    """
    List the finding publishers this deployment registers, with how each asks for its destination.

    Returns:
        FindingPublisherListResponse: The publishers, sorted by name. An empty list means publishing isn't offered.
    """
    return list_finding_publishers()
