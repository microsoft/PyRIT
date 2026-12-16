# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from fastapi import APIRouter

from pyrit.backend.models.finding_publishers import WorkItemPublisherListResponse
from pyrit.backend.services.finding_publish import list_work_item_publishers

router = APIRouter(prefix="/finding-publishers", tags=["finding-publishers"])


@router.get("", response_model=WorkItemPublisherListResponse)
async def list_finding_publishers_async() -> WorkItemPublisherListResponse:
    """
    List the work-item publishers this deployment registers, with how each presents itself.

    Returns:
        WorkItemPublisherListResponse: The publishers, sorted by name. An empty list means publishing isn't offered.
    """
    return list_work_item_publishers()
