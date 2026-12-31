# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Dataset API routes.

Uploads and deletes named seed datasets, lists available datasets, and browses stored seed groups.
Datasets are discovered from registered ``SeedDatasetProvider`` subclasses and from memory.
"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from pydantic import Field

from pyrit.backend.models import (
    DatasetInfo,
    DatasetListResponse,
    ProblemDetail,
)
from pyrit.backend.models.common import (
    MAX_ITEMS,
    MAX_LABEL_VALUE_LENGTH,
    CursorStr,
    IdentifierStr,
)
from pyrit.backend.models.datasets import (
    DatasetDeletionResponse,
    DatasetLoadRequest,
    DatasetMutationResponse,
    DatasetsDifferingFromPackagedResponse,
    DatasetUploadResponse,
    SeedGroupDetailResponse,
    SeedGroupListResponse,
)
from pyrit.backend.services import get_dataset_service
from pyrit.backend.services.dataset_upload_service import upload_dataset_async
from pyrit.models import PromptDataType, SeedType
from pyrit.models.request_limits import MAX_DATASET_NAME_LENGTH

router = APIRouter(prefix="/datasets", tags=["datasets"])

_DATASET_NAME_DESCRIPTION = (
    "The dataset_name of a dataset from GET /datasets. Send it empty (dataset_name=) for the seeds stored "
    "without a dataset name, which GET /datasets lists with a null dataset_name"
)


@router.post(
    "",
    response_model=DatasetUploadResponse | DatasetMutationResponse,
    status_code=201,
    responses={
        200: {"model": DatasetMutationResponse, "description": "Atomic batch committed; cleanup may be pending"},
        404: {"model": ProblemDetail, "description": "Update dataset or exact record ID not found"},
        **{
            code: {"model": ProblemDetail, "description": description}
            for code, description in {
                409: "Dataset name already stored/reserved, or stale expected_version",
                413: "Request, manifest, or prompt count exceeds configured limits",
                415: "Use multipart/form-data",
                422: "Invalid manifest, prompt, or multipart reference",
                503: "Upload failed and cleanup remains pending; see Location",
            }.items()
        },
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["manifest"],
                        "properties": {
                            "manifest": {
                                "type": "string",
                                "description": (
                                    'JSON: {"name":"example","seeds":[{"seed_type":"prompt",'
                                    '"data_type":"binary_path","value":"upload:document"}]}. '
                                    "Other named parts contain referenced files. Defaults: 100 MiB request, "
                                    "10 MiB JSON, 10,000 prompts. Each file part must be referenced."
                                    " Default mode=create; mode=update requires expected_version and "
                                    "seeds (no ID=add, ID=replace) and/or delete_seed_ids (record UUIDs). "
                                    "Omitted records stay unchanged. GET seeds with editable=true supplies "
                                    "snapshot-consistent version and editable_seeds with retained media handles."
                                ),
                            }
                        },
                        "additionalProperties": {"type": "string", "format": "binary"},
                    }
                }
            },
        }
    },
)
async def upload_dataset_route_async(
    request: Request, response: Response
) -> DatasetUploadResponse | DatasetMutationResponse:
    """
    Create a dataset atomically from a JSON manifest and inert media file parts.

    Returns:
        DatasetUploadResponse: The committed dataset name and actual population counts.
    """
    result = await upload_dataset_async(request)
    if isinstance(result, DatasetMutationResponse):
        response.status_code = 200
    if result.cleanup_location is not None:
        response.headers["Location"] = result.cleanup_location
    return result


@router.delete(
    "",
    response_model=DatasetDeletionResponse,
    responses={
        202: {"model": DatasetDeletionResponse, "description": "Seeds removed; owned-media cleanup pending"},
        400: {"model": ProblemDetail, "description": "A non-empty dataset_name is required"},
        404: {"model": ProblemDetail, "description": "No stored dataset with this exact name"},
    },
)
async def delete_dataset_route_async(
    response: Response,
    dataset_name: str = Query(
        ..., max_length=MAX_DATASET_NAME_LENGTH, description="The dataset_name of a named dataset from GET /datasets"
    ),
) -> DatasetDeletionResponse:
    """
    Permanently delete exact-name stored seeds, not providers or shared/external media.

    Returns:
        DatasetDeletionResponse: Durable cleanup status and deleted seed count.
    """
    result = await get_dataset_service().delete_dataset_async(dataset_name=dataset_name)
    response.status_code = 202 if result.status == "pending" else 200
    response.headers["Location"] = f"/api/datasets/deletions/{result.deletion_id}"
    return result


@router.get(
    "/deletions/{deletion_id}",
    response_model=DatasetDeletionResponse,
    responses={404: {"model": ProblemDetail, "description": "Dataset deletion not found"}},
)
async def get_dataset_deletion_async(deletion_id: UUID) -> DatasetDeletionResponse:
    """
    Read durable cleanup status and retry pending owned-media cleanup inline.

    Returns:
        DatasetDeletionResponse: The current cleanup outcome.

    """
    return await get_dataset_service().get_dataset_deletion_async(deletion_id)


@router.get(
    "",
    response_model=DatasetListResponse,
    responses={
        500: {"model": ProblemDetail, "description": "Internal server error"},
    },
)
async def list_datasets(  # pyrit-async-suffix-exempt
    *,
    loaded_only: bool = False,
    dataset_name: str | None = Query(
        None,
        max_length=MAX_DATASET_NAME_LENGTH,
        description=(
            "Restricts the list to this dataset, counts its attached_prompts, and reads its authors, groups, "
            "and first_added_at, which are null in the full list. Send it empty (dataset_name=) for the seeds "
            "stored without a dataset name"
        ),
    ),
) -> DatasetListResponse:
    """
    List all available datasets, or one of them.

    Args:
        loaded_only (bool): When True, return only datasets that have seeds in memory.
        dataset_name (str | None): Restricts the list to this dataset; a name no dataset has lists none.

    Returns:
        DatasetListResponse: Available datasets.
    """
    service = get_dataset_service()
    return await service.list_datasets_async(loaded_only=loaded_only, dataset_name=dataset_name)


@router.post(
    "/load",
    response_model=DatasetInfo,
    responses={
        400: {
            "model": ProblemDetail,
            "description": (
                "An empty dataset_name, no registered provider for it, or fetched data that fails PyRIT's checks"
            ),
        },
        409: {"model": ProblemDetail, "description": "The stored dataset changed while it was reloading"},
        502: {
            "model": ProblemDetail,
            "description": (
                "The provider raised an error while fetching, such as an unreachable source or data it rejects, "
                "or the dataset was missing from memory after loading"
            ),
        },
    },
)
async def load_dataset_async(request: DatasetLoadRequest) -> DatasetInfo:
    """
    Load one dataset from its registered provider unless memory already stores it, or reload it.

    Returns:
        DatasetInfo: The dataset with its stored facts.
    """
    return await get_dataset_service().load_dataset_async(dataset_name=request.dataset_name, reload=request.reload)


@router.get("/differing-from-packaged", response_model=DatasetsDifferingFromPackagedResponse)
async def get_dataset_names_differing_from_packaged_async(
    name: list[IdentifierStr] = Query(..., max_length=MAX_ITEMS, description="Dataset names to check"),
) -> DatasetsDifferingFromPackagedResponse:
    """
    Check which of the named stored datasets differ from the version this PyRIT build installs.

    Reloading a dataset (``POST /api/datasets/load`` with ``reload``) replaces its stored copy with that version.

    Returns:
        DatasetsDifferingFromPackagedResponse: The named datasets whose stored copy differs.
    """
    return await get_dataset_service().get_dataset_names_differing_from_packaged_async(dataset_names=name)


@router.get(
    "/seeds",
    response_model=SeedGroupListResponse,
    responses={
        400: {
            "model": ProblemDetail,
            "description": "Invalid cursor, or editable=true for the seeds stored without a dataset name",
        },
        500: {"model": ProblemDetail, "description": "A stored seed can't be read"},
    },
)
async def list_seed_groups(  # pyrit-async-suffix-exempt
    *,
    dataset_name: str = Query(..., max_length=MAX_DATASET_NAME_LENGTH, description=_DATASET_NAME_DESCRIPTION),
    limit: int = Query(20, ge=1, le=100, description="Maximum seed groups per page"),
    cursor: CursorStr | None = Query(
        None,
        description="The next_cursor of the previous page. A cursor is valid only with the same "
        "dataset_name and filters.",
    ),
    search: str | None = Query(
        None,
        max_length=1000,
        description="Case-insensitive literal text to find in text prompt and objective values",
    ),
    value_pattern: str | None = Query(
        None,
        max_length=1000,
        description="Full case-insensitive LIKE pattern instead of search: % and _ wildcards, / escaping",
    ),
    modality: list[PromptDataType] | None = Query(None, max_length=MAX_ITEMS, description="Data types, OR-matched"),
    harm_category: list[Annotated[str, Field(max_length=MAX_LABEL_VALUE_LENGTH)]] | None = Query(
        None, max_length=MAX_ITEMS, description="Whole harm categories, case-insensitive, OR-matched"
    ),
    seed_type: list[SeedType] | None = Query(None, max_length=MAX_ITEMS, description="Seed types, OR-matched"),
    editable: bool = Query(False, description="Include submit-ready replacements and a snapshot-consistent version"),
) -> SeedGroupListResponse:
    """
    List one page of the stored seed groups of a dataset.

    Seed groups are ordered newest first. Different filters are AND-matched, and different members
    of a seed group can match different filters. Each row names its dataset.

    Returns:
        SeedGroupListResponse: The page, its pagination data, and the number of matching seed groups.
    """
    page, _ = await get_dataset_service().list_seed_groups_async(
        dataset_names=[dataset_name],
        limit=limit,
        cursor=cursor,
        search=search,
        value_pattern=value_pattern,
        data_types=modality,
        harm_categories=harm_category,
        seed_types=seed_type,
        editable=editable,
    )
    return page


@router.get(
    "/seeds/{group_id}",
    response_model=SeedGroupDetailResponse,
    responses={
        400: {"model": ProblemDetail, "description": "editable=true for the seeds stored without a dataset name"},
        404: {"model": ProblemDetail, "description": "Seed group not found in the dataset"},
        500: {"model": ProblemDetail, "description": "A stored seed can't be read"},
    },
)
async def get_seed_group_detail(  # pyrit-async-suffix-exempt
    *,
    group_id: UUID,
    dataset_name: str = Query(..., max_length=MAX_DATASET_NAME_LENGTH, description=_DATASET_NAME_DESCRIPTION),
    editable: bool = Query(False, description="Include submit-ready replacements and a snapshot-consistent version"),
) -> SeedGroupDetailResponse:
    """
    Get one stored seed group with all of its members.

    Returns:
        SeedGroupDetailResponse: The seed group and its members.

    Raises:
        HTTPException: If the dataset does not contain the seed group.
    """
    seed_group = await get_dataset_service().get_seed_group_detail_async(
        dataset_name=dataset_name, group_id=group_id, editable=editable
    )
    if seed_group is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Seed group '{group_id}' not found")
    return seed_group
