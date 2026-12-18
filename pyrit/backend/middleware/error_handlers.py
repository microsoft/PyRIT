# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Error handling middleware for RFC 7807 compliant responses.
"""

import logging
import traceback

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from pyrit.backend.middleware.request_size import RequestTooLargeError, request_too_large_response
from pyrit.backend.models import DatasetExampleSelectionProblemDetail, FieldError, ProblemDetail
from pyrit.backend.models.common import ENTRY_CHANGED_PROBLEM_TYPE
from pyrit.common.azure_storage import redact_urls
from pyrit.exceptions.analytics_exception import AnalyticsException
from pyrit.exceptions.dataset_exception import DatasetAPIException
from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.models import DatasetExampleSelectionError
from pyrit.registry import RegistryEntryChangedError
from pyrit.registry.file_document_storage import DocumentStorageUnavailableError, DocumentUnreadableError
from pyrit.scenario.core import DatasetFetchError

logger = logging.getLogger(__name__)


def register_error_handlers(app: FastAPI) -> None:
    """Register all error handlers with the FastAPI app."""

    @app.exception_handler(DatasetAPIException)
    async def dataset_exception_handler_async(request: Request, exc: DatasetAPIException) -> JSONResponse:
        """
        Return sanitized dataset errors with durable cleanup guidance.

        Returns:
            JSONResponse: An RFC 7807 problem, with Location when cleanup remains pending.
        """
        problem = ProblemDetail(
            type="/errors/dataset",
            title="Dataset request failed",
            status=exc.status_code,
            detail=exc.message,
            instance=request.url.path,
        )
        return JSONResponse(
            status_code=exc.status_code,
            media_type="application/problem+json",
            content=problem.model_dump(exclude_none=True),
            headers={"Location": f"/api/datasets/deletions/{exc.cleanup_id}"} if exc.cleanup_id else None,
        )

    @app.exception_handler(DatasetExampleSelectionError)
    async def dataset_example_selection_handler_async(
        request: Request,
        exc: DatasetExampleSelectionError,
    ) -> JSONResponse:  # pyrit-keyword-only-exempt Starlette exception handler (request, exc)
        """
        Return exact-selection failures with their stable code as structured data.

        Registered for the specific class, so it wins over the ``ValueError`` handler by MRO.
        Changed or deleted stored examples (``stale``, ``missing``) are 409; every other code is
        400. ``detail`` keeps the ``<code>: ...`` message, and ``code``, ``selection_key``, and
        ``example_id`` carry the first problem as fields clients can branch on without parsing it.
        ``problems`` lists every offending entry by position.

        Returns:
            JSONResponse: An RFC 7807 problem with the selection error's code and reference.
        """
        changed = exc.code in ("stale", "missing")
        status_code = status.HTTP_409_CONFLICT if changed else status.HTTP_400_BAD_REQUEST
        problem = DatasetExampleSelectionProblemDetail(
            type="/errors/dataset-example-selection",
            title="Dataset example selection failed",
            status=status_code,
            detail=str(exc),
            instance=str(request.url.path),
            code=exc.code,
            selection_key=exc.selection_key,
            example_id=exc.example_id,
            problems=exc.problems or None,
        )
        return JSONResponse(
            status_code=status_code,
            media_type="application/problem+json",
            content=problem.model_dump(mode="json", exclude_none=True),
        )

    @app.exception_handler(AnalyticsException)
    async def analytics_exception_handler_async(request: Request, exc: AnalyticsException) -> JSONResponse:
        """
        Surface overload, deadlines, and stored-data failures without empty-report fallbacks.

        Returns:
            JSONResponse: The shared error contract, with retry guidance for overload.
        """
        logger.warning(
            "Analytics request failed on %s request_id=%s: %s",
            request.url.path,
            getattr(request.state, "request_id", None),
            exc.message,
        )
        problem = ProblemDetail(
            type="/errors/analytics",
            title="Analytics unavailable",
            status=exc.status_code,
            detail=exc.message,
            instance=str(request.url.path),
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=problem.model_dump(exclude_none=True),
            headers={"Retry-After": "1"} if exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE else None,
        )

    @app.exception_handler(MemoryDataException)
    async def memory_data_exception_handler_async(
        request: Request,
        exc: MemoryDataException,
    ) -> JSONResponse:  # pyrit-keyword-only-exempt Starlette exception handler (request, exc)
        """
        Report stored memory data that can't be read as a logged server error, not a bad request.

        Returns:
            JSONResponse: RFC 7807 problem detail response with 500 status, naming the damaged row.
        """
        logger.error(
            "Stored memory data could not be read on %s %s request_id=%s: %s",
            request.method,
            request.url.path,
            getattr(request.state, "request_id", None),
            exc.message,
        )
        problem = ProblemDetail(
            type="/errors/memory-data",
            title="Stored data unreadable",
            status=exc.status_code,
            detail=exc.message,
            instance=str(request.url.path),
        )
        return JSONResponse(status_code=exc.status_code, content=problem.model_dump(exclude_none=True))

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(  # pyrit-async-suffix-exempt
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        """
        Handle Pydantic validation errors with RFC 7807 format.

        Returns:
            JSONResponse: RFC 7807 problem detail response with validation errors.
        """
        errors = []
        for error in exc.errors():
            field_path = ".".join(str(loc) for loc in error["loc"])
            errors.append(
                FieldError(
                    field=field_path,
                    message=error["msg"],
                    code=error["type"],
                )
            )

        problem = ProblemDetail(
            type="/errors/validation-error",
            title="Validation Error",
            status=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Request validation failed",
            instance=str(request.url.path),
            errors=errors,
        )

        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=problem.model_dump(exclude_none=True),
        )

    @app.exception_handler(RequestTooLargeError)
    async def request_too_large_handler(  # pyrit-async-suffix-exempt
        request: Request,
        exc: RequestTooLargeError,
    ) -> JSONResponse:
        """
        Handle a request body that grew past the size limit while it was read.

        Returns:
            JSONResponse: The same RFC 7807 problem response the size-limit middleware sends.
        """
        return request_too_large_response(status=status.HTTP_413_CONTENT_TOO_LARGE, title="Content Too Large")

    @app.exception_handler(ValueError)
    async def value_error_handler(  # pyrit-async-suffix-exempt
        request: Request,
        exc: ValueError,
    ) -> JSONResponse:
        """
        Handle ValueError as 400 Bad Request.

        Returns:
            JSONResponse: RFC 7807 problem detail response with 400 status.
        """
        problem = ProblemDetail(
            type="/errors/bad-request",
            title="Bad Request",
            status=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
            instance=str(request.url.path),
        )

        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=problem.model_dump(exclude_none=True),
        )

    @app.exception_handler(FileNotFoundError)
    async def not_found_handler(  # pyrit-async-suffix-exempt
        request: Request,
        exc: FileNotFoundError,
    ) -> JSONResponse:
        """
        Handle FileNotFoundError as 404 Not Found.

        Returns:
            JSONResponse: RFC 7807 problem detail response with 404 status.
        """
        problem = ProblemDetail(
            type="/errors/not-found",
            title="Not Found",
            status=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
            instance=str(request.url.path),
        )

        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content=problem.model_dump(exclude_none=True),
        )

    @app.exception_handler(PermissionError)
    async def permission_error_handler(  # pyrit-async-suffix-exempt
        request: Request,
        exc: PermissionError,
    ) -> JSONResponse:
        """
        Handle PermissionError as 403 Forbidden.

        Returns:
            JSONResponse: RFC 7807 problem detail response with 403 status.
        """
        problem = ProblemDetail(
            type="/errors/forbidden",
            title="Forbidden",
            status=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
            instance=str(request.url.path),
        )

        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content=problem.model_dump(exclude_none=True),
        )

    @app.exception_handler(RegistryEntryChangedError)
    async def entry_changed_handler(  # pyrit-async-suffix-exempt
        request: Request,
        exc: RegistryEntryChangedError,
    ) -> JSONResponse:  # pyrit-keyword-only-exempt Starlette exception handler (request, exc)
        """
        Refuse a write to a registry entry that changed since the caller read it, with a type to read it again by.

        Returns:
            JSONResponse: RFC 7807 problem detail response with 409 status and type ``ENTRY_CHANGED_PROBLEM_TYPE``.
        """
        problem = ProblemDetail(
            type=ENTRY_CHANGED_PROBLEM_TYPE,
            title="Changed since it was read",
            status=status.HTTP_409_CONFLICT,
            detail=str(exc),
            instance=str(request.url.path),
        )
        return JSONResponse(status_code=status.HTTP_409_CONFLICT, content=problem.model_dump(exclude_none=True))

    @app.exception_handler(DocumentStorageUnavailableError)
    async def storage_unavailable_handler(  # pyrit-async-suffix-exempt
        request: Request,
        exc: DocumentStorageUnavailableError,
    ) -> JSONResponse:  # pyrit-keyword-only-exempt Starlette exception handler (request, exc)
        """
        Handle stored documents that can't be read or written as 503 Service Unavailable.

        The log names the storage location, without credentials, and the reason, with the traceback at debug
        level. URL credentials are removed from the traceback, since the error behind it can carry a SAS URL.
        The response never carries a path or URL.

        Returns:
            JSONResponse: RFC 7807 problem detail response with 503 status.
        """
        logger.warning(f"{exc} ({request.method} {request.url.path})")
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"Storage error details:\n{redact_urls(''.join(traceback.format_exception(exc)).rstrip())}")
        if isinstance(exc, DocumentUnreadableError):
            detail = f"{exc.label} '{exc.name}' can't be read: {exc.reason}"
        else:
            detail = f"{exc.label} storage is unavailable"
        problem = ProblemDetail(
            type="/errors/storage-unavailable",
            title="Service Unavailable",
            status=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
            instance=str(request.url.path),
        )

        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=problem.model_dump(exclude_none=True),
        )

    @app.exception_handler(DatasetFetchError)
    async def dataset_fetch_error_handler(  # pyrit-async-suffix-exempt
        request: Request,
        exc: DatasetFetchError,
    ) -> JSONResponse:  # pyrit-keyword-only-exempt Starlette exception handler (request, exc)
        """
        Handle a provider's failed dataset fetch, such as an unreachable source, as 502 Bad Gateway.

        Returns:
            JSONResponse: RFC 7807 problem detail response with 502 status, naming the dataset and the cause.
        """
        logger.error(f"{exc} ({request.method} {request.url.path})", exc_info=exc)
        problem = ProblemDetail(
            type="/errors/dataset-fetch",
            title="Bad Gateway",
            status=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
            instance=str(request.url.path),
        )

        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content=problem.model_dump(exclude_none=True),
        )

    @app.exception_handler(NotImplementedError)
    async def not_implemented_handler(  # pyrit-async-suffix-exempt
        request: Request,
        exc: NotImplementedError,
    ) -> JSONResponse:
        """
        Handle NotImplementedError as 501 Not Implemented.

        Returns:
            JSONResponse: RFC 7807 problem detail response with 501 status.
        """
        problem = ProblemDetail(
            type="/errors/not-implemented",
            title="Not Implemented",
            status=status.HTTP_501_NOT_IMPLEMENTED,
            detail=str(exc) or "This feature is not yet implemented",
            instance=str(request.url.path),
        )

        return JSONResponse(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            content=problem.model_dump(exclude_none=True),
        )

    @app.exception_handler(Exception)
    async def generic_exception_handler(  # pyrit-async-suffix-exempt
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        """
        Handle unexpected exceptions with RFC 7807 format.

        Returns:
            JSONResponse: RFC 7807 problem detail response with 500 status.
        """
        request_id = getattr(request.state, "request_id", None)
        # Log the full exception for debugging
        logger.exception(  # noqa: LOG004 – Starlette exception handler, not a try/except block
            f"Unhandled exception on {request.method} {request.url.path}"
            f"{f' request_id={request_id}' if request_id else ''}: {exc}",
        )

        problem = ProblemDetail(
            type="/errors/internal-error",
            title="Internal Server Error",
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred",
            instance=str(request.url.path),
        )

        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=problem.model_dump(exclude_none=True),
        )
