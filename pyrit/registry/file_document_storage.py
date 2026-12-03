# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Shared local-directory and Azure Blob storage for flat, named documents.

This does not build on ``StorageIO`` (``pyrit/memory/storage/storage.py``), which is
async, owned by memory, and offers neither the conditional write nor the exclusive lock
that a safe read-modify-write needs. Those two primitives are the whole reason this
module exists, so they could not be layered on top.
"""

from __future__ import annotations

import errno
import fnmatch
import hashlib
import logging
import os
import stat
import sys
import tempfile
import time
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlparse

from pyrit.common.azure_storage import has_sas_signature, is_azure_blob_uri, redact_url_credentials
from pyrit.models import validate_registry_name

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping

    from azure.storage.blob import ContainerClient

logger = logging.getLogger(__name__)

# Called through these names so tests can change the folder between steps without patching ``os`` for the
# whole process.
_open = os.open
_stat = os.stat
_lstat = os.lstat
_scandir = os.scandir


@dataclass(frozen=True)
class UnreadableDocument:
    """
    A stored document with a valid name whose content could not be read.

    ``message`` is a short reason that is safe to show. ``error`` is what stopped the read, kept for logging and
    for telling a passing failure from a broken file; it is None when nothing raised, such as for a folder.
    """

    name: str
    file_name: str
    message: str
    error: BaseException | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class IgnoredDocument:
    """A stored file whose name breaks the naming rule, so no single-document call can address it."""

    file_name: str
    message: str


@dataclass(frozen=True)
class DocumentListing:
    """Every document a listing found, including the ones it could not use."""

    documents: Mapping[str, bytes] = field(default_factory=lambda: MappingProxyType({}))
    unreadable: tuple[UnreadableDocument, ...] = ()
    ignored: tuple[IgnoredDocument, ...] = ()


class DocumentStorageUnavailableError(Exception):
    """
    The folder or container that holds the documents couldn't be used, so nothing was read or written.

    The message names the location for logs; ``display_source`` already hides a SAS token. ``reason`` is short and
    carries no path or URL, so an API response can show it.
    """

    def __init__(self, *, label: str, source: str, reason: str, message: str | None = None) -> None:
        """
        Initialize the error.

        Args:
            label (str): The kind of document, such as "Scenario preset".
            source (str): The storage location, without credentials.
            reason (str): A short reason without a path or URL, such as "Permission denied".
            message (str | None): The full message, or None for the default one. Defaults to None.
        """
        super().__init__(message or f"{label} storage at {source} is unavailable: {reason}")
        self.label = label
        self.source = source
        self.reason = reason


class DocumentUnreadableError(DocumentStorageUnavailableError):
    """One stored document exists but couldn't be read, such as a file without read permission or a folder."""

    def __init__(self, *, label: str, source: str, name: str, file_name: str, reason: str) -> None:
        """
        Initialize the error.

        Args:
            label (str): The kind of document, such as "Scenario preset".
            source (str): The storage location, without credentials.
            name (str): The document's name.
            file_name (str): The file or blob name in storage.
            reason (str): A short reason without a path or URL, such as "Not a regular file".
        """
        super().__init__(
            label=label,
            source=source,
            reason=reason,
            message=f"{label} '{file_name}' in {source} can't be read: {reason}",
        )
        self.name = name
        self.file_name = file_name


# Both platforms lock a single byte at offset zero, which they allow past the end of an
# empty file. The lock belongs to the open file handle, so it excludes other threads in
# this process as well as other processes, and the kernel drops it if the holder exits.
if sys.platform == "win32":
    import msvcrt

    def _try_acquire_exclusive_lock(descriptor: int) -> bool:
        """
        Try to take the exclusive lock without waiting.

        Returns:
            bool: Whether the lock was taken.
        """
        os.lseek(descriptor, 0, os.SEEK_SET)
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def _release_exclusive_lock(descriptor: int) -> None:
        """Release the exclusive lock held on an open descriptor."""
        os.lseek(descriptor, 0, os.SEEK_SET)
        with suppress(OSError):
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_acquire_exclusive_lock(descriptor: int) -> bool:
        """
        Try to take the exclusive lock without waiting.

        Returns:
            bool: Whether the lock was taken.
        """
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def _release_exclusive_lock(descriptor: int) -> None:
        """Release the exclusive lock held on an open descriptor."""
        with suppress(OSError):
            fcntl.flock(descriptor, fcntl.LOCK_UN)


# Opening without blocking keeps a pipe from hanging the read; it changes nothing for a regular
# file. Windows has no O_NONBLOCK and needs O_BINARY so the bytes aren't translated.
_READ_FLAGS = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)


def _read_regular_file(path: str) -> bytes | None:
    """
    Read a file only if what was opened is a regular file.

    The opened file is checked rather than the path, so the check still holds if the path
    was replaced after it was listed. On Windows, opening a folder raises ``PermissionError``,
    so a folder swapped in after listing is reported as "Permission denied" there.

    Returns:
        bytes | None: The content, or None if the path names something other than a regular file.
    """
    descriptor = _open(path, _READ_FLAGS)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            return None
        with open(descriptor, "rb", closefd=False) as file:
            return file.read()
    finally:
        os.close(descriptor)


def _affects_whole_store(error: Exception) -> bool:
    """
    Return whether a Blob error means the container can't be used, rather than one blob.

    Returns:
        bool: True for sign-in and permission failures, a missing container, and network errors.
    """
    from azure.core.exceptions import ClientAuthenticationError, ServiceRequestError, ServiceResponseError
    from azure.storage.blob import StorageErrorCode

    if isinstance(error, (ClientAuthenticationError, ServiceRequestError, ServiceResponseError)):
        return True
    if getattr(error, "status_code", None) in (401, 403):
        return True
    error_code = getattr(error, "error_code", None)
    return isinstance(error_code, str) and error_code == StorageErrorCode.CONTAINER_NOT_FOUND


def _is_missing_blob(error: Exception) -> bool:
    """
    Return whether a Blob error says the blob itself doesn't exist, as opposed to its container.

    Returns:
        bool: True only for ``BlobNotFound``.
    """
    from azure.storage.blob import StorageErrorCode

    error_code = getattr(error, "error_code", None)
    return isinstance(error_code, str) and error_code == StorageErrorCode.BLOB_NOT_FOUND


def describe_storage_error(error: Exception) -> str:
    """
    Describe a storage error in a few words, leaving out any path or URL it carries.

    Args:
        error (Exception): The error a local folder or Azure Blob Storage raised.

    Returns:
        str: For example ``Permission denied`` or ``HttpResponseError (403, AuthorizationPermissionMismatch)``.
    """
    if isinstance(error, OSError) and error.strerror:
        return error.strerror
    error_code = getattr(error, "error_code", None)
    details = [
        str(detail)
        for detail in (getattr(error, "status_code", None), getattr(error_code, "value", error_code))
        if detail is not None
    ]
    return f"{type(error).__name__} ({', '.join(details)})" if details else type(error).__name__


class DocumentConflictError(ValueError):
    """A stored document changed after the caller read it."""

    def __init__(
        self,
        *,
        name: str,
        expected_version: str | None,
        actual_version: str | None,
        label: str = "Document",
        action: str = "saved",
    ) -> None:
        """
        Initialize the error with the versions that failed to match.

        Args:
            name (str): The document name the write addressed.
            expected_version (str | None): The version the caller believed was stored.
            actual_version (str | None): The version storage actually held.
            label (str): Human-readable noun for the stored document. Defaults to "Document".
            action (str): Past-tense verb for the refused operation. Defaults to "saved".
        """
        self.name = name
        self.expected_version = expected_version
        self.actual_version = actual_version
        if actual_version is None:
            detail = "it no longer exists"
        elif expected_version is None:
            detail = "it already exists"
        else:
            detail = "it was changed by someone else"
        super().__init__(f"{label} '{name}' could not be {action} because {detail}. Reload it and reapply.")


class FileDocumentStorage:
    """
    Read and write flat, named text documents in a directory or blob container.

    Documents live directly under the configured source, one file per name, with a fixed
    extension; nested paths are ignored so both backends behave alike. Names are validated
    here rather than in each subclass, because a name becomes a path component and an
    unvalidated one would reach a file outside the configured source.

    Content is raw bytes: decoding belongs to the subclasses, which can skip just the one
    document they cannot interpret, and text mode would rewrite line endings per platform
    so a caller's hash no longer matched what is stored.

    Two separate mechanisms protect a write. Local writes stage content beside the
    destination and move it into place, so a reader never sees a half-written document.
    The version check in ``_save_document_conditional`` stops a second writer discarding
    the first's edit, enforced by ``overwrite=False`` and ``If-Match`` ETags on blob and by
    an OS advisory lock held across the whole read-compare-replace locally. That lock binds
    only writers using this class; a direct edit is caught by the version instead.

    A failure of the storage itself (a folder that can't be read, a missing container, a
    sign-in or network error, a lock that stays taken) raises ``DocumentStorageUnavailableError``.
    Its message names the location for logs, using ``display_source`` so a SAS token never
    appears; an API response shows only its short reason. One document that exists but
    can't be read raises ``DocumentUnreadableError`` from a single read, and is reported in
    a listing's ``unreadable`` instead.

    Subclasses supply the extension and an error-message label.
    """

    LOCK_SUFFIX: str = ".lock"
    LOCK_TIMEOUT_SECONDS: float = 10.0
    LOCK_POLL_SECONDS: float = 0.05

    def __init__(self, *, source: str, extension: str, source_label: str) -> None:
        """
        Initialize storage from a local directory or Azure Blob source URI.

        Args:
            source (str): Local directory path or Azure Blob container URI with an
                optional blob prefix.
            extension (str): File extension including the leading dot, such as ``".py"``.
            source_label (str): Human-readable label naming the stored documents, used
                in error messages.

        Raises:
            ValueError: If the source has an unsupported URI scheme.
        """
        self._source = source
        self._extension = extension
        self._source_label = source_label
        self._is_blob = is_azure_blob_uri(source)
        if not self._is_blob and urlparse(source).scheme and not Path(source).drive:
            raise ValueError(
                f"{source_label} source must be a local directory or Azure Blob container URI "
                "with an optional blob prefix"
            )
        self._container_url, self._blob_prefix = self._parse_blob_source() if self._is_blob else (None, "")

    @property
    def display_source(self) -> str:
        """Storage source without Azure Blob credentials."""
        if not self._is_blob:
            return self._source
        return redact_url_credentials(self._source)

    def _get_document_source(self, name: str) -> str:
        """
        Get the credential-free location of one document.

        Returns:
            str: Local file path or Azure Blob URI for the document.

        Raises:
            ValueError: If *name* is not a legal registry name.
        """
        validate_registry_name(name)
        if self._is_blob:
            return f"{self.display_source.rstrip('/')}/{name}{self._extension}"
        return str(self._local_directory() / f"{name}{self._extension}")

    def _list_documents(self) -> dict[str, bytes]:
        """
        Read every stored document that the single-document operations can address.

        The documents ``_list_documents_with_issues`` can't use are logged and left out. A storage
        location that can't be listed at all raises instead of looking empty.

        Returns:
            dict[str, bytes]: Document content keyed by name.

        Raises:
            DocumentStorageUnavailableError: If the folder or container can't be listed.
        """
        listing = self._list_documents_with_issues()
        self._log_unusable_documents(listing)
        return dict(listing.documents)

    def _log_unusable_documents(self, listing: DocumentListing) -> None:
        """
        Log each document a listing found but can't use, so a skipped file is not silent.

        Args:
            listing (DocumentListing): The listing whose ignored and unreadable documents are logged.
        """
        for ignored in listing.ignored:
            logger.warning(
                f"Ignoring stored document '{ignored.file_name}' in {self.display_source}: {ignored.message}"
            )
        for unreadable in listing.unreadable:
            logger.warning(
                f"Skipping unreadable document '{unreadable.file_name}' in {self.display_source}: {unreadable.message}"
            )

    def _list_documents_with_issues(self) -> DocumentListing:
        """
        Read every stored document and report the ones that can't be used.

        A document that can't be read is reported as unreadable, and a file whose name breaks
        the naming rule is reported as ignored without being read, because no single-document
        call could address it. A storage location that can't be listed at all raises instead of
        looking empty, and so does a Blob error that affects the whole container.

        Messages carry only a short reason, never a path or URL, so they can be shown to users
        without exposing server paths or a SAS token.

        Returns:
            DocumentListing: Readable documents keyed by name, plus the unreadable and ignored ones.

        Raises:
            DocumentStorageUnavailableError: If the folder or container can't be listed or read.
        """
        with self._unavailable_on_storage_error():
            if self._is_blob:
                return self._list_blob_documents_with_issues()
            return self._list_local_documents_with_issues()

    def _list_local_documents_with_issues(self) -> DocumentListing:
        """
        Read the local directory, reporting unreadable and badly named documents.

        Returns:
            DocumentListing: The documents and issues found in the directory.
        """
        directory = self._local_directory(create=True)
        # ``Path.glob`` returns nothing for a directory it can't read; listing it directly raises instead.
        # ``fnmatch`` applies the platform's case rule, as ``glob`` does.
        with _scandir(directory) as entries:
            candidates = sorted(
                (entry for entry in entries if fnmatch.fnmatch(entry.name, f"*{self._extension}")),
                key=lambda entry: entry.name,
            )
        documents: dict[str, bytes] = {}
        unreadable: list[UnreadableDocument] = []
        ignored: list[IgnoredDocument] = []
        for entry in candidates:
            name = Path(entry.name).stem
            problem = self._name_problem(name)
            if problem is not None:
                ignored.append(IgnoredDocument(file_name=entry.name, message=problem))
                continue
            try:
                content = self._read_local_document(path=entry.path, name=name, file_name=entry.name)
            except DocumentUnreadableError as error:
                unreadable.append(
                    UnreadableDocument(name=name, file_name=entry.name, message=error.reason, error=error.__cause__)
                )
                continue
            if content is not None:
                documents[name] = content
        return DocumentListing(
            documents=MappingProxyType(documents), unreadable=tuple(unreadable), ignored=tuple(ignored)
        )

    def _read_local_document(self, *, path: str, name: str, file_name: str) -> bytes | None:
        """
        Read one local document, the same way for a listing and for a single read.

        The folder can change after it is listed, so what is opened is checked again: an entry
        deleted in between counts as missing, whether or not it was a link, and anything that isn't
        a regular file is reported without being read.

        Returns:
            bytes | None: The content, or None if nothing exists at the path.

        Raises:
            DocumentUnreadableError: If something exists at the path but can't be read as a regular file.
        """
        try:
            if stat.S_ISREG(_stat(path).st_mode):
                content = _read_regular_file(path)
                if content is not None:
                    return content
        except FileNotFoundError:
            pass
        except OSError as error:
            raise self._unreadable(name=name, file_name=file_name, reason=describe_storage_error(error)) from error
        try:
            _lstat(path)
        except FileNotFoundError:
            return None
        except OSError as error:
            raise self._unreadable(name=name, file_name=file_name, reason=describe_storage_error(error)) from error
        # A broken link, a folder, or a pipe, which would block if read.
        raise self._unreadable(name=name, file_name=file_name, reason="Not a regular file")

    def _list_blob_documents_with_issues(self) -> DocumentListing:
        """
        Read the blob container, reporting unreadable and badly named documents.

        Returns:
            DocumentListing: The documents and issues found under the configured prefix.

        Raises:
            DocumentStorageUnavailableError: If a blob error affects the whole container.
        """
        from azure.core.exceptions import AzureError

        documents: dict[str, bytes] = {}
        unreadable: list[UnreadableDocument] = []
        ignored: list[IgnoredDocument] = []
        with self._open_container_client() as client:
            prefix = f"{self._blob_prefix}/" if self._blob_prefix else None
            blobs = client.list_blobs(name_starts_with=prefix) if prefix else client.list_blobs()
            blob_names = sorted(
                blob.name for blob in blobs if self._is_direct_document_blob(blob_name=blob.name, prefix=prefix)
            )
            for blob_name in blob_names:
                file_name = blob_name.removeprefix(prefix or "")
                name = PurePosixPath(file_name).stem
                problem = self._name_problem(name)
                if problem is not None:
                    ignored.append(IgnoredDocument(file_name=file_name, message=problem))
                    continue
                try:
                    documents[name] = client.download_blob(blob_name).readall()
                except AzureError as error:
                    if _is_missing_blob(error):
                        # Deleted after the container was listed, so it is no longer part of the listing.
                        continue
                    if _affects_whole_store(error):
                        raise self._unavailable(error) from error
                    unreadable.append(
                        UnreadableDocument(
                            name=name, file_name=file_name, message=describe_storage_error(error), error=error
                        )
                    )
        return DocumentListing(
            documents=MappingProxyType(documents), unreadable=tuple(unreadable), ignored=tuple(ignored)
        )

    @staticmethod
    def _name_problem(name: str) -> str | None:
        """
        Return why a discovered document name can't be addressed, or None if it can.

        Returns:
            str | None: The naming-rule error, or ``None`` for a legal name.
        """
        try:
            validate_registry_name(name)
        except ValueError as error:
            return str(error)
        return None

    def _read_document_bytes(self, name: str) -> bytes | None:
        """
        Read the raw bytes of one document, agreeing with what a listing reports.

        Returns:
            bytes | None: Document content, or ``None`` if it does not exist.

        Raises:
            ValueError: If *name* is not a legal registry name.
            DocumentUnreadableError: If the document exists but can't be read, such as a folder or a file
                without read permission.
            DocumentStorageUnavailableError: If the folder or container can't be used.
        """
        validate_registry_name(name)
        file_name = f"{name}{self._extension}"
        with self._unavailable_on_storage_error():
            if self._is_blob:
                return self._read_blob_document(name=name, file_name=file_name)
            path = self._local_directory() / file_name
            return self._read_local_document(path=str(path), name=name, file_name=file_name)

    def _read_blob_document(self, *, name: str, file_name: str) -> bytes | None:
        """
        Read one blob, treating only a missing blob as missing.

        Returns:
            bytes | None: The content, or None if the blob doesn't exist.

        Raises:
            DocumentUnreadableError: If the blob exists but can't be read.
            DocumentStorageUnavailableError: If the error affects the whole container.
        """
        from azure.core.exceptions import AzureError

        with self._open_container_client() as client:
            try:
                return client.download_blob(self._get_blob_name(name)).readall()
            except AzureError as error:
                if _is_missing_blob(error):
                    return None
                if _affects_whole_store(error):
                    raise self._unavailable(error) from error
                raise self._unreadable(name=name, file_name=file_name, reason=describe_storage_error(error)) from error

    def _unreadable(self, *, name: str, file_name: str, reason: str) -> DocumentUnreadableError:
        """
        Build the error for one document that exists but can't be read.

        Returns:
            DocumentUnreadableError: The error naming the document and the storage location.
        """
        return DocumentUnreadableError(
            label=self._source_label, source=self.display_source, name=name, file_name=file_name, reason=reason
        )

    @contextmanager
    def _unavailable_on_storage_error(self) -> Generator[None, None, None]:
        """
        Report a failure of the folder or container itself as ``DocumentStorageUnavailableError``.

        Yields:
            None: Control while storage is used.

        Raises:
            DocumentStorageUnavailableError: If an ``OSError`` or Azure error escapes the block.
        """
        from azure.core.exceptions import AzureError

        try:
            yield
        except DocumentStorageUnavailableError:
            raise
        except (OSError, AzureError) as error:
            raise self._unavailable(error) from error

    def _unavailable(self, error: Exception) -> DocumentStorageUnavailableError:
        """
        Build the error for a folder or container that can't be used.

        Returns:
            DocumentStorageUnavailableError: The error naming the storage location and a short reason.
        """
        return DocumentStorageUnavailableError(
            label=self._source_label, source=self.display_source, reason=describe_storage_error(error)
        )

    def _save_document(self, *, name: str, content: bytes) -> None:
        """
        Persist one document, replacing any existing content.

        Raises:
            ValueError: If *name* is not a legal registry name.
            DocumentStorageUnavailableError: If the folder or container can't be written.
        """
        validate_registry_name(name)
        with self._unavailable_on_storage_error():
            if self._is_blob:
                with self._open_container_client() as client:
                    client.upload_blob(name=self._get_blob_name(name), data=content, overwrite=True)
            else:
                directory = self._local_directory(create=True)
                self._replace_file(path=directory / f"{name}{self._extension}", content=content)

    @staticmethod
    def _compute_version(content: bytes) -> str:
        """
        Create an opaque version token from stored document content.

        The token hashes the stored bytes rather than recording writes made through this
        class, so an edit made by hand or by another tool invalidates it too.

        Returns:
            str: The document-state version token.
        """
        return hashlib.sha256(content).hexdigest()

    def _conflict_error(
        self, *, name: str, expected_version: str | None, actual_version: str | None, action: str = "saved"
    ) -> DocumentConflictError:
        """
        Build the error raised when a conditional write or delete is refused.

        Subclasses override this to surface a domain-specific error type without
        reimplementing the comparison that detects the conflict.

        Returns:
            DocumentConflictError: The error describing the version mismatch.
        """
        return DocumentConflictError(
            name=name,
            expected_version=expected_version,
            actual_version=actual_version,
            label=self._source_label,
            action=action,
        )

    def _save_document_conditional(self, *, name: str, content: bytes, expected_version: str | None) -> str:
        """
        Persist one document only while storage still holds *expected_version*.

        Args:
            name (str): The document name to write.
            content (bytes): The content to store.
            expected_version (str | None): ``None`` to create a document that must not
                already exist, or the version read before the content was edited.

        Returns:
            str: The version token for the newly stored content.

        Raises:
            DocumentConflictError: If the stored version does not match *expected_version*.
            ValueError: If *name* is not a legal registry name.
            DocumentStorageUnavailableError: If the folder or container can't be written, or a local write
                could not acquire the document lock.
        """
        validate_registry_name(name)
        with self._unavailable_on_storage_error():
            if self._is_blob:
                return self._save_blob_conditional(name=name, content=content, expected_version=expected_version)
            return self._save_local_conditional(name=name, content=content, expected_version=expected_version)

    def _save_local_conditional(self, *, name: str, content: bytes, expected_version: str | None) -> str:
        """
        Write a local document while holding the lock that covers its version check.

        Returns:
            str: The version token for the newly stored content.

        Raises:
            DocumentConflictError: If the stored version does not match *expected_version*.
            DocumentUnreadableError: If something that can't be read is stored under the name.
            TimeoutError: If the document lock could not be acquired.
        """
        path = self._local_directory(create=True) / f"{name}{self._extension}"
        with self._local_document_lock(path):
            stored = self._read_local_document(path=str(path), name=name, file_name=path.name)
            actual_version = None if stored is None else self._compute_version(stored)
            if actual_version != expected_version:
                raise self._conflict_error(name=name, expected_version=expected_version, actual_version=actual_version)
            self._replace_file(path=path, content=content)
        return self._compute_version(content)

    def _save_blob_conditional(self, *, name: str, content: bytes, expected_version: str | None) -> str:
        """
        Write a blob behind a precondition the service evaluates, not an unconditional overwrite.

        A create and an update fail for different reasons, so they are guarded separately:
        on create a missing blob means a missing container rather than a lost race.

        Returns:
            str: The version token for the newly stored content.

        Raises:
            DocumentConflictError: If the stored version does not match *expected_version*.
            DocumentStorageUnavailableError: If the container is missing rather than the blob.
        """
        from azure.core import MatchConditions
        from azure.core.exceptions import ResourceExistsError, ResourceModifiedError, ResourceNotFoundError

        blob_name = self._get_blob_name(name)
        with self._open_container_client() as client:
            if expected_version is None:
                try:
                    client.upload_blob(name=blob_name, data=content, overwrite=False)
                except ResourceExistsError:
                    raise self._conflict_error(
                        name=name,
                        expected_version=None,
                        actual_version=self._read_blob_version(client=client, blob_name=blob_name),
                    ) from None
            else:
                etag = self._read_unmodified_blob_etag(
                    client=client, blob_name=blob_name, name=name, expected_version=expected_version
                )
                try:
                    client.upload_blob(
                        name=blob_name,
                        data=content,
                        overwrite=True,
                        etag=etag,
                        match_condition=MatchConditions.IfNotModified,
                    )
                except (ResourceModifiedError, ResourceNotFoundError) as error:
                    if isinstance(error, ResourceNotFoundError) and not _is_missing_blob(error):
                        raise self._unavailable(error) from error
                    raise self._conflict_error(
                        name=name,
                        expected_version=expected_version,
                        actual_version=self._read_blob_version(client=client, blob_name=blob_name),
                    ) from None
        return self._compute_version(content)

    def _read_unmodified_blob_etag(
        self, *, client: ContainerClient, blob_name: str, name: str, expected_version: str
    ) -> str:
        """
        Read the ETag of a blob that still holds *expected_version*.

        The ETag is only a race guard: the version the caller holds is compared first, so
        the public token stays the content hash on both backends.

        Returns:
            str: The ETag to send as the write precondition.

        Raises:
            DocumentConflictError: If the blob is absent or no longer holds that version.
            DocumentStorageUnavailableError: If the container is missing rather than the blob.
        """
        from azure.core.exceptions import ResourceNotFoundError

        try:
            downloader = client.download_blob(blob_name)
        except ResourceNotFoundError as error:
            if not _is_missing_blob(error):
                raise self._unavailable(error) from error
            raise self._conflict_error(name=name, expected_version=expected_version, actual_version=None) from None
        actual_version = self._compute_version(downloader.readall())
        if actual_version != expected_version:
            raise self._conflict_error(name=name, expected_version=expected_version, actual_version=actual_version)
        return downloader.properties.etag

    def _read_blob_version(self, *, client: ContainerClient, blob_name: str) -> str | None:
        """
        Read the stored version of one blob.

        Returns:
            str | None: The version token, or ``None`` if the blob does not exist.

        Raises:
            DocumentStorageUnavailableError: If the container is missing rather than the blob.
        """
        from azure.core.exceptions import ResourceNotFoundError

        try:
            return self._compute_version(client.download_blob(blob_name).readall())
        except ResourceNotFoundError as error:
            if not _is_missing_blob(error):
                raise self._unavailable(error) from error
            return None

    @contextmanager
    def _local_document_lock(self, path: Path) -> Generator[None, None, None]:
        """
        Hold an exclusive lock covering one document for the duration of the block.

        The lock is an OS advisory lock taken on a sibling file, so it excludes writers in
        other processes as well as other threads, and the kernel releases it if the holder
        exits without cleaning up. Crash recovery therefore needs no timeout heuristic: a
        lock is held only while its owner is alive. The file itself stays in place because
        it carries no state and deleting it would let two writers hold what they each
        believe is the same lock while the path pointed at different files. It does not
        carry the document extension, so listing never sees it.

        Yields:
            None: Control while the lock is held.

        Raises:
            TimeoutError: If the lock could not be acquired.
        """
        lock_path = path.with_name(f".{path.name}{self.LOCK_SUFFIX}")
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR)
        try:
            self._acquire_document_lock(descriptor=descriptor, lock_path=lock_path)
            try:
                yield
            finally:
                _release_exclusive_lock(descriptor)
        finally:
            os.close(descriptor)

    def _acquire_document_lock(self, *, descriptor: int, lock_path: Path) -> None:
        """
        Wait for the exclusive lock on an open lock file until the wait budget runs out.

        Args:
            descriptor (int): Open descriptor for the lock file.
            lock_path (Path): Path of the lock file, named in the timeout message.

        Raises:
            TimeoutError: If the lock is still held when the wait budget runs out.
        """
        deadline = time.monotonic() + self.LOCK_TIMEOUT_SECONDS
        while not _try_acquire_exclusive_lock(descriptor):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    errno.ETIMEDOUT, f"Timed out waiting for another writer to finish with '{lock_path.name}'"
                )
            time.sleep(self.LOCK_POLL_SECONDS)

    @staticmethod
    def _replace_file(*, path: Path, content: bytes) -> None:
        """
        Write *content* to *path* without destroying what is already there on failure.

        Writing in place truncates the destination before the new content lands, so an
        interrupted write would leave the stored document empty and a concurrent reader
        could observe a half-written one. Staging the content in a sibling temporary file
        and moving it over the destination keeps the previous document readable until the
        new one is complete. The temporary file does not carry the document extension, so
        a crash between the two steps cannot leave something that listing would pick up.

        Raises:
            OSError: If the document could not be written.
        """
        descriptor, temporary_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as file:
                file.write(content)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_path, path)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise

    def _delete_document(self, name: str, *, expected_version: str | None = None) -> bool:
        """
        Delete one document, reporting whether it was there to delete.

        The answer comes from the delete itself rather than a preceding existence check,
        so two callers racing to remove the same document cannot both be told they did.

        A local delete takes the same lock a conditional write holds, because a delete is
        a writer: without it, a delete landing inside a save's read-compare-replace
        sequence is reported as successful and then immediately undone by that replace.

        With *expected_version*, the delete is refused if the document changed after the
        caller read it, so a reviewed delete cannot discard an edit the caller never saw.
        A document that is already gone is reported as absent rather than as a conflict,
        because the caller's intended end state already holds.

        Args:
            name (str): The document name.
            expected_version (str | None): The version the caller read, or ``None`` to
                delete whatever is stored. Defaults to ``None``.

        Returns:
            bool: True if the document existed and was deleted, False if it was already gone.

        Raises:
            DocumentConflictError: If the stored version does not match *expected_version*.
            ValueError: If *name* is not a legal registry name.
            DocumentStorageUnavailableError: If the folder or container can't be written, or a local delete
                could not acquire the document lock.
        """
        validate_registry_name(name)
        with self._unavailable_on_storage_error():
            if self._is_blob:
                return self._delete_blob(name=name, expected_version=expected_version)
            return self._delete_local(name=name, expected_version=expected_version)

    def _delete_local(self, *, name: str, expected_version: str | None) -> bool:
        """
        Delete a local document while holding the lock that covers its version check.

        Returns:
            bool: True if the document existed and was deleted, False if it was already gone.

        Raises:
            DocumentConflictError: If the stored version does not match *expected_version*.
            DocumentUnreadableError: If a version is given and something that can't be read is stored under
                the name.
            TimeoutError: If the document lock could not be acquired.
        """
        path = self._local_directory(create=True) / f"{name}{self._extension}"
        with self._local_document_lock(path):
            if expected_version is not None:
                stored = self._read_local_document(path=str(path), name=name, file_name=path.name)
                if stored is None:
                    return False
                actual_version = self._compute_version(stored)
                if actual_version != expected_version:
                    raise self._conflict_error(
                        name=name,
                        expected_version=expected_version,
                        actual_version=actual_version,
                        action="deleted",
                    )
            try:
                path.unlink()
            except FileNotFoundError:
                return False
        return True

    def _delete_blob(self, *, name: str, expected_version: str | None) -> bool:
        """
        Delete a blob, behind an ETag precondition when the caller holds a version.

        Returns:
            bool: True if the blob existed and was deleted, False if it was already gone.

        Raises:
            DocumentConflictError: If the stored version does not match *expected_version*.
            DocumentStorageUnavailableError: If the container is missing rather than the blob.
        """
        from azure.core.exceptions import ResourceNotFoundError

        blob_name = self._get_blob_name(name)
        with self._open_container_client() as client:
            if expected_version is not None:
                return self._delete_unmodified_blob(
                    client=client, blob_name=blob_name, name=name, expected_version=expected_version
                )
            try:
                client.delete_blob(blob_name)
            except ResourceNotFoundError as error:
                if not _is_missing_blob(error):
                    raise self._unavailable(error) from error
                return False
        return True

    def _delete_unmodified_blob(
        self, *, client: ContainerClient, blob_name: str, name: str, expected_version: str
    ) -> bool:
        """
        Delete a blob only while it still holds *expected_version*.

        As with a conditional write, the version is compared first and the ETag read
        alongside it guards the delete against a write that lands in between.

        Returns:
            bool: True if the blob existed and was deleted, False if it was already gone.

        Raises:
            DocumentConflictError: If the blob no longer holds *expected_version*.
            DocumentStorageUnavailableError: If the container is missing rather than the blob.
        """
        from azure.core import MatchConditions
        from azure.core.exceptions import ResourceModifiedError, ResourceNotFoundError

        try:
            downloader = client.download_blob(blob_name)
        except ResourceNotFoundError as error:
            if not _is_missing_blob(error):
                raise self._unavailable(error) from error
            return False
        actual_version = self._compute_version(downloader.readall())
        if actual_version != expected_version:
            raise self._conflict_error(
                name=name, expected_version=expected_version, actual_version=actual_version, action="deleted"
            )
        try:
            client.delete_blob(
                blob_name, etag=downloader.properties.etag, match_condition=MatchConditions.IfNotModified
            )
        except ResourceNotFoundError as error:
            if not _is_missing_blob(error):
                raise self._unavailable(error) from error
            return False
        except ResourceModifiedError:
            actual_version = self._read_blob_version(client=client, blob_name=blob_name)
            if actual_version is None:
                return False
            raise self._conflict_error(
                name=name, expected_version=expected_version, actual_version=actual_version, action="deleted"
            ) from None
        return True

    def _local_directory(self, *, create: bool = False) -> Path:
        """
        Resolve the configured local directory.

        Returns:
            Path: The expanded directory path.
        """
        directory = Path(self._source).expanduser()
        if create:
            directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _parse_blob_source(self) -> tuple[str, str]:
        """
        Split the configured source into a container URL and blob prefix.

        Returns:
            tuple[str, str]: The container URL and decoded blob prefix.
        """
        parsed_uri = urlparse(self._source)
        container_path, _, prefix = parsed_uri.path.strip("/").partition("/")
        container_url = parsed_uri._replace(path=f"/{container_path}", fragment="").geturl()
        return container_url, unquote(prefix).strip("/")

    def _get_blob_name(self, name: str) -> str:
        """
        Build the blob name for one document.

        Returns:
            str: The prefixed blob name.
        """
        file_name = f"{name}{self._extension}"
        return f"{self._blob_prefix}/{file_name}" if self._blob_prefix else file_name

    def _is_direct_document_blob(self, *, blob_name: str, prefix: str | None) -> bool:
        """Return whether a blob is a direct child of the configured prefix with the expected extension."""
        if prefix and not blob_name.startswith(prefix):
            return False
        relative_name = blob_name.removeprefix(prefix or "")
        return "/" not in relative_name and PurePosixPath(relative_name).suffix == self._extension

    @contextmanager
    def _open_container_client(self) -> Generator[ContainerClient, None, None]:
        """
        Yield an Azure Blob container client and close its credential.

        Yields:
            ContainerClient: A client scoped to the configured container.

        Raises:
            RuntimeError: If called for a non-Blob source.
        """
        from azure.identity import DefaultAzureCredential
        from azure.storage.blob import ContainerClient

        if self._container_url is None:
            raise RuntimeError("Azure Blob container URL is not configured")

        if has_sas_signature(self._container_url):
            with ContainerClient.from_container_url(container_url=self._container_url) as client:
                yield client
            return

        with DefaultAzureCredential() as credential:
            with ContainerClient.from_container_url(
                container_url=self._container_url,
                credential=credential,
            ) as client:
                yield client
