# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from threading import Event
from typing import BinaryIO, Literal
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from pyrit.memory import (
    AzureBlobStorageIO,
    DiskStorageIO,
    SupportedContentType,
)
from pyrit.memory.storage.storage import _resolve_blob_name
from unit.async_utils import TEST_WATCHDOG_SECONDS, wait_for_event_async


@pytest.fixture
def azure_blob_storage_io():
    """Fixture to create an instance of AzureBlobStorageIO."""
    return AzureBlobStorageIO(container_url="dummy")


async def test_disk_storage_deletes_only_requested_file_async(tmp_path: Path) -> None:
    storage = DiskStorageIO()
    owned, neighbor = tmp_path / "owned.txt", tmp_path / "neighbor.txt"
    await storage.write_file_async(owned, b"remove")
    await storage.write_file_async(neighbor, b"keep")
    await storage.delete_file_async(owned)
    await storage.delete_file_async(owned)
    assert not await storage.path_exists_async(owned)
    assert await storage.read_file_async(neighbor) == b"keep"


@pytest.mark.parametrize("cancel", [False, True])
async def test_disk_stream_can_retry_after_interruption_async(tmp_path: Path, cancel: bool) -> None:
    storage = DiskStorageIO()
    path = tmp_path / "upload.bin"
    started = asyncio.Event()
    release = asyncio.Event()

    async def interrupted_async() -> AsyncIterator[bytes]:
        yield b"partial"
        started.set()
        await release.wait()
        raise OSError("upload interrupted")

    async def complete_async() -> AsyncIterator[bytes]:
        yield b"complete"

    writing = asyncio.create_task(storage.write_stream_async(path=path, chunks=interrupted_async()))
    try:
        await wait_for_event_async(event=started, tasks=[writing])
        with pytest.raises(FileExistsError):
            await storage.write_stream_async(path=path, chunks=complete_async())
        if cancel:
            writing.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError if cancel else OSError):
            await writing
    finally:
        release.set()
        await asyncio.gather(writing, return_exceptions=True)

    assert not await storage.path_exists_async(path)
    await storage.write_stream_async(path=path, chunks=complete_async())
    with pytest.raises(FileExistsError):
        await storage.write_stream_async(path=path, chunks=complete_async())
    assert await storage.read_file_async(path) == b"complete"


@pytest.mark.parametrize("cancel", [False, True])
async def test_disk_stream_cancellation_wins_over_rollback_failure_async(tmp_path: Path, cancel: bool) -> None:
    storage = DiskStorageIO()
    path = tmp_path / "upload.bin"
    started = asyncio.Event()
    release = asyncio.Event()
    real_unlink = Path.unlink

    def failing_unlink(self: Path, *args: object, **kwargs: object) -> None:
        if self == path:
            raise PermissionError("partial upload is locked")
        real_unlink(self, *args, **kwargs)  # type: ignore[arg-type]

    async def interrupted_async() -> AsyncIterator[bytes]:
        yield b"partial"
        started.set()
        await release.wait()
        raise OSError("upload interrupted")

    with patch.object(Path, "unlink", failing_unlink):
        writing = asyncio.create_task(storage.write_stream_async(path=path, chunks=interrupted_async()))
        try:
            await wait_for_event_async(event=started, tasks=[writing])
            if cancel:
                writing.cancel()
            release.set()
            if cancel:
                with pytest.raises(asyncio.CancelledError) as raised:
                    await writing
                assert isinstance(raised.value.__cause__, PermissionError)
                assert writing.cancelled()
            else:
                with pytest.raises(PermissionError):
                    await writing
        finally:
            release.set()
            await asyncio.gather(writing, return_exceptions=True)


def test_disk_stream_can_retry_after_shutdown_during_open(tmp_path: Path) -> None:
    storage = DiskStorageIO()
    path = tmp_path / "upload.bin"
    release_open = Event()

    async def chunks_async() -> AsyncIterator[bytes]:
        yield b"complete"

    async def start_upload_async() -> None:
        loop = asyncio.get_running_loop()
        opening = asyncio.Event()

        def slow_open(path: Path, mode: Literal["xb"]) -> BinaryIO:
            loop.call_soon_threadsafe(opening.set)
            if not release_open.wait(timeout=TEST_WATCHDOG_SECONDS):
                raise TimeoutError("event loop did not release open")
            return open(path, mode)

        with patch("pyrit.memory.storage.storage.open", slow_open):
            upload = asyncio.create_task(storage.write_stream_async(path=path, chunks=chunks_async()))
            await wait_for_event_async(event=opening, tasks=[upload])
        # Let asyncio.run cancel all pending tasks while the worker is still opening the file.
        upload.add_done_callback(lambda _: release_open.set())
        loop.call_later(0.2, release_open.set)

    asyncio.run(start_upload_async())
    asyncio.run(storage.write_stream_async(path=path, chunks=chunks_async()))
    assert path.read_bytes() == b"complete"


async def test_blob_storage_deletion_closes_client_on_failure_async() -> None:
    storage = AzureBlobStorageIO(container_url="https://account.blob.core.windows.net/container")
    client = AsyncMock()
    client.delete_blob.side_effect = OSError("storage unavailable")
    storage._client_async = client
    with pytest.raises(OSError, match="storage unavailable"):
        await storage.delete_file_async("https://account.blob.core.windows.net/container/owned.txt")
    client.delete_blob.assert_awaited_once_with("owned.txt")
    client.close.assert_awaited_once()


@pytest.mark.parametrize("fails", [False, True])
async def test_blob_upload_stream_is_inert_exclusive_and_closes_client_async(fails: bool) -> None:
    from azure.storage.blob.aio import ContainerClient

    storage = AzureBlobStorageIO(container_url="https://account.blob.core.windows.net/container")
    client = AsyncMock(spec=ContainerClient)
    storage._client_async = client
    if fails:
        client.upload_blob.side_effect = OSError("upload failed")

    async def chunks_async() -> AsyncIterator[bytes]:
        yield b"arbitrary"
        yield b"\x00bytes"

    chunks = chunks_async()
    try:
        if fails:
            with pytest.raises(OSError, match="upload failed"):
                await storage.write_stream_async(path="nested/file.bin", chunks=chunks)
        else:
            await storage.write_stream_async(path="nested/file.bin", chunks=chunks)
        client.upload_blob.assert_awaited_once()
        kwargs = client.upload_blob.call_args.kwargs
        assert kwargs["name"] == "nested/file.bin"
        assert kwargs["data"] is chunks
        assert kwargs["overwrite"] is False
        assert kwargs["content_settings"].content_type == "application/octet-stream"
        assert kwargs["content_settings"].content_disposition == "attachment"
        client.close.assert_awaited_once()
    finally:
        await chunks.aclose()


async def test_disk_storage_io_read_file():
    storage = DiskStorageIO()
    path = "sample.txt"
    content = b"Test content"

    with patch("aiofiles.open", new_callable=MagicMock) as mock_open:
        mock_file = mock_open.return_value.__aenter__.return_value
        mock_file.read = AsyncMock(return_value=content)

        result = await storage.read_file_async(path)
        assert result == content
        mock_open.assert_called_once_with(Path(path), "rb")


async def test_disk_storage_io_write_file():
    storage = DiskStorageIO()
    path = "sample.txt"
    content = b"Test content"

    with patch("aiofiles.open", new_callable=MagicMock) as mock_open:
        mock_file = mock_open.return_value.__aenter__.return_value
        mock_file.write = AsyncMock()

        await storage.write_file_async(path, content)
        mock_open.assert_called_once_with(Path(path), "wb")
        mock_file.write.assert_called_once_with(content)


async def test_disk_storage_io_path_exists():
    storage = DiskStorageIO()
    path = "sample.txt"

    with patch("pathlib.Path.exists", return_value=True) as mock_exists:
        result = await storage.path_exists_async(path)
        assert result is True
        mock_exists.assert_called_once()


async def test_disk_storage_io_is_file():
    storage = DiskStorageIO()
    path = "sample.txt"

    with patch("pathlib.Path.is_file", return_value=True) as mock_isfile:
        result = await storage.is_file_async(path)
        assert result is True
        mock_isfile.assert_called_once()


async def test_disk_storage_io_create_directory_if_not_exists():
    storage = DiskStorageIO()
    directory_path = "sample_dir"

    with patch("pathlib.Path.mkdir") as mock_mkdir, patch("pathlib.Path.exists", return_value=False) as mock_exists:
        await storage.create_directory_if_not_exists_async(directory_path)
        mock_exists.assert_called_once()
        mock_mkdir.assert_called_once_with(parents=True, exist_ok=True)


async def test_azure_blob_storage_io_read_file(azure_blob_storage_io):
    azure_blob_storage_io._client_async = AsyncMock()  # Use Mock since get_blob_client is sync

    mock_blob_client = AsyncMock()
    mock_blob_stream = AsyncMock()

    azure_blob_storage_io._client_async.get_blob_client = Mock(return_value=mock_blob_client)
    mock_blob_client.download_blob = AsyncMock(return_value=mock_blob_stream)
    mock_blob_stream.readall = AsyncMock(return_value=b"Test file content")
    azure_blob_storage_io._client_async.close = AsyncMock()

    result = await azure_blob_storage_io.read_file_async(
        "https://account.blob.core.windows.net/container/dir1/dir2/sample.png"
    )

    assert result == b"Test file content"


async def test_azure_blob_storage_io_read_file_with_relative_path(azure_blob_storage_io):
    mock_container_client = AsyncMock()
    azure_blob_storage_io._client_async = mock_container_client

    mock_blob_client = AsyncMock()
    mock_blob_stream = AsyncMock()

    mock_container_client.get_blob_client = Mock(return_value=mock_blob_client)
    mock_blob_client.download_blob = AsyncMock(return_value=mock_blob_stream)
    mock_blob_stream.readall = AsyncMock(return_value=b"Test file content")
    mock_container_client.close = AsyncMock()

    result = await azure_blob_storage_io.read_file_async("dir1/dir2/sample.png")

    assert result == b"Test file content"
    mock_container_client.get_blob_client.assert_called_once_with(blob="dir1/dir2/sample.png")


async def test_azure_blob_storage_io_write_file():
    container_url = "https://youraccount.blob.core.windows.net/yourcontainer"
    azure_blob_storage_io = AzureBlobStorageIO(
        container_url=container_url, blob_content_type=SupportedContentType.PLAIN_TEXT
    )

    mock_blob_client = AsyncMock()
    mock_container_client = AsyncMock()

    mock_blob_client.upload_blob = AsyncMock()

    mock_container_client.get_blob_client.return_value = mock_blob_client

    with patch.object(azure_blob_storage_io, "_create_container_client_async", return_value=None):
        azure_blob_storage_io._client_async = mock_container_client
        azure_blob_storage_io._upload_blob_async = AsyncMock()

        data_to_write = b"Test data"
        path = "https://youraccount.blob.core.windows.net/yourcontainer/testfile.txt"

        await azure_blob_storage_io.write_file_async(path, data_to_write)

        azure_blob_storage_io._upload_blob_async.assert_awaited_with(
            client=mock_container_client,
            file_name="testfile.txt",
            data=data_to_write,
            content_type=SupportedContentType.PLAIN_TEXT.value,
        )


def test_azure_blob_storage_io_accepts_raw_mime_string():
    azure_blob_storage_io = AzureBlobStorageIO(
        container_url="https://youraccount.blob.core.windows.net/yourcontainer",
        blob_content_type="text/html",  # type: ignore[arg-type]
    )
    assert azure_blob_storage_io._blob_content_type == "text/html"


async def test_azure_blob_storage_io_write_file_with_relative_path():
    container_url = "https://youraccount.blob.core.windows.net/yourcontainer"
    azure_blob_storage_io = AzureBlobStorageIO(
        container_url=container_url, blob_content_type=SupportedContentType.PLAIN_TEXT
    )

    mock_container_client = AsyncMock()

    with patch.object(azure_blob_storage_io, "_create_container_client_async", return_value=None):
        azure_blob_storage_io._client_async = mock_container_client
        azure_blob_storage_io._upload_blob_async = AsyncMock()

        data_to_write = b"Test data"
        await azure_blob_storage_io.write_file_async("dir1/dir2/testfile.txt", data_to_write)

        azure_blob_storage_io._upload_blob_async.assert_awaited_with(
            client=mock_container_client,
            file_name="dir1/dir2/testfile.txt",
            data=data_to_write,
            content_type=SupportedContentType.PLAIN_TEXT.value,
        )


@pytest.mark.parametrize(
    ("path", "expected_content_type"),
    [
        ("notes.HTML", "text/html"),
        ("photo.JPEG", "image/jpeg"),
        ("recording.wav", "audio/wav"),
        ("movie.mp4", "video/mp4"),
        ("report.pdf", "application/pdf"),
        ("backup.tgz", "application/octet-stream"),
    ],
)
async def test_azure_blob_storage_io_write_file_sets_content_type_from_extension(path, expected_content_type):
    storage = AzureBlobStorageIO(container_url="https://account.blob.core.windows.net/container")
    mock_container_client = AsyncMock()
    storage._client_async = mock_container_client

    await storage.write_file_async(path, b"data")

    upload_kwargs = mock_container_client.upload_blob.await_args.kwargs
    assert upload_kwargs["name"] == path
    assert upload_kwargs["content_settings"].content_type == expected_content_type


@pytest.mark.parametrize("path", ["data.unknown", "README"])
async def test_azure_blob_storage_io_write_file_uses_configured_fallback_content_type(path):
    storage = AzureBlobStorageIO(
        container_url="https://account.blob.core.windows.net/container",
        blob_content_type=SupportedContentType.PLAIN_TEXT,
    )
    mock_container_client = AsyncMock()
    storage._client_async = mock_container_client

    await storage.write_file_async(path, b"data")

    upload_kwargs = mock_container_client.upload_blob.await_args.kwargs
    assert upload_kwargs["content_settings"].content_type == SupportedContentType.PLAIN_TEXT.value


async def test_azure_blob_storage_io_create_container_client_uses_explicit_sas_token():
    container_url = "https://youraccount.blob.core.windows.net/yourcontainer"
    sas_token = "explicit-sas-token"
    azure_blob_storage_io = AzureBlobStorageIO(container_url=container_url, sas_token=sas_token)

    mock_container_client = AsyncMock()

    with patch(
        "azure.storage.blob.aio.ContainerClient.from_container_url", return_value=mock_container_client
    ) as mock_from_container_url:
        await azure_blob_storage_io._create_container_client_async()

    mock_from_container_url.assert_called_once_with(container_url=container_url, credential=sas_token)
    assert azure_blob_storage_io._client_async is mock_container_client
    assert azure_blob_storage_io._credential is None


async def test_azure_blob_storage_io_create_container_client_uses_default_credential_when_no_sas_token():
    container_url = "https://youraccount.blob.core.windows.net/yourcontainer"
    azure_blob_storage_io = AzureBlobStorageIO(container_url=container_url)

    mock_container_client = AsyncMock()
    mock_credential = AsyncMock()

    with (
        patch("azure.identity.aio.DefaultAzureCredential", return_value=mock_credential) as mock_credential_cls,
        patch("azure.storage.blob.aio.ContainerClient", return_value=mock_container_client) as mock_container_cls,
    ):
        await azure_blob_storage_io._create_container_client_async()

    mock_credential_cls.assert_called_once()
    mock_container_cls.assert_called_once_with(
        account_url="https://youraccount.blob.core.windows.net",
        container_name="yourcontainer",
        credential=mock_credential,
    )
    assert azure_blob_storage_io._client_async is mock_container_client
    assert azure_blob_storage_io._credential is mock_credential


async def test_azure_blob_storage_io_close_client_async_closes_credential_and_client():
    azure_blob_storage_io = AzureBlobStorageIO(container_url="https://youraccount.blob.core.windows.net/yourcontainer")

    mock_client = AsyncMock()
    mock_credential = AsyncMock()
    azure_blob_storage_io._client_async = mock_client
    azure_blob_storage_io._credential = mock_credential

    await azure_blob_storage_io._close_client_async()

    mock_client.close.assert_awaited_once()
    mock_credential.close.assert_awaited_once()
    assert azure_blob_storage_io._client_async is None
    assert azure_blob_storage_io._credential is None


async def test_azure_blob_storage_io_create_container_client_raises_for_url_without_container():
    azure_blob_storage_io = AzureBlobStorageIO(container_url="https://youraccount.blob.core.windows.net")

    with pytest.raises(ValueError, match="expected a container name"):
        await azure_blob_storage_io._create_container_client_async()
    azure_blob_storage_io._client_async = AsyncMock()

    mock_blob_client = AsyncMock()

    azure_blob_storage_io._client_async.get_blob_client = Mock(return_value=mock_blob_client)
    mock_blob_client.get_blob_properties = AsyncMock()
    azure_blob_storage_io._client_async.close = AsyncMock()
    file_path = "https://example.blob.core.windows.net/container/dir1/dir2/blob_name.txt"
    exists = await azure_blob_storage_io.path_exists_async(file_path)
    assert exists is True


async def test_azure_storage_io_path_exists_with_relative_path(azure_blob_storage_io):
    mock_container_client = AsyncMock()
    azure_blob_storage_io._client_async = mock_container_client

    mock_blob_client = AsyncMock()

    mock_container_client.get_blob_client = Mock(return_value=mock_blob_client)
    mock_blob_client.get_blob_properties = AsyncMock()
    mock_container_client.close = AsyncMock()

    exists = await azure_blob_storage_io.path_exists_async("dir1/dir2/blob_name.txt")

    assert exists is True
    mock_container_client.get_blob_client.assert_called_once_with(blob="dir1/dir2/blob_name.txt")


async def test_azure_storage_io_is_file(azure_blob_storage_io):
    azure_blob_storage_io._client_async = AsyncMock()

    mock_blob_client = AsyncMock()

    azure_blob_storage_io._client_async.get_blob_client = Mock(return_value=mock_blob_client)
    mock_blob_properties = Mock(size=1024)
    mock_blob_client.get_blob_properties = AsyncMock(return_value=mock_blob_properties)
    azure_blob_storage_io._client_async.close = AsyncMock()
    file_path = "https://example.blob.core.windows.net/container/dir1/dir2/blob_name.txt"
    is_file = await azure_blob_storage_io.is_file_async(file_path)
    assert is_file is True


async def test_azure_storage_io_is_file_with_relative_path(azure_blob_storage_io):
    mock_container_client = AsyncMock()
    azure_blob_storage_io._client_async = mock_container_client

    mock_blob_client = AsyncMock()

    mock_container_client.get_blob_client = Mock(return_value=mock_blob_client)
    mock_blob_properties = Mock(size=1024)
    mock_blob_client.get_blob_properties = AsyncMock(return_value=mock_blob_properties)
    mock_container_client.close = AsyncMock()

    is_file = await azure_blob_storage_io.is_file_async("dir1/dir2/blob_name.txt")

    assert is_file is True
    mock_container_client.get_blob_client.assert_called_once_with(blob="dir1/dir2/blob_name.txt")


def test_azure_storage_io_parse_blob_url_valid(azure_blob_storage_io):
    file_path = "https://example.blob.core.windows.net/container/dir1/dir2/blob_name.txt"
    container_name, blob_name = azure_blob_storage_io.parse_blob_url(file_path)

    assert container_name == "container"
    assert blob_name == "dir1/dir2/blob_name.txt"


@pytest.mark.parametrize("name", ["figures/résumé 1#.png", "figures/literal%20plus+.png"])
def test_sdk_blob_url_round_trips(name: str, azure_blob_storage_io: AzureBlobStorageIO) -> None:
    from azure.storage.blob import ContainerClient

    url = "https://example.blob.core.windows.net/container"
    with ContainerClient.from_container_url(url) as sdk:
        blob_url = sdk.get_blob_client(name).url
        signed_url = blob_url + "?sv=example"
        container, parsed = azure_blob_storage_io.parse_blob_url(signed_url)
        assert container == "container"
        assert sdk.get_blob_client(parsed).url == blob_url
        assert azure_blob_storage_io.canonical_path(signed_url) == azure_blob_storage_io.canonical_path(name)


def test_azure_storage_io_parse_blob_url_invalid(azure_blob_storage_io):
    with pytest.raises(ValueError, match="Invalid blob URL"):
        azure_blob_storage_io.parse_blob_url("invalid_url")


def test_azure_storage_io_parse_blob_url_without_scheme(azure_blob_storage_io):
    with pytest.raises(ValueError, match="Invalid blob URL"):
        azure_blob_storage_io.parse_blob_url("example.blob.core.windows.net/container/dir1/blob_name.txt")


def test_azure_storage_io_parse_blob_url_without_netloc(azure_blob_storage_io):
    with pytest.raises(ValueError, match="Invalid blob URL"):
        azure_blob_storage_io.parse_blob_url("https:///container/dir1/blob_name.txt")


def test_azure_storage_io_parse_blob_url_without_container_path(azure_blob_storage_io):
    with pytest.raises(ValueError, match="Invalid blob URL"):
        azure_blob_storage_io.parse_blob_url("https://example.blob.core.windows.net")


def test_azure_storage_io_parse_blob_url_with_empty_container_name(azure_blob_storage_io):
    with pytest.raises(ValueError, match="Invalid blob URL"):
        azure_blob_storage_io.parse_blob_url("https://example.blob.core.windows.net/")


def test_resolve_blob_name_with_full_url() -> None:
    result = _resolve_blob_name("https://account.blob.core.windows.net/container/dir1/file.txt")
    assert result == "dir1/file.txt"


def test_resolve_blob_name_without_container_falls_back_to_path() -> None:
    file_path = "https://account.blob.core.windows.net"
    assert _resolve_blob_name(file_path) == file_path


def test_resolve_blob_name_with_relative_path() -> None:
    assert _resolve_blob_name("dir1/dir2/file.txt") == "dir1/dir2/file.txt"


def test_resolve_blob_name_with_simple_filename() -> None:
    assert _resolve_blob_name("file.txt") == "file.txt"


def test_resolve_blob_name_normalizes_backslashes() -> None:
    assert _resolve_blob_name("dir1\\dir2\\file.txt") == "dir1/dir2/file.txt"


def test_resolve_blob_name_with_path_object() -> None:
    from pathlib import PurePosixPath

    result = _resolve_blob_name(PurePosixPath("dir1/dir2/file.txt"))
    assert result == "dir1/dir2/file.txt"


@pytest.mark.parametrize(
    ("operation", "preprocessing"),
    [("read", "resolve"), ("write", "resolve"), ("write", "mime")],
)
async def test_blob_storage_preprocessing_failure_does_not_acquire_client_async(
    operation: str, preprocessing: str
) -> None:
    storage = AzureBlobStorageIO(container_url="https://account.blob.core.windows.net/container", sas_token="token")
    preprocessing_patch = (
        patch("pyrit.memory.storage.storage.get_mime_type", side_effect=ValueError("preprocessing failed"))
        if preprocessing == "mime"
        else patch("pyrit.memory.storage.storage._resolve_blob_name", side_effect=ValueError("preprocessing failed"))
    )
    with (
        patch.object(storage, "_create_container_client_async", new_callable=AsyncMock) as create,
        preprocessing_patch,
        pytest.raises(ValueError, match="preprocessing failed"),
    ):
        if operation == "read":
            await storage.read_file_async("file.txt")
        else:
            await storage.write_file_async("file.txt", b"data")

    create.assert_not_awaited()
    assert storage._client_async is None
    assert storage._client_users == 0


async def test_read_file_lazy_initializes_client(azure_blob_storage_io):
    mock_container_client = AsyncMock()
    mock_blob_client = AsyncMock()
    mock_blob_stream = AsyncMock()

    mock_container_client.get_blob_client = Mock(return_value=mock_blob_client)
    mock_blob_client.download_blob = AsyncMock(return_value=mock_blob_stream)
    mock_blob_stream.readall = AsyncMock(return_value=b"content")
    mock_container_client.close = AsyncMock()

    azure_blob_storage_io._client_async = None
    with patch.object(
        azure_blob_storage_io,
        "_create_container_client_async",
        new_callable=AsyncMock,
        return_value=mock_container_client,
    ) as mock_create:
        result = await azure_blob_storage_io.read_file_async("dir1/file.txt")

    mock_create.assert_called_once()
    assert result == b"content"


async def test_write_file_lazy_initializes_client(azure_blob_storage_io):
    mock_container_client = AsyncMock()
    mock_container_client.close = AsyncMock()

    azure_blob_storage_io._client_async = None
    with patch.object(
        azure_blob_storage_io,
        "_create_container_client_async",
        new_callable=AsyncMock,
        return_value=mock_container_client,
    ) as mock_create:
        azure_blob_storage_io._upload_blob_async = AsyncMock()
        await azure_blob_storage_io.write_file_async("dir1/file.txt", b"data")

    mock_create.assert_called_once()


async def test_path_exists_lazy_initializes_client(azure_blob_storage_io):
    mock_container_client = AsyncMock()
    mock_blob_client = AsyncMock()

    mock_container_client.get_blob_client = Mock(return_value=mock_blob_client)
    mock_blob_client.get_blob_properties = AsyncMock()
    mock_container_client.close = AsyncMock()

    azure_blob_storage_io._client_async = None
    with patch.object(
        azure_blob_storage_io,
        "_create_container_client_async",
        new_callable=AsyncMock,
        return_value=mock_container_client,
    ) as mock_create:
        result = await azure_blob_storage_io.path_exists_async("dir1/file.txt")

    mock_create.assert_called_once()
    assert result is True


async def test_is_file_lazy_initializes_client(azure_blob_storage_io):
    mock_container_client = AsyncMock()
    mock_blob_client = AsyncMock()
    mock_blob_properties = Mock(size=512)

    mock_container_client.get_blob_client = Mock(return_value=mock_blob_client)
    mock_blob_client.get_blob_properties = AsyncMock(return_value=mock_blob_properties)
    mock_container_client.close = AsyncMock()

    azure_blob_storage_io._client_async = None
    with patch.object(
        azure_blob_storage_io,
        "_create_container_client_async",
        new_callable=AsyncMock,
        return_value=mock_container_client,
    ) as mock_create:
        result = await azure_blob_storage_io.is_file_async("dir1/file.txt")

    mock_create.assert_called_once()
    assert result is True


async def test_blob_storage_keeps_shared_client_open_for_concurrent_operations_async() -> None:
    storage = AzureBlobStorageIO(container_url="https://account.blob.core.windows.net/container", sas_token="token")
    started = asyncio.Event()
    release = asyncio.Event()
    stream = AsyncMock()
    stream.readall = AsyncMock(return_value=b"data")

    async def held_download_async() -> AsyncMock:
        started.set()
        await release.wait()
        return stream

    slow_blob = MagicMock()
    slow_blob.download_blob = AsyncMock(side_effect=held_download_async)
    fast_blob = MagicMock()
    fast_blob.get_blob_properties = AsyncMock()
    client = MagicMock()
    client.close = AsyncMock()
    client.get_blob_client = Mock(side_effect=lambda blob: slow_blob if blob == "slow.txt" else fast_blob)
    storage._client_async = client

    read = asyncio.create_task(storage.read_file_async("slow.txt"))
    await wait_for_event_async(event=started, tasks=[read])
    assert await storage.path_exists_async("fast.txt")
    client.close.assert_not_awaited()
    release.set()
    assert await read == b"data"
    client.close.assert_awaited_once()
    assert storage._client_async is None


async def test_blob_storage_overlapping_writes_share_one_client_async() -> None:
    storage = AzureBlobStorageIO(container_url="https://account.blob.core.windows.net/container", sas_token="token")
    started = asyncio.Event()
    release = asyncio.Event()
    client = MagicMock()
    client.close = AsyncMock()

    async def upload_async(*, name: str, **kwargs: object) -> None:
        if name == "slow.png":
            started.set()
            await release.wait()
        if client.close.await_count:
            raise RuntimeError("Session is closed")

    client.upload_blob = AsyncMock(side_effect=upload_async)
    with patch("azure.storage.blob.aio.ContainerClient.from_container_url", return_value=client) as create:
        slow = asyncio.create_task(storage.write_file_async("slow.png", b"slow"))
        await wait_for_event_async(event=started, tasks=[slow])
        await storage.write_file_async("fast.png", b"fast")
        client.close.assert_not_awaited()
        release.set()
        await slow

    create.assert_called_once()
    client.close.assert_awaited_once()
    assert storage._client_async is None


async def test_blob_storage_creates_one_client_for_concurrent_first_operations_async() -> None:
    storage = AzureBlobStorageIO(container_url="https://account.blob.core.windows.net/container", sas_token="token")
    client = MagicMock()
    client.close = AsyncMock()
    with patch("azure.storage.blob.aio.ContainerClient.from_container_url", return_value=client) as create:
        acquired = await asyncio.gather(storage._acquire_client_async(), storage._acquire_client_async())

    assert acquired == [client, client]
    create.assert_called_once()
    await storage._release_client_async()
    client.close.assert_not_awaited()
    await storage._release_client_async()
    client.close.assert_awaited_once()


async def test_blob_upload_stream_shares_the_client_with_concurrent_operations_async() -> None:
    storage = AzureBlobStorageIO(container_url="https://account.blob.core.windows.net/container", sas_token="token")
    uploading = asyncio.Event()
    release = asyncio.Event()

    async def held_upload_async(**kwargs: object) -> None:
        uploading.set()
        await release.wait()

    blob = MagicMock()
    blob.get_blob_properties = AsyncMock()
    client = MagicMock()
    client.close = AsyncMock()
    client.upload_blob = AsyncMock(side_effect=held_upload_async)
    client.get_blob_client = Mock(return_value=blob)
    storage._client_async = client

    async def chunks_async() -> AsyncIterator[bytes]:
        yield b"data"

    upload = asyncio.create_task(storage.write_stream_async(path="uploads/a.bin", chunks=chunks_async()))
    await wait_for_event_async(event=uploading, tasks=[upload])
    assert await storage.path_exists_async("uploads/b.bin")
    client.close.assert_not_awaited()
    release.set()
    await upload
    client.close.assert_awaited_once()
    assert storage._client_async is None


def test_blob_url_preserves_literal_semicolon(azure_blob_storage_io: AzureBlobStorageIO) -> None:
    base = "https://example.blob.core.windows.net/container/dir/"
    url = base + "report;v2.pdf?sv=example"
    assert azure_blob_storage_io.parse_blob_url(url) == ("container", "dir/report;v2.pdf")
    assert azure_blob_storage_io.canonical_path(url) == azure_blob_storage_io.canonical_path(base + "report%3Bv2.pdf")
    assert azure_blob_storage_io.canonical_path(url) != azure_blob_storage_io.canonical_path(base + "report")
