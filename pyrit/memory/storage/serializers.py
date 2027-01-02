# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import abc
import asyncio
import base64
import hashlib
import re
import tempfile
import uuid
import wave
from mimetypes import guess_type
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args
from urllib.parse import quote, urlparse

import aiofiles

from pyrit.common.path import DB_DATA_PATH
from pyrit.memory.storage.storage import DiskStorageIO, StorageIO

if TYPE_CHECKING:
    from collections.abc import AsyncIterable

    from pyrit.memory import MemoryInterface
    from pyrit.models import MessagePiece, PromptDataType, Seed

# Define allowed categories for validation
AllowedCategories = Literal["seed-prompt-entries", "prompt-memory-entries", "scorable-content-entries"]


def _write_wav_sync(
    path: str,
    *,
    num_channels: int,
    sample_width: int,
    sample_rate: int,
    data: bytes,
) -> None:
    """Write PCM audio bytes to a WAV file synchronously."""
    with wave.open(path, "wb") as wav_file:
        wav_file.setnchannels(num_channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(data)


def _validate_category(category: object) -> None:
    """
    Reject missing storage categories before selecting a serializer.

    Raises:
        ValueError: If the category is missing.
    """
    if not category:
        raise ValueError(
            f"The 'category' argument is mandatory and must be one of the following: {get_args(AllowedCategories)}."
        )


def _resolve_local_path(path: Path) -> Path:
    """
    Resolve a local path for containment checks.

    Returns:
        Path: The resolved path without the Windows extended-length prefix.
    """
    resolved = path.resolve()
    # Concurrent directory creation can leave the extended prefix on only one of the two paths.
    if not resolved.drive.startswith("\\\\?\\"):
        return resolved
    name = str(resolved).removeprefix("\\\\?\\")
    return Path("\\\\" + name.removeprefix("UNC\\") if name.startswith("UNC\\") else name)


def _validate_file_name(*, file_name: str | None, extension: str) -> None:
    """
    Require a single portable filename, regardless of the host or storage backend.

    Raises:
        ValueError: If the name or extension is not a safe file component.
    """
    for part in (file_name, extension):
        if part is not None and (not part or part.endswith((" ", ".")) or re.search(r'[<>:"/\\|?*\x00-\x1f]', part)):
            raise ValueError("Expected a single file name and extension without path or reserved characters.")

    # Windows device names are reserved even when followed by an extension.
    if file_name and re.fullmatch(
        r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]", file_name.partition(".")[0].rstrip().upper()
    ):
        raise ValueError("A reserved device name cannot be used as a file name.")


def data_serializer_factory(
    *,
    data_type: PromptDataType,
    value: str | None = None,
    extension: str | None = None,
    category: AllowedCategories,
) -> DataTypeSerializer:
    """
    Create a DataTypeSerializer instance.

    Args:
        data_type (str): The type of the data (e.g., 'text', 'image_path', 'audio_path').
        value (str): The data value to be serialized.
        extension (str | None): The file extension, if applicable.
        category (AllowedCategories): The category or context for the data (e.g., 'seed-prompt-entries').

    Returns:
        DataTypeSerializer: An instance of the appropriate serializer.

    Raises:
        ValueError: If the category is not provided or invalid.

    """
    _validate_category(category)
    if value is not None:
        if data_type in ["text", "reasoning", "function_call", "tool_call", "function_call_output"]:
            return TextDataTypeSerializer(prompt_text=value, data_type=data_type)
        if data_type == "image_path":
            return ImagePathDataTypeSerializer(category=category, prompt_text=value, extension=extension)
        if data_type == "audio_path":
            return AudioPathDataTypeSerializer(category=category, prompt_text=value, extension=extension)
        if data_type == "video_path":
            return VideoPathDataTypeSerializer(category=category, prompt_text=value, extension=extension)
        if data_type == "binary_path":
            return BinaryPathDataTypeSerializer(category=category, prompt_text=value, extension=extension)
        if data_type == "error":
            return ErrorDataTypeSerializer(prompt_text=value)
        if data_type == "url":
            return URLDataTypeSerializer(category=category, prompt_text=value, extension=extension)
        raise ValueError(f"Data type {data_type} not supported")
    if data_type == "image_path":
        return ImagePathDataTypeSerializer(category=category, extension=extension)
    if data_type == "audio_path":
        return AudioPathDataTypeSerializer(category=category, extension=extension)
    if data_type == "video_path":
        return VideoPathDataTypeSerializer(category=category, extension=extension)
    if data_type == "binary_path":
        return BinaryPathDataTypeSerializer(category=category, extension=extension)
    if data_type == "error":
        return ErrorDataTypeSerializer(prompt_text="")
    raise ValueError(f"Data type {data_type} without prompt text not supported")


class DataTypeSerializer(abc.ABC):
    """
    Abstract base class for data type normalizers.

    Responsible for reading and saving multi-modal data types to local disk or Azure Storage Account.
    """

    data_type: PromptDataType
    value: str
    category: str
    data_sub_directory: str
    file_extension: str

    _file_path: Path | str | None = None

    @property
    def _memory(self) -> MemoryInterface:
        from pyrit.memory import CentralMemory

        return CentralMemory.get_memory_instance()

    def _get_storage_io(self) -> StorageIO:
        """
        Retrieve the input datasets storage handle.

        Returns:
        StorageIO: An instance of DiskStorageIO or AzureBlobStorageIO based on the storage configuration.

        Raises:
            ValueError: If the Azure Storage URL is detected but the datasets storage handle is not set.
            RuntimeError: If results_storage_io is not configured but Azure storage URL was detected.

        """
        if self._is_azure_storage_url(self.value):
            # Scenarios where a user utilizes an in-memory DuckDB but also needs to interact
            # with an Azure Storage Account, ex., XPIAWorkflow.
            if self._memory.results_storage_io is None:
                raise RuntimeError("results_storage_io is not configured but Azure storage URL was detected")
            return self._memory.results_storage_io
        return DiskStorageIO()

    @abc.abstractmethod
    def data_on_disk(self) -> bool:
        """
        Indicate whether the data is stored on disk.

        Returns:
            bool: True when data is persisted on disk.

        """

    async def save_data_async(self, data: bytes, output_filename: str | None = None) -> None:
        """
        Save data to storage.

        Arguments:
            data: bytes: The data to be saved.
            output_filename (optional, str): filename to store data as. Defaults to UUID if not provided

        Raises:
            RuntimeError: If storage IO is not initialized.
        """
        file_path = await self.get_data_filename_async(file_name=output_filename)
        if self._memory.results_storage_io is None:
            raise RuntimeError("Storage IO not initialized")
        await self._memory.results_storage_io.write_file_async(file_path, data)
        self.value = str(file_path)

    async def save_stream_async(self, chunks: AsyncIterable[bytes]) -> None:
        """
        Persist a bounded multipart stream through the configured storage backend.

        Raises:
            RuntimeError: If results storage is not initialized.
        """
        file_path = await self.get_data_filename_async()
        if self._memory.results_storage_io is None:
            raise RuntimeError("Storage IO not initialized")
        await self._memory.results_storage_io.write_stream_async(path=file_path, chunks=chunks)
        self.value = str(file_path)

    async def save_b64_image_async(self, data: str | bytes, output_filename: str | None = None) -> None:
        """
        Save a base64-encoded image to storage.

        Arguments:
            data: string or bytes with base64 data
            output_filename (optional, str): filename to store image as. Defaults to UUID if not provided

        Raises:
            RuntimeError: If storage IO is not initialized.
        """
        file_path = await self.get_data_filename_async(file_name=output_filename)
        image_bytes = base64.b64decode(data)
        if self._memory.results_storage_io is None:
            raise RuntimeError("Storage IO not initialized")
        await self._memory.results_storage_io.write_file_async(file_path, image_bytes)
        self.value = str(file_path)

    async def save_formatted_audio_async(
        self,
        data: bytes,
        num_channels: int = 1,
        sample_width: int = 2,
        sample_rate: int = 16000,
        output_filename: str | None = None,
    ) -> None:
        """
        Save PCM16 or similarly formatted audio data to storage.

        Arguments:
            data: bytes with audio data
            output_filename (optional, str): filename to store audio as. Defaults to UUID if not provided
            num_channels (optional, int): number of channels in audio data. Defaults to 1
            sample_width (optional, int): sample width in bytes. Defaults to 2
            sample_rate (optional, int): sample rate in Hz. Defaults to 16000

        Raises:
            RuntimeError: If storage IO is not initialized.
            ValueError: If a non-WAV file path was already reserved for this serializer.
        """
        if self._file_path and Path(str(self._file_path)).suffix.casefold() != ".wav":
            raise ValueError(
                f"A file path was already reserved with a non-WAV extension ({self._file_path}); "
                "formatted audio is always saved as WAV."
            )
        original_file_extension = self.file_extension
        self.file_extension = "wav"
        if output_filename:
            output_suffix = Path(output_filename).suffix
            if output_suffix.casefold() == f".{original_file_extension}".casefold():
                output_filename = output_filename[: -len(output_suffix)]
        file_path = await self.get_data_filename_async(file_name=output_filename)

        # save audio file locally first if in AzureStorageBlob so we can use wave.open to set audio parameters
        if self._is_azure_storage_url(str(file_path)):
            with tempfile.NamedTemporaryFile(suffix=".wav", dir=DB_DATA_PATH, delete=False) as tmp:
                local_temp_path = Path(tmp.name)
            try:
                await asyncio.to_thread(
                    _write_wav_sync,
                    str(local_temp_path),
                    num_channels=num_channels,
                    sample_width=sample_width,
                    sample_rate=sample_rate,
                    data=data,
                )
                async with aiofiles.open(local_temp_path, "rb") as f:
                    audio_data = await f.read()
                if self._memory.results_storage_io is None:
                    raise RuntimeError("self._memory.results_storage_io is not initialized")
                await self._memory.results_storage_io.write_file_async(file_path, audio_data)
            finally:
                await asyncio.to_thread(local_temp_path.unlink, missing_ok=True)

        # If local, we can just save straight to disk and do not need to delete temp file after
        else:
            await asyncio.to_thread(
                _write_wav_sync,
                str(file_path),
                num_channels=num_channels,
                sample_width=sample_width,
                sample_rate=sample_rate,
                data=data,
            )

        self.value = str(file_path)

    async def read_data_async(self) -> bytes:
        """
        Read data from storage.

        Returns:
            bytes: The data read from storage.

        Raises:
            TypeError: If the serializer does not represent on-disk data.
            RuntimeError: If no value is set.
            FileNotFoundError: If the referenced file does not exist.

        """
        if not self.data_on_disk():
            raise TypeError(f"Data for data Type {self.data_type} is not stored on disk")

        if not self.value:
            raise RuntimeError("Prompt text not set")

        storage_io = self._get_storage_io()
        # Check if path exists
        file_exists = await storage_io.path_exists_async(path=self.value)
        if not file_exists:
            raise FileNotFoundError(f"File not found: {self.value}")
        # Read the contents from the path
        return await storage_io.read_file_async(self.value)

    async def read_data_base64_async(self) -> str:
        """
        Read data from storage and return it as a base64 string.

        Returns:
            str: Base64-encoded data.

        """
        byte_array = await self.read_data_async()
        return base64.b64encode(byte_array).decode("utf-8")

    async def get_sha256_async(self) -> str:
        """
        Compute SHA256 hash for this serializer's current value.

        Returns:
            str: Hex digest of the computed SHA256 hash.

        Raises:
            FileNotFoundError: If on-disk data path does not exist.
            ValueError: If in-memory data cannot be converted to bytes.

        """
        input_bytes: bytes | None = None

        if self.data_on_disk():
            storage_io = self._get_storage_io()
            file_exists = await storage_io.path_exists_async(self.value)
            if not file_exists:
                raise FileNotFoundError(f"File not found: {self.value}")

            # Read the data from storage
            input_bytes = await storage_io.read_file_async(self.value)
        else:
            if isinstance(self.value, str):
                input_bytes = self.value.encode("utf-8")
            else:
                raise ValueError(f"Invalid data type {self.value}, expected str data type.")

        hash_object = hashlib.sha256(input_bytes)
        return hash_object.hexdigest()

    async def get_data_filename_async(self, file_name: str | None = None) -> Path | str:
        """
        Generate or retrieve a unique filename for the data file.

        Args:
            file_name (str | None): Single file name, optionally including the extension. Defaults to a UUID.

        Returns:
            Path | str: Full storage path for the generated data file.

        Raises:
            TypeError: If the serializer is not configured for on-disk data.
            RuntimeError: If required data subdirectory information is missing.
            ValueError: If the name or extension is unsafe or a local path leaves its storage directory.

        """
        if not self.data_on_disk():
            raise TypeError("Data is not stored on disk")

        if not self.data_sub_directory:
            raise RuntimeError("Data sub directory not set")

        _validate_file_name(file_name=file_name, extension=self.file_extension)
        if self._memory.results_path:
            results_path = str(self._memory.results_path)
        else:
            from pyrit.common.path import DB_DATA_PATH

            results_path = str(DB_DATA_PATH)
        path = self._file_path
        if path is None:
            file_name = file_name or str(uuid.uuid4())
            file_suffix = Path(file_name).suffix
            if file_suffix.casefold() == f".{self.file_extension}".casefold():
                file_name = file_name[: -len(file_suffix)]
            filename = f"{file_name}.{self.file_extension}"
            if self._is_azure_storage_url(results_path):
                path = f"{results_path}{self.data_sub_directory}/{quote(filename, safe='')}"
            else:
                path = Path(results_path + self.data_sub_directory, filename)

        if isinstance(path, Path):
            # Recheck reservations: a link may have changed since the cache lookup.
            await asyncio.to_thread(self._validate_local_path, results_path=results_path, path=path)
            if self._file_path is None:
                storage = self._memory.results_storage_io
                if storage is None:
                    raise RuntimeError("self._memory.results_storage_io is not initialized")
                await storage.create_directory_if_not_exists_async(path.parent)

        self._file_path = path
        return path

    def _validate_local_path(self, *, results_path: str, path: Path) -> None:
        """
        Resolve only the trusted root when defining the intended category and media directory.

        Raises:
            ValueError: If a file or directory link redirects the path outside that directory.
        """
        root = _resolve_local_path(Path(results_path))
        directory = root / self.data_sub_directory.lstrip("/")
        if not directory.is_relative_to(root) or _resolve_local_path(path).parent != directory:
            raise ValueError("The file must resolve inside its results storage directory.")

    @staticmethod
    def get_extension(file_path: str) -> str | None:
        """
        Get the file extension from the file path.

        Args:
            file_path (str): Input file path.

        Returns:
            str | None: File extension (including dot) or None if unavailable.

        """
        ext = Path(file_path).suffix
        return ext or None

    @staticmethod
    def get_mime_type(file_path: str) -> str | None:
        """
        Get the MIME type of the file path.

        Args:
            file_path (str): Input file path.

        Returns:
            str | None: MIME type if detectable; otherwise None.

        """
        mime_type, _ = guess_type(file_path)
        return mime_type

    def _is_azure_storage_url(self, path: str) -> bool:
        """
        Classify HTTP(S) URLs by the Azure Blob Storage hostname suffix.

        Args:
            path (str): Path or URL to check.

        Returns:
            bool: True if the path is an Azure Blob Storage URL.

        """
        parsed = urlparse(path)
        hostname = parsed.hostname or ""
        return parsed.scheme in ("http", "https") and hostname.endswith(".blob.core.windows.net")


class TextDataTypeSerializer(DataTypeSerializer):
    """Serializer for text and text-like prompt values that stay in-memory."""

    def __init__(self, *, prompt_text: str, data_type: PromptDataType = "text") -> None:
        """
        Initialize a text serializer.

        Args:
            prompt_text (str): Prompt value.
            data_type (PromptDataType): Text-like prompt data type.

        """
        self.data_type = data_type
        self.value = prompt_text

    def data_on_disk(self) -> bool:
        """
        Indicate whether this serializer persists data on disk.

        Returns:
            bool: Always False for text serializers.

        """
        return False


class ErrorDataTypeSerializer(DataTypeSerializer):
    """Serializer for error payloads stored as in-memory text."""

    def __init__(self, *, prompt_text: str) -> None:
        """
        Initialize an error serializer.

        Args:
            prompt_text (str): Error payload text.

        """
        self.data_type = "error"
        self.value = prompt_text

    def data_on_disk(self) -> bool:
        """
        Indicate whether this serializer persists data on disk.

        Returns:
            bool: Always False for error serializers.

        """
        return False


class URLDataTypeSerializer(DataTypeSerializer):
    """Serializer for URL values and URL-backed local file references."""

    def __init__(self, *, category: str, prompt_text: str, extension: str | None = None) -> None:
        """
        Initialize a URL serializer.

        Args:
            category (str): Data category folder name.
            prompt_text (str): URL or path value.
            extension (str | None): Optional extension for persisted content.

        """
        self.data_type = "url"
        self.value = prompt_text
        self.data_sub_directory = f"/{category}/urls"
        self.file_extension = extension if extension else "txt"
        self.on_disk = not (prompt_text.lower().startswith(("http://", "https://")))

    def data_on_disk(self) -> bool:
        """
        Indicate whether this serializer persists data on disk.

        Returns:
            bool: True for non-http values, False for URL values.

        """
        return self.on_disk


class ImagePathDataTypeSerializer(DataTypeSerializer):
    """Serializer for image path values stored on disk."""

    def __init__(self, *, category: str, prompt_text: str | None = None, extension: str | None = None) -> None:
        """
        Initialize an image-path serializer.

        Args:
            category (str): Data category folder name.
            prompt_text (str | None): Optional existing image path.
            extension (str | None): Optional image extension.

        """
        self.data_type = "image_path"
        self.data_sub_directory = f"/{category}/images"
        self.file_extension = extension if extension else "png"

        if prompt_text:
            self.value = prompt_text

    def data_on_disk(self) -> bool:
        """
        Indicate whether this serializer persists data on disk.

        Returns:
            bool: Always True for image path serializers.

        """
        return True


class AudioPathDataTypeSerializer(DataTypeSerializer):
    """Serializer for audio path values stored on disk."""

    def __init__(
        self,
        *,
        category: str,
        prompt_text: str | None = None,
        extension: str | None = None,
    ) -> None:
        """
        Initialize an audio-path serializer.

        Args:
            category (str): Data category folder name.
            prompt_text (str | None): Optional existing audio path.
            extension (str | None): Optional audio extension.

        """
        self.data_type = "audio_path"
        self.data_sub_directory = f"/{category}/audio"
        self.file_extension = extension if extension else "mp3"

        if prompt_text:
            self.value = prompt_text

    def data_on_disk(self) -> bool:
        """
        Indicate whether this serializer persists data on disk.

        Returns:
            bool: Always True for audio path serializers.

        """
        return True


class VideoPathDataTypeSerializer(DataTypeSerializer):
    """Serializer for video path values stored on disk."""

    def __init__(
        self,
        *,
        category: str,
        prompt_text: str | None = None,
        extension: str | None = None,
    ) -> None:
        """
        Initialize a video-path serializer.

        Args:
            category (str): The category or context for the data.
            prompt_text (str | None): The video path or identifier.
            extension (str | None): The file extension, defaults to 'mp4'.

        """
        self.data_type = "video_path"
        self.data_sub_directory = f"/{category}/videos"
        self.file_extension = extension if extension else "mp4"

        if prompt_text:
            self.value = prompt_text

    def data_on_disk(self) -> bool:
        """
        Indicate whether this serializer persists data on disk.

        Returns:
            bool: Always True for video path serializers.

        """
        return True


class BinaryPathDataTypeSerializer(DataTypeSerializer):
    """Serializer for generic binary path values stored on disk."""

    def __init__(
        self,
        *,
        category: str,
        prompt_text: str | None = None,
        extension: str | None = None,
    ) -> None:
        """
        Initialize a generic binary-path serializer.

        This serializer handles generic binary data that doesn't fit into specific
        categories like images, audio, or video. Useful for XPIA attacks and
        storing files like PDFs, documents, or other binary formats.

        Args:
            category (str): The category or context for the data.
            prompt_text (str | None): The binary file path or identifier.
            extension (str | None): The file extension, defaults to 'bin'.

        """
        self.data_type = "binary_path"
        self.data_sub_directory = f"/{category}/binaries"
        self.file_extension = extension if extension else "bin"

        if prompt_text:
            self.value = prompt_text

    def data_on_disk(self) -> bool:
        """
        Indicate whether this serializer persists data on disk.

        Returns:
            bool: Always True for binary path serializers.

        """
        return True


async def set_message_piece_sha256_async(message_piece: MessagePiece) -> None:
    """
    Compute and assign SHA256 hash values for a message piece's original and converted payloads.

    Async because blob payloads may need to be fetched. Must be called explicitly after
    the message piece is constructed and its values are finalized.

    Args:
        message_piece (MessagePiece): The message piece to populate with SHA256 values.
    """
    original_serializer = data_serializer_factory(
        category="prompt-memory-entries",
        data_type=message_piece.original_value_data_type,
        value=message_piece.original_value,
    )
    message_piece.original_value_sha256 = await original_serializer.get_sha256_async()

    converted_serializer = data_serializer_factory(
        category="prompt-memory-entries",
        data_type=message_piece.converted_value_data_type,
        value=message_piece.converted_value,
    )
    message_piece.converted_value_sha256 = await converted_serializer.get_sha256_async()


async def set_seed_sha256_async(seed: Seed[Any]) -> None:
    """
    Compute and assign the SHA256 hash value for a seed's value.

    Should be called after the seed ``value`` is serialized to text, as file paths used in
    the ``value`` may have changed from local to memory storage paths. Async due to blob retrieval.

    Args:
        seed (Seed): The seed to populate with its SHA256 value.
    """
    serializer = data_serializer_factory(
        category="seed-prompt-entries",
        data_type=seed.data_type,
        value=seed.value,
    )
    seed.value_sha256 = await serializer.get_sha256_async()
