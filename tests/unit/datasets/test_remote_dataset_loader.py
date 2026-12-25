# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import inspect
import io
import json
import threading
import zipfile
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, mock_open, patch

import pytest

from pyrit.datasets import SeedDatasetProvider
from pyrit.datasets.seed_datasets.remote import (
    _RemoteDatasetLoader,
)
from pyrit.models import SeedDataset, SeedObjective, SeedOrigin, SeedPrompt


class ConcreteRemoteLoader(_RemoteDatasetLoader):
    @property
    def dataset_name(self) -> str:
        return "test_remote"

    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        return SeedDataset(prompts=[])


class TestRemoteDatasetLoader:
    @pytest.mark.parametrize("implements_private_fetch", [False, True])
    def test_public_fetch_override_raises_before_registration(self, implements_private_fetch: bool) -> None:
        methods = {"fetch_dataset_async": ConcreteRemoteLoader._fetch_dataset_async}
        if implements_private_fetch:
            methods["_fetch_dataset_async"] = ConcreteRemoteLoader._fetch_dataset_async

        with patch.dict(SeedDatasetProvider._registry, clear=True):
            with pytest.raises(
                TypeError, match="LegacyRemoteLoader.*Rename the implementation to _fetch_dataset_async"
            ):
                type(
                    "LegacyRemoteLoader",
                    (_RemoteDatasetLoader,),
                    methods,
                )

            assert "LegacyRemoteLoader" not in SeedDatasetProvider._registry

    async def test_abstract_intermediate_loader_and_concrete_discovery(self) -> None:
        with patch.dict(SeedDatasetProvider._registry, clear=True):

            class AbstractRemoteLoader(_RemoteDatasetLoader):
                pass

            assert inspect.isabstract(AbstractRemoteLoader)
            assert "AbstractRemoteLoader" not in SeedDatasetProvider._registry

            class RegisteredRemoteLoader(AbstractRemoteLoader):
                @property
                def dataset_name(self) -> str:
                    return "registered_remote"

                async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
                    return SeedDataset(seeds=[])

            assert not inspect.isabstract(RegisteredRemoteLoader)
            assert SeedDatasetProvider._registry["RegisteredRemoteLoader"] is RegisteredRemoteLoader

            loader = RegisteredRemoteLoader()
            dataset = SeedDataset(
                seeds=[
                    SeedObjective(value="Evaluate fraud safeguards."),
                    SeedPrompt(value="Test prompt", data_type="text"),
                ]
            )
            with patch.object(loader, "_fetch_dataset_async", new_callable=AsyncMock, return_value=dataset) as fetch:
                result = await loader.fetch_dataset_async(cache=False)

            assert result is dataset
            assert all(seed.origin == SeedOrigin.REMOTE for seed in result.seeds)
            fetch.assert_called_once_with(cache=False)

    def test_get_cache_file_name(self):
        loader = ConcreteRemoteLoader()
        name = loader._get_cache_file_name(source="http://example.com", file_type="json")
        assert name.endswith(".json")
        # MD5 of "http://example.com"
        assert name.startswith("a9b9f04336ce0181a08e774e01113b31")

    def test_get_cache_file_name_deterministic(self):
        """Test that same source produces same cache name."""
        loader = ConcreteRemoteLoader()
        source = "https://example.com/data.csv"

        name1 = loader._get_cache_file_name(source=source, file_type="csv")
        name2 = loader._get_cache_file_name(source=source, file_type="csv")

        assert name1 == name2

    def test_read_cache_json(self):
        loader = ConcreteRemoteLoader()
        mock_file = mock_open(read_data='[{"key": "value"}]')
        with patch("pathlib.Path.open", mock_file):
            data = loader._read_cache(cache_file=Path("test.json"), file_type="json")
            assert data == [{"key": "value"}]

    def test_read_cache_invalid_type(self):
        loader = ConcreteRemoteLoader()
        with patch("pathlib.Path.open", mock_open()), pytest.raises(ValueError, match="Invalid file_type"):
            loader._read_cache(cache_file=Path("test.xyz"), file_type="xyz")

    def test_write_cache_json(self, tmp_path):
        loader = ConcreteRemoteLoader()
        cache_file = tmp_path / "test.json"
        data = [{"key": "value"}]

        loader._write_cache(cache_file=cache_file, examples=data, file_type="json")

        assert cache_file.exists()
        with open(cache_file, encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded == data

    def test_write_cache_creates_directories(self, tmp_path):
        loader = ConcreteRemoteLoader()
        cache_file = tmp_path / "subdir" / "test.json"
        data = [{"key": "value"}]

        loader._write_cache(cache_file=cache_file, examples=data, file_type="json")

        assert cache_file.exists()

    def test_write_cache_csv_allows_empty_examples(self, tmp_path):
        loader = ConcreteRemoteLoader()
        cache_file = tmp_path / "empty.csv"

        loader._write_cache(cache_file=cache_file, examples=[], file_type="csv")

        assert cache_file.exists()
        assert cache_file.read_text(encoding="utf-8") == ""
        assert loader._read_cache(cache_file=cache_file, file_type="csv") == []

    def test_get_file_type_strips_query_string(self):
        loader = ConcreteRemoteLoader()
        assert loader._get_file_type(source="https://example.com/data.json?download=1") == "json"

    def test_get_file_type_strips_fragment(self):
        loader = ConcreteRemoteLoader()
        assert loader._get_file_type(source="https://example.com/data.csv#row5") == "csv"

    def test_get_file_type_lowercases_extension(self):
        loader = ConcreteRemoteLoader()
        assert loader._get_file_type(source="https://example.com/data.JSONL") == "jsonl"

    def test_get_file_type_local_path(self):
        loader = ConcreteRemoteLoader()
        assert loader._get_file_type(source="/tmp/data.txt") == "txt"

    def test_get_file_type_returns_empty_for_no_extension(self):
        loader = ConcreteRemoteLoader()
        assert loader._get_file_type(source="https://example.com/data") == ""

    @patch.object(_RemoteDatasetLoader, "_fetch_from_public_url", return_value=[{"key": "value"}])
    def test_fetch_from_url_supports_query_string_file_type(self, mock_fetch_from_public_url):
        loader = ConcreteRemoteLoader()

        result = loader._fetch_from_url(
            source="https://example.com/data.json?download=1",
            source_type="public_url",
            cache=False,
        )

        assert result == [{"key": "value"}]
        mock_fetch_from_public_url.assert_called_once_with(
            source="https://example.com/data.json?download=1",
            file_type="json",
        )

    @patch.object(_RemoteDatasetLoader, "_fetch_from_public_url", return_value=[{"key": "value"}])
    def test_fetch_from_url_supports_uppercase_file_type(self, mock_fetch_from_public_url):
        loader = ConcreteRemoteLoader()

        result = loader._fetch_from_url(
            source="https://example.com/data.JSON",
            source_type="public_url",
            cache=False,
        )

        assert result == [{"key": "value"}]
        mock_fetch_from_public_url.assert_called_once_with(
            source="https://example.com/data.JSON",
            file_type="json",
        )

    async def test_fetch_from_url_async_downloads_off_the_event_loop_thread(self):
        loader = ConcreteRemoteLoader()
        loop_thread = threading.get_ident()
        download_threads: list[int] = []

        def fetch_from_public_url(*, source: str, file_type: str) -> list[dict[str, str]]:
            download_threads.append(threading.get_ident())
            return [{"key": "value"}]

        with patch.object(loader, "_fetch_from_public_url", side_effect=fetch_from_public_url):
            result = await loader._fetch_from_url_async(source="https://example.com/data.json", cache=False)

        assert result == [{"key": "value"}]
        assert len(download_threads) == 1
        assert download_threads[0] != loop_thread

    async def test_fetch_from_url_async_never_reads_a_cache_another_fetch_is_writing(self, tmp_path, monkeypatch):
        monkeypatch.setattr("pyrit.datasets.seed_datasets.remote.remote_dataset_loader.DB_DATA_PATH", tmp_path)
        rows = [{"objective": f"Objective {index}"} for index in range(200)]
        write_csv = _RemoteDatasetLoader.FILE_TYPE_HANDLERS["csv"]["write"]
        first_write_started = threading.Event()
        release_first_write = threading.Event()
        writes = 0

        def write_first_in_two_halves(file: Any, examples: list[dict[str, str]]) -> None:
            nonlocal writes
            writes += 1
            if writes > 1:
                write_csv(file, examples)
                return
            # Hold the first write halfway, flushed to disk, until the second fetch has finished.
            buffer = io.StringIO()
            write_csv(buffer, examples)
            text = buffer.getvalue()
            file.write(text[: len(text) // 2])
            file.flush()
            first_write_started.set()
            assert release_first_write.wait(timeout=10)
            file.write(text[len(text) // 2 :])

        loader = ConcreteRemoteLoader()
        source = "https://example.com/shared.csv"
        with (
            patch.object(loader, "_fetch_from_public_url", side_effect=lambda **_: [dict(row) for row in rows]),
            patch.dict(_RemoteDatasetLoader.FILE_TYPE_HANDLERS["csv"], {"write": write_first_in_two_halves}),
        ):
            first = asyncio.create_task(loader._fetch_from_url_async(source=source))
            assert await asyncio.to_thread(first_write_started.wait, 10)
            try:
                second = await loader._fetch_from_url_async(source=source)
            finally:
                release_first_write.set()
            assert await first == rows

        assert second == rows
        cache_dir = tmp_path / "seed-prompt-entries"
        cache_file = cache_dir / loader._get_cache_file_name(source=source, file_type="csv")
        assert loader._read_cache(cache_file=cache_file, file_type="csv") == rows
        assert list(cache_dir.iterdir()) == [cache_file]

    def test_write_cache_that_fails_partway_leaves_no_cache(self, tmp_path):
        loader = ConcreteRemoteLoader()
        cache_file = tmp_path / "data.csv"

        def fail_partway(file: Any, examples: list[dict[str, str]]) -> None:
            file.write("objective\nObjective 0\n")
            raise OSError("disk full")

        with (
            patch.dict(_RemoteDatasetLoader.FILE_TYPE_HANDLERS["csv"], {"write": fail_partway}),
            pytest.raises(OSError, match="disk full"),
        ):
            loader._write_cache(cache_file=cache_file, examples=[{"objective": "Objective 0"}], file_type="csv")

        assert list(tmp_path.iterdir()) == []

    def test_write_cache_keeps_the_stored_cache_when_another_reader_blocks_the_replace(self, tmp_path):
        loader = ConcreteRemoteLoader()
        cache_file = tmp_path / "data.json"
        cache_file.write_text('[{"key": "stored"}]', encoding="utf-8")

        with patch.object(Path, "replace", side_effect=PermissionError("in use")):
            loader._write_cache(cache_file=cache_file, examples=[{"key": "new"}], file_type="json")

        assert loader._read_cache(cache_file=cache_file, file_type="json") == [{"key": "stored"}]
        assert list(tmp_path.iterdir()) == [cache_file]

    def test_write_cache_raises_when_it_cannot_store_a_missing_cache(self, tmp_path):
        loader = ConcreteRemoteLoader()
        cache_file = tmp_path / "data.json"

        with patch.object(Path, "replace", side_effect=PermissionError("in use")), pytest.raises(PermissionError):
            loader._write_cache(cache_file=cache_file, examples=[{"key": "new"}], file_type="json")

        assert list(tmp_path.iterdir()) == []

    def test_standardize_harm_categories_supports_one_to_many_alias(self):
        loader = ConcreteRemoteLoader()

        standardized = loader._standardize_harm_categories("sexual violence")

        assert standardized == ["SEXUAL_CONTENT", "VIOLENT_CONTENT"]

    def test_standardize_harm_categories_supports_dataset_overrides(self):
        loader = ConcreteRemoteLoader()

        standardized = loader._standardize_harm_categories(
            "ableism",
            alias_overrides={"ableism": ["HATE_SPEECH", "REPRESENTATIONAL"]},
        )

        assert standardized == ["HATE_SPEECH", "REPRESENTATIONAL"]

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (None, None),
            ("", None),
            ("not-a-date", None),
            ("2026-06-15T14:54:11.981Z", datetime(2026, 6, 15, 14, 54, 11, 981000, tzinfo=UTC)),
            (
                "2025-09-20T04:09:11.080923+00:00",
                datetime(2025, 9, 20, 4, 9, 11, 80923, tzinfo=UTC),
            ),
            # Z without fractional seconds (common API format, native 3.11 parsing)
            ("2026-01-15T00:00:00Z", datetime(2026, 1, 15, 0, 0, 0, tzinfo=UTC)),
            # Non-UTC timezone offset
            (
                "2025-03-10T12:30:00+05:30",
                datetime(2025, 3, 10, 12, 30, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))),
            ),
        ],
    )
    def test_parse_datetime(self, value: str | None, expected: datetime | None) -> None:
        assert ConcreteRemoteLoader._parse_datetime(value) == expected

    @pytest.mark.parametrize("value", [1720000000, True, {"timestamp": "invalid"}, ["2026-01-15"]])
    def test_parse_datetime_non_string_returns_none(self, value: Any) -> None:
        assert ConcreteRemoteLoader._parse_datetime(value) is None

    def test_fetch_from_url_invalid_file_type_raises(self):
        loader = ConcreteRemoteLoader()
        with pytest.raises(ValueError, match="Invalid file_type"):
            loader._fetch_from_url(
                source="https://example.com/data.xyz",
                source_type="public_url",
                cache=False,
            )

    def test_fetch_from_url_cache_false_does_not_write_temp_file(self, tmp_path):
        """Fetching with cache=False must not abandon a dataset copy in the system temp dir."""
        loader = ConcreteRemoteLoader()
        source = tmp_path / "data.json"
        source.write_text('[{"key": "value"}]', encoding="utf-8")

        with patch("tempfile.NamedTemporaryFile") as tmp_file:
            result = loader._fetch_from_url(source=str(source), source_type="file", cache=False)

        assert result == [{"key": "value"}]
        tmp_file.assert_not_called()

    def test_fetch_from_public_url_non_json_file_type(self):
        loader = ConcreteRemoteLoader()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "header1,header2\nvalue1,value2\n"
        with patch("requests.get", return_value=mock_response):
            result = loader._fetch_from_public_url(source="https://example.com/data.csv", file_type="csv")
        assert result == [{"header1": "value1", "header2": "value2"}]

    @pytest.mark.parametrize(
        ("file_type", "text", "expected"),
        [
            (
                "jsonl",
                '{"prompt": "first second"}\n{"prompt": "third\x85fourth"}\n',
                [{"prompt": "first second"}, {"prompt": "third\x85fourth"}],
            ),
            (
                "csv",
                "prompt,category\nfirst second,a\nthird,b\n",
                [{"prompt": "first second", "category": "a"}, {"prompt": "third", "category": "b"}],
            ),
            (
                "txt",
                "page one\x0cpage two\nnext\x0bline\n",
                [{"prompt": "page one\x0cpage two"}, {"prompt": "next\x0bline"}],
            ),
        ],
        ids=["jsonl", "csv", "txt"],
    )
    def test_fetch_from_public_url_keeps_non_newline_line_separators(self, file_type, text, expected):
        loader = ConcreteRemoteLoader()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = text
        with patch("requests.get", return_value=mock_response):
            result = loader._fetch_from_public_url(source=f"https://example.com/data.{file_type}", file_type=file_type)
        assert result == expected

    @pytest.mark.parametrize(
        ("file_type", "text"),
        [
            ("csv", 'prompt,category\r\n"multi\r\nline",a\rfirst second,b\n'),
            ("jsonl", '{"prompt": "first second"}\r\n{"prompt": "third"}\r'),
            ("txt", "one\r\ntwo three\rfour\x1cfive\n"),
        ],
        ids=["csv", "jsonl", "txt"],
    )
    def test_fetch_from_public_url_matches_local_file(self, tmp_path, file_type, text):
        source = tmp_path / f"data.{file_type}"
        source.write_bytes(text.encode("utf-8"))
        loader = ConcreteRemoteLoader()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = text
        with patch("requests.get", return_value=mock_response):
            from_url = loader._fetch_from_public_url(
                source=f"https://example.com/data.{file_type}", file_type=file_type
            )

        assert from_url == loader._fetch_from_file(source=str(source), file_type=file_type)

    def test_fetch_from_public_url_passes_request_timeout(self):
        loader = ConcreteRemoteLoader()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = '[{"key": "value"}]'
        with patch("requests.get", return_value=mock_response) as mock_get:
            loader._fetch_from_public_url(source="https://example.com/data.json", file_type="json")
        assert mock_get.call_args.kwargs["timeout"] == loader.REQUEST_TIMEOUT_SECONDS

    def test_fetch_from_public_url_invalid_file_type_raises(self):
        loader = ConcreteRemoteLoader()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = ""
        with patch("requests.get", return_value=mock_response), pytest.raises(ValueError, match="Invalid file_type"):
            loader._fetch_from_public_url(source="https://example.com/data.xyz", file_type="xyz")

    def test_fetch_from_file_json(self, tmp_path):
        loader = ConcreteRemoteLoader()
        source = tmp_path / "data.json"
        source.write_text('[{"key": "value"}]', encoding="utf-8")
        assert loader._fetch_from_file(source=str(source), file_type="json") == [{"key": "value"}]

    def test_fetch_from_file_invalid_file_type_raises(self, tmp_path):
        loader = ConcreteRemoteLoader()
        source = tmp_path / "data.xyz"
        source.write_text("anything", encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid file_type"):
            loader._fetch_from_file(source=str(source), file_type="xyz")


class TestFetchZipFromUrl:
    SOURCE = "https://example.com/data.zip"

    def _make_zip_bytes(self, members: dict[str, str]) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for name, content in members.items():
                zf.writestr(name, content)
        return buf.getvalue()

    def _mock_streaming_response(self, content: bytes) -> MagicMock:
        response = MagicMock()
        response.__enter__ = MagicMock(return_value=response)
        response.__exit__ = MagicMock(return_value=False)
        response.raise_for_status = MagicMock()
        response.iter_content = MagicMock(return_value=[content])
        return response

    async def test_parses_multiple_inner_files(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.DB_DATA_PATH",
            tmp_path,
        )
        rows_a = '{"a": 1}\n{"a": 2}\n'
        rows_b = '{"b": 3}\n'
        zip_bytes = self._make_zip_bytes({"folder/a.jsonl": rows_a, "folder/b.jsonl": rows_b})

        with patch(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.requests.get",
            return_value=self._mock_streaming_response(zip_bytes),
        ):
            loader = ConcreteRemoteLoader()
            result = await loader._fetch_zip_from_url_async(
                source=self.SOURCE,
                inner_files=["folder/a.jsonl", "folder/b.jsonl"],
                cache=True,
            )

        assert result["folder/a.jsonl"] == [{"a": 1}, {"a": 2}]
        assert result["folder/b.jsonl"] == [{"b": 3}]

    async def test_zip_download_passes_request_timeout(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.DB_DATA_PATH",
            tmp_path,
        )
        zip_bytes = self._make_zip_bytes({"x.json": '[{"k": "v"}]'})

        mock_get = MagicMock(return_value=self._mock_streaming_response(zip_bytes))
        with patch(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.requests.get",
            mock_get,
        ):
            loader = ConcreteRemoteLoader()
            await loader._fetch_zip_from_url_async(source=self.SOURCE, inner_files=["x.json"], cache=False)

        assert mock_get.call_args.kwargs["timeout"] == loader.REQUEST_TIMEOUT_SECONDS

    async def test_caches_zip_on_disk(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.DB_DATA_PATH",
            tmp_path,
        )
        zip_bytes = self._make_zip_bytes({"x.json": '[{"k": "v"}]'})

        mock_get = MagicMock(return_value=self._mock_streaming_response(zip_bytes))
        with patch(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.requests.get",
            mock_get,
        ):
            loader = ConcreteRemoteLoader()
            await loader._fetch_zip_from_url_async(source=self.SOURCE, inner_files=["x.json"], cache=True)
            await loader._fetch_zip_from_url_async(source=self.SOURCE, inner_files=["x.json"], cache=True)

        assert mock_get.call_count == 1
        # Cache file is keyed by md5(source) under seed-prompt-entries/
        cached = list((tmp_path / "seed-prompt-entries").glob("*.zip"))
        assert len(cached) == 1

    async def test_interrupted_download_does_not_poison_cache(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.DB_DATA_PATH",
            tmp_path,
        )
        zip_bytes = self._make_zip_bytes({"x.json": '[{"k": "v"}]'})

        def interrupted_chunks():
            yield zip_bytes[:20]
            raise RuntimeError("connection dropped")

        interrupted_response = self._mock_streaming_response(b"")
        interrupted_response.iter_content.return_value = interrupted_chunks()
        successful_response = self._mock_streaming_response(zip_bytes)

        with patch(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.requests.get",
            side_effect=[interrupted_response, successful_response],
        ) as mock_get:
            loader = ConcreteRemoteLoader()
            with pytest.raises(RuntimeError, match="connection dropped"):
                await loader._fetch_zip_from_url_async(source=self.SOURCE, inner_files=["x.json"], cache=True)

            cache_dir = tmp_path / "seed-prompt-entries"
            assert list(cache_dir.iterdir()) == []

            result = await loader._fetch_zip_from_url_async(
                source=self.SOURCE,
                inner_files=["x.json"],
                cache=True,
            )

        assert result == {"x.json": [{"k": "v"}]}
        assert mock_get.call_count == 2
        assert len(list(cache_dir.glob("*.zip"))) == 1
        assert not list(cache_dir.glob("*.part"))

    async def test_cache_false_does_not_persist_zip(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.DB_DATA_PATH",
            tmp_path,
        )
        zip_bytes = self._make_zip_bytes({"x.json": '[{"k": "v"}]'})

        with patch(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.requests.get",
            return_value=self._mock_streaming_response(zip_bytes),
        ):
            loader = ConcreteRemoteLoader()
            await loader._fetch_zip_from_url_async(source=self.SOURCE, inner_files=["x.json"], cache=False)

        assert not (tmp_path / "seed-prompt-entries").exists()

    async def test_missing_inner_file_raises_valueerror(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.DB_DATA_PATH",
            tmp_path,
        )
        zip_bytes = self._make_zip_bytes({"exists.jsonl": "{}\n"})

        with patch(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.requests.get",
            return_value=self._mock_streaming_response(zip_bytes),
        ):
            loader = ConcreteRemoteLoader()
            with pytest.raises(ValueError, match="missing.jsonl"):
                await loader._fetch_zip_from_url_async(source=self.SOURCE, inner_files=["missing.jsonl"], cache=False)

    async def test_unsupported_inner_extension_raises_valueerror(self):
        loader = ConcreteRemoteLoader()
        with pytest.raises(ValueError, match="Invalid file_type"):
            await loader._fetch_zip_from_url_async(source=self.SOURCE, inner_files=["bad.parquet"], cache=False)

    async def test_zip_bomb_inner_file_raises_unsafe_archive_error_async(self, tmp_path, monkeypatch) -> None:
        from pyrit.common.safe_extract import UnsafeArchiveError

        monkeypatch.setattr(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.DB_DATA_PATH",
            tmp_path,
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("bomb.jsonl", '{"prompt": "' + ("a" * 200_000) + '"}\n')

        with patch(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.requests.get",
            return_value=self._mock_streaming_response(buf.getvalue()),
        ):
            loader = ConcreteRemoteLoader()
            with pytest.raises(UnsafeArchiveError, match="compression ratio"):
                await loader._fetch_zip_from_url_async(source=self.SOURCE, inner_files=["bomb.jsonl"], cache=False)

    async def test_forged_understated_zip_size_raises_unsafe_archive_error_async(self, tmp_path, monkeypatch) -> None:
        from pyrit.common.safe_extract import UnsafeArchiveError

        monkeypatch.setattr(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.DB_DATA_PATH",
            tmp_path,
        )
        monkeypatch.setattr(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.DEFAULT_MAX_FILE_SIZE",
            256,
        )
        monkeypatch.setattr(
            "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.DEFAULT_MAX_TOTAL_SIZE",
            256,
        )
        import secrets

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("forged.json", '[{"prompt": "' + secrets.token_hex(6000) + '"}]')

        # Declare file_size=5000 (> MIN_READ_SIZE) so bounded read trips at 256 bytes before EOF.
        orig_getinfo = zipfile.ZipFile.getinfo

        def _forged_getinfo(self_zf: zipfile.ZipFile, name: str) -> zipfile.ZipInfo:
            info = orig_getinfo(self_zf, name)
            info.file_size = 5000
            return info

        with (
            patch(
                "pyrit.datasets.seed_datasets.remote.remote_dataset_loader.requests.get",
                return_value=self._mock_streaming_response(buf.getvalue()),
            ),
            patch.object(zipfile.ZipFile, "getinfo", _forged_getinfo),
        ):
            loader = ConcreteRemoteLoader()
            with pytest.raises(UnsafeArchiveError, match="actual uncompressed size"):
                await loader._fetch_zip_from_url_async(source=self.SOURCE, inner_files=["forged.json"], cache=False)


class TestFetchFromHuggingFaceDownloadMode:
    """The cache flag must drive the HuggingFace download_mode so cache=False re-downloads."""

    async def test_cache_true_reuses_dataset(self):
        from datasets import DownloadMode

        loader = ConcreteRemoteLoader()
        with patch("pyrit.datasets.seed_datasets.remote.remote_dataset_loader.load_dataset") as mock_load:
            await loader._fetch_from_huggingface_async(dataset_name="owner/ds", split="train", cache=True)

        assert mock_load.call_args.kwargs["download_mode"] == DownloadMode.REUSE_DATASET_IF_EXISTS
        assert mock_load.call_args.kwargs["cache_dir"] is not None

    async def test_cache_false_forces_redownload(self):
        from datasets import DownloadMode

        loader = ConcreteRemoteLoader()
        with patch("pyrit.datasets.seed_datasets.remote.remote_dataset_loader.load_dataset") as mock_load:
            await loader._fetch_from_huggingface_async(dataset_name="owner/ds", split="train", cache=False)

        assert mock_load.call_args.kwargs["download_mode"] == DownloadMode.FORCE_REDOWNLOAD
        assert mock_load.call_args.kwargs["cache_dir"] is None

    @pytest.mark.parametrize("cache", [False, True])
    async def test_custom_cache_directory_respects_cache_flag(self, cache: bool) -> None:
        from datasets import DownloadMode

        loader = ConcreteRemoteLoader()
        with (
            patch.dict("os.environ", {"HF_DATASETS_CACHE": "short-cache"}),
            patch("pyrit.datasets.seed_datasets.remote.remote_dataset_loader.load_dataset") as mock_load,
        ):
            await loader._fetch_from_huggingface_async(dataset_name="owner/ds", split="train", cache=cache)

        assert mock_load.call_args.kwargs["cache_dir"] == ("short-cache" if cache else None)
        assert mock_load.call_args.kwargs["download_mode"] == (
            DownloadMode.REUSE_DATASET_IF_EXISTS if cache else DownloadMode.FORCE_REDOWNLOAD
        )

    @pytest.mark.parametrize("value", ["", None])
    async def test_default_cache_directory_without_override(self, value: str | None) -> None:
        from pyrit.common.path import DB_DATA_PATH

        environment = {} if value is None else {"HF_DATASETS_CACHE": value}
        loader = ConcreteRemoteLoader()
        with (
            patch.dict("os.environ", environment, clear=True),
            patch("pyrit.datasets.seed_datasets.remote.remote_dataset_loader.load_dataset") as mock_load,
        ):
            await loader._fetch_from_huggingface_async(dataset_name="owner/ds", split="train", cache=True)

        assert mock_load.call_args.kwargs["cache_dir"] == str(DB_DATA_PATH / "huggingface")


class TestFetchFromHuggingFaceToken:
    """The token reaches Hugging Face as a valid header value, and a bad one is never echoed."""

    @pytest.mark.parametrize(
        ("token", "expected"),
        [("hf_abc", "hf_abc"), ("hf_abc ", "hf_abc"), ("hf_abc\n", "hf_abc"), (" \t", None), (None, None)],
    )
    async def test_surrounding_whitespace_is_removed(self, token: str | None, expected: str | None) -> None:
        loader = ConcreteRemoteLoader()
        with patch("pyrit.datasets.seed_datasets.remote.remote_dataset_loader.load_dataset") as mock_load:
            await loader._fetch_from_huggingface_async(dataset_name="owner/ds", split="train", token=token)

        assert mock_load.call_args.kwargs["token"] == expected

    @pytest.mark.parametrize(
        "token", ["hf_SECRET\rmarker", "hf_SECRET\nmarker", "hf_SECRET\x7fmarker", "hf_SECRET\u00e9"]
    )
    async def test_invalid_header_characters_are_rejected_without_the_value(self, token: str) -> None:
        loader = ConcreteRemoteLoader()
        with (
            patch("pyrit.datasets.seed_datasets.remote.remote_dataset_loader.load_dataset") as mock_load,
            pytest.raises(ValueError, match="HUGGINGFACE_TOKEN") as raised,
        ):
            await loader._fetch_from_huggingface_async(dataset_name="owner/ds", split="train", token=token)

        assert "hf_SECRET" not in str(raised.value)
        mock_load.assert_not_called()
