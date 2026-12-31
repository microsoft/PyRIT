# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from azure.storage.blob import UserDelegationKey
from azure.storage.blob.aio import BlobServiceClient

from pyrit.auth import AzureStorageAuth


async def test_get_user_delegation_key_async():
    mock_blob_service_client = AsyncMock(spec=BlobServiceClient)
    expected_start_time = datetime.now(tz=UTC)
    expected_expiry_time = expected_start_time + timedelta(days=1)

    mock_user_delegation_key = UserDelegationKey()
    mock_user_delegation_key.signed_oid = "test_oid"
    mock_user_delegation_key.signed_tid = "test_tid"
    mock_user_delegation_key.signed_start = expected_start_time.isoformat()
    mock_user_delegation_key.signed_expiry = expected_expiry_time.isoformat()
    mock_user_delegation_key.signed_service = "b"
    mock_user_delegation_key.signed_version = "2020-02-10"

    mock_blob_service_client.get_user_delegation_key.return_value = mock_user_delegation_key

    actual_delegation_key = await AzureStorageAuth.get_user_delegation_key_async(mock_blob_service_client)

    assert actual_delegation_key.signed_oid == mock_user_delegation_key.signed_oid
    assert actual_delegation_key.signed_tid == mock_user_delegation_key.signed_tid
    assert actual_delegation_key.signed_start == mock_user_delegation_key.signed_start
    assert actual_delegation_key.signed_expiry == mock_user_delegation_key.signed_expiry
    assert actual_delegation_key.signed_service == mock_user_delegation_key.signed_service
    assert actual_delegation_key.signed_version == mock_user_delegation_key.signed_version


@pytest.mark.parametrize("cloud", ["windows.net", "usgovcloudapi.net"])
async def test_get_sas_token_async(cloud: str) -> None:
    container_url = f"https://MockAccount.blob.core.{cloud}/mockcontainer/?sp=rw"
    with (
        patch("pyrit.auth.azure_storage_auth.DefaultAzureCredential", autospec=True) as credential,
        patch("pyrit.auth.azure_storage_auth.BlobServiceClient") as client,
        patch("pyrit.auth.azure_storage_auth.generate_container_sas", return_value="mock_sas_token") as generate_sas,
    ):
        blob_service = client.return_value.__aenter__.return_value
        blob_service.get_user_delegation_key = AsyncMock(return_value=UserDelegationKey())
        sas_token = await AzureStorageAuth.get_sas_token_async(container_url)

    assert sas_token == "mock_sas_token"
    client.assert_called_once_with(
        account_url=f"https://mockaccount.blob.core.{cloud}", credential=credential.return_value
    )
    blob_service.get_user_delegation_key.assert_awaited_once()
    assert generate_sas.call_args.kwargs["account_name"] == "mockaccount"
    assert generate_sas.call_args.kwargs["container_name"] == "mockcontainer"
    credential.return_value.close.assert_awaited_once()


@pytest.mark.parametrize(
    "container_url",
    [
        "",
        "mockaccount.blob.core.windows.net/mockcontainer",
        "https:///mockcontainer",
        "https://mockaccount.blob.core.windows.net",
        "https://mockaccount.blob.core.windows.net/",
        "https://mockaccount.blob.core.windows.net/container/blob",
        "http://mockaccount.blob.core.windows.net/container",
        "https://mockaccount.example.com/container",
        "https://user@mockaccount.blob.core.windows.net/container",
        "https://mockaccount.blob.core.windows.net:443/container",
        "https://mockaccount.blob.core.windows.net:invalid/container",
        "https://mockaccount..blob.core.windows.net/container",
    ],
)
async def test_invalid_container_rejected_before_auth_async(container_url: str) -> None:
    with (
        patch("pyrit.auth.azure_storage_auth.DefaultAzureCredential") as credential,
        patch("pyrit.auth.azure_storage_auth.BlobServiceClient") as client,
        pytest.raises(ValueError, match="Azure Storage Container URL"),
    ):
        await AzureStorageAuth.get_sas_token_async(container_url)

    credential.assert_not_called()
    client.assert_not_called()
