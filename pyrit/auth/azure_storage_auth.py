# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from datetime import UTC, datetime, timedelta

from azure.identity.aio import DefaultAzureCredential
from azure.storage.blob import (
    ContainerSasPermissions,
    UserDelegationKey,
    generate_container_sas,
)
from azure.storage.blob.aio import BlobServiceClient

from pyrit.common.azure_storage import parse_azure_blob_uri


class AzureStorageAuth:
    """
    A utility class for Azure Storage authentication, providing methods to generate SAS tokens
    using user delegation keys.
    """

    @staticmethod
    async def get_user_delegation_key_async(blob_service_client: BlobServiceClient) -> UserDelegationKey:
        """
        Retrieve a user delegation key valid for one day.

        Args:
            blob_service_client (BlobServiceClient): An instance of BlobServiceClient to interact
                with Azure Blob Storage.

        Returns:
            UserDelegationKey: A user delegation key valid for one day.
        """
        delegation_key_start_time = datetime.now(tz=UTC)
        delegation_key_expiry_time = delegation_key_start_time + timedelta(days=1)

        return await blob_service_client.get_user_delegation_key(
            key_start_time=delegation_key_start_time, key_expiry_time=delegation_key_expiry_time
        )

    @staticmethod
    async def get_sas_token_async(container_url: str) -> str:
        """
        Generate a SAS token for one Azure Blob container using a user delegation key.

        Args:
            container_url (str): HTTPS container URL on a recognised Azure Blob host, without user info or a port.

        Returns:
            str: The generated SAS token.

        Raises:
            ValueError: If container_url is empty or invalid.
        """
        if not container_url:
            raise ValueError(
                "Azure Storage Container URL is not provided. The correct format "
                "is 'https://storageaccountname.blob.core.windows.net/containername'."
            )

        parsed_url = parse_azure_blob_uri(container_url)
        if parsed_url is None or not parsed_url.hostname:
            raise ValueError(
                "Invalid Azure Storage Container URL."
                " The correct format is 'https://storageaccountname.blob.core.windows.net/containername'."
            )

        container_name = parsed_url.path.removeprefix("/").removesuffix("/")
        if not container_name or "/" in container_name:
            raise ValueError("Invalid Azure Storage Container URL. Expected a single container name.")

        account_url = f"https://{parsed_url.hostname}"
        storage_account_name = parsed_url.hostname.split(".")[0]
        credential = DefaultAzureCredential()

        try:
            async with BlobServiceClient(account_url=account_url, credential=credential) as blob_service_client:
                user_delegation_key = await AzureStorageAuth.get_user_delegation_key_async(
                    blob_service_client=blob_service_client
                )
                # Set start_time 5 minutes before the current time to account for any clock skew
                start_time = datetime.now(tz=UTC) - timedelta(minutes=5)
                expiry_time = start_time + timedelta(days=1)

                sas_token = generate_container_sas(
                    account_name=storage_account_name,
                    container_name=container_name,
                    user_delegation_key=user_delegation_key,
                    permission=ContainerSasPermissions(read=True, write=True, create=True, list=True, delete=True),
                    expiry=expiry_time,
                    start=start_time,
                )
        finally:
            await credential.close()

        return sas_token
