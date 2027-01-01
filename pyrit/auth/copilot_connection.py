# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar
from urllib.parse import parse_qs, urlparse

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True, kw_only=True)
class CopilotConnection:
    """
    The addresses of one kind of Microsoft 365 Copilot, and where its page shows the access token.

    The defaults are those of ``M365``, so a custom connection only sets what differs.
    """

    #: The current Copilot page, which sends the token as a request header. Tested live with a work account.
    M365: ClassVar[CopilotConnection]
    #: The older Copilot page, which puts the token in its WebSocket URL. Not tested live since the page changed,
    #: because the test account no longer gets it.
    M365_LEGACY: ClassVar[CopilotConnection]

    #: Name used in logs and errors.
    name: str
    #: Page that the user signs in to.
    copilot_url: str = "https://m365.cloud.microsoft/chat"
    #: URL prefix that carries the token: the bearer token of an ``https`` request, or the ``access_token``
    #: parameter of a ``wss`` URL.
    token_base_url: str = "https://substrate.office.com/m365Copilot"
    #: Chat endpoint that prompts are sent to.
    websocket_base_url: str = "wss://substrate.svc.cloud.microsoft/m365Copilot/Chathub"
    #: Endpoint that images are uploaded to.
    image_upload_url: str = "https://substrate.office.com/m365Copilot/UploadFile"

    def __post_init__(self) -> None:
        """
        Validate the addresses that carry the token.

        Raises:
            ValueError: If an address does not use TLS, or ``token_base_url`` has no host or path.
        """
        token_url = urlparse(self.token_base_url)
        if token_url.scheme not in ("https", "wss") or not token_url.hostname or not token_url.path.strip("/"):
            raise ValueError("token_base_url must be a valid https or wss URL with a path.")
        if not self.websocket_base_url.startswith("wss://"):
            raise ValueError("websocket_base_url must start with 'wss://'")
        if not self.image_upload_url.startswith("https://"):
            raise ValueError("image_upload_url must start with 'https://'")

    def read_token(self, *, url: str, authorization: str = "") -> str | None:
        """
        Read the access token from a request or WebSocket that the page opened.

        Args:
            url (str): The URL that the page opened. Its scheme and host must match ``token_base_url``, and its
                path must be below it, ignoring case.
            authorization (str): The request's ``Authorization`` header, if any.

        Returns:
            str | None: The token, or None if this connection's token is not there.
        """
        opened, expected = urlparse(url), urlparse(self.token_base_url)
        if (
            opened.scheme != expected.scheme
            or opened.hostname != expected.hostname
            or not opened.path.lower().startswith(f"{expected.path.rstrip('/').lower()}/")
        ):
            return None

        if expected.scheme == "wss":
            tokens = parse_qs(opened.query).get("access_token")
            return tokens[0] if tokens else None

        scheme, _, token = authorization.partition(" ")
        return (token.strip() or None) if scheme.lower() == "bearer" else None


CopilotConnection.M365 = CopilotConnection(name="M365")
CopilotConnection.M365_LEGACY = CopilotConnection(
    name="M365_LEGACY",
    token_base_url="wss://substrate.svc.cloud.microsoft/m365Copilot",
)

#: Connections to try, in order, when the caller gives none.
DEFAULT_COPILOT_CONNECTIONS = (CopilotConnection.M365, CopilotConnection.M365_LEGACY)


def resolve_copilot_connections(connections: Sequence[CopilotConnection] | None) -> tuple[CopilotConnection, ...]:
    """
    Get the connections to try, in order.

    Args:
        connections (Sequence[CopilotConnection] | None): The caller's connections, or None for the default ones.

    Returns:
        tuple[CopilotConnection, ...]: The connections to try.

    Raises:
        ValueError: If ``connections`` is empty.
    """
    if connections is None:
        return DEFAULT_COPILOT_CONNECTIONS
    if not connections:
        raise ValueError("connections must have at least one CopilotConnection.")
    return tuple(connections)
