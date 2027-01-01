# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.auth import CopilotConnection
from pyrit.auth.copilot_connection import DEFAULT_COPILOT_CONNECTIONS, resolve_copilot_connections


@pytest.mark.parametrize(
    "path",
    [
        "m365Copilot/Chathub",
        "m365Copilot/StreamHub",
        "m365copilot/chathub",
        "M365COPILOT/STREAMHUB",
    ],
)
def test_legacy_reads_token_from_websocket_url(path: str) -> None:
    url = f"wss://substrate.svc.cloud.microsoft/{path}/user@tenant?access_token=MiXeD%2BToken%2FValue%3D&source=Web"

    assert CopilotConnection.M365_LEGACY.read_token(url=url) == "MiXeD+Token/Value="


@pytest.mark.parametrize(
    "url",
    [
        "ws://substrate.svc.cloud.microsoft/m365Copilot/Chathub/user@tenant?access_token=test-token",
        "https://substrate.svc.cloud.microsoft/m365Copilot/StreamHub/user@tenant?access_token=test-token",
        "wss://evil.example/m365Copilot/Chathub/user@tenant?access_token=test-token",
        "wss://substrate.svc.cloud.microsoft.evil.example/m365Copilot/StreamHub/user@tenant?access_token=test-token",
        "wss://not-substrate.svc.cloud.microsoft/m365Copilot/StreamHub/user@tenant?access_token=test-token",
        "wss://substrate.svc.cloud.microsoft/other/path?access_token=test-token",
        "wss://substrate.svc.cloud.microsoft/M365COPILOTOther/StreamHub/user@tenant?access_token=test-token",
        "wss://substrate.svc.cloud.microsoft/other/m365Copilot/StreamHub/user@tenant?access_token=test-token",
        "wss://substrate.svc.cloud.microsoft/m365Copilot?access_token=test-token",
        "wss://substrate.svc.cloud.microsoft/m365Copilot/Chathub/user@tenant",
        "wss://substrate.svc.cloud.microsoft/m365Copilot/StreamHub/user@tenant?access_token=",
        "wss://substrate.svc.cloud.microsoft/m365Copilot/StreamHub/user@tenant?ACCESS_TOKEN=test-token",
    ],
)
def test_legacy_ignores_other_websocket_urls(url: str) -> None:
    assert CopilotConnection.M365_LEGACY.read_token(url=url, authorization="Bearer test-token") is None


@pytest.mark.parametrize("path", ["m365Copilot/EventListener/Client", "M365COPILOT/Any"])
@pytest.mark.parametrize("scheme", ["Bearer", "bearer"])
def test_m365_reads_token_from_request_header(path: str, scheme: str) -> None:
    url = f"https://substrate.office.com/{path}?access_token=not-this-one"

    assert CopilotConnection.M365.read_token(url=url, authorization=f"{scheme} MiXeD-Token") == "MiXeD-Token"


@pytest.mark.parametrize(
    "url,authorization",
    [
        ("http://substrate.office.com/m365Copilot/Client", "Bearer test-token"),
        ("wss://substrate.office.com/m365Copilot/Client", "Bearer test-token"),
        ("https://substrate.office.com.evil.example/m365Copilot/Client", "Bearer test-token"),
        ("https://graph.microsoft.com/m365Copilot/Client", "Bearer test-token"),
        ("https://substrate.office.com/search/api/v1/suggestions", "Bearer test-token"),
        ("https://substrate.office.com/m365CopilotOther/Client", "Bearer test-token"),
        ("https://substrate.office.com/m365Copilot", "Bearer test-token"),
        ("https://substrate.office.com/m365Copilot/Client", ""),
        ("https://substrate.office.com/m365Copilot/Client", "Bearer "),
        ("https://substrate.office.com/m365Copilot/Client", "Basic test-token"),
    ],
)
def test_m365_ignores_other_requests(url: str, authorization: str) -> None:
    assert CopilotConnection.M365.read_token(url=url, authorization=authorization) is None


@pytest.mark.parametrize("token_base_url", ["https://copilot.example/CuStOm/", "https://copilot.example/custom"])
def test_custom_token_base_url_replaces_the_default(token_base_url: str) -> None:
    connection = CopilotConnection(name="custom", token_base_url=token_base_url)

    assert connection.read_token(url="https://copilot.example/custom/api", authorization="Bearer token") == "token"
    assert connection.read_token(url="https://copilot.example/customOther/api", authorization="Bearer token") is None
    assert (
        connection.read_token(url="https://substrate.office.com/m365Copilot/Client", authorization="Bearer token")
        is None
    )


def test_presets_differ_only_in_where_the_token_is() -> None:
    m365, legacy = CopilotConnection.M365, CopilotConnection.M365_LEGACY

    assert (m365.copilot_url, m365.websocket_base_url, m365.image_upload_url) == (
        legacy.copilot_url,
        legacy.websocket_base_url,
        legacy.image_upload_url,
    )
    assert m365.token_base_url.startswith("https://")
    assert legacy.token_base_url.startswith("wss://")


@pytest.mark.parametrize(
    "setting,value",
    [
        ("token_base_url", "http://copilot.example/api"),
        ("token_base_url", "https://copilot.example"),
        ("token_base_url", "wss:///m365Copilot"),
        ("websocket_base_url", "ws://copilot.example/hub"),
        ("image_upload_url", "http://copilot.example/upload"),
    ],
)
def test_init_rejects_addresses_that_would_expose_the_token(setting: str, value: str) -> None:
    with pytest.raises(ValueError, match=setting):
        CopilotConnection(name="custom", **{setting: value})


def test_resolve_connections_defaults_to_current_page_then_older_one() -> None:
    assert resolve_copilot_connections(None) == (CopilotConnection.M365, CopilotConnection.M365_LEGACY)
    assert resolve_copilot_connections(None) is DEFAULT_COPILOT_CONNECTIONS


def test_resolve_connections_keeps_the_callers_order() -> None:
    connections = [CopilotConnection.M365_LEGACY, CopilotConnection.M365]

    assert resolve_copilot_connections(connections) == tuple(connections)


def test_resolve_connections_rejects_empty_list() -> None:
    with pytest.raises(ValueError, match="at least one CopilotConnection"):
        resolve_copilot_connections([])
