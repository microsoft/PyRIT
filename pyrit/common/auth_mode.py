# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Canonical credential-selection mode shared by auth resolvers and targets.

Lives in ``pyrit.common`` rather than ``pyrit.prompt_target`` because
``pyrit.auth`` resolvers consume it and must not depend on the target layer.

Not to be confused with ``pyrit.cli._auth.AuthMode``, which names the *Azure
credential flow* the CLI should use (``"auto"`` / ``"azure_cli"`` /
``"device_code"`` / ``"none"``).
"""

import os
from collections.abc import Sequence
from typing import Literal, cast

__all__ = ["AUTH_MODES", "AuthMode", "resolve_auth_mode"]

#: How a component chooses its credential.
#:
#: ``identity`` is an explicit caller choice: the key and its environment variable are
#: skipped entirely and the component authenticates with an ambient Azure identity
#: (e.g. a Microsoft Entra ID token minted for its own endpoint).
#:
#: ``api_key`` resolves a key from the explicit argument or the component's API key
#: environment variable, and raises when neither is available. It never falls back to an
#: ambient Azure identity.
#:
#: ``none`` is for endpoints that need no credential, such as a local OpenAI-compatible
#: server. The component reads no key and mints no token. Only components that list it in
#: ``supported_auth_modes`` accept it.
AuthMode = Literal["api_key", "identity", "none"]

AUTH_MODES: tuple[AuthMode, ...] = ("api_key", "identity", "none")


def resolve_auth_mode(
    *,
    component_type: type[object],
    auth_mode: AuthMode | None,
    credential: object,
    environment_variable: str | None,
    supported_auth_modes: Sequence[AuthMode] = AUTH_MODES,
) -> AuthMode:
    """
    Decide how a component authenticates.

    A mode from the caller or an initializer default comes first. Without one, a credential the caller
    passed is used, whatever the environment says. Then comes the environment variable, and last ``"api_key"``.

    Args:
        component_type (type[object]): The component's class, named in the error.
        auth_mode (AuthMode | None): The mode from the caller or an initializer default.
        credential (object): The API key, token provider, or SAS token the caller passed. An empty one
            doesn't choose the mode.
        environment_variable (str | None): The variable that holds the component's mode. A blank value
            counts as unset. None when the component has no variable.
        supported_auth_modes (Sequence[AuthMode]): The modes the component supports. Defaults to all.

    Returns:
        AuthMode: The mode to use.

    Raises:
        ValueError: If the mode, from either source, isn't one the component supports.
    """
    if auth_mode is not None:
        if auth_mode not in supported_auth_modes:
            raise ValueError(
                f"{component_type.__name__} does not support auth_mode={auth_mode!r}. "
                f"Use one of: {', '.join(supported_auth_modes)}."
            )
        return auth_mode
    if credential or environment_variable is None:
        return "api_key"
    configured = os.environ.get(environment_variable)
    if not configured:
        return "api_key"
    if configured not in supported_auth_modes:
        # The value isn't shown, because someone may have pasted a key into the wrong variable.
        raise ValueError(f"{environment_variable} must be one of: {', '.join(supported_auth_modes)}.")
    return cast("AuthMode", configured)
