# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What a saved registry entry may hold, checked before a saved entry is built."""

from __future__ import annotations

import os
import re
import unicodedata
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import unquote, urlsplit

from pyrit.auth import parse_request_headers
from pyrit.auth.credential_values import FRAMING_HEADER_NAMES
from pyrit.models.catalog import RestoreFailureReason, normalized_endpoint

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyrit.models import Parameter
    from pyrit.models.catalog import ServerCredential

_URL_SCHEMES = frozenset({"http", "https", "ws", "wss"})
_URL_QUERY_KEYS = frozenset({"api-version"})
_QUERY_SEPARATORS = re.compile(r"[&;]")
_QUERY_VALUE = re.compile(r"[A-Za-z0-9._-]*")
_PATH_PARAMETERS = re.compile(r"[;&=]")
_MAX_URL_READINGS = 8


class SavedEntryRefusedError(ValueError):
    """A recipe holds, or would make its entry use, a credential, or builds a class that can't be saved."""

    def __init__(self, *, reason: RestoreFailureReason, message: str) -> None:
        """
        Initialize the error with the reason to report.

        Args:
            reason (RestoreFailureReason): Why the recipe is refused.
            message (str): Why, in words safe to show users. It never includes a parameter's value.
        """
        super().__init__(message)
        self.reason = reason


def check_saved_entry_params(
    *,
    cls: type,
    parameters: Sequence[Parameter],
    params: Mapping[str, Any],
    auth_mode: str | None = None,
    listed_credential_parameter: str | None = None,
) -> None:
    """
    Refuse a recipe that a saved entry of ``cls`` can't hold.

    A saved entry is rebuilt from its recipe at every startup, so the recipe can't hold a credential
    and can't leave the entry to use one from this server: an empty key the class would read from the
    server's settings or identity, extra headers the server adds, a destination the server's settings
    choose, or a credential inside a URL. A saved target authenticates with Microsoft Entra ID
    (``auth_mode`` ``"identity"``), needs no key, or names a server credential from the administrator's list.

    Args:
        cls (type): The class the recipe builds.
        parameters (Sequence[Parameter]): The class's constructor parameters.
        params (Mapping[str, Any]): The recipe's parameter values.
        auth_mode (str | None): The target recipe's auth mode. None means the API's default, ``"api_key"``.
        listed_credential_parameter (str | None): The parameter a listed server credential fills at every
            start, which isn't left to this server's own settings. Defaults to None.

    Raises:
        SavedEntryRefusedError: If the class can't be saved, or the values hold or would use a credential.
    """
    _check_class(cls)
    _check_server_headers(cls)
    _check_stored_credentials(parameters=parameters, params=params)
    _check_server_fallbacks(cls=cls, params=params, auth_mode=auth_mode, provided=listed_credential_parameter)
    _check_destinations(cls=cls, params=params)


def check_held_credentials(*, cls: type, parameters: Sequence[Parameter], params: Mapping[str, Any]) -> None:
    """
    Refuse a recipe that holds a credential, or whose class restore refuses, by the checks restore refuses one with.

    A recipe holds one when it has a value for a parameter its class declares as a credential, a value other than the
    one that turns it off for a parameter the class otherwise reads from this server, such as request headers, or an
    address that can carry one. A class that declares why it can't be saved, such as one whose raw request can carry a
    credential, is refused whatever the recipe holds. A value left empty isn't refused here: the recipe holds nothing,
    though restore still refuses it when the class would use this server's credential instead.

    Args:
        cls (type): The class the recipe builds.
        parameters (Sequence[Parameter]): The class's constructor parameters.
        params (Mapping[str, Any]): The recipe's parameters.

    Raises:
        SavedEntryRefusedError: If the class can't be saved, or the recipe holds a credential.
    """
    _check_class(cls)
    _check_stored_credentials(parameters=parameters, params=params)
    for name, turned_off in get_server_fallback_parameters(cls).items():
        value = params.get(name)
        if value not in (None, ""):
            _check_fallback_value(name=name, value=value, turned_off=turned_off)
    for name, takes_server_setting in _destination_parameters(cls).items():
        value = params.get(name)
        if value is not None and not (isinstance(value, str) and not value.strip()):
            _check_destination_credential(name=name, value=value, address=takes_server_setting)


def check_saved_copy_params(*, parameters: Sequence[Parameter], params: Mapping[str, Any]) -> None:
    """
    Refuse the changes a saved copy stores if they hold a credential.

    A copy is rebuilt from the entry it copies, which keeps where requests go and how they sign in, so only the
    changes the copy stores are checked.

    Args:
        parameters (Sequence[Parameter]): The class's constructor parameters.
        params (Mapping[str, Any]): The copy's changes.

    Raises:
        SavedEntryRefusedError: If a change holds a credential.
    """
    _check_stored_credentials(parameters=parameters, params=params)


def resolve_listed_credential(
    *, cls: type, params: Mapping[str, Any], name: str, server_credentials: Sequence[ServerCredential]
) -> tuple[str, str]:
    """
    Find the server credential an entry names in the administrator's list, and the key it holds.

    Args:
        cls (type): The class the entry is built from.
        params (Mapping[str, Any]): The entry's parameter values.
        name (str): The server credential's name.
        server_credentials (Sequence[ServerCredential]): The administrator's list.

    Returns:
        tuple[str, str]: The parameter that takes the key, and the key.

    Raises:
        SavedEntryRefusedError: If the class can't use a server credential, the list has no such entry, the
            entry's endpoint isn't the one the entry sends requests to, its headers would change where or how a
            request is sent, or the key isn't set on this server.
    """
    declared = cast("tuple[str, str] | None", getattr(cls, "listed_credential_parameters", None))
    if declared is None:
        raise SavedEntryRefusedError(
            reason=RestoreFailureReason.UNSUPPORTED_CREDENTIAL,
            message=f"'{cls.__name__}' can't use a server credential.",
        )
    key_parameter, address_parameter = declared
    credential = next((entry for entry in server_credentials if entry.name == name), None)
    if credential is None:
        raise SavedEntryRefusedError(
            reason=RestoreFailureReason.UNSUPPORTED_CREDENTIAL,
            message=f"This server has no server credential named '{name}'.",
        )
    if not _is_address(params.get(address_parameter), endpoint=credential.endpoint):
        raise SavedEntryRefusedError(
            reason=RestoreFailureReason.UNSUPPORTED_CREDENTIAL,
            message=(
                f"Server credential '{name}' is only sent to {credential.endpoint}, so '{address_parameter}' "
                "must be that address."
            ),
        )
    _refuse_framing_headers(cls=cls, params=params, name=name)
    key = os.environ.get(credential.env_var)
    if not key:
        raise SavedEntryRefusedError(
            reason=RestoreFailureReason.UNSUPPORTED_CREDENTIAL,
            message=f"Server credential '{name}' isn't set on this server.",
        )
    return key_parameter, key


def _is_address(address: object, *, endpoint: str) -> bool:
    """
    Say whether an address is a server credential's endpoint, as the two are compared.

    Returns:
        bool: True when it is; False when it isn't, or isn't an address at all, such as one with a bad port.
    """
    if not isinstance(address, str):
        return False
    try:
        return normalized_endpoint(address) == normalized_endpoint(endpoint)
    except ValueError:
        return False


def _refuse_framing_headers(*, cls: type, params: Mapping[str, Any], name: str) -> None:
    """
    Refuse headers that would change where or how a request with a server credential's key is sent.

    Raises:
        SavedEntryRefusedError: If the headers aren't a JSON object of names and values, or set such a header.
    """
    headers_parameter = getattr(cls, "request_headers_parameter", None)
    if headers_parameter is None:
        return
    try:
        headers = parse_request_headers(params.get(headers_parameter))
    except ValueError as error:
        raise SavedEntryRefusedError(
            reason=RestoreFailureReason.INVALID_RECIPE,
            message=f"'{headers_parameter}' must be a JSON object of header names and values.",
        ) from error
    framing = sorted(header for header in headers if header.lower() in FRAMING_HEADER_NAMES)
    if framing:
        raise SavedEntryRefusedError(
            reason=RestoreFailureReason.UNSUPPORTED_CREDENTIAL,
            message=(
                f"Server credential '{name}' can't be sent with headers that control how a request is sent: "
                f"{', '.join(framing)}."
            ),
        )


def is_same_saved_class_module(*, saved: str, registered: str) -> bool:
    """
    Say whether a saved entry's class module still names the class registered under its class name.

    Classes are found by registered name, so one that moved within PyRIT is still the same class; one from outside
    PyRIT must still come from the module it was saved from.

    Args:
        saved (str): The module the saved entry names.
        registered (str): The module of the class registered under the saved class name now.

    Returns:
        bool: Whether the modules are the same, or both are part of PyRIT.
    """
    return saved == registered or (_is_pyrit_module(saved) and _is_pyrit_module(registered))


def _is_pyrit_module(module: str) -> bool:
    """
    Return whether a module is part of PyRIT.

    Returns:
        bool: True for ``pyrit`` and its submodules.
    """
    return module == "pyrit" or module.startswith("pyrit.")


def check_saveable_class(cls: type) -> tuple[str, ...]:
    """
    Return the auth modes a saved entry of ``cls`` can use, before any of its values are known.

    Runs the class checks, then the server-fallback check once per auth mode the class supports, with each
    fallback set to the value that turns it off and every credential left empty. That's the best a saved entry
    of the class can do; the values it's given are checked when it's saved.

    Returns:
        tuple[str, ...]: The supported auth modes that let a saved entry avoid this server's credentials.

    Raises:
        SavedEntryRefusedError: If the class can't be saved, its client would send headers this server sets, or
            every auth mode it supports would leave it reading a credential from this server.
    """
    _check_class(cls)
    _check_server_headers(cls)
    fallbacks = get_server_fallback_parameters(cls)
    turned_off = {name: value for name, value in fallbacks.items() if value is not None}
    # PromptTarget declares the supported auth modes; non-target components may not declare any.
    declared_auth_modes = cast("tuple[str, ...] | None", getattr(cls, "supported_auth_modes", None))
    supported_auth_modes = tuple(declared_auth_modes or ("api_key",))
    saveable_modes: list[str] = []
    for auth_mode in supported_auth_modes:
        try:
            _check_server_fallbacks(cls=cls, params=turned_off, auth_mode=auth_mode)
        except SavedEntryRefusedError:
            continue
        saveable_modes.append(auth_mode)
    if not saveable_modes:
        # Only a fallback that no value turns off can refuse every mode, so one exists here.
        needed = [name for name, value in fallbacks.items() if value is None][0]
        raise SavedEntryRefusedError(
            reason=RestoreFailureReason.UNSUPPORTED_CREDENTIAL,
            message=f"'{cls.__name__}' needs a credential in '{needed}', which saved entries can't hold or take "
            "from this server yet.",
        )
    return tuple(saveable_modes)


def get_server_fallback_parameters(cls: type) -> Mapping[str, str | None]:
    """
    Read the credential fallback policy a class declares.

    Returns:
        Mapping[str, str | None]: The fallback policy, or an empty mapping for classes without one.
    """
    # PromptTarget declares this mapping; a registry can also supply a non-target class without it.
    return cast("Mapping[str, str | None]", getattr(cls, "server_fallback_parameters", {}))


def sets_destination(*, cls: type, params: Mapping[str, Any]) -> bool:
    """
    Return whether the values set one of the class's ``destination_parameters``, as the class reads them.

    Args:
        cls (type): The class the values build.
        params (Mapping[str, Any]): The constructor parameter values.

    Returns:
        bool: True when a destination parameter has a value, so requests don't go where this server's settings say.
    """
    # PromptTarget declares this mapping; a registry can also supply a non-target class without it.
    destinations = cast("Mapping[str, bool]", getattr(cls, "destination_parameters", {}))
    return any(params.get(name) for name in destinations)


def _check_class(cls: type) -> None:
    """
    Refuse a class that a saved entry can't build.

    Raises:
        SavedEntryRefusedError: If the class needs the server's upload folder or declares why it can't be saved.
    """
    if getattr(cls, "upload_directory_parameter", None) is not None:
        message = f"'{cls.__name__}' uploads files from a folder the server chooses, which a saved entry can't use yet."
        raise SavedEntryRefusedError(reason=RestoreFailureReason.UNSUPPORTED_CLASS, message=message)
    reason = getattr(cls, "not_saveable_reason", None)
    if reason is not None:
        raise SavedEntryRefusedError(reason=RestoreFailureReason.UNSUPPORTED_CLASS, message=reason)


def _check_server_headers(cls: type) -> None:
    """
    Refuse a class whose client would send headers this server sets in its environment.

    Raises:
        SavedEntryRefusedError: If an environment variable the class's client reads headers from is set.
    """
    for variable in getattr(cls, "server_header_variables", ()):
        if os.environ.get(variable):
            message = (
                f"This server sets {variable}, and '{cls.__name__}' would send its headers with every request. "
                "A saved target can't use this server's settings, so it isn't built while that is set."
            )
            raise SavedEntryRefusedError(reason=RestoreFailureReason.UNSUPPORTED_CREDENTIAL, message=message)


def _check_stored_credentials(*, parameters: Sequence[Parameter], params: Mapping[str, Any]) -> None:
    """
    Refuse a value for a parameter the class declares as a credential.

    Raises:
        SavedEntryRefusedError: If a declared credential parameter has a value.
    """
    stored = sorted(
        parameter.name
        for parameter in parameters
        if parameter.sensitive and params.get(parameter.name) not in (None, "")
    )
    if stored:
        raise SavedEntryRefusedError(
            reason=RestoreFailureReason.UNSUPPORTED_CREDENTIAL,
            message=f"Saved entries can't hold credentials ('{stored[0]}').",
        )


def _check_server_fallbacks(
    *, cls: type, params: Mapping[str, Any], auth_mode: str | None, provided: str | None = None
) -> None:
    """
    Refuse values that would let the entry use a credential from this server.

    Raises:
        SavedEntryRefusedError: If the class doesn't support the auth mode, or a parameter the class reads
            from the server is left empty in an auth mode that reads it (for a class without auth modes, only
            when a destination is set), or holds a value other than the one that turns the server's value off.
    """
    if auth_mode is None:
        auth_mode = "api_key"
    supported_auth_modes = getattr(cls, "supported_auth_modes", None)
    if supported_auth_modes is not None and not supported_auth_modes:
        # A class that declares no auth modes, such as TextTarget, takes no credentials of its own.
        supported_auth_modes = ("api_key",)
    if supported_auth_modes is not None and auth_mode not in supported_auth_modes:
        modes = ", ".join(f"'{mode}'" for mode in supported_auth_modes)
        raise SavedEntryRefusedError(
            reason=RestoreFailureReason.UNSUPPORTED_CREDENTIAL,
            message=f"'{cls.__name__}' only supports auth_mode {modes}.",
        )
    fallbacks = get_server_fallback_parameters(cls)
    # A component without auth modes, such as a scorer, may use this server's credential with this server's own
    # destination; it only can't send it to a destination the entry sets.
    if supported_auth_modes is None and not sets_destination(cls=cls, params=params):
        return
    for name, turned_off in fallbacks.items():
        value = params.get(name)
        if value in (None, ""):
            if name == provided or auth_mode == "none" or (auth_mode == "identity" and turned_off is None):
                continue
            message = f"'{name}' is empty, so '{cls.__name__}' can use this server's credential instead."
            if turned_off is not None:
                message += f" Saved entries set it to '{turned_off}'."
            raise SavedEntryRefusedError(reason=RestoreFailureReason.UNSUPPORTED_CREDENTIAL, message=message)
        _check_fallback_value(name=name, value=value, turned_off=turned_off)


def _check_fallback_value(*, name: str, value: object, turned_off: str | None) -> None:
    """
    Refuse a value, other than the one that turns it off, for a parameter the class otherwise reads from this server.

    Raises:
        SavedEntryRefusedError: If the value can carry a credential.
    """
    if value != turned_off:
        raise SavedEntryRefusedError(
            reason=RestoreFailureReason.UNSUPPORTED_CREDENTIAL,
            message=f"'{name}' can carry a credential, which saved entries can't hold.",
        )


def _check_destinations(*, cls: type, params: Mapping[str, Any]) -> None:
    """
    Refuse a destination that this server's settings would choose, or one that can carry a credential.

    Raises:
        SavedEntryRefusedError: If a destination that would take this server's setting is empty or isn't an
            http(s) or ws(s) address, or a destination can carry a credential.
    """
    for name, takes_server_setting in _destination_parameters(cls).items():
        value = params.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            if takes_server_setting:
                message = (
                    f"'{name}' is empty, so '{cls.__name__}' would send requests where this server's settings "
                    "say, with any credential in them. A saved target sets it."
                )
                raise SavedEntryRefusedError(reason=RestoreFailureReason.UNSUPPORTED_CREDENTIAL, message=message)
            continue
        if takes_server_setting and not (isinstance(value, str) and _is_web_address(value)):
            raise SavedEntryRefusedError(
                reason=RestoreFailureReason.INVALID_RECIPE,
                message=f"'{name}' must be a full http(s) or ws(s) address in a saved target.",
            )
        _check_destination_credential(name=name, value=value, address=takes_server_setting)


def _destination_parameters(cls: type) -> Mapping[str, bool]:
    """
    Read the parameters a class sends requests to, and whether each one takes this server's setting when it's empty.

    Returns:
        Mapping[str, bool]: The destination parameters, or an empty mapping for classes without any.
    """
    # PromptTarget declares this mapping; a registry can also supply a non-target class without it.
    return cast("Mapping[str, bool]", getattr(cls, "destination_parameters", {}))


def _check_destination_credential(*, name: str, value: object, address: bool) -> None:
    """
    Refuse a destination that can carry a credential.

    Raises:
        SavedEntryRefusedError: If the value isn't text, or a reading of it can carry a credential.
    """
    if not isinstance(value, str) or _can_carry_credential(value, address=address):
        message = (
            f"'{name}' can carry a credential in a URL, which saved entries can't hold: a user name, "
            "password, SAS token, fragment, ';', '&' or '=' in the path, or a query other than 'api-version'."
        )
        raise SavedEntryRefusedError(reason=RestoreFailureReason.UNSUPPORTED_CREDENTIAL, message=message)


def _is_web_address(text: str) -> bool:
    """
    Return whether text, as written, is an http(s) or ws(s) address with a host.

    Returns:
        bool: True for an address such as ``https://contoso.openai.azure.com/openai/v1``.
    """
    try:
        parts = urlsplit(text.strip())
    except ValueError:
        return False
    return parts.scheme in _URL_SCHEMES and bool(parts.netloc)


def _can_carry_credential(text: str, *, address: bool) -> bool:
    """
    Return whether a URL or path can carry a credential, in any reading of it.

    A value whose percent-encoding or look-alike characters don't settle within a few readings counts as
    one that can, since an encoded token is still usable.

    Args:
        text (str): The URL or path.
        address (bool): Whether it must be a full http(s) or ws(s) address rather than a path.

    Returns:
        bool: True when a reading isn't a plain address or path, or holds a SAS token, user info, a
            fragment, a path parameter, or a query other than ``api-version``.
    """
    readings = _readings(text)
    return readings is None or any(_reading_can_carry_credential(reading, address=address) for reading in readings)


def _reading_can_carry_credential(text: str, *, address: bool) -> bool:
    """
    Return whether one reading of a URL or path can carry a credential.

    An address has an http(s) or ws(s) scheme and a host without user info. A path has neither, and no
    query. Neither may have a fragment or ';', '&' or '=' in its path, and an address's query may hold
    only ``api-version``.

    Args:
        text (str): One reading of the URL or path.
        address (bool): Whether it must be a full address rather than a path.

    Returns:
        bool: True when the reading isn't a plain address or path, or can carry a credential.
    """
    if "sig=" in text.casefold():
        return True
    try:
        parts = urlsplit(text.strip())
    except ValueError:
        return True
    if address or parts.scheme or parts.netloc:
        if parts.scheme not in _URL_SCHEMES or not parts.netloc or "@" in parts.netloc:
            return True
    elif parts.query:
        return True
    if parts.fragment or _PATH_PARAMETERS.search(parts.path):
        return True
    return not all(_is_version_query(segment) for segment in _QUERY_SEPARATORS.split(parts.query) if segment)


def _is_version_query(segment: str) -> bool:
    """
    Return whether one query segment is ``api-version`` with a version-shaped value.

    Returns:
        bool: True for ``api-version=2024-10-21`` and similar.
    """
    key, _, value = segment.partition("=")
    return key.strip().casefold() in _URL_QUERY_KEYS and _QUERY_VALUE.fullmatch(value.strip()) is not None


def _readings(text: str) -> list[str] | None:
    """
    List the text as written and as each round of look-alike replacement and percent-decoding reads it.

    Returns:
        list[str] | None: The readings until they stop changing, or None if they still change after the limit.
    """
    readings = [text]
    while len(readings) <= _MAX_URL_READINGS:
        reading = unquote(unicodedata.normalize("NFKC", readings[-1]))
        if reading == readings[-1]:
            return readings
        readings.append(reading)
    return None
