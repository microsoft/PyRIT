# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


import base64
import contextlib
import email
import functools
import hashlib
import json
import logging
import re
from collections.abc import Callable
from typing import Any, ClassVar, Self
from urllib.parse import parse_qsl, unquote_plus, urlencode, urlsplit

import httpx

from pyrit.exceptions import (
    CONTENT_FILTER_MARKERS,
    RateLimitException,
    handle_bad_request_exception,
    pyrit_target_retry,
)
from pyrit.models import (
    ComponentIdentifier,
    Message,
    MessagePiece,
    construct_response_from_request,
)
from pyrit.prompt_target.common.discover_target_capabilities import _redact_secret_values
from pyrit.prompt_target.common.prompt_target import PromptTarget
from pyrit.prompt_target.common.target_configuration import TargetConfiguration
from pyrit.prompt_target.common.target_trace_config import TargetTraceConfig, request_trace_headers
from pyrit.prompt_target.common.utils import limit_requests_per_minute

logger = logging.getLogger(__name__)


RequestBody = dict[str, Any] | str


@functools.cache
def _httpx_default_headers() -> dict[str, str]:
    """
    Get the headers httpx adds to every client, so identity can tell them apart from configured ones.

    Returns:
        dict[str, str]: The default client headers, keyed by lower-case name.
    """
    with httpx.Client(transport=httpx.BaseTransport(), trust_env=False) as client:
        return dict(client.headers.items())


def _url_as_sent(*, url: str, method: str, client_params: httpx.QueryParams) -> httpx.URL:
    """
    Resolve the URL a client with these query parameters sends for a request to ``url``.

    httpx replaces the request's query with non-empty client parameters, so the parameters that reach
    the endpoint depend on both.

    Args:
        url (str): The request URL from the template.
        method (str): The request method.
        client_params (httpx.QueryParams): The client's query parameters.

    Returns:
        httpx.URL: The URL the request is sent to.
    """
    with httpx.Client(params=client_params, transport=httpx.BaseTransport(), trust_env=False) as client:
        return client.build_request(method, url).url


class HTTPTarget(PromptTarget):
    """
    HTTP_Target is for endpoints that do not have an API and instead require HTTP request(s) to send a prompt.

    """

    not_saveable_reason: ClassVar[str | None] = "Its raw HTTP request can carry credentials."

    # Recorded in the identifier: increment it when the handling of error statuses changes.
    _ERROR_STATUS_VERSION: ClassVar[int] = 1

    _CREDENTIAL_HEADERS: ClassVar[frozenset[str]] = frozenset(
        {
            "authorization",
            "proxy-authorization",
            "x-api-key",
            "api-key",
            "ocp-apim-subscription-key",
            "cookie",
            "set-cookie",
        }
    )

    _CREDENTIAL_QUERY_NAME_TOKENS: ClassVar[frozenset[str]] = frozenset(
        {
            "key",
            "keys",
            "token",
            "tokens",
            "secret",
            "secrets",
            "password",
            "passwords",
            "passwd",
            "pwd",
            "auth",
            "authorization",
            "credential",
            "credentials",
            "sig",
            "signature",
            "signatures",
            "jwt",
            "assertion",
            "assertions",
            "bearer",
            "apikey",
            "oauth",
        }
    )

    @classmethod
    def _is_sensitive_query_param(cls, key: str) -> bool:
        # Match credential parameter names by word, not by substring: `design`
        # contains "sig" and `author` contains "auth", but neither is a
        # credential, and stripping them collapses distinct URLs into one
        # identifier. Splitting on non-alphanumeric separators and on camelCase
        # word boundaries keeps compound credential names (`api_key`,
        # `client_secret`, `access_token`, `accessToken`, `clientSecret`)
        # sensitive while leaving unrelated names intact. A word that ends in a
        # credential term counts too, since names such as `authtoken` have no boundary.
        words = re.split(r"[^a-zA-Z0-9]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", key)
        if any(word.lower().endswith(tuple(cls._CREDENTIAL_QUERY_NAME_TOKENS)) for word in words):
            return True
        return key.lower() in {"code", "pass"}

    @classmethod
    def _is_credential_header(cls, name: str) -> bool:
        # Header names arrive lower-cased, so compound names such as `accesstoken` or `clientsecret`
        # have no camelCase boundary; match words that end in a credential term instead.
        name = name.lower()
        if name in cls._CREDENTIAL_HEADERS:
            return True
        words = (word for word in re.split(r"[^a-z0-9]+", name) if word)
        return any(word.endswith(term) for word in words for term in cls._CREDENTIAL_QUERY_NAME_TOKENS)

    @classmethod
    def _redact_url_for_identifier(cls, url: httpx.URL | str) -> str:
        parsed_url = httpx.URL(url) if not isinstance(url, httpx.URL) else url
        # The fragment is never part of the HTTP request target, and can carry
        # credentials (e.g. '#access_token=...'), so it is dropped entirely.
        cleaned_url = parsed_url.copy_with(username=None, password=None, fragment=None)
        if cleaned_url.query:
            query_items = [(k, v) for k, v in cleaned_url.params.multi_items() if not cls._is_sensitive_query_param(k)]
            new_query = urlencode(query_items) if query_items else None
            cleaned_url = cleaned_url.copy_with(query=new_query.encode("ascii") if new_query else None)
        return str(cleaned_url)

    @classmethod
    def _sent_credentials(cls, request: httpx.Request) -> list[str]:
        """
        Get the credential values a request carries in its URL, headers and body.

        Args:
            request (httpx.Request): The request.

        Returns:
            list[str]: The values, both as sent and URL-decoded.
        """
        # Either half can be the key, as in `https://key:x-oauth-basic@host`.
        url_values = request.url.userinfo.decode("ascii").split(":", 1)
        for parameter in request.url.query.decode("ascii").split("&"):
            name, _, value = parameter.partition("=")
            if cls._is_sensitive_query_param(unquote_plus(name)):
                url_values.append(value)

        header_values: list[str] = []
        for name, value in request.headers.multi_items():
            if name == "cookie":
                header_values += [cookie.partition("=")[2].strip(' "') for cookie in value.split(";")]
            elif cls._is_credential_header(name):
                # `Bearer <token>` can be echoed without its scheme.
                header_values += [value, *value.split()[-1:]]
                scheme, _, encoded = value.partition(" ")
                if scheme.lower() == "basic":
                    with contextlib.suppress(ValueError):
                        header_values += base64.b64decode(encoded).decode("utf-8").split(":", 1)
        return [
            *url_values,
            *(unquote_plus(value) for value in url_values),
            *header_values,
            *cls._sent_body_credentials(request),
        ]

    @classmethod
    def _sent_body_credentials(cls, request: httpx.Request) -> list[str]:
        """
        Get the text values a JSON, form or multipart body sends under a credential name, at any depth.

        Args:
            request (httpx.Request): The request.

        Returns:
            list[str]: The values. Empty for any other body, and for a streamed one, which is only a file upload.
        """
        try:
            content = request.content
        except httpx.RequestNotRead:
            return []
        content_type = request.headers.get("content-type", "")
        fields: list[tuple[str, Any]] = []
        if content_type.lower().startswith("multipart/"):
            form = email.message_from_bytes(f"Content-Type: {content_type}\n\n".encode() + content)
            for part in form.walk():
                payload = part.get_payload(decode=True)
                if isinstance(payload, bytes):
                    name = part.get_param("name", failobj="", header="content-disposition")
                    fields.append((str(name), payload.decode("utf-8", errors="replace")))
        else:
            try:
                fields.append(("", json.loads(content)))
            except ValueError:
                fields += parse_qsl(content.decode("utf-8", errors="replace"))

        values: list[str] = []
        while fields:
            name, value = fields.pop()
            if isinstance(value, dict):
                fields += value.items()
            elif isinstance(value, list):
                fields += [(name, item) for item in value]
            elif (
                isinstance(value, str)
                and cls._is_sensitive_query_param(name)
                # In a body, `code` is usually source code, not an OAuth code.
                and name.lower() != "code"
                # In a form, a limit such as `max_tokens=1024` is text too.
                and not (value.isdecimal() and "tokens" in name.lower())
            ):
                # As in a header, the value can be echoed without its scheme.
                values += [value, *value.split()[-1:]]
        return values

    def __init__(
        self,
        *,
        http_request: str,
        prompt_regex_string: str = "{PROMPT}",
        use_tls: bool = True,
        callback_function: Callable[..., Any] | None = None,
        max_requests_per_minute: int | None = None,
        client: httpx.AsyncClient | None = None,
        model_name: str = "",
        follow_redirects: bool = True,
        custom_configuration: TargetConfiguration | None = None,
        trace_config: TargetTraceConfig | None = None,
        **httpx_client_kwargs: Any,
    ) -> None:
        """
        Initialize the HTTPTarget.

        Args:
            http_request (str): the header parameters as a request (i.e., from Burp).
                Pasted Accept-Encoding is ignored so httpx advertises supported response codings.
                Configure encoding preferences on the client or with the headers client kwarg.
            prompt_regex_string (str): the placeholder for the prompt
                (default is {PROMPT}) which will be replaced by the actual prompt.
                make sure to modify the http request to have this included, otherwise it will not be properly replaced!
            use_tls (bool): Whether to use TLS. Defaults to True.
            callback_function (Callable, Optional): Function to parse HTTP response.
            max_requests_per_minute (int, Optional): Maximum number of requests per minute.
            client (httpx.AsyncClient, Optional): Pre-configured httpx client.
            model_name (str): The model name. Defaults to empty string.
            follow_redirects (bool): Whether to follow HTTP redirects. Defaults to True for backward compatibility;
                set to False when redirects are unnecessary or the destination must remain fixed.
                Credential headers are not sent to redirect destinations outside the configured origin.
            custom_configuration (TargetConfiguration, Optional): Override the default configuration for
                this target instance. Defaults to None.
            trace_config: Request tracing configuration. Tracing is disabled by default because an
                arbitrary HTTP endpoint is not known to support W3C trace context. Pass
                ``TargetTraceConfig(enabled=True)`` for an instrumented endpoint.
            **httpx_client_kwargs: Additional keyword arguments for httpx.AsyncClient.

        Raises:
            ValueError: If both client and httpx_client_kwargs are provided.
        """
        # Initialize attributes needed by parse_raw_http_request before calling it
        self._client = client
        self.use_tls = use_tls

        # Parse the URL early to use as endpoint identifier
        # This will fail early if the http_request is malformed
        _, _, endpoint, _, _ = self.parse_raw_http_request(http_request)
        self._destination_origin = self._get_destination_origin(endpoint)

        super().__init__(
            max_requests_per_minute=max_requests_per_minute,
            endpoint=endpoint,
            model_name=model_name,
            custom_configuration=custom_configuration,
            trace_config=trace_config,
        )
        self.http_request = http_request
        self.callback_function = callback_function
        self.prompt_regex_string = prompt_regex_string
        self.follow_redirects = follow_redirects
        self.httpx_client_kwargs = httpx_client_kwargs or {}

        if client and httpx_client_kwargs:
            raise ValueError("Cannot provide both a pre-configured client and additional httpx client kwargs.")

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier with HTTP target-specific parameters.

        The recorded endpoint leaves out credentials, since retry events and attack errors show it.

        Returns:
            ComponentIdentifier: The identifier for this target instance.
        """
        endpoint = httpx.URL(self._endpoint)
        has_credentials = (
            endpoint.userinfo or endpoint.fragment or any(map(self._is_sensitive_query_param, endpoint.params))
        )
        return self._create_identifier(
            # Redacting re-encodes the URL, so an endpoint without credentials is recorded unchanged.
            endpoint=self._redact_url_for_identifier(endpoint) if has_credentials else None,
            params={
                "use_tls": self.use_tls,
                "prompt_regex_string": self.prompt_regex_string,
                "callback_function": getattr(self.callback_function, "__name__", None),
                "follow_redirects": self.follow_redirects,
                "http_request_fingerprint": self._http_request_fingerprint(),
                "error_status_version": self._ERROR_STATUS_VERSION,
            },
        )

    def _http_request_fingerprint(self) -> str:
        """
        Hash what every send asks the endpoint, without its deployment address or credentials.

        The method, encoded path, query, body and effective headers change how the endpoint responds, so
        they belong to the target's identity and to its evaluation identity. Query parameters and
        headers set on an injected client or passed as ``params`` and ``headers`` in the client
        kwargs are merged with the template the same way a send combines them. The scheme, host and
        port are left out, so the same request on another deployment keeps its evaluation identity,
        and so are unchanged httpx default headers. Credential headers and credential query
        parameters are left out so a secret never reaches the identifier and rotating it does not
        change the identity.

        Returns:
            str: The first 16 hex characters of the SHA-256 of the canonical request.
        """
        template_headers, body, url, method, _ = self.parse_raw_http_request(self.http_request)
        if self._client:
            headers: dict[str, str] = {}
            client_params = self._client.params
        else:
            headers = dict(httpx.Headers(self.httpx_client_kwargs.get("headers")).items())
            client_params = httpx.QueryParams(self.httpx_client_kwargs.get("params"))
        headers.update(template_headers)
        default_headers = _httpx_default_headers()
        kept_headers = {
            name: value
            for name, value in headers.items()
            if name != "host" and name not in self._CREDENTIAL_HEADERS and default_headers.get(name) != value
        }
        sent_url = _url_as_sent(url=url, method=method, client_params=client_params)
        kept_query = [
            [name, value] for name, value in sent_url.params.multi_items() if not self._is_sensitive_query_param(name)
        ]
        canonical = json.dumps(
            {
                "method": method,
                "path": sent_url.raw_path.partition(b"?")[0].decode("ascii"),
                "query": kept_query,
                "headers": kept_headers,
                "body": body if isinstance(body, str) else json.dumps(body, sort_keys=True),
            },
            sort_keys=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def with_client(
        cls,
        client: httpx.AsyncClient,
        http_request: str,
        prompt_regex_string: str = "{PROMPT}",
        callback_function: Callable[..., Any] | None = None,
        max_requests_per_minute: int | None = None,
        follow_redirects: bool = True,
        *,
        trace_config: TargetTraceConfig | None = None,
    ) -> Self:
        """
        Alternative constructor that accepts a pre-configured httpx client.

        Parameters:
            client: Pre-configured httpx.AsyncClient instance
            http_request: the header parameters as a request (i.e., from Burp)
            prompt_regex_string: the placeholder for the prompt
            callback_function: function to parse HTTP response
            max_requests_per_minute: Optional rate limiting
            follow_redirects: Whether to follow HTTP redirects. Defaults to True for backward compatibility; set to
                False when redirects are unnecessary or the destination must remain fixed.
            trace_config: Request tracing configuration.

        Returns:
            HTTPTarget: an instance of HTTPTarget
        """
        return cls(
            http_request=http_request,
            prompt_regex_string=prompt_regex_string,
            callback_function=callback_function,
            max_requests_per_minute=max_requests_per_minute,
            client=client,
            follow_redirects=follow_redirects,
            trace_config=trace_config,
        )

    def _inject_prompt_into_request(self, request: MessagePiece) -> str:
        """
        Add the prompt into the URL if the prompt_regex_string is found in the
        http_request.

        Args:
            request: The message piece containing the prompt to inject.

        Returns:
            str: the http request with the prompt added in

        Raises:
            ValueError: If a multiline prompt would be substituted into the request line or headers.
        """
        re_pattern = re.compile(self.prompt_regex_string)
        self._validate_prompt_for_template_context(prompt=request.converted_value, pattern=re_pattern)
        if re.search(self.prompt_regex_string, self.http_request):
            http_request_w_prompt = re_pattern.sub(lambda m: request.converted_value, self.http_request)
        else:
            http_request_w_prompt = self.http_request
        return http_request_w_prompt

    @pyrit_target_retry
    @limit_requests_per_minute
    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        """
        Asynchronously send a message to the HTTP target.

        Args:
            normalized_conversation (list[Message]): The full conversation
                (history + current message) after running the normalization
                pipeline. The current message is the last element.

        Returns:
            list[Message]: A list containing the response from the prompt target.

        Raises:
            RateLimitException: If the target still returns 429 after retries.
            httpx.HTTPStatusError: If the target returns any other error status.
        """
        message = normalized_conversation[-1]
        request = message.message_pieces[0]

        http_request_w_prompt = self._inject_prompt_into_request(request)

        header_dict, http_body, url, http_method, http_version = self.parse_raw_http_request(http_request_w_prompt)
        self._validate_destination(url)

        http2_version = False
        if http_version and "HTTP/2" in http_version:
            http2_version = True

        if self._client is not None:
            client = self._client
            cleanup_client = False
        else:
            client = httpx.AsyncClient(http2=http2_version, **self.httpx_client_kwargs)
            cleanup_client = True

        try:
            header_dict = request_trace_headers(request=message, headers=header_dict, default_headers=client.headers)
            if isinstance(http_body, dict):
                http_request = client.build_request(method=http_method, url=url, headers=header_dict, data=http_body)
            else:
                http_request = client.build_request(method=http_method, url=url, headers=header_dict, content=http_body)
            response = await self._send_following_redirects_async(client=client, request=http_request)

            blocked_response = self._handle_error_status(response=response, request_piece=request)
            if blocked_response:
                return [blocked_response]

            response_content = response.text

            if self.callback_function:
                response_content = self.callback_function(response=response)

            response_message = construct_response_from_request(
                request=request, response_text_pieces=[str(response_content)]
            )
            return [response_message]
        finally:
            if cleanup_client:
                await client.aclose()

    @classmethod
    def _handle_error_status(cls, *, response: httpx.Response, request_piece: MessagePiece) -> Message | None:
        """
        Raise for an error status, so an error body is never stored as the target's answer.

        A 429 raises ``RateLimitException`` so the send is retried, and a 400 caused by a content filter
        comes back as a blocked response, as in ``AzureMLChatTarget``. The error names the request that
        got the response, after any redirects, and leaves out the user info, query and fragment of its URL,
        since they can carry credentials. Credentials this send used are masked where the body echoes them;
        the rest of the body is kept, since it says why the request failed.

        Args:
            response (httpx.Response): The response to check.
            request_piece (MessagePiece): The request piece a blocked response answers.

        Returns:
            Message | None: The blocked response for a content-filtered 400, or None for a success status.

        Raises:
            RateLimitException: If the status is 429.
            httpx.HTTPStatusError: If the status is any other error.
        """
        if not response.is_error:
            return None
        request = response.request
        url = request.url.copy_with(username=None, password=None, query=None, fragment=None)
        requests = [request, *(earlier.request for earlier in response.history)]
        body = _redact_secret_values(
            response.text, secrets=[value for sent in requests for value in cls._sent_credentials(sent)]
        )
        error = httpx.HTTPStatusError(
            f"HTTP {response.status_code} {response.reason_phrase} for url '{url}': {body}",
            request=httpx.Request(request.method, url),
            response=response,
        )
        try:
            raise error
        except httpx.HTTPStatusError:
            if response.status_code == 400:
                # Masking can hide a marker that is also a sent value, so the original text decides.
                return handle_bad_request_exception(
                    response_text=body,
                    request=request_piece,
                    is_content_filter=any(marker in response.text for marker in CONTENT_FILTER_MARKERS),
                )
            if response.status_code == 429:
                raise RateLimitException(message=str(error)) from error
            raise

    async def _send_following_redirects_async(
        self, *, client: httpx.AsyncClient, request: httpx.Request
    ) -> httpx.Response:
        """
        Send a request and follow redirects without sending credential headers off the configured origin.

        httpx drops only Authorization when a redirect leaves the origin, so API-key, cookie and other
        credential headers would otherwise reach the redirect destination. Redirects are followed here
        instead, and credential headers are removed from every hop outside the configured origin. As in
        httpx, the client's auth flow wraps the whole redirect chain, so it can answer a challenge
        returned after a redirect.

        Args:
            client (httpx.AsyncClient): The client to send with.
            request (httpx.Request): The request to the configured destination.

        Returns:
            httpx.Response: The final response, with earlier responses in its history.
        """
        auth_flow = (client.auth or httpx.Auth()).async_auth_flow(request)
        history: list[httpx.Response] = []
        try:
            request = await auth_flow.__anext__()
            while True:
                response = await self._send_redirect_chain_async(client=client, request=request)
                try:
                    request = await auth_flow.asend(response)
                except StopAsyncIteration:
                    response.history = history + response.history
                    return response
                await response.aread()
                history.extend([*response.history, response])
        finally:
            await auth_flow.aclose()

    async def _send_redirect_chain_async(self, *, client: httpx.AsyncClient, request: httpx.Request) -> httpx.Response:
        """
        Send a request and follow its redirects, removing credential headers on hops outside its origin.

        Args:
            client (httpx.AsyncClient): The client to send with.
            request (httpx.Request): The first request of the chain, already authenticated.

        Returns:
            httpx.Response: The final response, with the redirect responses in its history.

        Raises:
            httpx.TooManyRedirects: If the client's redirect limit is exceeded.
        """
        origin = (request.url.scheme, request.url.host, request.url.port)
        # The caller runs the client's auth flow around the chain, so no hop applies it again.
        response = await client.send(request, follow_redirects=False, auth=None)
        history: list[httpx.Response] = []
        while self.follow_redirects and response.next_request is not None:
            if len(history) >= client.max_redirects:
                raise httpx.TooManyRedirects("Exceeded maximum allowed redirects.", request=response.next_request)
            next_request = response.next_request
            # httpx.URL drops default ports, so an explicit `:443` still matches its redirects.
            if (next_request.url.scheme, next_request.url.host, next_request.url.port) != origin:
                for name in [name for name in next_request.headers if self._is_credential_header(name)]:
                    del next_request.headers[name]
            history.append(response)
            response = await client.send(next_request, follow_redirects=False, auth=None)
        response.history = history
        return response

    def parse_raw_http_request(self, http_request: str) -> tuple[dict[str, str], RequestBody, str, str, str]:
        """
        Parse the HTTP request string into a dictionary of headers.

        Parameters:
            http_request: the header parameters as a request str with
                          prompt already injected

        Returns:
            headers_dict (dict): dictionary of all http header values
            body (str): string with body data
            url (str): string with URL
            http_method (str): method (ie GET vs POST)
            http_version (str): HTTP version to use

        Raises:
            ValueError: If the HTTP request line is invalid.
        """
        headers_dict: dict[str, str] = {}
        if self._client:
            headers_dict = dict(self._client.headers.copy())
        if not http_request:
            return {}, "", "", "", ""

        body = ""

        # Split before normalizing headers so CRLF in non-JSON bodies is preserved.
        # Support both LF and CRLF raw HTTP requests (e.g. copied from Burp).
        request_parts = re.split(r"\r?\n\r?\n", http_request, maxsplit=1)

        # Parse out the header components
        header_lines = request_parts[0].replace("\r\n", "\n").strip().split("\n")
        http_req_info_line = header_lines[0].split(" ")  # get 1st line like POST /url_ending HTTP_VSN
        header_lines = header_lines[1:]  # rest of the raw request is the headers info

        # Loop through each line and split into key-value pairs
        request_headers: dict[str, str] = {}
        for line in header_lines:
            key, value = line.split(":", 1)
            key = key.strip().lower()
            value = value.strip()
            # HTTP/2 can split cookies across lines, which must be rejoined with "; " (RFC 9113 8.2.3).
            if key == "cookie" and key in request_headers:
                value = "; ".join(part for part in (request_headers[key], value) if part)
            request_headers[key] = value
        # Ignore browser compression offers, but retain deliberately configured client headers.
        request_headers.pop("accept-encoding", None)
        headers_dict.update(request_headers)

        for framing_header in ("content-length", "transfer-encoding"):
            headers_dict.pop(framing_header, None)

        if len(request_parts) > 1:
            # Parse as JSON object if it can be parsed that way
            try:
                body = json.loads(request_parts[1], strict=False)  # Check if valid json
                body = json.dumps(body)
            except json.JSONDecodeError:
                body = request_parts[1]

        if len(http_req_info_line) != 3:
            raise ValueError("Invalid HTTP request line")

        # Capture info from 1st line of raw request
        http_method = http_req_info_line[0]

        url_path = http_req_info_line[1]
        full_url = self._infer_full_url_from_host(path=url_path, headers_dict=headers_dict)

        http_version = http_req_info_line[2]

        return headers_dict, body, full_url, http_method, http_version

    def _infer_full_url_from_host(
        self,
        *,
        path: str,
        headers_dict: dict[str, str],
    ) -> str:
        # If path is already a full URL, return it as is. URL schemes are
        # case-insensitive (RFC 3986 §3.1), and an absolute-form request
        # target may use any casing.
        if path.lower().startswith(("http://", "https://")):
            return path

        http_protocol = "http://"
        if self.use_tls is True:
            http_protocol = "https://"

        host = headers_dict["host"]
        return f"{http_protocol}{host}{path}"

    def _validate_destination(self, url: str) -> None:
        destination_origin = self._get_destination_origin(url)
        if destination_origin != self._destination_origin:
            raise ValueError("Prompt substitution cannot change the configured HTTP destination.")

    def _validate_prompt_for_template_context(self, *, prompt: str, pattern: re.Pattern[str]) -> None:
        if "\r" not in prompt and "\n" not in prompt:
            return

        separator = re.search(r"\r?\n\r?\n", self.http_request)
        header_end = separator.start() if separator else len(self.http_request)

        if any(match.start() < header_end for match in pattern.finditer(self.http_request)):
            raise ValueError("Prompts substituted into the HTTP request line or headers cannot contain CR or LF.")

    @staticmethod
    def _get_destination_origin(url: str) -> tuple[str, str | None, int | None]:
        parsed_url = urlsplit(url)
        try:
            port = parsed_url.port
        except ValueError as exc:
            raise ValueError(f"Invalid port in HTTP destination: {url}") from exc
        return parsed_url.scheme.lower(), parsed_url.hostname, port
