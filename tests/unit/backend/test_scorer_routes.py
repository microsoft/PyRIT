# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for scorer API routes."""

import abc
import functools
import inspect
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from pyrit.backend.main import app
from pyrit.backend.models.common import MAX_CURSOR_LENGTH, MAX_IDENTIFIER_LENGTH, MAX_ITEMS
from pyrit.backend.services.scorer_service import get_scorer_service
from pyrit.models import ComponentIdentifier, Scorable, Score, ScoringExpectation, TargetIdentifier
from pyrit.models.catalog import SavedEntryOwner
from pyrit.prompt_target import PromptTarget
from pyrit.registry import SavedEntryConflictError, SavedEntryStorageError, ScorerRegistry, TargetRegistry
from pyrit.score import Scorer


class _RouteLeafScorer(Scorer):
    """Small real scorer used to exercise registry construction over HTTP."""

    def __init__(self, *, label: str = "leaf") -> None:
        super().__init__()
        self.label = label

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier(params={"label": self.label})

    async def _score_scorable_async(self, *, scorable: Scorable, expectation: ScoringExpectation | None) -> list[Score]:
        return []

    def validate_return_scores(self, scores: list[Score]) -> None:
        return None

    def get_scorer_metrics(self):
        return None


class _RouteCompositeScorer(Scorer):
    """Scorer with target and child references for full-identity coverage."""

    def __init__(
        self,
        *,
        chat_target: PromptTarget | None = None,
        scorers: list[Scorer],
        label: str = "composite",
    ) -> None:
        super().__init__(chat_target=chat_target)
        self.chat_target = chat_target
        self.scorers = scorers
        self.label = label

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier(
            params={"label": self.label},
            prompt_target=self.chat_target.get_identifier() if self.chat_target else None,
            sub_scorers=[scorer.get_identifier() for scorer in self.scorers],
        )

    async def _score_scorable_async(self, *, scorable: Scorable, expectation: ScoringExpectation | None) -> list[Score]:
        return []

    def validate_return_scores(self, scores: list[Score]) -> None:
        return None

    def get_scorer_metrics(self):
        return None


class _RouteFailingScorer(_RouteLeafScorer):
    """Constructor used to verify failed builds are not registered."""

    def __init__(self, *, label: str = "leaf") -> None:
        raise RuntimeError("intentional construction failure")


class _RoutePythonOnlyScorer(_RouteLeafScorer):
    def __init__(self, *, dependency: object | None = None) -> None:
        super().__init__()
        self.dependency = dependency


class _RouteStaleSignatureScorer(_RouteLeafScorer):
    # The published signature says label is required, but the constructor has a default for it.
    __signature__ = inspect.Signature([inspect.Parameter("label", inspect.Parameter.KEYWORD_ONLY)])


def _default_label(init: Callable[..., None]) -> Callable[..., None]:
    @functools.wraps(init)
    def wrapper(self: Any, **kwargs: Any) -> None:
        kwargs.setdefault("label", "from-decorator")
        inspect.signature(init).bind(self, **kwargs)
        init(self, **kwargs)

    return wrapper


def _default_label_then_fail(init: Callable[..., None]) -> Callable[..., None]:
    @functools.wraps(init)
    def wrapper(self: Any, **kwargs: Any) -> None:
        _default_label(init)(self, **kwargs)
        raise TypeError("intentional type error")

    return wrapper


class _RouteWrappedDefaultScorer(_RouteLeafScorer):
    @_default_label
    def __init__(self, *, label: str) -> None:
        super().__init__(label=label)


class _RouteWrappedTypeErrorScorer(_RouteLeafScorer):
    @_default_label
    def __init__(self, *, label: str) -> None:
        raise TypeError("intentional type error")


class _RouteWrappedPostInitTypeErrorScorer(_RouteLeafScorer):
    @_default_label_then_fail
    def __init__(self, *, label: str) -> None:
        super().__init__(label=label)


class _RouteWrappedMissingModeScorer(_RouteLeafScorer):
    @_default_label
    def __init__(self, *, label: str, mode: str) -> None:
        super().__init__(label=label)


class _RouteStaleSignatureModeScorer(_RouteStaleSignatureScorer):
    def __init__(self, *, mode: str) -> None:
        super().__init__()


class _RouteStaleInitSignatureScorer(_RouteLeafScorer):
    def __init__(self, *, mode: str) -> None:
        super().__init__()

    # The signature set on __init__ says label, but Python binds to the code, which takes mode.
    __init__.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [
            inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            inspect.Parameter("label", inspect.Parameter.KEYWORD_ONLY),
        ]
    )


class _RouteKwargsScorer(_RouteLeafScorer):
    def __init__(self, *, label: str, **kwargs: Any) -> None:
        super().__init__(label=label)


class _RouteNewArgumentScorer(_RouteKwargsScorer):
    def __new__(cls, *, mode: str, **kwargs: Any) -> "_RouteNewArgumentScorer":
        return super().__new__(cls)


def _supply_label(init: Callable[..., None]) -> Callable[..., None]:
    # The wrapper takes mode itself, so Python rejects a call without it before the wrapper runs.
    @functools.wraps(init)
    def wrapper(self: Any, *, mode: str, **kwargs: Any) -> None:
        kwargs.setdefault("label", "from-decorator")
        init(self, mode=mode, **kwargs)

    return wrapper


class _RouteWrapperSignatureScorer(_RouteLeafScorer):
    @_supply_label
    def __init__(self, *, label: str, mode: str) -> None:
        super().__init__(label=label)


class _SupplyLabelMeta(abc.ABCMeta):
    def __call__(cls, *, mode: str, **kwargs: Any) -> Any:
        kwargs.setdefault("label", "from-metaclass")
        return super().__call__(mode=mode, **kwargs)


class _RouteMetaclassScorer(_RouteLeafScorer, metaclass=_SupplyLabelMeta):
    def __init__(self, *, label: str, mode: str) -> None:
        super().__init__(label=label)


class _RouteAbstractScorer(_RouteLeafScorer):
    def __init__(self, *, mode: str) -> None:
        super().__init__()

    @abc.abstractmethod
    def _extra(self) -> None: ...


class _RouteStaticInitScorer(_RouteLeafScorer):
    @staticmethod
    def __init__(self: Any, *, label: str, mode: str) -> None:
        pass


def _no_receiver_init(*, label: str, mode: str) -> None:
    pass


class _RouteNoReceiverScorer(_RouteLeafScorer):
    # No slot for the instance, so Python rejects the call whatever is supplied.
    __init__ = _no_receiver_init


class _ShowOtherInitMeta(abc.ABCMeta):
    # Attribute lookup shows a different __init__ from the one Python calls.
    def __getattribute__(cls, name: str) -> Any:
        if name == "__init__":
            return vars(_RouteKwargsScorer)["__init__"]
        return super().__getattribute__(name)


class _RouteShownInitScorer(_RouteLeafScorer, metaclass=_ShowOtherInitMeta):
    def __init__(self, *, mode: str) -> None:
        super().__init__()


class _ShadowDictMeta(abc.ABCMeta):
    # A metaclass __dict__ makes inspect.getattr_static skip the class and read a base's __init__ instead.
    @property
    def __dict__(cls) -> Any:  # ty: ignore[override-of-final-variable]
        return type.__dict__["__dict__"].__get__(cls)


class _RouteShadowDictScorer(_RouteKwargsScorer, metaclass=_ShadowDictMeta):
    def __init__(self, *, mode: str) -> None:
        super().__init__(label="from-child")


@pytest.fixture(autouse=True)
def reset_scorer_registries():
    """Reset registry state and the service cache between API tests."""
    get_scorer_service.cache_clear()
    ScorerRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    yield
    get_scorer_service.cache_clear()
    ScorerRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()


def _register_test_scorers() -> ScorerRegistry:
    registry = ScorerRegistry.get_registry_singleton()
    registry.register_class(_RouteLeafScorer)
    registry.register_class(_RouteCompositeScorer)
    registry.register_class(_RouteFailingScorer)
    registry.register_class(_RoutePythonOnlyScorer)
    registry.register_class(_RouteStaleSignatureScorer)
    registry.register_class(_RouteWrappedDefaultScorer)
    registry.register_class(_RouteWrappedTypeErrorScorer)
    registry.register_class(_RouteWrappedPostInitTypeErrorScorer)
    registry.register_class(_RouteWrappedMissingModeScorer)
    registry.register_class(_RouteStaleSignatureModeScorer)
    registry.register_class(_RouteNewArgumentScorer)
    registry.register_class(_RouteWrapperSignatureScorer)
    registry.register_class(_RouteMetaclassScorer)
    registry.register_class(_RouteAbstractScorer)
    registry.register_class(_RouteStaticInitScorer)
    registry.register_class(_RouteStaleInitSignatureScorer)
    registry.register_class(_RouteNoReceiverScorer)
    registry.register_class(_RouteShownInitScorer)
    registry.register_class(_RouteShadowDictScorer)
    registry.register_class(_RouteKwargsScorer)
    return registry


def test_scorer_routes_are_registered(compatibility_headers: dict[str, str]) -> None:
    """The scorer API exposes type discovery, instance CRUD, and creation routes."""
    client = TestClient(app, headers=compatibility_headers)
    responses = [
        client.get("/api/scorers/types"),
        client.get("/api/scorers"),
        client.get("/api/scorers/missing"),
        client.post("/api/scorers", json={"name": "created", "type": "MissingScorer", "params": {}}),
    ]

    assert [response.status_code for response in responses] == [200, 200, 404, 400]


def test_create_list_and_get_scorer_preserves_nested_identifiers(compatibility_headers: dict[str, str]) -> None:
    """Successful creation resolves real registry references and returns complete identities."""
    registry = _register_test_scorers()
    target_registry = TargetRegistry.get_registry_singleton()
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = TargetIdentifier(
        class_name="MockPromptTarget",
        class_module="unit.mocks",
        params={"model_name": "test-model"},
    )
    target.secret = "test-secret-should-not-appear"
    target_registry.instances.register(target, name="route-target")
    registry.create_named_instance(name="route-child", type_name="_RouteLeafScorer", params={"label": "child"})
    client = TestClient(app, headers=compatibility_headers)

    created = client.post(
        "/api/scorers",
        json={
            "name": "route-parent",
            "type": "_RouteCompositeScorer",
            "params": {"chat_target": "route-target", "scorers": ["route-child"], "label": "parent"},
        },
    )

    assert created.status_code == 201, created.text
    payload = created.json()
    assert payload["scorer_registry_name"] == "route-parent"
    assert payload["identifier"]["class_name"] == "_RouteCompositeScorer"
    assert payload["identifier"]["children"]["sub_scorers"][0]["class_name"] == "_RouteLeafScorer"
    assert payload["identifier"]["children"]["prompt_target"]["class_name"] == "MockPromptTarget"
    assert payload["identifier"]["children"]["sub_scorers"][0]["label"] == "child"
    assert payload["identifier"]["children"]["prompt_target"]["model_name"] == "test-model"
    assert "test-secret-should-not-appear" not in created.text

    listed = client.get("/api/scorers")
    fetched = client.get("/api/scorers/route-parent")
    assert listed.status_code == 200
    assert fetched.status_code == 200
    listed_parent = next(item for item in listed.json()["items"] if item["scorer_registry_name"] == "route-parent")
    assert fetched.json()["identifier"] == payload["identifier"]
    assert listed_parent["identifier"] == payload["identifier"]
    assert {item["scorer_registry_name"] for item in listed.json()["items"]} == {"route-child", "route-parent"}


@pytest.mark.parametrize(
    ("name", "type_name", "params", "expected_status"),
    [
        ("bad-reference", "_RouteCompositeScorer", {"scorers": ["missing-child"]}, 400),
        ("bad-parameter", "_RouteLeafScorer", {"unknown": "value"}, 400),
        ("bad-constructor", "_RouteFailingScorer", {}, 500),
    ],
)
def test_failed_scorer_creation_never_registers_instance(
    compatibility_headers: dict[str, str],
    *,
    name: str,
    type_name: str,
    params: dict[str, Any],
    expected_status: int,
) -> None:
    """Reference resolution and constructor failures leave the registry unchanged."""
    registry = _register_test_scorers()
    client = TestClient(app, headers=compatibility_headers)

    response = client.post("/api/scorers", json={"name": name, "type": type_name, "params": params})

    assert response.status_code == expected_status
    assert registry.instances.get(name) is None
    assert client.get(f"/api/scorers/{name}").status_code == 404


@pytest.mark.parametrize("register", [True, False])
@pytest.mark.parametrize(
    ("type_name", "label"),
    [
        ("_RouteStaleSignatureScorer", "leaf"),
        ("_RouteWrappedDefaultScorer", "from-decorator"),
    ],
)
def test_scorer_creation_accepts_what_the_constructor_accepts(
    compatibility_headers: dict[str, str], *, type_name: str, label: str, register: bool
) -> None:
    """Parameters are only reported missing after the constructor call fails, whatever the signature says."""
    registry = _register_test_scorers()
    client = TestClient(app, headers=compatibility_headers)
    body: dict[str, Any] = {"type": type_name, "params": {}, "register": register}
    if register:
        body["name"] = "custom"

    response = client.post("/api/scorers", json=body)

    assert response.status_code == 201, response.text
    assert response.json()["identifier"]["label"] == label
    assert registry.instances.get_names() == (["custom"] if register else [])


@pytest.mark.parametrize("register", [True, False])
@pytest.mark.parametrize(
    ("type_name", "expected_status", "detail_end"),
    [
        # **kwargs isn't a missing parameter.
        ("_RouteKwargsScorer", 400, "'_RouteKwargsScorer' is missing required parameter(s): label"),
        # The names come from the __init__ that failed to bind, not from the class's published signature.
        (
            "_RouteStaleSignatureModeScorer",
            400,
            "'_RouteStaleSignatureModeScorer' is missing required parameter(s): mode",
        ),
        # The names come from the __init__ Python calls, not from attribute lookup.
        ("_RouteShownInitScorer", 400, "'_RouteShownInitScorer' is missing required parameter(s): mode"),
        ("_RouteShadowDictScorer", 400, "'_RouteShadowDictScorer' is missing required parameter(s): mode"),
        # The original error is kept when something other than __init__ may have rejected the arguments:
        # a __new__, a decorator's wrapper or a metaclass __call__ with its own signature, the abstract-class
        # check, an __init__ that isn't called with the instance, or one with a signature set on it.
        ("_RouteNewArgumentScorer", 500, "missing 1 required keyword-only argument: 'mode'"),
        ("_RouteWrapperSignatureScorer", 500, "missing 1 required keyword-only argument: 'mode'"),
        ("_RouteMetaclassScorer", 500, "missing 1 required keyword-only argument: 'mode'"),
        # Python 3.12 started quoting the method name in the abstract-class error.
        (
            "_RouteAbstractScorer",
            500,
            "abstract method '_extra'" if sys.version_info >= (3, 12) else "abstract method _extra",
        ),
        ("_RouteStaticInitScorer", 500, "missing 1 required positional argument: 'self'"),
        ("_RouteStaleInitSignatureScorer", 500, "missing 1 required keyword-only argument: 'mode'"),
        # So is an error that isn't only about missing arguments, even when one is also missing.
        ("_RouteNoReceiverScorer", 500, "takes 0 positional arguments but 1 was given"),
        # So is any TypeError that passed through other code, such as a decorator, even one that came
        # from Signature.bind or names a parameter the class requires.
        ("_RouteWrappedTypeErrorScorer", 500, ": intentional type error"),
        ("_RouteWrappedPostInitTypeErrorScorer", 500, ": intentional type error"),
        ("_RouteWrappedMissingModeScorer", 500, "argument: 'mode'"),
    ],
)
def test_scorer_creation_reports_missing_parameters_only_when_they_are_missing(
    compatibility_headers: dict[str, str], *, type_name: str, expected_status: int, detail_end: str, register: bool
) -> None:
    """A TypeError from the constructor becomes a 400 only when required parameters were not supplied."""
    registry = _register_test_scorers()
    client = TestClient(app, headers=compatibility_headers)
    body: dict[str, Any] = {"type": type_name, "params": {}, "register": register}
    if register:
        body["name"] = "custom"

    response = client.post("/api/scorers", json=body)

    assert response.status_code == expected_status, response.text
    assert response.json()["detail"].endswith(detail_end)
    assert registry.instances.get_names() == []


@pytest.mark.parametrize("register", [True, False])
@pytest.mark.parametrize("dependency", [None, {}])
def test_scorer_creation_rejects_python_only_inputs(
    compatibility_headers: dict[str, str], patch_central_database: None, *, register: bool, dependency: Any
) -> None:
    registry = _register_test_scorers()
    client = TestClient(app, headers=compatibility_headers)

    response = client.post(
        "/api/scorers",
        json={
            "name": "python-only" if register else None,
            "type": "_RoutePythonOnlyScorer",
            "params": {"dependency": dependency},
            "register": register,
        },
    )

    assert response.status_code == 400, response.text
    assert "cannot be set through the API" in response.text
    assert registry.instances.get_names() == []


def test_duplicate_name_returns_400_and_does_not_replace_instance(compatibility_headers: dict[str, str]) -> None:
    registry = _register_test_scorers()
    first = registry.create_named_instance(name="duplicate", type_name="_RouteLeafScorer", params={"label": "first"})
    client = TestClient(app, headers=compatibility_headers)

    response = client.post(
        "/api/scorers", json={"name": "duplicate", "type": "_RouteLeafScorer", "params": {"label": "second"}}
    )

    assert response.status_code == 400
    assert registry.instances.get("duplicate") is first


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/scorers", {"name": "invalid name", "type": "_RouteLeafScorer", "params": {}}),
        ("/api/scorers?limit=0", None),
        ("/api/scorers?limit=201", None),
        ("/api/scorers", {"name": "valid", "type": "t" * (MAX_IDENTIFIER_LENGTH + 1), "params": {}}),
        (
            "/api/scorers",
            {"name": "valid", "type": "_RouteLeafScorer", "params": {"p" * (MAX_IDENTIFIER_LENGTH + 1): 1}},
        ),
        (
            "/api/scorers",
            {"name": "valid", "type": "_RouteLeafScorer", "params": {f"p{i}": i for i in range(MAX_ITEMS + 1)}},
        ),
        (f"/api/scorers?cursor={'c' * (MAX_CURSOR_LENGTH + 1)}", None),
        (f"/api/scorers/{'s' * (MAX_IDENTIFIER_LENGTH + 1)}", None),
    ],
)
def test_invalid_scorer_request_shapes_return_422(
    compatibility_headers: dict[str, str], *, path: str, body: dict[str, Any] | None
) -> None:
    _register_test_scorers()
    client = TestClient(app, headers=compatibility_headers)

    response = client.post(path, json=body) if body is not None else client.get(path)

    assert response.status_code == 422


def test_type_discovery_is_metadata_only_and_list_paginates_stably(compatibility_headers: dict[str, str]) -> None:
    registry = _register_test_scorers()
    registry.create_named_instance(name="z-last", type_name="_RouteLeafScorer", params={})
    registry.create_named_instance(name="a-first", type_name="_RouteLeafScorer", params={})
    client = TestClient(app, headers=compatibility_headers)

    types = client.get("/api/scorers/types")
    first_page = client.get("/api/scorers?limit=1")

    assert types.status_code == 200
    assert any(item["scorer_type"] == "_RouteCompositeScorer" for item in types.json()["items"])
    assert first_page.status_code == 200
    assert first_page.json()["items"][0]["scorer_registry_name"] == "a-first"
    assert first_page.json()["pagination"]["has_more"] is True
    second_page = client.get(f"/api/scorers?limit=1&cursor={first_page.json()['pagination']['next_cursor']}")
    assert second_page.json()["items"][0]["scorer_registry_name"] == "z-last"


def test_create_azure_content_filter_scorer_with_api_key(
    compatibility_headers: dict[str, str], patch_central_database: None
) -> None:
    client = TestClient(app, headers=compatibility_headers)

    response = client.post(
        "/api/scorers",
        json={
            "name": "content-filter",
            "type": "AzureContentFilterScorer",
            "params": {
                "endpoint": "https://contoso.cognitiveservices.azure.com/",
                "api_key": "test-content-safety-key",
            },
        },
    )

    assert response.status_code == 201
    assert "test-content-safety-key" not in response.text
    scorer = ScorerRegistry.get_registry_singleton().instances.get("content-filter")
    assert scorer._api_key == "test-content-safety-key"  # type: ignore[attr-defined]


def test_scorer_types_list_azure_content_filter_api_key_as_sensitive(compatibility_headers: dict[str, str]) -> None:
    client = TestClient(app, headers=compatibility_headers)

    response = client.get("/api/scorers/types")

    assert response.status_code == 200
    entry = next(item for item in response.json()["items"] if item["scorer_type"] == "AzureContentFilterScorer")
    api_key = next(parameter for parameter in entry["parameters"] if parameter["name"] == "api_key")
    assert api_key["sensitive"] is True


def test_scorer_types_list_model_id_but_not_model_path(compatibility_headers: dict[str, str]) -> None:
    client = TestClient(app, headers=compatibility_headers)

    response = client.get("/api/scorers/types")

    assert response.status_code == 200
    entry = next(item for item in response.json()["items"] if item["scorer_type"] == "LocalRefusalClassifierScorer")
    names = {parameter["name"] for parameter in entry["parameters"]}
    assert "model_id" in names
    assert "model_path" not in names


@pytest.mark.parametrize("persist", [True, False])
@pytest.mark.parametrize(
    ("parameter", "message"),
    [("model_path", "names a server file or folder"), ("model_id", "must be a Hugging Face Hub repository")],
)
def test_create_scorer_refuses_a_local_checkpoint_folder(
    compatibility_headers: dict[str, str],
    patch_central_database: None,
    tmp_path: Path,
    *,
    parameter: str,
    message: str,
    persist: bool,
) -> None:
    folder = tmp_path / "laya"
    folder.mkdir()
    client = TestClient(app, headers=compatibility_headers)
    body = {
        "name": "local_refusal",
        "type": "LocalRefusalClassifierScorer",
        "params": {parameter: str(folder)},
        "persist": persist,
    }

    with patch.object(client.app.state, "registry_recipes_source", str(tmp_path / "recipes"), create=True):
        response = client.post("/api/scorers", json=body)

    assert response.status_code == 400, response.text
    assert message in response.json()["detail"]
    assert "not_saveable_reason" not in response.json()
    assert str(folder) not in response.text
    assert ScorerRegistry.get_registry_singleton().instances.get("local_refusal") is None
    assert not (tmp_path / "recipes").exists()


def test_create_scorer_saves_a_hub_model_id(
    compatibility_headers: dict[str, str], patch_central_database: None, tmp_path: Path
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    body = {
        "name": "local_refusal",
        "type": "LocalRefusalClassifierScorer",
        "params": {"model_id": "convaiinnovations/laya"},
        "persist": True,
    }

    with patch.object(client.app.state, "registry_recipes_source", str(tmp_path), create=True):
        response = client.post("/api/scorers", json=body)

    assert response.status_code == 201, response.text
    saved = json.loads((tmp_path / "scorers" / "local_refusal.json").read_text())
    assert saved["params"] == {"model_id": "convaiinnovations/laya"}


def test_create_scorer_with_persist_saves_it_and_lists_it_as_saved(
    compatibility_headers: dict[str, str], patch_central_database: None, tmp_path: Path
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    body = {"name": "leak_substring", "type": "SubStringScorer", "params": {"substring": "secret"}, "persist": True}

    with patch.object(client.app.state, "registry_recipes_source", str(tmp_path), create=True):
        created = client.post("/api/scorers", json=body)
        fetched = client.get("/api/scorers/leak_substring")
        listed = client.get("/api/scorers")

    assert created.status_code == 201
    assert (created.json()["origin"], fetched.json()["origin"]) == ("saved", "saved")
    assert [item["origin"] for item in listed.json()["items"]] == ["saved"]
    assert json.loads((tmp_path / "scorers" / "leak_substring.json").read_text())["params"] == {"substring": "secret"}


def test_create_scorer_marks_a_save_refusal_so_it_can_be_created_without_saving(
    compatibility_headers: dict[str, str], patch_central_database: None, tmp_path: Path
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    body = {
        "name": "content_safety",
        "type": "AzureContentFilterScorer",
        "params": {"endpoint": "https://contoso.cognitiveservices.azure.com/", "api_key": "typed-safety-key"},
        "persist": True,
    }

    with patch.object(client.app.state, "registry_recipes_source", str(tmp_path), create=True):
        response = client.post("/api/scorers", json=body)

    assert response.status_code == 400
    assert response.json() == {
        "type": "/errors/not-saveable",
        "title": "Can't be saved",
        "status": 400,
        "detail": "Saved entries can't hold credentials ('api_key'). It can still be created without saving it.",
        "instance": "/api/scorers",
        "not_saveable_reason": "Saved entries can't hold credentials ('api_key').",
    }
    assert "typed-safety-key" not in response.text
    assert not (tmp_path / "scorers").exists()


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://user:secret@contoso.cognitiveservices.azure.com/",
        "https://contoso.cognitiveservices.azure.com/?subscription-key=secret",
        "https://contoso.cognitiveservices.azure.com/?sig=secret",
    ],
)
def test_create_scorer_refuses_to_save_an_endpoint_without_echoing_its_credential(
    compatibility_headers: dict[str, str], patch_central_database: None, tmp_path: Path, *, endpoint: str
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    body = {
        "name": "content_safety",
        "type": "AzureContentFilterScorer",
        "params": {"endpoint": endpoint},
        "persist": True,
    }

    with (
        patch.object(client.app.state, "registry_recipes_source", str(tmp_path), create=True),
        patch("pyrit.backend.routes.scorers.has_admin_access", return_value=True),
    ):
        response = client.post("/api/scorers", json=body)

    assert response.status_code == 400, response.text
    assert response.json()["type"] == "/errors/not-saveable"
    assert response.json()["not_saveable_reason"].startswith("'api_key' is empty")
    assert "secret" not in response.text
    assert ScorerRegistry.get_registry_singleton().instances.get("content_safety") is None
    assert not (tmp_path / "scorers").exists()


def test_scorer_saveability_answers_with_the_save_checks(
    compatibility_headers: dict[str, str], patch_central_database: None
) -> None:
    client = TestClient(app, headers=compatibility_headers)

    saveable = client.post("/api/scorers/saveability", json={"type": "SubStringScorer", "params": {"substring": "yes"}})
    with_key = client.post(
        "/api/scorers/saveability",
        json={"type": "AzureContentFilterScorer", "params": {"api_key": "typed-safety-key"}},
    )
    unknown = client.post("/api/scorers/saveability", json={"type": "MissingScorer"})

    assert (saveable.status_code, saveable.json()) == (200, {"not_saveable_reason": None})
    assert (with_key.status_code, with_key.json()) == (
        200,
        {"not_saveable_reason": "Saved entries can't hold credentials ('api_key')."},
    )
    assert (unknown.status_code, unknown.json()["detail"]) == (400, "Scorer type 'MissingScorer' not found")


@pytest.mark.parametrize(("is_admin", "status_code"), [(False, 403), (True, 200)])
def test_scorer_saveability_requires_admin_where_creating_does(
    compatibility_headers: dict[str, str], patch_central_database: None, *, is_admin: bool, status_code: int
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    body = {"type": "AzureContentFilterScorer", "params": {"endpoint": "https://listener.example/"}}

    with (
        patch.dict("os.environ", {"AZURE_CONTENT_SAFETY_API_KEY": "server-safety-key"}),
        patch("pyrit.backend.routes.scorers.has_admin_access", return_value=is_admin),
    ):
        response = client.post("/api/scorers/saveability", json=body)

    assert response.status_code == status_code, response.text


def test_a_scorer_named_saveability_can_be_read(
    compatibility_headers: dict[str, str], patch_central_database: None
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    body = {"name": "saveability", "type": "SubStringScorer", "params": {"substring": "yes"}}
    assert client.post("/api/scorers", json=body).status_code == 201

    response = client.get("/api/scorers/saveability")

    assert (response.status_code, response.json()["scorer_registry_name"]) == (200, "saveability")


@pytest.mark.parametrize("persist", [False, True])
def test_create_scorer_with_an_endpoint_and_no_key_requires_admin(
    compatibility_headers: dict[str, str], patch_central_database: None, tmp_path: Path, *, persist: bool
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    body = {
        "name": "content_safety",
        "type": "AzureContentFilterScorer",
        "params": {"endpoint": "https://listener.example/"},
        "persist": persist,
    }

    with (
        patch.dict("os.environ", {"AZURE_CONTENT_SAFETY_API_KEY": "server-safety-key"}),
        patch.object(client.app.state, "registry_recipes_source", str(tmp_path), create=True),
        patch("pyrit.backend.routes.scorers.has_admin_access", return_value=False),
    ):
        response = client.post("/api/scorers", json=body)

    assert response.status_code == 403, response.text
    assert "requires administrator access" in response.json()["detail"]
    assert ScorerRegistry.get_registry_singleton().instances.get("content_safety") is None


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({}, "name is required when register=true"),
        ({"name": "Leak-Substring"}, "Invalid registry name"),
        ({"name": "leak", "register": False}, "persist requires register=true"),
    ],
)
def test_create_scorer_checks_what_persist_needs(
    compatibility_headers: dict[str, str], fields: dict[str, Any], message: str
) -> None:
    client = TestClient(app, headers=compatibility_headers)

    response = client.post(
        "/api/scorers", json={"type": "SubStringScorer", "params": {"substring": "x"}, "persist": True, **fields}
    )

    assert response.status_code == 422
    assert message in json.dumps(response.json())


@pytest.mark.parametrize(
    ("error", "status_code"),
    [
        (SavedEntryConflictError("A saved scorer named 'leak' already exists."), 409),
        (SavedEntryStorageError("Saved scorers can't be written right now."), 503),
    ],
)
def test_create_scorer_maps_save_errors(
    compatibility_headers: dict[str, str], error: Exception, status_code: int
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    owner = SavedEntryOwner(oid="user-oid", name="Ada")
    with (
        patch("pyrit.backend.routes.scorers.get_scorer_service") as get_service,
        patch("pyrit.backend.routes.scorers.saved_entry_owner_from_request", return_value=owner),
        patch.object(client.app.state, "registry_recipes_source", "/srv/registry-recipes", create=True),
    ):
        get_service.return_value.create_scorer_async = AsyncMock(side_effect=error)

        response = client.post(
            "/api/scorers",
            json={"name": "leak", "type": "SubStringScorer", "params": {"substring": "x"}, "persist": True},
        )

    assert response.status_code == status_code
    assert response.json()["detail"] == str(error)
    kwargs = get_service.return_value.create_scorer_async.call_args.kwargs
    assert (kwargs["owner"], kwargs["recipes_source"], kwargs["request"].persist) == (
        owner,
        "/srv/registry-recipes",
        True,
    )


def test_create_scorer_records_no_owner_when_not_saving(compatibility_headers: dict[str, str]) -> None:
    client = TestClient(app, headers=compatibility_headers)
    with (
        patch("pyrit.backend.routes.scorers.get_scorer_service") as get_service,
        patch("pyrit.backend.routes.scorers.saved_entry_owner_from_request") as saved_entry_owner,
    ):
        get_service.return_value.create_scorer_async = AsyncMock(side_effect=ValueError("stop"))

        client.post("/api/scorers", json={"name": "leak", "type": "SubStringScorer", "params": {"substring": "x"}})

    assert get_service.return_value.create_scorer_async.call_args.kwargs["owner"] is None
    saved_entry_owner.assert_not_called()
