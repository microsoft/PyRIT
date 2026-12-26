---
applyTo: "pyrit/prompt_target/**"
---

# Prompt Target Development Guidelines

**Responsibility**: A prompt target is "the thing we're sending the prompt to" — often an LLM, but it can be any endpoint (e.g. a storage account for cross-domain prompt injection). A target turns each prepared `Message` into its API's request. It declares what it supports in its `TargetConfiguration`, and message normalizers, not the target, work around what's missing.

**Does not own** (see [framework.md](../../doc/code/framework.md)): what to send or what to do with the response. A target sends a prepared `Message` and returns a response; it must not convert prompts (converters), score (scorers), or manage the conversation / decide the next turn (attacks). Flag such bleed in review.

## Base Class Contract

All targets MUST inherit from ``PromptTarget`` (or one of its public
subclasses such as ``OpenAITarget`` / ``HTTPTarget``) and implement
``_send_prompt_to_target_async``:

```python
from pyrit.prompt_target.common.prompt_target import PromptTarget


class MyTarget(PromptTarget):
    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str,
        max_requests_per_minute: int | None = None,
        custom_configuration: TargetConfiguration | None = None,
    ) -> None:
        super().__init__(
            endpoint=endpoint,
            max_requests_per_minute=max_requests_per_minute,
            custom_configuration=custom_configuration,
        )
        self._api_key = api_key

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]: ...
```

``send_prompt_async`` (the public entry point) is ``@final`` and MUST NOT
be overridden. Override ``_send_prompt_to_target_async`` instead.

Targets that hold external state keyed by conversation (a websocket
connection, browser page, or upstream session) SHOULD override
``reset_conversation_async``. It must be safe to call more than once and for
unknown conversation IDs. Whole-target cleanup stays in
``cleanup_target_async``.

## Keyword-only ``__init__`` is enforced

Every ``PromptTarget`` subclass MUST make all ``__init__`` parameters
keyword-only (i.e., place ``*`` as the first parameter after ``self``).
``PromptTarget.__init_subclass__`` validates this at class-definition time
via ``enforce_keyword_only_init`` and raises ``TypeError`` on violations.

The check is satisfied by either of:

```python
def __init__(self, *, endpoint: str, api_key: str) -> None: ...


def __init__(self, *args: Any, **kwargs: Any) -> None: ...  # *args after self
```

It rejects:

```python
def __init__(self, endpoint: str, api_key: str) -> None: ...  # missing *
```

> [!NOTE]
> ``PromptTarget.__init__`` *itself* is now keyword-only as well (``*`` after
> ``self``), so both the base class and its subclasses enforce the same
> contract.

## Configuration and Capabilities

Capabilities describe the target, never how callers use it. See
[Target Capabilities](../../doc/code/targets/6_1_target_capabilities.ipynb), including how to add one.

- Set ``_DEFAULT_CONFIGURATION`` at the class level when your target's
  capabilities differ from the base defaults (multi-turn support, non-text
  modalities, JSON-mode responses, etc.).
- Accept ``custom_configuration: TargetConfiguration | None = None`` in
  ``__init__`` and forward it to ``super().__init__`` so callers can
  override capabilities per-instance (this is required for HTTP / Playwright
  targets whose capabilities depend on deployment configuration).
- ``supports_editable_history`` describes native support for caller-supplied
  history changes, not whether the target stores state. Callers use
  ``validate_history_replay()`` before branching stored history. Targets with
  an explicit restoration path can override this check without claiming
  editable history. Live session and context checks remain at send time.

## Identifiable Pattern

All targets inherit ``Identifiable``. Override ``_build_identifier()`` to
include parameters that affect target behaviour:

```python
def _build_identifier(self) -> ComponentIdentifier:
    return self._create_identifier(params={"temperature": self._temperature, "top_p": self._top_p})
```

The base class adds the endpoint and the model names.

Include: generation settings, deployment identifiers, custom headers that
affect routing.
Exclude: API keys, retry counts, logging config, timeouts.

The evaluation hash counts only the fields that ``TargetIdentifier`` declares.
See [Adding a Setting](../../doc/code/memory/3_memory_data_types.md#adding-a-setting).

## Exports

New targets MUST be added to ``pyrit/prompt_target/__init__.py`` — both
the import and the ``__all__`` list.
