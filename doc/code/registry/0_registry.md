# Registry

Registries in PyRIT provide a centralized way to discover, manage, and access components. They support lazy loading, singleton access, and metadata introspection.

## Why Registries?

- **Discovery**: Automatically find available components (scenarios, scorers, etc.)
- **Consistency**: Access components through a uniform API
- **Metadata**: Inspect what's available without instantiating everything
- **Extensibility**: Register custom components alongside built-in ones

## Two Types of Registries

PyRIT has two registry patterns for different use cases:

| Type | Stores | Use Case |
|------|--------|----------|
| **Class Registry** | Classes (type[T]) | Components instantiated with user-provided parameters |
| **Instance Registry** | Pre-configured instances | Components requiring complex setup before use |

## Common API

Class catalogs share an interface for discovery and metadata:

| Method | Description |
|--------|-------------|
| `get_registry_singleton()` | Get the singleton registry instance |
| `get_class_names()` | List all registered class names |
| `get_all_registered_class_metadata()` | Get constructor metadata for registered classes |
| `reset_registry_singleton()` | Reset the singleton (useful for testing) |

Registries that also store configured objects expose `get_names()` and
`list_metadata()` through `.instances`.

This makes it easy to write code that inspects any registry:

```python
from pyrit.registry import ScenarioRegistry


def show_registry_contents(registry) -> None:
    for name in registry.get_class_names():
        print(name)


show_registry_contents(ScenarioRegistry.get_registry_singleton())
```


## Key Difference with Class and Instance Registries

| Aspect | Class Registry | Instance Registry |
|--------|----------------|-------------------|
| Stores | Classes (type[T]) | Instances (T) |
| Registration | Automatic discovery | Explicit via `register()` |
| Returns | Class to instantiate | Ready-to-use instance |
| Instantiation | Caller provides parameters | Pre-configured by initializer |
| When to use | Self-contained components with deferred configuration | Components requiring constructor parameters or compositional setup |

## Named Component Construction

Converter, target, and scorer registries use `InstanceHoldingRegistry` to build
components and store them in their `.instances` registry. Use
`create_named_instance(name=..., type_name=..., params=...)` to build and register
a component in one operation. The instance registry stores objects; it does not
construct them.

Duplicate names raise `ValueError`. Use `.instances.register(..., replace=True)`
only when replacement is intended. Converter and target registries also reject
reserved route names such as `catalog` and `types`. Use `.instances.unregister(name)`
to remove an instance.

The instance registry checks and inserts each name under one lock. Concurrent
creation can build more than one component for the same name, but only one
registration succeeds unless replacement is requested. The backend does not
need a separate registration lock.

### Construction without registration

Use `create_instance(type_name, **params)` to build an object without adding it
to `.instances`. The caller owns that object and its cleanup.
`create_named_instance(...)` remains the build-and-register operation.

For a target that owns resources, release it even if the operation fails:

```python
from pyrit.registry import TargetRegistry

temporary = TargetRegistry.get_registry_singleton().create_instance(
    "OpenAIChatTarget", endpoint=endpoint, model_name=model_name, api_key=api_key
)
try:
    response = await temporary.send_prompt_async(message=message)
finally:
    await temporary.cleanup_target_async()
```

To retry, construct a new temporary target for each attempt and keep cleanup
inside that attempt's `finally` block.

The existing `POST /api/targets`, `POST /api/converters`, and `POST /api/scorers`
endpoints accept `register: false`. Registration defaults to `true`, so existing
clients keep their behavior. For example:

```json
{
  "type": "CaesarConverter",
  "register": false,
  "params": { "caesar_offset": 3 }
}
```

The response contains an `identifier` and, for targets, `capabilities`. It does
not contain a registry name or a reusable object handle. The backend discards
the built object after returning its descriptor.

Targets and converters can also use a registered source that supports
reconstruction:

```json
{
  "type": "OpenAIChatTarget",
  "register": false,
  "source": {
    "source_name": "objective",
    "source_hash": "<source identifier hash>",
    "params": { "temperature": 0.7 }
  }
}
```

Use `source.params` to override constructor defaults; do not also supply `params`. The backend
keeps the source's other constructor inputs, including authentication, on the
server. It does not change the source. A copy also keeps the settings that
choose where requests go and how they sign in, such as `endpoint`, `auth_mode`,
`api_key` and `headers` for OpenAI targets, `model_name`, `endpoint`, `api_key`,
`headers` and `extra_body_parameters` for LiteLLM targets (including Claude), and
the region, key and resource ID for the Azure Speech converters; overriding one of
these is an error. Such parameters report `copy_locked: true`, and components
declare them in `COPY_LOCKED_PARAMETER_NAMES`. Missing, changed, or ambiguous sources
produce an error. If a source was renamed, a unique matching hash can resolve it.
An optional `effective_hash` checks the reconstructed object's identity.
Converter descriptors expose `reconstructable` and `reconstruction_error`;
target REST descriptors expose runtime support in `capabilities` and inclusive
bounds in the `generation_ranges` map, such as `{"temperature": [0, 2]}`, independent
of reconstruction. Missing entries mean unknown bounds, not lack of support.
Reconstruction preserves explicitly configured ranges and leaves omitted entries
to model inference. Use
[runtime generation configuration](../targets/0_prompt_targets.md#runtime-generation-configuration)
for per-request overrides instead of rebuilding a target.
Constructor inputs that are not in the registry's build contract are not
discarded silently: reconstruction is rejected. Such sources can still be used
as registered objects.
Reconstruction retains resolved defaults from the declared constructor chain,
including explicitly forwarded parent parameters. Arguments generated inside a
constructor are not treated as extra inputs from its caller.

This REST flag applies to targets, converters, and scorers. `AttackRegistry`
remains a class catalog, not a store of attack instances, and has no new REST
endpoint.

Constructor annotations define parameter metadata and coercion. Enum parameters
accept member names or values. Types that inherit `StructuredParameterValue` declare their
allowed variants through `get_registry_input_variants()`; the registry
derives each variant's constructor fields and accepts `{ "type": "<name>",
"parameters": { ... } }`. Word-selection strategies use this shared mechanism.
Both enums and structured inputs also accept existing Python objects. Use `Path` for a
local file input. Use `Path | str` when a component also supports a remote URL.
For this union, the registry preserves the supplied type: a `Path` stays a `Path`,
and a string stays a string. It never passes a URL through `Path`. Both union
orders have the same metadata, `type_name: "Path | str"`, including after a JSON
round-trip. Nullable annotations retain ` | None` in `type_name`, for example
`"int | None"`, `"list[int] | None"`, or `"Path | str | None"`. Registry references
use `"str | None"` or `"list[str] | None"` for nullable names. Deserialization
preserves these null values without a separate nullable flag. A plain type name
from an older payload keeps its existing non-nullable contract. Nullability is
independent of whether a parameter is required or has a default.

External construction rejects a parameter whose type includes `Path`, because its
value can name a file on the server. A caller that has made the value safe, as the
backend does by storing an uploaded file first, passes the name in
`allowed_path_params` to `create_instance_from_external_input`, or to
`create_named_instance` or `recreate_instance` with `external_input=True`.
In-process `create_instance` still accepts paths.

The backend exposes scorer types at `GET /api/scorers/types`, lists registered
instances at `GET /api/scorers`, retrieves one at `GET /api/scorers/{name}`, and
creates one with `POST /api/scorers` (`name`, `type`, and optional `params`). The
type response uses the registry's shared `Parameter` contract. Instance responses
include the complete `ScorerIdentifier`, including nested scorer and target
identifiers; target identifiers apply their existing credential-exclusion rules.
Construction and reference resolution remain owned by `ScorerRegistry`: an LLM
scorer's `chat_target` names a registered target, and a wrapper scorer's `scorer`,
`fallback_scorer`, `text_capable_scorer`, `image_capable_scorer`, or `audio_scorer`
names a registered scorer. The registry does not check what kind of scorer the name
resolves to; each wrapper is responsible for rejecting the wrong kind.
Scorer list responses build identifiers only for the requested page. Runtime
replacement clears the cached scorer service so requests use the new registry.

The backend owns file-upload handling and cleanup, not the registry.

## Source Registry

`SourceRegistry` holds observation sources, the components that acquire the
evidence a source-backed scorer judges (a conversation, a trace, files on a
surface). It discovers the source classes exported from
`pyrit.score.observation` and holds configured instances under `.instances`,
like the converter, scorer, and target registries. Sources have their own
namespace rather than sharing the scorer namespace: a source is configured
independently of the scorer that reads it, and one source can serve several
scorers.

A scorer's `source` argument is a registry reference, so a scorer can name a
registered source instead of receiving the object:

```python
from pyrit.registry import ScorerRegistry, SourceRegistry

SourceRegistry.get_registry_singleton().create_named_instance(
    name="workspace",
    type_name="LocalFileSurfaceSource",
    params={"root": "/path/to/workspace"},
)
scorer = ScorerRegistry.get_registry_singleton().create_instance("FileWriteScorer", source="workspace")
```

A live source object is still accepted and passes through unchanged.
`ScorerIdentifier` declares `source` in `constructor_references` rather than as
a promoted field, so stored scorer identities, their hashes, and the memory
schema are unchanged.

## Attack Class Registry

`AttackRegistry` discovers concrete `AttackStrategy` classes from
`pyrit.executor.attack`. It stores classes, not live attack instances, and has no
`.instances` property. Discovery works when `AttackTechniqueRegistry` is empty.
Discovery and constructor metadata do not construct attacks or call targets.

Use `get_class_names()`, `get_class()`, and
`get_all_registered_class_metadata()` to inspect the class catalog. Use
`register_class(CustomAttack, name="custom")` to add a custom class.
`get_registry_singleton()` returns the shared registry;
`reset_registry_singleton()` clears it. PyRIT setup also resets this registry.

After PyRIT initialization, build an attack with constructor arguments:

```python
from pyrit.executor.attack import AttackConverterConfig
from pyrit.registry import AttackRegistry, TargetRegistry

# objective_target is an existing configured target.
TargetRegistry.get_registry_singleton().instances.register(objective_target, name="objective")
attack = AttackRegistry.get_registry_singleton().create_instance(
    "PromptSendingAttack",
    objective_target="objective",
    attack_converter_config=AttackConverterConfig(),
    max_attempts_on_failure=1,
)
```

`objective_target` accepts a registered target name or a live target object.
Simple scalar inputs use the shared resolver. Pass live Python configuration
objects, such as `AttackAdversarialConfig`, `AttackConverterConfig`, and
`AttackScoringConfig`, for nested components. Advanced Python values, such as a
prompt normalizer or a parameter class, pass through unchanged. The shared
resolver also constructs explicitly declared structured configuration variants.

An attack class implements the conversation algorithm. An attack technique
factory selects and configures that class, converters, scorers, and seeds.
`AttackTechniqueRegistry` continues to store those factories separately.

## See Also

- [Class Registries](1_class_registry.ipynb) - ScenarioRegistry, InitializerRegistry
- [Instance Registries](2_instance_registry.ipynb) - ConverterRegistry, ScorerRegistry, TargetRegistry
