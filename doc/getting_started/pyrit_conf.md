# Configuration File (.pyrit_conf)

The recommended way to configure PyRIT. A `.pyrit_conf` file declares your database, initializers, and environment files in one place. PyRIT loads it automatically, from the command line and from Python, so you don't have to pass options every time.

## Quick Setup

Create `~/.pyrit/.pyrit_conf`. An empty file is enough to load your variables from `~/.pyrit/.env` and `~/.pyrit/.env.local`:

```bash
mkdir -p ~/.pyrit
touch ~/.pyrit/.pyrit_conf
```

In PowerShell, use `New-Item ~/.pyrit/.pyrit_conf`.

To load them from Key Vault instead, name a bootstrap document:

```yaml
env_akv_ref:
  - https://my-vault.vault.azure.net/secrets/my-pyrit-env
```

The Key Vault secret value uses dotenv syntax. When Azure is unavailable or you need a quick local patch, put only those values in `~/.pyrit/.env.local`.

## File Location

The default configuration file path is:

```text
~/.pyrit/.pyrit_conf
```

PyRIT looks for this file whenever it starts: from the CLI, the shell, the GUI backend, or `initialize_pyrit_async` in a script or notebook. To use another file, name it with `--config-file` or `config_file`.

If the file doesn't exist, PyRIT uses its built-in defaults and the process environment. It doesn't read `~/.pyrit/.env` or `~/.pyrit/.env.local`, because only a configuration file points to them. If those files exist, PyRIT prints how to load them.

A file that can't be parsed, or that has an invalid value, stops PyRIT with an error that names the file.

## Environment Configuration

```{important}
Azure Key Vault is PyRIT's canonical environment source for shared, CI/CD, and deployed configuration. `~/.pyrit/.env` remains supported, but PyRIT warns because plaintext files are less secure. Use `~/.pyrit/.env.local` for deliberate plaintext local iteration or when Azure is unavailable.
```

See [Populating Secrets](./populating_secrets.md) for provider-specific variable examples.

### Loading Order

PyRIT loads environment sources in this order:

1. Existing process environment variables.
2. A Key Vault bootstrap document, `~/.pyrit/.env`, or explicit `env_files`. These sources fill only missing values.
3. Files named `.env.local`. These are the only dotenv sources that override existing values.

When `env_akv_ref` is configured, PyRIT ignores `~/.pyrit/.env`, emits a security warning, and still loads `~/.pyrit/.env.local`. Explicit `env_files` are never blocked based on their filename or location.

This applies to scripts and notebooks too. If your file names a shared Key Vault document, they use its values, including database settings such as `AZURE_SQL_DB_CONNECTION_STRING`. For one script that should use your own values, pass `env_files=[Path.home() / ".pyrit" / ".env"]` to `initialize_pyrit_async`.

### Using .env.local for Overrides

Use `~/.pyrit/.env.local` to override process or Key Vault values deliberately. This is useful for:

- Testing different targets
- Using personal credentials instead of shared ones
- Switching between configurations quickly

Only put the values you need to patch in this file. Because it contains plaintext secrets, do not commit it.

### Authentication Options

**API keys:** Store shared API keys as Key Vault scalar secrets and reference them from the bootstrap document with `kv:`. For local-only work, place them in `.env.local`.

**Azure Entra Authentication (Optional):** For Azure resources, you can use Entra auth instead of API keys. This requires the [Azure CLI](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli) and `az login`. When using Entra auth, you don't need to set API keys for Azure resources.

## Configuration Fields

The `.pyrit_conf` file is YAML-formatted with the following fields:

### `memory_db_type`

The database backend for storing prompts and results.

| Value       | Description                                                 |
| ----------- | ----------------------------------------------------------- |
| `in_memory` | Temporary in-memory database (data lost on exit)            |
| `sqlite`    | Persistent local SQLite database **(default)**              |
| `azure_sql` | Azure SQL database (requires connection string in env vars) |

Values are case-insensitive and accept underscores or hyphens (e.g., `in_memory`, `in-memory`, `InMemory` all work).

### `initializers`

A list of built-in initializers to run during PyRIT initialization. Initializers configure default values for converters, scorers, and targets. Names are automatically normalized to snake_case.

Each entry can be:

- **A simple string** — just the initializer name
- **A dictionary** — with `name`, optional `args` (each arg is a list of strings passed to `initialize_async`), and optional `background` (see [Background Initializers](#background-initializers))

Example:

```yaml
initializers:
  - scorer
  - name: target
    args:
      tags:
        - default
        - scorer
```

Run `pyrit_scan list-initializers` (or `list-initializers` inside `pyrit_shell`) to see all registered initializers. See the [initializer documentation notebook](../code/setup/pyrit_initializer.ipynb) for reference.

#### Recommended Defaults

Most users should enable the following initializers. These are what the `.pyrit_conf_example` ships with and support normal `pyrit_scan` and automated scenario workflows.

| Initializer | What It Registers | When You Need It |
| --- | --- | --- |
| `target` | Prompt targets (OpenAI, Azure, AML, etc.) into the `TargetRegistry` | Recommended for `pyrit_scan` and registry-based workflows |
| `converter` | Curated core converter presets | Recommended when attaching registered converters to techniques |
| `scorer` | Scorers (refusal, content safety, harm-category, Likert, etc.) into the `ScorerRegistry` | Recommended for automated scoring and `pyrit_scan` evaluations |
| `technique` | Attack techniques into the `AttackTechniqueRegistry` | Recommended for scenarios that select registered techniques |
| `detect_target_capabilities` | Nothing new; it updates what each registered target supports | Recommended when endpoints may support more or less than PyRIT declares for them |

The `converter` initializer registers a curated set of text, LLM, audio, and image converter presets. The
LLM-backed presets use the registered `adversarial_chat` target and are skipped when that target is not available.
The Azure Speech preset uses the standard Azure Speech environment variables and is skipped when they are not set.
Use `pyrit_scan list-converters` to list the presets that were registered.

Parameterized presets include past and future tense, professional and sarcastic tone, Spanish translation,
whitespace replacement with underscores, the `jailbreak_1.yaml` text jailbreak template, the packaged blank
canvas for text-to-image conversion, and the packaged benign cake image for the transparency attack.

```{note}
**Execution order follows listing order.** Initializers execute in the order they appear in the config, except those that run [in the background](#background-initializers). Ensure dependencies are satisfied — for example, list `target` before `scorer` since scorers need targets to be registered first.
```

(background-initializers)=
#### Background Initializers

`load_datasets` and `detect_target_capabilities` can take minutes, and PyRIT is usable without them, so they run in the background. They start together after the other initializers finish, wherever you list them, and PyRIT is ready without waiting for them. If one fails, the error is logged. A short-lived process may exit before they finish.

To make startup wait for one, set `background: false`. A dataset that can't be loaded then stops startup. A target that can't be checked doesn't: that's only logged, and the target keeps the capabilities it had.

```yaml
initializers:
  - name: load_datasets
    background: false
```

If the local backend then takes too long to start, increase `server.startup_timeout`.

`background: true` is an error for the other built-in initializers, which don't support running in the background. A custom initializer can opt in by setting `background = True` on its class.

From Python, `get_initializer_jobs()` in `pyrit.setup` shows which are still running. To wait for one, call `await get_initializer_jobs().wait_async(initializer)` with the initializer you passed to `initialize_pyrit_async`. That returns even if the initializer failed, so if your script needs the result, set `initializer.background = False` before you initialize. Setup then waits, and raises the error if a dataset can't be loaded.

```{important}
The default initializers were consolidated and renamed as part of the cleanup leading up to the **v1.0.0** release. Configurations created before v1.0.0 may still reference the removed names `simple`, `airt`, `scenario_technique`, or `scenario_objective_list` — replace them with the current initializers listed above.
```

The recommended config:

```yaml
initializers:
  - name: target
    args:
      tags:
        - default
        - scorer
  - name: converter
  - name: scorer
  - name: technique
  - name: detect_target_capabilities
```

#### Target Capability Detection

`detect_target_capabilities` checks every registered target when PyRIT starts, like **Auto-detect capabilities** in the GUI. It runs [in the background](#background-initializers), sending each target small test requests, one target at a time, and applies what the target supports. The Targets table shows which targets are waiting or being checked. Wherever you list it, and even with `background: false`, it runs after the other initializers and, on `pyrit_backend`, after saved targets are restored, so it checks those too.

The requests can incur provider charges each time PyRIT starts or is reinitialized. Remove the initializer to keep the declared capabilities. A target that can't be checked, for example because its credentials are rejected, also keeps them; the reason is logged, and the Targets table in the GUI shows it. Image, video, speech, and other targets without capability checks are skipped, as are private targets.

#### Optional Dataset Preload

`load_datasets` is not required for `pyrit_scan`, the GUI, suites, or the API: each of them loads the selected datasets that aren't stored yet, from their registered providers, before the run starts. A scan never replaces a stored dataset. To get a new copy, choose **Reload** on the dataset's page under Datasets, or use `load_datasets` with `reload: true` (below).

A scan started from Python loads nothing. Call `await scenario.load_datasets_async()` after you set the run's parameters and before you start it, or the run raises `MissingDatasetError` naming that call.

Use `load_datasets` only when you intentionally want to preload datasets—for example, to warm a shared cache, prepare an offline environment, or have a deployment load its datasets when it starts:

```yaml
initializers:
  - name: target
  - name: scorer
  - name: technique
  - name: load_datasets
```

With no arguments, `load_datasets` loads the datasets the registered scenarios use by default. To choose others, set either `dataset_names` (list the datasets you want by name) or `tags` (datasets whose metadata matches the tags, such as `jailbreak` or `multilingual`); setting both is an error. Only selected datasets that memory doesn't store yet are loaded; `reload: true` fetches them again and replaces their stored copies:

```yaml
initializers:
  - name: load_datasets
    args:
      dataset_names:
        - harmbench
      reload: true
```

A `load_datasets` entry loads one dataset at a time, so that only one is in memory. Entries load at the same time, so don't name a dataset in two of them. Loading can take a long time and may require network access, provider credentials, or acceptance of gated dataset licenses. A dataset that fails to load, for example because its credentials are missing, stops the load with an error that names it. Each dataset is stored when it finishes loading, so the next start loads only what is still missing. A name in `dataset_names` that isn't a registered dataset stops startup before anything is fetched.

`load_datasets` runs [in the background](#background-initializers), so a failed load is logged and PyRIT keeps running. Set `background: false` when the datasets must be there before PyRIT is ready, for example before a script that runs a scenario.

`load_default_datasets` is the deprecated name of this initializer. It still works, with a deprecation warning, until it is removed in 1.5.0. It waits for the load. To keep that behavior when you rename it to `load_datasets`, set `background: false`.

#### Optional Scenario Suites

The `scenario_suite` initializer registers read-only suites with fixed presets. The
default `horizontal_techniques` suite applies 50 jailbreak templates, translation into
10 languages, and 10 encodings and obfuscations to the same `airt_harms` text
objectives, with one baseline. Launch it from the **Presets** tab of the GUI Scanner.

```yaml
initializers:
  - name: target
  - name: scorer
  - name: technique
  - name: scenario_suite
```

Presets list their templates, languages, and techniques explicitly, so results stay
comparable across runs. This suite is text-only and uses the existing scenario scoring behavior.

See [Scenario Suites](../code/scenarios/4_scenario_suites.ipynb) for the suite contents
and running a suite.

(custom-initializers-source)=
### `custom_initializers_source`

Stores custom initializer Python files in a local directory or Azure Blob container. An Azure URI may include a blob-name prefix, which behaves like a folder:

```yaml
custom_initializers_source: https://account.blob.core.windows.net/pyrit-storage/custom-initializers
```

With this configuration, PyRIT reads and writes scripts directly under the `custom-initializers/` prefix in the `pyrit-storage` container. A SAS query string may be included; otherwise, PyRIT uses `DefaultAzureCredential`. The default is `~/.pyrit/custom_initializers`.

```{warning}
When `allow_custom_initializers: true`, the backend imports every script in this source at startup and during live reinitialization, under the backend's identity. PyRIT does not sign or verify these scripts, so write access to this source is code-execution authority on the backend. The same applies to write access to `.pyrit_conf`, which selects this source and `initialization_scripts`. Grant write access only to principals you already trust as backend administrators, and use a dedicated directory or blob prefix that less-trusted users and services cannot write to.
```

### `scenario_presets_source`

Stores scenario presets in a local directory or Azure Blob container. An Azure URI may include a blob-name prefix, which behaves like a folder:

```yaml
scenario_presets_source: https://account.blob.core.windows.net/pyrit-storage/scenario-presets
```

Point several deployments at the same container to share presets between them. A SAS query string may be included; otherwise, PyRIT uses `DefaultAzureCredential`. The default is `~/.pyrit/scenario_presets`.

In a local directory, PyRIT writes a small hidden `.<name>.json.lock` file beside each preset to serialize concurrent writers. These files remain after a preset is deleted, and are safe to remove when no PyRIT process is running.

A preset document may set `"show_in_scanner": false`. The GUI no longer reads this field: the Scanner launches scenario suites, which the GUI calls presets, rather than individual scenario presets, and editing a scenario keeps the stored value. PyRIT versions that predate this field cannot read a document that sets it, so upgrade every deployment that shares the source before adding it.

A preset document may also set `"launch_defaults": {"objective_scorer": "<registered scorer name>"}` to choose the objective scorer its suite entries use, so presets in one suite can score differently. Omitting the section uses the scenario default. Older PyRIT versions cannot read presets that set it. The name stays portable: each deployment uses the scorer it registers under that name when the preset launches.

### `scenario_suites_source`

Stores ScenarioSuite definitions in a local directory or Azure Blob container. An Azure URI may include a blob-name prefix:

```yaml
scenario_suites_source: https://account.blob.core.windows.net/pyrit-storage/scenario-suites
```

Suites store ordered references to scenario presets and resolve each preset's current status when read. The `ScenarioSuiteRegistry` merges editable suites from this source with read-only suites registered by code. A stored document takes precedence when both layers use the same name, while creating or updating a document under a registered name is rejected so one name has one owner. Registered suites report no document version.

A SAS query string may be included; otherwise, PyRIT uses `DefaultAzureCredential`. The default is `~/.pyrit/scenario_suites`. Local writes use the same hidden lock-file and atomic replacement behavior as scenario presets. Startup scans the configured source so malformed suite documents are reported immediately without preventing the backend from starting.

`ConfigurationLoader` applies preset and suite storage sources before initializers register their definitions, including in notebooks and during live reload. Reload clears code registrations but preserves stored documents. Omitting a source setting restores its default location.

### `registry_recipes_source`

Stores saved targets, converters, scorers, and techniques in a local directory or Azure Blob container, so they come back when the backend restarts. Targets, converters, and scorers created through `POST /api/targets`, `POST /api/converters`, and `POST /api/scorers` with `"persist": true` are saved here. An Azure URI may include a blob-name prefix:

```yaml
registry_recipes_source: https://account.blob.core.windows.net/pyrit-storage/registry-recipes
```

A SAS query string may be included; otherwise, PyRIT uses `DefaultAzureCredential`. The default is `~/.pyrit/registry_recipes`.

Each kind has its own folder under the source (`targets/`, `converters/`, `scorers/`, `techniques/`), with one JSON file per saved entry named after the entry. A file holds the create request the entry was made with, and restore builds the entry through the API's create for its kind.

Restore can't tell who wrote a saved file, even one that names the user who saved it, so the backend rebuilds every entry in this source as an administrator, at startup and after a live apply. A file here can, for example, make the backend run a model's repository code, or use the server's identity on a storage container that the file names. Write access to this source is administrator authority on the backend: grant it only to principals you already trust as backend administrators, and use a dedicated directory or blob prefix that less-trusted users and services cannot write to.

The backend restores saved entries at startup and after a live apply, once the configured initializers have registered theirs. If any saved entry can't be restored, the backend doesn't become ready (state `failed`, outcome `restore-failed`), so a scan can't quietly run without an entry it expects. Until then, only the configuration, status and saved-entry routes answer; the rest return 503. Administrators see each failure with its reason in `GET /api/config/runtime` and on the GUI's Configuration page, where they can fix the listed files or delete them with **Delete** (`DELETE /api/saved-entries/{kind}/{name}`); everyone else sees that an administrator has to fix saved entries. When a folder couldn't be listed, check that the backend can read this source. Then apply the configuration, if `enable_live_reinitialization` is on and the backend runs as one worker and one replica, which live apply requires; otherwise, restart the backend. Files whose names aren't valid entry names (up to 64 lowercase letters, digits, and underscores, starting with a letter) aren't failures and don't block startup; administrators can see them under `restore_ignored` in `GET /api/config/runtime`.

#### Saved entry requirements

A saved file never holds a credential: restore refuses a file that stores a value for a parameter its class marks as a credential, such as `api_key`. A saved target also can't use a key from this server unless it is listed in `server_credentials` (below): otherwise it signs in with Microsoft Entra ID (`"auth_mode": "identity"`), which uses this server's Azure identity for everyone using the app, or needs no key. Targets from the server's configuration that it uses, such as a round-robin's members, keep their own sign-in. Restore refuses a target file that breaks these rules:

- It can't read an empty key from an environment variable or leave an address to this server's settings. An address the server would otherwise fill in must be a full http(s) or ws(s) address.
- It sets each setting its target type would otherwise read from this server's environment, such as an OpenAI target's `model_name`, and only parameters the create API accepts, so no Python objects such as `httpx_client_kwargs`.
- The addresses each target type declares (such as `endpoint`, `container_url` for Blob storage, or an A2A agent card path) can't hold a user name, password, SAS token, fragment, path parameters (`;`, `&`, `=`), or a query other than `api-version`, and a path can't have a query at all.
- In identity mode, an OpenAI target file sets `"headers": "{}"` in its `params` so that the server's `OPENAI_ADDITIONAL_REQUEST_HEADERS` aren't added. The OpenAI SDK adds the headers in `OPENAI_CUSTOM_HEADERS` to every request, so while the server sets it, OpenAI targets can't be saved and saved ones aren't restored. The SDK's `OPENAI_ORG_ID` and `OPENAI_PROJECT_ID` still apply to every OpenAI target on this server.
- GitHub Copilot, Hugging Face, HackAPrompt, LiteLLM, HTTP, and Copilot WebSocket targets can't be saved yet.

### `server_credentials`

Keys in this server's environment that users can pick by name for an OpenAI target instead of typing one. Each entry has a `name` users pick, the `env_var` that holds the key, and the only `endpoint` the key is sent to:

```yaml
server_credentials:
  - name: contoso
    env_var: CONTOSO_OPENAI_KEY
    endpoint: https://contoso.openai.azure.com/openai/v1
```

`GET /api/targets/types` lists each entry's name and endpoint for the types that can use it, never the key or the variable. A target that names an entry (`"server_credential": "contoso"` with `"auth_mode": "api_key"` in `POST /api/targets`) gets the key only when its endpoint is the entry's endpoint, compared with the scheme and host lowercased and a default port and trailing slash removed, and only when its headers don't set one that controls how a request is sent, such as `Host`. A saved target stores the entry's name, never the key, and reads the key again each time the backend starts, so rotating the variable's value takes effect at the next start. Restore refuses a saved target whose entry is no longer listed, whose variable isn't set, or whose endpoint is no longer the entry's endpoint, so changing an entry's endpoint stops every saved target that uses it.

For a gateway that expects a [custom API key header](../code/targets/0_prompt_targets.md#openai-api-key-headers), set `api_key_header` on the **target**, not in `server_credentials`. In **New Target**, choose **Server credential** and select the entry. In **API Key Header** below the credential picker, enter only the header name (for example `api-key`). Leave it blank for Bearer authentication. Switching to **Identity-based** or **No key** clears and hides this field. The target keeps the header name and credential reference across restarts and configuration applies, not the key.

List a variable that holds only this key. A variable a target reads on its own, such as `OPENAI_CHAT_KEY`, can still reach any endpoint through a Temporary target created without a key, so listing it doesn't limit where that key goes. Names are up to 64 lowercase letters, digits, and underscores, starting with a letter, and each name can be listed once. The default is none.

### `initialization_scripts`

Local paths to custom Python scripts containing `PyRITInitializer` subclasses. Paths can be absolute or relative to the current working directory.

| Value             | Behavior                           |
| ----------------- | ---------------------------------- |
| Omitted or `null` | No custom scripts loaded (default) |
| `[]` (empty list) | Explicitly load no scripts         |
| List of paths     | Load the specified scripts         |

```yaml
initialization_scripts:
  - /path/to/my_custom_initializer.py
  - ./local_initializer.py
```

### `env_files`

Optional local dotenv paths. Key Vault remains the canonical shared source; explicit files support local and non-Azure workflows.

| Value             | Behavior                                                 |
| ----------------- | -------------------------------------------------------- |
| Omitted or `null` | Load `~/.pyrit/.env` and `~/.pyrit/.env.local`           |
| `[]` (empty list) | Load **no** environment files                            |
| List of paths     | Load **only** the specified files (defaults are skipped) |

```yaml
env_files:
  - /path/to/.env
  - /path/to/.env.local
```

Local files use standard python-dotenv parsing and `${NAME}` interpolation. Ordinary files fill missing values; any file whose basename is `.env.local` overrides existing values. Explicit files load in their listed order.

Complete-value `kv:`, `akv:`, `azure_key_vault:`, and `env_akv_ref:` references resolve in local files as well as the remote bootstrap document. Local references may use any validated supported Key Vault URL; remote child references must remain in the bootstrap document's vault. A local assignment that loses to an existing value does not fetch its secret.

Ordinary malformed dotenv lines retain python-dotenv's permissive behavior. `env_akv_strict` controls malformed Key Vault reference syntax in all sources: strict mode raises; non-strict mode warns and skips that assignment. Authentication, authorization, transport, missing-secret, and missing-value failures always raise.

Environment loading preserves the historical non-transactional dotenv behavior. The bootstrap document and each local file update `os.environ` as they load. If a later source or child-secret lookup fails, assignments made by earlier sources remain in the process environment.

When `env_akv_ref` is not configured, an empty `env_files` list or missing default files leaves existing process environment variables unchanged and initialization continues.

`PYTHON_DOTENV_DISABLED` disables the complete PyRIT environment-loading step using python-dotenv's accepted true values (`1`, `true`, `t`, `yes`, and `y`, case-insensitive). When enabled, default discovery and configured `env_akv_ref` or `env_files` sources are skipped. Existing process environment variables remain unchanged.

### `env_akv_ref`

List-shaped Azure Key Vault bootstrap configuration. It may be omitted, empty, or contain one secret URL; multiple bootstrap URLs are rejected. The secret value contains dotenv-formatted entries, and authentication uses `DefaultAzureCredential`.

```yaml
env_akv_ref:
  - https://my-vault.vault.azure.net/secrets/shared-pyrit-env
```

The bootstrap document fills values missing from the process environment and uses native dotenv interpolation against the process environment and assignments already parsed. It can mix literal values, `${NAME}` interpolation, and complete-value references to scalar secrets in the same vault:

```dotenv
OPENAI_CHAT_ENDPOINT="https://example.openai.azure.com/openai/v1"
OPENAI_CHAT_KEY="kv:https://my-vault.vault.azure.net/secrets/openai-chat-key"
PINNED_OPENAI_CHAT_KEY="kv:https://my-vault.vault.azure.net/secrets/openai-chat-key/version-id"
OPENAI_CHAT_MODEL="${PYRIT_OPENAI_CHAT_MODEL}"
```

Resolution is limited to one child-secret lookup:

1. PyRIT validates and loads the bootstrap dotenv document.
2. For each complete-value Key Vault reference in that document, PyRIT fetches the same-vault scalar secret and replaces the environment value.

For example, if `OPENAI_CHAT_KEY="kv:https://my-vault.vault.azure.net/secrets/openai-chat-key"`, the value of the `openai-chat-key` secret becomes `OPENAI_CHAT_KEY` verbatim. If that secret happens to contain `kv:another-secret`, the final environment value is the string `kv:another-secret`; PyRIT does not fetch `another-secret`.

References must occupy the entire value. `kv:` is the canonical Key Vault prefix; `akv:`, `azure_key_vault:`, and `env_akv_ref:` are accepted aliases.

A Key Vault reference must use a full HTTPS secret URL from the bootstrap document's vault. Supported vault DNS suffixes are `.vault.azure.net`, `.vault.azure.cn`, and `.vault.usgovcloudapi.net`. An unversioned URL reads the latest secret version at initialization. Include the version in the URL to pin it. Short names, malformed paths, arbitrary hosts, and cross-vault child references are rejected before a client is created.

PyRIT does not cache referenced secrets. Each winning `kv:` occurrence performs a Key Vault read during initialization. References that lose to an existing process or earlier source are not fetched. The standalone exporter described below resolves bootstrap references independently and does not change runtime precedence.

```dotenv
LATEST_KEY_URI="kv:https://my-vault.vault.azure.net/secrets/openai-chat-key"
PINNED_KEY="kv:https://my-vault.vault.azure.net/secrets/openai-chat-key/version-id"
```

The bootstrap document stays in memory. Use `.env.local` when an intentional local override is required.

### `env_akv_strict`

Controls Key Vault bootstrap validation and Key Vault reference syntax in local files. It defaults to `true`.

```yaml
env_akv_strict: false
```

In strict mode, malformed bootstrap dotenv lines, valueless bootstrap entries, and malformed Key Vault references stop initialization. Empty assignments such as `OPTIONAL_VALUE=` remain valid. With `env_akv_strict: false`, PyRIT warns and skips malformed bootstrap entries and malformed reference assignments without logging secret values.

Non-strict mode does not suppress operational failures. Missing secrets, authentication, authorization, transport errors, and a bootstrap document with no valid assignments still stop initialization. Loading remains non-transactional, so earlier successful assignments remain.

Key Vault clients use an explicit Azure retry policy with up to three retries and exponential backoff. Bootstrap parsing, invalid or missing secrets, authentication, authorization, and Azure transport failures are raised as `KeyVaultInitializationException` with the original exception preserved as the cause. The exception remains `ValueError`-compatible for callers migrating from the previous contract.

### Exporting AKV Configuration for Debugging

Environment initialization never writes secrets to disk. To inspect an AKV-only configuration explicitly from a source checkout, run the standalone helper:

```powershell
python -m build_scripts.export_akv_environment `
  --secret-url https://my-vault.vault.azure.net/secrets/my-pyrit-env
```

The helper accepts exactly one `--secret-url` and writes `~/.pyrit/.env_akv` by default. This file is not auto-loaded by PyRIT and excludes process, `.env`, explicit file, and `.env.local` values.

The helper resolves child-secret references and writes plaintext secrets with owner-only permissions where supported. It refuses to overwrite an existing path; remove the file when debugging is complete. Use `--output` to select a different path and `--non-strict` to skip malformed entries or references with warnings.

### `silent`

If `true`, suppresses print statements during initialization. Useful for non-interactive environments or when embedding PyRIT in other tools. Defaults to `false`.

### `target_health_checks`

Whether scenarios and attacks check their targets before using them, and the backend API checks a target before creating it, refusing one that can't be used (see [target health checks](../code/targets/0_prompt_targets.md#target-health-checks)). Set `false` for offline runs, mocked targets, or tests that count requests. Checks are on by default. Omitted, a start keeps the process's current setting, and a live reinitialization turns the checks back on.

### `server`

Client settings for connecting to or launching a PyRIT backend.

| Field | Description | Default |
| --- | --- | --- |
| `url` | Backend URL used when `--server-url` is omitted | `http://localhost:8000` |
| `startup_timeout` | Seconds `pyrit_scan start-server` waits for a healthy backend before terminating the spawned process | `120` |
| `auth_mode` | Backend authentication mode: `auto`, `azure_cli`, `device_code`, or `none` | `auto` |

`startup_timeout` must be a finite number greater than zero. The `--startup-timeout` CLI option overrides the configured value for an individual scanner invocation.

Set `server: null` to reset all server settings, including values inherited from an earlier configuration layer, to their defaults.

```yaml
server:
  url: http://localhost:8000
  startup_timeout: 120
  auth_mode: auto
```

In `auto` mode, the CLI reads the backend's public `/api/auth/config` endpoint. It sends no
token when authentication is disabled. For an authenticated backend, it uses Entra device-code
login with the exact Microsoft Graph `User.Read` scope. The encrypted persistent token cache
normally prevents a new prompt on each run. A non-interactive process fails instead of waiting
for a prompt.

Use an explicit mode when needed:

```yaml
server:
  url: https://copyrit.example.com/
  auth_mode: azure_cli
```

`azure_cli` is an explicit compatibility mode. It can send a Microsoft Graph token with
permissions beyond `User.Read` because the Azure CLI application controls the token's granted
permissions. Prefer `auto` or `device_code`. If you accept this behavior, sign in to the
backend's tenant before using `azure_cli`:

```bash
az login --tenant <tenant-id>
pyrit_scan --config-file ./.pyrit_conf list-scenarios
```

Use `device_code` to require the same exact-scope interactive flow as `auto`. Use `none` only
when you intentionally need to suppress authentication discovery. Access tokens are not stored
in `.pyrit_conf`.

## Configuration Precedence

PyRIT uses a 3-layer configuration precedence model. **Later layers override earlier ones:**

```{mermaid}
flowchart LR
    A["1. Default config\n~/.pyrit/.pyrit_conf"] --> B["2. Explicit config file\n--config-file path"]
    B --> C["3. Individual arguments\nCLI flags / API params"]
```

| Priority | Source                 | Description                                                             |
| -------- | ---------------------- | ----------------------------------------------------------------------- |
| Lowest   | `~/.pyrit/.pyrit_conf` | Loaded automatically if it exists                                       |
| Medium   | Explicit config file   | Passed via `--config-file` (CLI) or `config_file` parameter             |
| Highest  | Individual arguments   | CLI flags like `--initializers` or API keyword arguments               |

This means you can set sensible defaults in `~/.pyrit/.pyrit_conf` and override specific values on a per-run basis without modifying the file.

Two pairs of settings are replaced together, because each pair is one choice: `initializers` with `initialization_scripts`, and `env_files` with `env_akv_ref`. Passing either one as an argument drops the file's value for both.

`initialize_pyrit_async` and `initialize_from_config_async` read one file. If you name one, they don't read `~/.pyrit/.pyrit_conf`.

### Execution Order Within Resolved Configuration

The 3-layer model above determines **which config values are selected**. Once resolved, the values are applied in a fixed runtime order:

1. Process values are retained, AKV or ordinary local sources fill gaps, and `.env.local` applies final overrides
2. Default values are reset
3. Memory database is configured (from `memory_db_type`)
4. Initializers are executed in listed order, then [background initializers](#background-initializers) start

Because initializers run last, they can modify anything set up in earlier steps — including environment variables and the memory instance. In practice, built-in initializers like `target` and `scorer` only call `set_default_value` and `set_global_variable` and do not touch memory or environment variables. However, a custom initializer could override those if needed. When this happens, the initializer's changes take effect because it runs after the other settings have been applied.

## Usage

### From the CLI

The CLI and shell automatically load `~/.pyrit/.pyrit_conf`. You can also point to a different config file:

```bash
pyrit_scan run airt.scam --config-file ./my_project_config.yaml
```

Individual CLI arguments (like `--initializers`) override values from the config file.

### From Python

`initialize_pyrit_async` reads `~/.pyrit/.pyrit_conf`, and what you pass wins over the same setting in the file:

```python
from pyrit.setup import initialize_pyrit_async

# Uses the file's environment and initializers, with an in-memory database
await initialize_pyrit_async(memory_db_type="InMemory")

# Uses another file, which must exist
await initialize_pyrit_async(memory_db_type="InMemory", config_file="/path/to/my_config.yaml")
```

- `memory_db_type` always comes from the call, not the file.
- Your `initializers` or `initialization_scripts` run instead of the file's. Pass `initializers=[]` to run PyRIT's built-in targets and techniques instead of the file's initializers, or `load_defaults=False` to run none.
- If the file lists no initializers or scripts, the built-in targets and techniques are registered. If it lists any, only those run, so list `target` and `technique` too if you need them.
- The file's `allow_custom_initializers` and `custom_initializers_source` apply, so it can name a stored custom initializer.

Use `initialize_from_config_async` to take everything, including the database, from the file:

```python
from pyrit.setup import initialize_from_config_async

# Uses ~/.pyrit/.pyrit_conf by default
await initialize_from_config_async()

# Or specify a custom path
await initialize_from_config_async("/path/to/my_config.yaml")
```

For more control, use `ConfigurationLoader.load_with_overrides` which implements the full 3-layer precedence model:

```python
from pathlib import Path
from pyrit.setup import ConfigurationLoader

# Layer 1 (~/.pyrit/.pyrit_conf) is always loaded automatically if it exists.
# Layer 2 and 3 overrides are optional keyword arguments:
config = ConfigurationLoader.load_with_overrides(
    config_file=Path("./my_project.yaml"),  # Layer 2: explicit config file (omit to skip)
    memory_db_type="in_memory",  # Layer 3: override database type
    initializers=["target", "scorer"],  # Layer 3: override initializers
)

await config.initialize_pyrit_async()
```

## Full Example

Below is an annotated example showing all available fields. Copy this to `~/.pyrit/.pyrit_conf` and customize as needed, or copy over from `.pyrit_conf_example` in the base PyRIT folder (i.e. `PYRIT_PATH`).

```yaml
# Memory Database Type
# Options: in_memory, sqlite, azure_sql
memory_db_type: sqlite

# Built-in initializers to run
# Each can be a string or a dict with name + args
initializers:
  - name: target
    args:
      tags:
        - default
        - scorer
  - name: converter
  - name: scorer
  - name: technique
  # Optional preload/cache warming; a scan loads the datasets it needs that aren't stored yet.
  # Preloading can take several minutes and may require network access,
  # provider credentials, and accepted dataset licenses.
  # - name: load_datasets
  # Sends each target small test requests, which may incur charges.
  - name: detect_target_capabilities

# Custom initialization scripts (optional)
# Omit or set to null for no scripts; [] to explicitly load nothing
# initialization_scripts:
#   - /path/to/my_custom_initializer.py

# Canonical: zero or one Azure Key Vault bootstrap environment document
# env_akv_ref:
#   - https://my-vault.vault.azure.net/secrets/my-pyrit-env
# env_akv_strict: true

# Optional plaintext local patch or non-Azure workflow
# env_files:
#   - /path/to/.env.local

# Suppress initialization messages
silent: false

# Check targets before runs use them (on by default)
# target_health_checks: false

# Backend connection and local startup settings
server:
  url: http://localhost:8000
  startup_timeout: 120
```

## What's Next?

Once you're configured, head to the [Framework](../code/framework.md) to start using PyRIT.
