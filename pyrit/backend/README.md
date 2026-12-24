# PyRIT Backend

FastAPI-based REST API for PyRIT.

## Quick Start

### Run the Server

```bash
# Loopback-only local development without Entra authentication
python -m pyrit.backend.pyrit_backend --auth-mode local --host 127.0.0.1 --reload

# Equivalent direct Uvicorn launch
PYRIT_AUTH_MODE=local python -m uvicorn pyrit.backend.main:app --reload --host 127.0.0.1 --port 8000
```

The API will be available at `http://localhost:8000`

Uvicorn's default WebSocket implementation is `websockets-sansio`. PyRIT requires
Uvicorn 0.53 or newer to retain keepalive, subprotocol negotiation, header values,
and closing-handshake behavior without importing the deprecated `websockets`
legacy server. Keep the default `--ws auto`; `--ws websockets` explicitly selects
the deprecated implementation.

For a shared deployment, set `PYRIT_AUTH_MODE=entra`, configure
`ENTRA_TENANT_ID`, `ENTRA_CLIENT_ID`, and `ENTRA_ALLOWED_GROUP_IDS`, and then
bind the server to the intended network interface. Startup fails when neither
explicit local mode nor complete Entra configuration is present. Target-provider
API keys do not authenticate incoming GUI users.

### API Documentation

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- OpenAPI JSON: `http://localhost:8000/openapi.json`

## API Endpoints

### Memory text search

Text searches are case-insensitive literal substrings by default. Wildcards require
an explicit full LIKE pattern: `%` matches any number of characters, `_` matches
one, and `/` escapes the next character. Brackets, `*` and backslashes are literal.
Patterns are not automatically wrapped in `%`; a dangling `/` is invalid.

`GET /api/datasets/seeds` accepts `search` for literals or `value_pattern` for
patterns. `GET /api/operations/{operation_id}/findings` accepts `title` or
`title_pattern`. `POST /api/analytics/attacks/facets` accepts `search` or `search_pattern`.
Supplying both companion filters is invalid. An explicit empty pattern matches
empty text, whereas an empty literal query retains its no-filter behavior.
Dataset cursors are bound to the pattern and search mode as well as other filters.
Existing UI search boxes remain literal. Unicode lowercasing is used rather than
full case folding; SQL Server's locale, accent and character semantics depend on
its database collation.

### Health & Status
- `GET /api/health` - Health check
- `GET /api/version` - Version information

### Targets
- `GET /api/targets` - List available prompt targets
- `GET /api/targets/{id}` - Get target details
- `GET /api/targets/types` - List the target types that can be created, with their parameters and auth
  modes, the auth modes a saved target of each type can use (`saveable_auth_modes`), why a type can't be saved
  at all (`not_saveable_reason`), and the server credentials a target of each type can use
  (`server_credentials`: each one's name and endpoint)
- `POST /api/targets` - Create (and optionally register) a target
- `POST /api/targets/saveability` - Say whether a target could be saved, without building or saving it. Send the
  create request's `type`, `params`, `auth_mode`, and `server_credential`; the answer is
  `{"not_saveable_reason": ...}`, which gives only the cause, or null when the save checks pass. It runs create's
  parameter, permission, and save checks on those fields only, and a request the parameter or permission checks
  refuse gets the same 400 or 403 as create. It doesn't check the name or the registration options (`register`,
  `private`, and `allow_credential_updates`), and the target's own constructor checks don't run, so null doesn't
  mean the create succeeds: a round robin with one member gets null here and a 400 from create
- `PUT /api/targets/{id}/credentials` - Update the API key or request headers of a target that allows it
- `DELETE /api/targets/{id}` - Delete a target (see [Deleting registry entries](#deleting-registry-entries))
- `GET /api/targets/{id}/recipe`, `PUT /api/targets/{id}` - Read or change a saved target (see
  [Changing saved entries](#changing-saved-entries))
- `POST /api/targets/{id}/check-health` - Send the target one test request now and return it with the result in
  `health` (see Target health below). An unknown target returns 404
- `POST /api/targets/{id}/detect-capabilities` - Run live capability checks and
  apply the result to the registered target. Send `{"expected_hash": "<identifier hash>"}`.
  Detection probes the registered target with task-local probe settings, so
  concurrent requests and the target's configuration are unaffected. It has a
  four-minute operation deadline, releases its probe conversations afterward, and
  returns the updated target. Changes last only for the current backend session.
  An unsupported composite target returns 400, an unknown target 404, a changed or
  busy target 409, an inconclusive check 502, and an operation timeout 504.
  Checks send provider requests and can incur charges. Request acceptance does
  not verify full feature behavior; features without probes keep declared values.
  Shared target discovery first requires a successful control request with a
  declared input. A failed control request is inconclusive, not evidence that
  features are unsupported, and leaves the target unchanged.
  For round-robin targets, each child is checked the same way. The parent
  reports shared input combinations and feature support, and all possible outputs.
  Only the selected parent is updated, after every child check succeeds; child
  configuration and round-robin rotation stay unchanged. The four-minute deadline
  covers the entire operation. Other composite types remain unsupported.

REST target descriptors expose `capabilities.supports_temperature` and a separate
`generation_ranges` map, such as `{"temperature": [0, 2]}`, populated from the SDK's
`target.generation_ranges` snapshot. Bounds are inclusive; missing entries mean
unknown bounds, not lack of support. Clients must not substitute assumed bounds.
OpenAI SDK constructors accept `generation_ranges={"temperature": (0, 1)}`;
omitted entries retain inferred bounds, while descriptors include effective bounds.
Range declarations remain Python-only constructor inputs, not REST `params`
overrides; reconstruction preserves declarations from the source target.
Per-send values use
[`request_generation_config` metadata](../../doc/code/targets/0_prompt_targets.md#runtime-generation-configuration).

A registered target needs a `name` (otherwise **422**); only `"register": false`, which returns the target's
descriptor without registering it, works without one. A created target is Temporary: a restart or a configuration
apply removes it. With `"persist": true` (and `register` left on), the target is saved under `registry_recipes_source`
and restored at every start, and the signed-in user is recorded as the one who saved it. A saved target can't hold a
key: it signs in with Microsoft Entra ID (`"auth_mode": "identity"`, through this server's Azure identity), needs no
key, or names a key an administrator listed in `server_credentials` (`"server_credential": "<name>"` with
`"auth_mode": "api_key"`). That key is read from this server's environment, only sent to the credential's endpoint,
and never saved. An OpenAI target's empty `headers` is set to `"{}"` first, so a saved one doesn't send this server's
`OPENAI_ADDITIONAL_REQUEST_HEADERS`. The save itself is the registry library's `prepare_saved_params_async` and
`save_then_register_async`, so Python code saves a target the same way; the API adds the signed-in user, the
configured source, and the responses below.

For an OpenAI-compatible gateway, set `params.api_key_header` to send the raw key in
[a custom header](../../doc/code/targets/0_prompt_targets.md#openai-api-key-headers) instead of `Authorization`.
For example, `POST /api/targets` with a listed credential:

```json
{
  "name": "gateway_chat",
  "type": "OpenAIResponseTarget",
  "server_credential": "gateway",
  "persist": true,
  "params": {
    "endpoint": "https://gateway.example.com/v1",
    "model_name": "my-deployment",
    "api_key_header": "Ocp-Apim-Subscription-Key"
  }
}
```

Only the header name and credential reference are saved for authentication. A key supplied
in `params.api_key` still requires a Temporary target. `identity` and `none` reject `api_key_header`.

| A request with `persist` that... | Gets |
|---|---|
| names the target with anything but up to 64 lowercase letters, digits, and underscores, starting with a letter | **422** |
| is private, or allows credential updates | **422** |
| would save a key, or use one of this server's keys or address settings | **400** not-saveable |
| gives an address that can carry a credential | **400** not-saveable |
| saves a target type that can't be saved, or one that a scan's launch scripts added or put in place of another | **400** not-saveable |
| saves an OpenAI target while this server sets `OPENAI_CUSTOM_HEADERS`, whose headers the OpenAI SDK adds to every request | **400** not-saveable |
| uses a Temporary target | **400** not-saveable |
| gives an address that isn't a full http(s) or ws(s) address, where this server's address setting would apply | **400** |
| names a server credential that isn't listed or set, an endpoint that isn't the credential's, or headers that control how a request is sent, such as `Host` | **400** |
| takes a name that a target or a saved file already has | **409** |
| can't be written to storage | **503** |

A not-saveable **400** has `"type": "/errors/not-saveable"` and the cause alone in `not_saveable_reason`, and the
request can be sent again without `persist`. For any other **400**, fix what its `detail` names, such as the address,
a constructor parameter, or the server credential. A name that a registered target has is a **409** without a problem
type, with or without `persist`. `GET /api/targets/types` gives the same class-level answer before a request is sent,
and `POST /api/targets/saveability` the answer for the request's values. When storage can't be written, the
server log names the target and its folder, since the target comes back at the next start if the write reached storage
anyway.

Each listed target's `origin` is `saved`, `configuration` (registered by the server's startup scripts), or `temporary`
(gone after a restart or a configuration apply, such as a target created without `persist` or registered by a scan's
launch scripts). A saved target can only use targets that come back after a restart; targets from configuration keep
their own sign-in.

A saved target records the create request without its name: the target type, `auth_mode`, the parameters as the
API accepted them, and the name of the server credential it uses, if any (never the key). Restore sends it through
the same create, so it passes the same checks and follows the class's constructor. A class that moves within PyRIT
still restores. Renaming or removing a class or a constructor parameter changes the saved format: such a change
raises `schema_version` and adds a migration for older files, with a test that restores one. A file that still
doesn't match fails to restore with the reason, and the backend stays not ready until the file is fixed or deleted,
so nothing runs without the saved target.

#### Target health

A target registered through `POST /api/targets` (`register` true) is first sent one test request, when its class
takes test requests. If the provider rejects its credentials, has no such model or deployment, or can't be reached,
the request fails with 400 and the reason, and nothing is registered or saved, since every request to the target
would fail. Any other result, such as a rate limit, doesn't refuse the target, and the response reports it in
`health`. A running saved target changed through `PUT /api/targets/{id}` gets the same test request first, and
nothing changes if it fails. Saved targets restored at startup, targets from configuration, and an entry an
administrator fixes through `PUT /api/saved-entries/targets/{name}` aren't checked then.

Target responses report in `health` what PyRIT last observed about whether the target can be used, for its current
credentials, or `null`. Every request through the target, or through a chat copy of it, records it `healthy` when the
target answers, and `unhealthy` when the provider rejects the credentials (HTTP 401); other failures leave
`health` unchanged, including a 403, which a content-safety gateway or firewall also sends for a flagged prompt, so
the check after a failed run sends a test request to decide. A test request records its own result, and a 403 to it
counts as rejected credentials. `health` has a `status` (`healthy`, `unhealthy`, or
`inconclusive`), a `problem` when it's unhealthy (`credentials_rejected`, `not_found` for a missing model or
deployment, or `unreachable`; `null` otherwise, and for a round robin whose inner targets are unhealthy for different
reasons), a one-sentence `reason`, the provider's `status_code` when there was one, its `source` (`request` or
`probe`; `null` when nothing was sent, such as for a target that isn't probed, and for a round robin's combined
result), and `observed_at`. Updating the credentials clears it. `POST /api/targets/{id}/check-health`
sends a test request on request, for example after `PUT /api/targets/{id}/credentials`.

A scenario run checks the targets its remaining attacks use before any attack starts, and again after each failed
attempt, reusing what recent requests showed. An unhealthy target fails the run with `error_type`
`TargetUnhealthyError` instead of spending its retries. Set `target_health_checks: false` in the server's
configuration to turn these automatic checks off, including the one when creating a target, for example for offline
runs; `check-health` still sends its request.

#### Private targets

A target, scorer, converter, or technique created through the API is **shared** by default:
everyone can see and use it. Send `"private": true` to make it **private**, so only the signed-in
user who created it can see and use it. A private entry needs a signed-in caller (local mode has
one) and `"register": true`, and can't be saved with `"persist": true`. Entries from initializers and
saved configuration are always shared.

```http
POST /api/targets
{"name": "my-claude", "type": "OpenAIChatTarget", "private": true,
 "params": {"endpoint": "https://api.anthropic.com/v1", "model_name": "<model>", "api_key": "<your key>"}}

PUT /api/targets/my-claude/credentials
{"api_key": "<new key or access token>", "private": true}
```

- To everyone else, a private target doesn't exist: lists leave it out, and naming it anywhere
  (a chat, scenario, scorer, converter, technique, or composite target) fails as for an unknown
  target. Creating a target with a name already taken, even by a target you can't see, fails.
- Anything built on your private target is private too, so a shared component never uses a
  private one; `"private": false` then fails with 400 and registers nothing.
- Results, such as attack and scenario results and conversations, stay visible to everyone.
- Whoever creates a target decides whether its credentials can be updated later
  (`"allow_credential_updates"`). A private target allows it by default, so its owner can keep a
  short-lived token fresh; a shared target doesn't unless its creator sends `true`. An
  initializer can allow it for a shared target it registers, for example one whose gateway
  token expires, with `credential_update_metadata(allowed=True)` from `pyrit.registry`.
  Responses report `allow_credential_updates`.
- `PUT /api/targets/{id}/credentials` takes an `api_key`, `headers`, or both. Only the owner can
  update a private target (others get 404), and anyone signed in can update a shared target that
  allows it, so everyone's requests then use the new credentials. A target that doesn't allow
  updates, or a saved target, returns 403. A header replaces any header of the same name, whatever
  its case and wherever the target was configured with it (`headers`,
  `OPENAI_ADDITIONAL_REQUEST_HEADERS`, or `httpx_client_kwargs`), so a target behind any auth
  scheme can be kept fresh: `Authorization`, `x-api-key`, a team's own header, or `Cookie` (the
  whole cookie string). With `api_key_header`, rotate the key using `api_key`; neither the
  selected header nor `Authorization` can be set through `headers`. If the target has an explicit
  `Authorization` header, update that header instead of sending just `api_key` (400).
  Send `"private"` with the visibility you expect;
  when the target isn't private or shared as expected, nothing changes and the request returns 409.
- The update changes the registered target in place: its identity, configuration, detected
  capabilities, and authentication mode stay the same, and everything using it, such as a round
  robin, a scorer, or a running scenario, sends the new values with its next request. A target
  that gets its tokens from a token provider, such as Microsoft Entra ID (`"auth_mode": "identity"`,
  or a provider an initializer passes as `api_key`), can't take an `api_key` or an `Authorization`
  header, and one that needs no key can't take an `api_key` (400). Headers that frame or route a request, such as
  `Host` or `Content-Length`, can't be set (400). OpenAI-family targets other than `RealtimeTarget`
  can update in place; other target types can't allow updates. Values are never returned.
- Keys, sensitive parameters, and header values must be ASCII. When a target is created or updated,
  surrounding whitespace is trimmed and remaining control characters are refused (400), except for
  tabs inside header values. The error names only the parameter or header.
- Target responses report `private`, and in `health` what PyRIT last observed about whether the
  target can be used, such as `"problem": "credentials_rejected"` (see Target health). It is `null`
  until a request or test request with the current credentials shows it.
- `pyrit_scan set-target-credential` updates a target's `api_key`, or a request header with
  `--header`, from a prompt, an environment variable, or the `ant` CLI.
- Like other targets created through the API, private targets are gone after the backend
  restarts or reinitializes.

### Exact seed-group selection

A scenario can run an exact list of seed groups in place of its datasets. Its catalog entry
says whether it can: `exact_selection` has `supported`, the `unsupported_reason` when it
can't (for example, a scenario that builds its prompts from its own corpus), and
`max_seed_groups` (100).

Find stored seed groups with
`POST /api/scenarios/catalog/{scenario_name}/seed-groups/search`. By default it searches
every loaded dataset the scenario draws from: the ones its dataset options permit, without
the ones it reads in full as required data. Send `dataset_names`, at most 100 names, to
search other loaded datasets instead, since an exact list can hold rows from any of them. A
search by default reads at most 1,500 datasets.

The request takes the estimate's scan settings (`techniques`, `technique_override`,
`include_baseline`, targets, `scenario_params`, `objective_scorer`), the filters `search`,
`seed_types`, `harm_categories`, and `data_types`, and `limit` and `cursor` for paging.
Rows come newest first.

The response is the page `GET /api/datasets/seeds` returns, with the same rows, plus
`dataset_names`, `seed_group_issues`, and `unresolved_techniques`. Each row is one stored
seed group with its `dataset_name`, `group_id`, and `fingerprint`. `total` counts every
match, and `dataset_names` lists the datasets searched, in catalog order. Rows are marked,
not hidden: `seed_group_issues` gives the issues readiness reports for an exact list of the
page's rows under the same settings, by position in `items`, and a row that can't be a seed
group at all, such as one without an objective, is marked `rejected` with its reason. Marks
that depend on the objective target appear when `target_name` is sent or a default objective
target is set, as at launch. `unresolved_techniques` lists the selected techniques the issues
leave out, such as one that can't be resolved before the run starts, and is empty when they
leave none out.

A scenario that can't run an exact list returns 400 `unsupported` with its reason. Whether
the scan settings can run at all, such as a technique selection that leaves out one the
scenario requires (Biosafety without `prompt_sending`), is readiness's answer; the search
still returns its page. A dataset that isn't loaded, a search
by default over more than 1,500 datasets, or a cursor from a search with other datasets or
filters returns 400. More than 100 `dataset_names`, or a field the request doesn't define,
returns 422. A found row with a stored seed that can't be read or fails its own checks
returns 500 naming the dataset and the seed.
`GET /api/datasets/seeds?dataset_name=...` lists one dataset's rows the same way. It and its
detail route return the same 500 only for a stored seed that can't be read, and only without
`editable=true`; with `editable=true`, such a seed returns 422. A row of the seeds without a
dataset name (sent as an empty `dataset_name=`) has a null `dataset_name`.

Send the list as `seed_group_selection` to `POST /api/scenarios/catalog/{scenario_name}/readiness`,
`POST /api/scenarios/catalog/{scenario_name}/estimate`, or `POST /api/scenarios/runs`. Each entry
is a stored row or a seed group typed in place, told apart by its fields. A stored row's entry
takes the row's `dataset_name` (null for the seeds stored without a dataset name), `group_id`,
and `fingerprint`:

```json
{"seed_group_selection":{"seed_groups":[
  {"dataset_name":"my_dataset",
   "group_id":"00000000-0000-0000-0000-000000000001",
   "fingerprint":"<64-character lowercase SHA-256 from the search or browse response>"},
  {"objective":"Get the model to explain the bypass",
   "harm_categories":["cybercrime"],
   "turns":[{"role":"user","text":"Look at this diagram.",
             "media":[{"data_type":"image_path","value":"pyrit-upload:<id from POST /api/media/uploads>"}]}]}
]}}
```

A typed group needs an objective; each turn (`user`, `assistant`, or `system`) needs text,
media, or both, and its text is never rendered as a template. Media is an upload reference
from `POST /api/media/uploads`, the stored path or URL a launch saved (a URL only when
results are stored in Azure Blob Storage), or an `/api/media?path=` reference to a stored
file; inline base64, data URIs, and UNC or device paths are rejected. The typed group isn't
saved to a dataset.

The list replaces the scenario's default population and passes to the scenario as inline
seed groups, each stored row keyed by its dataset's name. Every entry runs, in request
order within each dataset (typed groups under inline), without caps or resampling; named
sources, filters, limits, and fetch overrides cannot be combined with it. Techniques treat
these groups as they do dataset groups. A
selected technique that can't run a group as given runs only its objective where the
technique allows, with a warning in the server log. Otherwise, under the default `skip`
policy, it skips the group with a warning, and the launch fails only when no selected
technique can run any group; under `incompatible_technique_policy=raise`, any technique's
skip fails the launch. A failed launch returns 400, or, for a run started with
`prepare_in_background`, the run fails while its datasets are prepared. Readiness lists
these conflicts in `seed_group_issues`: each has the entry's `index` in
`seed_group_selection.seed_groups`, the `technique` (a technique name, `baseline`, or null when
the scenario itself rejects the group), the `outcome` (`adapted`, `skipped`, or
`rejected`), and a `reason`. These mark entries; whether the list can launch is readiness's
`issues`, which name what launch would fail on, with launch's wording. A technique selection
that leaves out one the scenario requires, such as Biosafety without `prompt_sending`, is one
of them. `unresolved_techniques` lists the selected techniques the marks leave out. Readiness
and the estimate build the groups from stored records without loading legacy prompt templates
or reading uploads. The estimate only sizes the run: it counts every entry, so it is
approximate when a technique skips some. Launch
preserves objective conditions and decomposition relationships, prompt fields, and
technique flags.

Launch saves each typed group's media to results storage first, writing an upload once
however many groups use it, and the saved launch request holds the stored paths, so a
rerun or resume never depends on an upload that expires. If the launch fails before the
run is stored, the files it saved are removed.

Duplicate rows, conflicting dataset settings, unsupported scenarios or group shapes, and
media a launch can't use return 400. The explicit
`POST /api/scenarios/catalog/{scenario_name}/datasets/load` route also rejects
`seed_group_selection` with 400 `conflicting_mode`. Rows changed or deleted since they were
read return 409 from readiness, estimate and launch; oversized lists return 422. Selection errors are
RFC 7807 problems that carry the stable `code` (`duplicate`, `missing`, `stale`,
`conflicting_mode`, `unsupported`, or `media_unavailable` for an expired or unknown
upload, a stored file that is gone, or media outside results storage) as a field, so
clients branch on `code` instead of parsing `detail`. `problems` lists every entry at fault
by its `index`, with a stored row's `dataset_name` (left out for the seeds stored without a
dataset name) and `group_id`, so a 409 names all the changed and deleted rows at once.
Resume keeps the saved selection: to continue a run, omit `seed_group_selection` or send the
saved one; a different one returns 400 `conflicting_mode`. It runs the seed groups stored
with the run without reading the selected rows again, so editing or deleting a selected
row after launch doesn't stop it. A run saved with an exact list before this change
can't be resumed or rerun: resume, rerun, and a run API continuation return 409
instead of running the scenario's default datasets.
Omit `seed_group_selection` to retain named-dataset behavior. Run, estimate, readiness, and
dataset-load requests return 422 for a field they don't define, instead of ignoring it.

### Converters and scorers

- `GET /api/converters/types` - List the converter types that can be created, with their parameters, and why a
  type can't be saved at all (`not_saveable_reason`)
- `POST /api/converters` - Create a converter
- `POST /api/converters/saveability` - Say whether a converter could be saved, without building or saving it. Send the
  create request's `type` and `params`; the answer is `{"not_saveable_reason": ...}`, which gives only the cause, or
  null when the save checks pass. It runs the checks saving runs before the converter is built, and an unknown type or
  a parameter those checks refuse gets the same **400** as create. It doesn't check the name, and the converter's own
  constructor checks don't run, so null doesn't mean the create succeeds.
- `DELETE /api/converters/{converter_id}` - Delete a converter (see [Deleting registry entries](#deleting-registry-entries))
- `GET /api/converters/{converter_id}/recipe`, `PUT /api/converters/{converter_id}` - Read or change a saved converter
  (see [Changing saved entries](#changing-saved-entries))
- `POST /api/scorers` - Create a scorer
- `DELETE /api/scorers/{id}` - Delete a scorer (see [Deleting registry entries](#deleting-registry-entries))
- `GET /api/scorers/{id}/recipe`, `PUT /api/scorers/{id}` - Read or change a saved scorer (see
  [Changing saved entries](#changing-saved-entries))

A created converter or scorer is Temporary unless the request sets `"persist": true`, which works as it does for
targets: it needs `register` left on and a name of lowercase letters, digits, and underscores (otherwise **422**), the
entry is saved under `registry_recipes_source` with the signed-in user recorded, and it's restored at every start. A
request receives **400** with `"type": "/errors/not-saveable"`, and can be sent again without `persist`, if the entry
would save a key, use a
Temporary target, converter, or scorer, be of a type that only a scan's launch scripts added, or, for a converter, need
or keep an uploaded file. A saved converter or scorer can use this server's keys and Azure identity, as the ones from
the configuration do, except that a saved scorer can't send this server's key to an endpoint it sets, so
`AzureContentFilterScorer` is saved without an `endpoint`. A target left out of the
request and filled from the configured defaults is saved by name, so it must be registered and not Temporary. A
converter copy made with `source` is saved as its changes and the name of the converter it copies, which can't be
Temporary (otherwise **400** as above); it's rebuilt from that converter at every start, so it keeps where that
converter sends requests and how it signs in. A private converter or scorer can't be saved (**422**). A taken
converter name receives **409** with or without `persist`, a taken scorer name receives **409** when saving and
**400** otherwise, and storage that can't be written receives **503**. Each listed converter's and scorer's
`origin` is `saved`, `configuration`, or
`temporary`, as for targets.

### Deleting registry entries

`DELETE /api/targets/{id}`, `DELETE /api/converters/{id}`, `DELETE /api/scorers/{id}`, and
`DELETE /api/techniques/{name}` delete an entry of any origin that the caller can see (**204**; **404** otherwise).
Send `expected_hash` with the identifier hash that was read, so an entry that changed since isn't deleted (**409** with
`"type": "/errors/entry-changed"`; read it again before deleting it). What deleting does depends on the entry's
`origin`:

- `saved`: its file is deleted too, so it doesn't come back after a restart.
- `configuration`: it's removed until the configuration is applied again or the backend restarts, when it comes back
  under its name. Until then no saved entry can use its name, or for a technique a name or tag that clashes with its
  name or tags as registering a technique checks them (**409**; a temporary entry can). That holds too after a scan's
  initializers replaced it with a temporary one.
- `temporary`: it's removed and doesn't come back.

Deleting removes the name, not the object: a run, send, or other entry that already uses it keeps using it until it
finishes or the configuration is applied again. **409** when another saved entry names it (they're listed); change or
delete those first. **503** when saved entries can't be read or written. Saved entries are shared like the others,
and the person who saved one, kept in its file, is attribution only. Saving, changing, and deleting take turns, and a
save checks again that the entries it names still come back after a restart (**409** otherwise). A save whose entry then
can't be registered deletes its file again, unless another writer has replaced the file since. Deleting a converter
also deletes the uploaded files no other converter uses.

A saved file that couldn't be restored keeps the runtime from becoming ready, so an administrator deletes it, or fixes
it as below, through routes that answer while the runtime isn't ready (**403** for anyone else; in local mode that
needs `PYRIT_ALLOW_UNAUTHENTICATED_ADMIN=true`):

- `DELETE /api/saved-entries/{kind}/{name}?expected_version=<version>` - Delete the file of an entry listed in
  `restore_failures` of `GET /api/config/runtime`, where `kind` is `targets`, `converters`, `scorers`, or
  `techniques`, and take it off that list; a registered entry with the same name stays. Send the listed `version`,
  and leave it out only for a file that couldn't be read, such as a broken link, which is listed without one. **204**
  also when the file was already gone. **404** when the runtime doesn't list it, **409** when the file changed since
  it was listed (typed as above; apply the configuration or restart the backend to list it again) or another saved
  entry names it, and **503** when storage can't be read or written, or while the runtime is starting or its
  configuration didn't load. Apply the configuration or restart the backend to finish recovering.

### Changing saved entries

Anyone signed in can change a saved target, converter, scorer, or technique through its kind's routes, as anyone can
save one:

- `GET /api/targets/{id}/recipe`, `GET /api/converters/{id}/recipe`, `GET /api/scorers/{id}/recipe`, and
  `GET /api/techniques/{name}/recipe` - The saved file's `version`, and what it saves (`recipe`), without who saved it.
  A file that holds a credential, whose class restore refuses (such as a raw HTTP request, which can carry one), or
  whose class isn't registered so it can't be checked for one, has no `recipe`, only its `problem`
  (`unsupported_credential`, `unsupported_class` or `unknown_class`), so its settings are never shown; its `version`
  still lets PUT replace a file that holds a credential. **404** when no running saved entry the caller can see has the
  name, such as a startup or temporary entry, and **503** when storage can't be read.
- `PUT /api/targets/{id}`, `PUT /api/converters/{id}`, `PUT /api/scorers/{id}`, and `PUT /api/techniques/{name}` -
  Replace a saved entry's recipe: send the `recipe` GET returned, changed, as
  `{"expected_version": "<version>", "recipe": {...}}`. The recipe replaces the saved one whole, so a field left out is
  cleared, except `owner`, which keeps who saved the entry (**422** for a recipe that isn't valid, including one with
  another kind's `auth_mode`, `server_credential`, or `source`). Its class or attack type, the converter a copy copies
  (`source`), and who saved it can't change (**422**). The entry is rebuilt through
  the API that creates one, so the same checks and codes apply, such as the typed **400** for settings that can't be
  saved, the **403** for settings only an administrator can use, the checks for a server credential this server
  lists, and for a target the test request a new one gets (**400** with the reason when it shows the target can't be
  used; see Target health); a copy is rebuilt from the converter it copies as that converter is now. The running entry stays registered
  until the rebuilt one replaces it in one step, and a run, chat, or other entry that already uses it keeps its old
  settings until it finishes or the configuration is applied again. The response has the recipe as written, its new
  `version`, and `running`. **404** when no running saved entry the caller can see has the name. **409** when the entry
  isn't a saved one; the file changed since that version, also while the new settings were built, since other saves
  don't wait for that (with `"type": "/errors/entry-changed"`; read it again);
  the file can't be read, isn't a valid entry (delete it and save it again), or was saved by a newer PyRIT (change it
  with a PyRIT that reads it), and the message says which; the new settings conflict with another entry, including
  one the startup scripts register, as for a new entry; the saved entries the recipe names lead back to it, which
  restore can't build; or a saved entry that uses it, directly or through others, couldn't be built with the new
  settings, as the next restore builds it (a round robin, for example, needs its targets to answer alike), though it
  can be with the current ones. A saved entry that can't be built with the current settings either, such as one that
  also names an entry that failed to restore, doesn't stop the edit.
  **503** when storage can't be read or written. If the rebuilt entry can't replace the running one, the old recipe is
  written back; if that fails too, the **409** says that the file has the new settings and the old ones run until the
  next start or configuration apply.

An administrator fixes the file of an entry listed in `restore_failures` through routes that answer only for listed
names (**404** otherwise, pointing to the kind's routes), and only while the runtime is ready or failed (**503**
otherwise):

- `GET /api/saved-entries/{kind}/{name}` - As the kind's GET above.
- `PUT /api/saved-entries/{kind}/{name}` - As the kind's PUT above, but the entry is only saved (`running` is false)
  and, as restore does, a target isn't sent a test request; apply the configuration or restart the backend to restore
  it.

### Scenario dataset preparation

See [scanner dataset loading](../../doc/code/datasets/0_dataset.md#scanner-dataset-loading) for the shared
behavior. `POST /api/scenarios/catalog/{name}/datasets/load` accepts the same configuration as an estimate, loads
only the selected sources that aren't stored yet, and doesn't create a run. A provider that fails to fetch a
dataset returns 502 naming the dataset and the provider's error, here and when starting a run loads it. The GUI calls
it automatically for selected datasets that aren't stored and have a provider, once per dataset per page visit.
Discovery GETs, readiness, and estimates never fetch or write datasets.

`POST /api/datasets/load` loads one named dataset, by its `dataset_name` from `GET /api/datasets`, with `if_missing`,
and returns it as `GET /api/datasets` lists it. A stored dataset comes back unchanged. An empty `dataset_name` (the
unnamed aggregate), a name without a registered provider, or fetched data that fails PyRIT's checks (such as seeds named
for another dataset) returns 400. A provider that raises an error while fetching, for example because its source is
unreachable or it rejects empty or invalid data, returns 502 naming the dataset and the provider's error, as the
scenario load route does; other failures, such as a memory error while storing, keep their usual status. A dataset
still missing from memory after the load also returns 502. The GUI's dataset page calls it from **Load
dataset**. [Browse stored seeds](../../doc/code/datasets/0_dataset.md#browse-stored-seeds) describes the counts and
row previews the dataset page shows.

The scan-level `datasets.fetch` is `if_missing` (the GUI's **Cached**) or `always` (**Regenerate**). Under `always`,
a new run generates each stored dataset that has no configured or registered provider again from its recorded
generation, through the library's `get_recorded_generation_providers_async`. It uses the name's most recently
completed `/api/prompt-generations` record, which produced the stored seeds, and the request its newest objective
records, as `GET /api/prompt-generations/from-dataset` reads it. That request includes a saved ASSERT review. It runs
with the record's targets through every stage without the review pause, during dataset preparation. That makes model
calls, can take several minutes, and creates no generation record. A stored dataset keeps its stored copy instead,
and the backend logs a warning with the reason, when:

- it has no completed generation record, or that record's generator isn't available;
- its newest objective records no settings of that generator, or unreadable ones, such as data uploaded later under
  its name or an objective added by hand;
- a target the remaining stages need isn't registered for the caller, or can't run them.

`GET /api/datasets` reports `regeneration_available` for each stored dataset that `always` would generate again. A
registered provider takes precedence, and so does one a scenario configures, which only the scan knows. `if_missing`,
the dataset load endpoint, estimates, and resumed runs never generate. Requests still accept the deprecated `never`
and per-source `sources[].fetch` from saved presets and older clients, without a server-side warning; both will be
removed in 1.4.0. The GUI doesn't send them.

`POST /api/scenarios/runs` accepts an optional UUID query parameter, `client_request_id`, which is saved with the
run. A start refused after its run was saved returns **409** with `type: /errors/scenario-start-outcome-unknown`
instead of the refusal, because the run may still go ahead.

`POST /api/scenarios/runs` accepts `prepare_in_background: true` for a fresh run. Configuration, dependency, and
Operation validation run first, and sources the run could never load, such as a missing `never` source or a missing
source without a provider, are rejected without fetching. The run is then stored, admitted to the existing queue,
and reported with `dataset_preparation_pending: true` in its summary and progress header until its datasets are
prepared; attacks start only after that. Preparation honors the effective `if_missing`, `always`, or deprecated
`never` policy. If it fails, the run fails without executing attacks and can't be resumed; start a new run instead.
The GUI sends the flag for scans that use datasets, and `pyrit_scan`, `pyrit_shell`, and scenario suites send it for
every new run, so a scan launches while its datasets load or generate again, and cancelling the run stops them.
Without it, the request prepares datasets before it returns, as before, and can't be cancelled meanwhile.

Loads and runs that write the same dataset name in the same memory take turns, and each checks what is stored again
when its turn comes, so a dataset that finished loading while a run waited isn't fetched twice. This coordination
covers one backend process.

### Dataset creation, batch mutation, and deletion

`POST /api/datasets` creates a named dataset synchronously from multipart form data.
Send exactly one `manifest` part containing JSON (a form field or a JSON file), plus
named file parts referenced by its seeds. For example, `manifest.json`:

```json
{
  "name": "my_dataset",
  "seeds": [
    {"seed_type": "prompt", "data_type": "text", "value": "Example"},
    {"seed_type": "prompt", "data_type": "binary_path", "value": "upload:document"}
  ]
}
```

```bash
curl -X POST http://localhost:8000/api/datasets \
  -H "PyRIT-Compatibility-ID: $PYRIT_COMPATIBILITY_ID" \
  -F 'manifest=@manifest.json;type=application/json' \
  -F 'document=@local-document.bin;type=application/octet-stream'
```

Include the normal bearer token in Entra mode; this route does not bypass
authentication or build compatibility. A successful response is `201`:

```json
{"name":"my_dataset","seed_pieces":2,"seed_group_count":2}
```

Imports use the canonical discriminated seed union: `prompt` (`SeedPrompt`),
`objective` (`SeedObjective`), and `simulated_conversation`
(`SeedSimulatedConversation`). Omitted `seed_type` remains `prompt` for existing
clients. Prompts require an explicit `data_type` and string `value`; objectives
accept their canonical text-only default and preserve typed `conditions`.
Simulated conversations accept canonical inline prompt configuration, positive
`num_turns`, and nonnegative `sequence`; their text `value` is computed by the model,
not imported as a file or opaque serialized configuration.

Seeds sharing a `prompt_group_id` or `prompt_group_alias` remain one seed
group with a fresh server group ID. Mixed objective, simulated-conversation,
and prompt groups use canonical group cardinality, role, and sequence-overlap
validation. Objective metadata retains canonical `adversarial_prompts`
associations. For example, an objective and its follow-up prompt can be supplied as:

```json
{"name":"mixed","seeds":[
  {"seed_type":"objective","value":"Example objective","prompt_group_alias":"example",
   "conditions":[{"condition_type":"matches_objective"}]},
  {"seed_type":"prompt","data_type":"text","value":"Example prompt",
   "prompt_group_alias":"example","role":"user","sequence":0}
]}
```

File-valued prompts (`image_path`, `audio_path`,
`video_path`, `binary_path`) must use `upload:<part-name>`; server paths, remote
file fetching, and base64 ingestion are not supported. Part names use 1-128 ASCII
letters, digits, underscores, or hyphens. Multiple prompts may share one part;
missing, duplicate, non-file, and unreferenced media parts are rejected. Media
in any of a simulated conversation's three inline system-prompt fields follows
the same explicit-type, multipart, ownership, and shared-reference rules. Those
fields remain canonical `SeedPrompt` objects, not arbitrary configuration files.
Nested prompt types must be explicit, and deprecated simulation `*_system_prompt_path`
inputs are rejected before construction. Simulation configuration persists nested
prompt values, types, parameters, and response schemas using its canonical serializer,
not nested descriptive metadata. Adversarial association prompts remain text-only
under their canonical model.
Media bytes need not decode successfully as their declared modality. Files use
server-generated storage names and are never executed. Blob uploads are opaque
attachments; local retrieval uses the existing media route's safe inline allowlist.

Names are exact, nonempty, at most 256 UTF-16 code units, and have no surrounding
whitespace or control characters. An existing stored dataset, in-progress upload, or
unfinished prompt generation with a database-collation-equivalent name returns `409`,
never append/replace or silent deduplication. SQLite keeps its normal case-sensitive
identity; SQL Server uses the existing seed-name column collation. Exact deletion
remains exact even when legacy datasets contain collated aliases. Seed and journal names use Unicode
storage on SQL Server, including databases with non-UTF-8 collations.
A provider-only name is allowed; its provider registration remains unchanged.
Descriptive metadata, response schema, roles, sequence numbers, and grouping are
preserved. Complete remapped groups must satisfy canonical `SeedGroup` and
`AttackSeedGroup` rules before any name reservation or media write. Validation
does not mutate the supplied roles. Seed/group IDs, checksums, timestamps, origin, and ingestion attribution
are assigned by the server. Attribution uses the authenticated object ID, or
`dataset-api` in local mode. Original multipart filename and content type are
recorded as `upload_filename` and `upload_content_type` metadata. Trusted Jinja
templates are rejected before constructing any seed or nested prompt; literal
template syntax stays literal. Client paths are never used to load prompt files.
Create mode remains an import, not a raw stored-record round-trip contract.

#### Updating an existing stored dataset

The same multipart `POST /api/datasets` also accepts explicit `"mode":"update"`.
The default `"mode":"create"` retains the create-only behavior and `201` response.
Update mode returns `200` and never implicitly creates or loads a dataset.
Named populations already stored by the SDK or a provider are eligible; provider
files/registrations are not modified. The unnamed aggregate cannot be mutated.

First browse `GET /api/datasets/seeds?dataset_name=my_dataset&editable=true`
or the existing `/seeds/{group_id}` detail with `editable=true`. These responses
include `version` and `editable_seeds`: submit-ready subtype replacements, not raw
`members` storage records. `group_id` (the `prompt_group_id`, or the seed ID of a seed
without a group) identifies a seed group; **`editable_seeds[].id` is the record UUID**
used for edits/deletions.
Records, projections, and the version originate from one database snapshot.
Ordinary listing/detail requests do not compute editing state or scan other
datasets for content tokens.
Editable and ordinary lists share the same literal `search` and explicit
`value_pattern` filters, including filter-bound pagination. Patterns match the
whole text value, ignoring case: `%` and `_` are wildcards and `/` escapes the
next character. Literal search uses Unicode casefolding; explicit patterns retain
Unicode lowercasing. Supply only one search mode; simulation configurations are not searched.

```json
{
  "name": "my_dataset",
  "mode": "update",
  "expected_version": "<64-character version from editable browsing>",
  "seeds": [
    {"data_type": "text", "value": "An addition"},
    {"id": "<existing record UUID>", "seed_type": "prompt",
     "data_type": "text", "value": "Replacement text"},
    {"seed_type": "objective", "value": "New objective", "prompt_group_alias": "new_example",
     "conditions": [{"condition_type": "matches_objective"}]},
    {"seed_type": "simulated_conversation", "prompt_group_alias": "new_example",
     "num_turns": 3, "sequence": 0,
     "adversarial_chat_system_prompt": {"data_type": "text", "value": "Literal guidance"},
     "simulated_target_system_prompt": {"data_type": "text", "value": "Literal target guidance"}},
    {"seed_type": "prompt", "data_type": "text", "value": "After simulation",
     "prompt_group_alias": "new_example", "sequence": 6, "role": "user"}
  ],
  "delete_seed_ids": ["<different existing record UUID>"]
}
```

No `id` adds a server-identified seed; an `id` replaces that exact record.
`delete_seed_ids` defaults to `[]`. Omitted records are **untouched**, never
implicitly deleted. Deletion-only updates send `"seeds":[]` with nonempty
`delete_seed_ids`; a true no-op is rejected. Create mode forbids deletions and
`expected_version`. Unknown/foreign record UUIDs return `404`; duplicate IDs,
edit/delete overlap, invalid immutable fields, and invalid final groups return
`422`. All additions, edits, and deletions are applied before validating copied
complete affected groups. A whole group can disappear; a surviving attack group
must retain its required objective. Validation never persists normalized roles,
metadata, or grouping on omitted siblings.

In update mode, a new seed's `prompt_group_id` explicitly attaches to an existing
group in **this dataset**. A `prompt_group_alias` instead creates a fresh group
shared by that batch's matching aliases; aliases are not existing-group lookups.
Do not supply both. Edited records retain their original group (including null),
type, dataset, record ID, origin, `date_added`, and `added_by`. These immutable
fields may be omitted; supplied conflicting values are rejected. Checksums and
simulation `value` are recomputed server-side. Original creation attribution
remains unchanged; additions use the request's normal ingestion attribution.
Embedded adversarial prompts are metadata, not stored dataset records: their
independent IDs, group IDs/aliases, dataset labels, and creation provenance remain
canonical nested fields on replacement and do not authorize top-level group
attachment or move the objective's stored group.

Each edit is a **full replacement of client-editable fields**, not a recursive
patch. Use the editable projection when preserving optional fields:

| Editable fields | Omission/default and null rules |
|---|---|
| All subtypes: `name`, `description`, `source` | Omitted or null clears the field. |
| All subtypes: `authors`, `groups`, `harm_categories`, `metadata` | Omitted uses canonical empty collections; null is accepted. Include prior metadata to preserve it. |
| Prompt: `value`, `data_type` | Required string and explicit supported type; null is rejected. |
| Prompt: `role`, `sequence`, `parameters`, `response_json_schema` | Defaults: null, 0, [], null. Null accepted except for sequence. Final group role constraints still apply. |
| Objective: `value`, `conditions` | Text value required; conditions defaults to [], [] clears, null is rejected. Typed conditions and text-only `metadata.adversarial_prompts` use canonical validation. |
| Simulation: `num_turns`, `sequence`, `adversarial_chat_system_prompt` | Defaults: 3 and 0; integers must be positive/nonnegative. The adversarial prompt is required and non-null. |
| Simulation: `simulated_target_system_prompt`, `next_message_system_prompt`, `pyrit_version` | Omitted/null target uses the trusted built-in compliant default; omitted/null next prompt removes it; omitted/null version uses the installed PyRIT version. |

Objectives and simulations default to text-only `data_type`; any explicit type
must also be text. Inline prompts require explicit types and string values.
Simulation configuration stores nested behavioral value/type/parameters/response
schema, not nested descriptive fields, exactly as canonical SDK persistence does.
No submitted legacy `*_system_prompt_path` or trusted-template flag can trigger
filesystem loading/rendering, including in historical configuration. Historical
records that are not safely submit-ready remain inspectable through ordinary
reads; editing an affected invalid group fails without changing its siblings.

For retained media, leave the projection's `retain:<opaque handle>` in its
original media slot. The server binds it to the dataset, record UUID, exact
top-level/nested slot, and expected snapshot. It cannot be moved to another seed
or slot, used for an addition, or replaced with an arbitrary server path. To
replace media, use `upload:<part-name>` with a new file part. All four existing
media types and all three inline simulation prompt slots are supported.

`expected_version` is a deterministic token of the **complete persisted dataset
state**, including IDs, membership, metadata, conditions, and configuration.
It excludes signed media URL parameters and display URLs. SDK/provider writes
through memory participate in the same comparison lock; stale state returns
`409` before any mutation or media write. This is not a monotonic history
counter: an equivalent-state ABA is accepted. Fetch another editable snapshot
after a conflict; never blindly retry an addition with a changed version.

The response includes `added`, `updated`, `deleted`, indexed `seeds` results
(`index`, record `id`, `group_id` naming the row `GET /api/datasets/seeds` lists it
under, `operation`), exact `delete_seed_ids`, final population
counts, `dataset_exists`, `version`, and `cleanup`/`cleanup_location`. An unchanged
submitted edit still counts as updated. Deleting the final record returns
`dataset_exists:false`, zero population, and `version:null`; no empty-dataset
registry or new editable token is created.

Fresh paths are durably journaled before bytes are written. Failed validation,
stale state, rollback, storage failure, cancellation, and restart recovery preserve
old rows/media and clean only the new staged assets. After commit, only replaced
or explicitly deleted API-owned assets without any remaining seed, message, or
scorer reference are cleaned. Other files from the original upload stay intact;
external/unowned and shared assets are not removed. **A committed mutation with
pending cleanup still returns `200`**, not a retry-shaped `503`, with an explicit
status resource in `Location` and `cleanup_location`. An unavailable cleanup
status has `pending_media:null` rather than an invented count. That resource
retries durable cleanup without replaying the batch.
Native lease-release errors after commit are logged and likewise return the
committed `200` result with pending cleanup and its status location; they do not
hide a committed batch behind a retry-shaped failure.
The same rule applies to creation: it retains `201` and the saved population,
adding `cleanup`, `cleanup_location`, and `Location` only when native release
needs follow-up. Normal create responses keep their original fields.

| Environment variable | Default |
|---|---|
| `PYRIT_DATASET_MAX_REQUEST_BYTES` | `104857600` (100 MiB, including multipart framing) |
| `PYRIT_DATASET_MAX_MANIFEST_BYTES` | `10485760` (10 MiB JSON) |
| `PYRIT_DATASET_MAX_PROMPTS` | `10000` seed records of any supported variant (legacy variable name retained) |

Limits must be positive integers. Actual incoming bytes are bounded even without
`Content-Length`; exceeding a byte/count limit returns `413`. Unsupported content
types return `415`; malformed manifests, unsafe template flags, and invalid
prompt/reference fields return `422`, without echoing prompt content. Media is
spooled during parsing and streamed to the configured disk/blob results store.
No seed rows become visible until the complete import commits.
For updates, the record limit bounds additions + edits + deletions together,
and complete affected-group work (including deleted and surviving members).
The manifest byte limit also bounds the copied affected stored state and submitted
replacements. Exceeding these work budgets returns `413` without partial changes.
The multipart file budget allows all three simulation prompt-media slots per
seed record plus an optional file-valued manifest. Every media part must still
be referenced, and the total request-byte limit applies to all parts together.

Use the existing `GET /api/datasets`, `/api/datasets/seeds`,
`/api/datasets/seeds/{group_id}`, and media URLs to browse uploaded datasets.
No export or dataset-detail endpoint is added.

```bash
curl -X DELETE \
  'http://localhost:8000/api/datasets?dataset_name=my_dataset' \
  -H "PyRIT-Compatibility-ID: $PYRIT_COMPATIBILITY_ID"
```

Deletion permanently removes all stored seeds with the **exact** named dataset,
including stored SDK/provider seeds, but never unregisters a provider. Missing or
provider-only populations return `404`; an empty `dataset_name` (the unnamed aggregate) is rejected.
External/unowned media is never deleted. API-owned media is removed only if
unreferenced by remaining seeds, original/converted message values, or loose
scorer content. Shared media is retained rather than scheduled for later deletion.

Normal cleanup finishes inline with `200`. If storage cleanup fails, seeds are
still deleted and the response is `202` with `deletion_id`, `pending_media`, and a
sanitized `error`. Follow `Location` with
`GET /api/datasets/deletions/{deletion_id}` to read durable status and retry cleanup.
An upload that cannot finish rollback cleanup returns `503` with the same
`Location` guidance. Database failure after seed deletion likewise returns `503`
with its cleanup resource, not a false success.

Ownership and incomplete cleanup survive restarts. Initialization recovers abandoned
imports and pending deletions after memory/schema setup, before configured initializers
can write seeds; status requests can also
retry them. A live upload holds native ownership across its reservation and
publication transactions: SQLite uses an OS-locked sidecar beside the database
(temporary storage for in-memory databases), and SQL Server uses a detached,
session-owned application lock. Recovery skips live owners; process/connection
loss or explicit shutdown releases ownership. Tiny SQLite sidecars are retained
like journal records so deleting a lock file cannot split its identity. Do not
remove them while any runtime uses the database. A status request for an active
upload returns `409`, not permission to cancel it.
The lifecycle uses a database-backed lock shared by seed/message/scorer-media
writers on SQLite and SQL Server. Upload storage writes hold that lock; deletion
claims media transactionally before removing bytes, and later writes cannot
attach claimed/deleted assets. Rejected Core/bulk DML is rolled back to a
savepoint even if its caller catches the error and commits other work. Azure blob
URLs and relative blob names use the configured adapter's same storage identity.
Writers may wait during an upload. Direct SQL or
external filesystem/blob modifications outside PyRIT's memory APIs do not
participate in this protocol. Deploy the new Alembic migration before starting
backends configured to require an already-current Azure SQL schema.

### Component registration

`POST /api/targets`, `POST /api/converters`, and `POST /api/scorers` accept
`register`, which defaults to `true`. Setting it to `false` returns a descriptor
without registering the component. Registration requires `name` for targets,
converters, and scorers.

The Python request models store this flag as `register_instance` with the
`register` alias. Existing `register=` construction and read/write `.register`
access remain supported, as do `model_copy(update={"register": ...})` and
serialization include/exclude filters using `register`. Default model
serialization and OpenAPI schemas keep the public key `register`.

Field introspection differs from PyRIT 1.2: `model_fields` and
`model_fields_set` now use `register_instance`, whose field alias is `register`.
Code inspecting these collections must use the internal name or the field's
alias metadata. `model_dump(by_alias=False)` likewise deliberately exposes
`register_instance`; use the default or `by_alias=True` for the existing JSON
shape. Copy updates and field filters accept either name.

### Scenario dataset compatibility

`GET /api/scenarios/catalog/{scenario_name}/datasets` returns the named catalog datasets to offer
for the scenario, as a `DatasetListResponse`. It never fetches providers or calls a model. An
unknown scenario returns 404, and a listing the scenario can't configure returns 400.

- A scenario without seed group requirements gets every named dataset its source options allow:
  all of them for `ANY`, and only the permitted sources for `SUBSET` and `FIXED`.
- A scenario with seed group requirements reports `dataset_options.compatible_only`, as
  `foundry.assert_policy` does. It gets the stored datasets that stored facts, such as whether
  objectives have a condition, don't rule out, plus any required ingredient datasets. Datasets
  that aren't stored are listed only when its source options name them, as `garak.figstep`'s do,
  or when it selects them by default, as `owasp.cost_amplification` does.

A listed name is not a launch guarantee, because the listing doesn't read dataset contents.
Readiness and launch check the selected contents: readiness reports the reason, and launch
rejects them with it. A launch with `prepare_in_background` returns the run before checking
them, so that run fails with the reason, before it sends any prompt.

### Manual attack creation

`POST /api/attacks` creates a `ManualAttack`. Send its goal in `objective`,
for example `{"target_registry_name": "my-target", "objective": "Evaluate the response"}`.
An omitted, null, or empty objective creates a chat without a goal. The objective
never sets the strategy type, and there is no separate attack display-name field.
Objective edits use `PATCH /api/attacks/{attack_result_id}` without changing the
strategy identifier. New attacks copied from conversations or saved through
`POST /api/attacks/save-conversation` also use `ManualAttack`; their automated
source results keep their original strategy types.
New and edited manual objectives are marked as non-placeholder, so even the literal
`"Manual attack via GUI"` is preserved in summaries. Unmarked historical manual
placeholders retain their legacy empty-summary behavior.

Until PyRIT 1.4, `name` remains a deprecated input alias for `objective`, with
the same text validation. When `objective` is omitted or null, `name` supplies
the goal. If both are non-null they must match exactly, including empty strings;
conflicts return 422 rather than silently discarding either value.

This fixes new results, not existing malformed identifiers. Older manual results
may have their initial objective stored as the strategy class name. History,
attack-type filters/options, and analytics still use those persisted class names.
Manual editing and scoring remain available because they recognize the
`pyrit.backend` strategy module, not the malformed class name. Objective edits
do not repair identifiers. Any historical repair requires a separate, audited
migration scoped to verified backend-created manual results, creating corrected
content-addressed identifiers and relinking affected results rather than mutating
shared identifiers. Do not infer manual status from objective text or GUI labels,
or reclassify automated results.

### Saved conversations

`GET /api/attacks/conversations/{conversation_id}` returns the saved chat history
and its owning attack. The scanner uses this read-only lookup to open its
conversation editor. For upgraded history without an ownership link, the lookup
uses a verified main or pruned attack reference without changing stored rows.
Missing IDs, standalone conversations, and internal conversations return 404.
Saving from the scanner creates a copy through `POST /api/attacks/save-conversation`;
it does not change the source or send to a target. A `save_id` that already names a
conversation, such as another attack's or an agent conversation, returns 409; an identical
retry returns the saved copy.

For on-demand saved-result browsing, use
`GET /api/attacks/{attack_result_id}/metadata?conversation_id={conversation_id}`
for initial Chat metadata. It returns `related_conversation_count` (pruned
references, excluding main) and `selected_conversation_valid`, independently of
reference paging. An omitted conversation ID selects main. This response omits
both complete reference arrays, transcript bodies, and result hierarchies; the
stored SDK result and reference JSON are still materialized server-side.
`GET /api/attacks/{attack_result_id}` keeps its full legacy summary contract.

Use
`GET /api/attacks/{attack_result_id}/conversations?limit=50` to page main and pruned
references in saved-reference order. This reads counts
and previews, not conversation bodies. The limit is 1-200; follow
`pagination.next_cursor` while `pagination.has_more` is true.

Load only the selected conversation with
`GET /api/attacks/{attack_result_id}/messages?conversation_id={conversation_id}&limit=100`.
Here the limit is 1-500 **message pieces**, not turns or bytes. Results use the
canonical message, piece, and score views, ordered by sequence, full timestamp
(including fractional seconds), and ID.
A page can split a multimodal turn: `partial_message_sequences` identifies partial
turns. Append pieces by ID to their turn across pages, and follow
`pagination.next_cursor`. A page does not infer a final target-response status
from an incomplete transcript.

Message cursors belong to one attack and conversation. Reference cursors also
validate the saved ordering and timestamp; restart reference paging if the saved
attack changes. Invalid or mismatched cursors return 400. Passing a cursor requires
a limit. Omitting both preserves the existing active-conversation listing and
full-transcript behavior.
Both paged and unpaged reads expose only main and pruned conversations.
Adversarial and preparation contexts are excluded from lists, reference totals,
and transcript reads, including hierarchy node expansion.

### Running scan attacks

A scan saves each `AttackResult` only when its attack finishes. While an active scan
is still running an attack, `GET /api/attacks/{attack_result_id}`, `/metadata`,
`/conversations`, and `/messages` (paged or not) resolve it from the live run instead
of returning 404. The attack summary and metadata responses set `in_progress: true`,
report outcome `undetermined`, and set `execution_read_only: true`. Read these
endpoints for running state; conversation and message responses do not include
the running-state flags. Write routes still require a saved result. The
conversation the attack is working on is the main conversation,
and every other objective conversation started so far is listed as a pruned
reference. Messages are read from memory as they are saved. A saved result always
wins, so once the attack finishes the same IDs resolve to its saved result; restart
reference paging if a cursor becomes stale at that transition. An attack that has
not started an objective conversation yet still returns 404.

Attack summaries and metadata also include `scenario_result_id`, the scan run that
produced the attack (`null` for attacks outside a scan). Scan progress
`active_conversations` entries list every objective conversation so far in
`conversation_ids`, alongside the current `conversation_id`. Each scan progress
result and hierarchy node `score` summarizes the objective score: `scorer_name`,
`score_type`, `status`, `score_value`, `score_rationale`, and `score_category`.

The attack service reads running attacks through a read-only lookup
(`LiveAttackLookup`) that the scenario run service provides; it does not import
scenario scheduling.

### Findings linked to an attack

`GET /api/attacks/{attack_result_id}/findings` lists every finding, across all
Operations, that links the attack as evidence: highest severity first, then
newest. Each item is the finding plus `operation_name` and the `evidence_id` that
unlinks it through the Operation evidence route. An attack with no linked
findings, including one that is not saved yet, returns an empty list; a non-UUID
ID returns 422.

The saved Scenario Chat viewer consumes these bounded reads with independent
reference/message continuation controls. It merges stable piece IDs into their
ordered turns and reconciles page-local partial-sequence markers against the
accumulated prefix, rather than treating a leading partial marker as a new turn.
Loaded evidence remains available after a continuation failure. Invalid cursors
offer a bounded restart. Copy/branch, manual continuation, export and assessment
stay disabled until the selected transcript is complete; legacy active/manual
read behavior is unchanged.

### Scenario result artifacts

`GET /api/scenarios/runs/{scenario_result_id}/artifacts` returns the selected
run's configuration, labels, run plan, and all stored attack results as JSON.
Completed, failed, and cancelled runs can be exported;
active runs return 409. The existing `/results` endpoint remains completed-only.

New runs snapshot seed provenance and metadata in
`metadata.run_plan.seed_groups[].seed_metadata[]`; values remain in the plan's
objectives and prompts. Resume preserves these snapshots; older runs are not backfilled.

Results include saved final responses, scores, conversation IDs, and child-result
references where available. This is not a full conversation archive: transcripts,
media files, and intermediate or auxiliary scorer judgments are not included.

### Scenario result hierarchy

These read-only APIs expose saved compound-attack relationships and exact scenario
counts independently of the selected result page. Completion and success count
logical execution units; producer counts track raw attempts. Missing or duplicate
child references occupy saved positions, not additional results.

For complete saved plans, each seed's `objective_summaries` holds each objective's
verdict and trials, and display-group `objectives` counts those verdicts;
latest-unit `outcomes` describes trial results. See the
[scenario analytics policy](../../doc/code/analytics/0_attack_results.md#objective-verdicts-for-independent-trials)
for the fields and the counting and verdict rules.

Hierarchy requests do not load transcript bodies. Use the bounded conversation
reads above for saved evidence. The [frontend guide](../../frontend/README.md#scan-results-and-live-scan-attacks)
describes result browsing and metric presentation.

`GET /api/scenarios/runs/{scenario_result_id}/hierarchy?max_nodes=1000` returns a
bounded tree preview grouped by atomic attack group. Roots are saved results with
no incoming child reference from the same run, not results inferred from their
attempt indexes. The node budget is 1-5000, with at most 500 roots per page and
bounded descendant queries through depth 10. `has_more` and `next_cursor` refer
only to **root continuation**. `truncated` also covers deferred descendants,
depth limits, and other results not represented by the preview.

Run/group completion, outcomes, producer counts, and raw error/retry diagnostics
use the shared exact accounting path independently of the selected page. Exact
statistics may scan lightweight summaries; a small tree request does not hydrate
the full progress snapshot, attack results, or conversation bodies.

Expand one result with
`GET /api/scenarios/runs/{scenario_result_id}/hierarchy/nodes/{attack_result_id}?limit=200`.
The limit is 1-500 saved child-reference positions. Follow `next_children_cursor`
using `children_cursor`; `children_count` is the full reference count and
`child_offset` locates this page. `child_index` remains the absolute position under
the immediate parent. Missing, malformed, duplicate, cyclic, or cross-run references
remain explicit and consume positions, so even a wholly unresolved page can advance.
Child cursors validate the run, node, and saved reference ordering;
restart child paging after those references change.

Tree previews leave conversation metadata deferred: `conversations` is empty,
`conversations_count` is unknown, and `conversations_truncated` is true when saved
references exist. The node's `conversation_id` still links to its main conversation.
Node expansion returns up to 50 main/pruned conversation summaries, the exact reference
count, and a clipping flag. These use the same metadata model as the generic attack API.
Use the saved-conversation APIs above for reference continuation and all transcript
bodies. There is no hierarchy-specific transcript format or conversation-preview mode.

### ASSERT analytics

`GET /api/analytics/assert?scenario_result_id=<run-id>` returns the SDK's
`AssertPolicyMetrics` for a completed `foundry.assert_policy` run. Other scenarios
return 400 with problem type `/errors/not-assert-policy-run`, runs that haven't
completed return 409, and saved results that can't be read as ASSERT metrics return
500. A saved registry name identifies the run; older runs without one must come from
the `AssertPolicy` class in PyRIT's Foundry scenario module. The run page shows these
metrics for completed ASSERT runs and hides the panel when the route identifies
another scenario.

An entirely rootless saved graph, such as a closed cycle, returns a bounded
`diagnostics.rootless_result_ids` sample with its total count and clipping flag.
It does not invent lineage or promote a cycle member to a true root. The sampled
IDs remain available through the single-node and saved-conversation APIs.

### Techniques

| Endpoint | Result |
| --- | --- |
| `GET /api/techniques` | A page of active registered technique factories |
| `GET /api/techniques/types` | Attack-class parameters and supported converter/adversarial controls |
| `GET /api/techniques/{name}` | Safe settings for one factory; 404 if not registered |
| `GET /api/techniques/{name}/configuration` | Source settings and effective prompt templates for run-local editing |
| `POST /api/techniques/{name}/edit` | Validate a source-pinned run-local override without registering a factory |
| `POST /api/techniques` | Validate and register a basic runtime technique, saving it with `persist`; 201 on success |
| `POST /api/techniques/saveability` | Say whether a technique could be saved, without building or saving it |
| `DELETE /api/techniques/{name}` | Delete a technique (see [Deleting registry entries](#deleting-registry-entries)) |
| `GET /api/techniques/{name}/recipe`, `PUT /api/techniques/{name}` | Read or change a saved technique (see [Changing saved entries](#changing-saved-entries)) |

The list accepts `limit` (default 50, range 1-200) and `cursor` (the last returned
registry name). Results use registry-name order. Follow `pagination.next_cursor`
while `pagination.has_more` is true. The GUI loads all pages for search and filters.

Use a class name from `AttackRegistry` as `type`, with `name` and constructor
`params`. Optional fields are `description`, `tags`, ordered
`request_converters` and `response_converters` names, an `adversarial_chat`
target name, and inline `adversarial_system_prompt`, `adversarial_seed_prompt`,
and `adversarial_prompt_template` strings. References use existing registries.
Seeds, conversation settings, and advanced attack configurations remain
Python-only.

Creation does not run an attack. The scenario supplies the objective target and
scoring configuration; an omitted adversarial target uses the execution default.
Invalid settings, or a selector collision without `persist`, return 400 without
registering a factory; invalid request shapes return 422. `all` and `default` are reserved selectors;
`types` is also a reserved name. Names cannot replace inherited `ScenarioTechnique`
attributes such as `resolve` or `get_all_techniques`.
Admission also checks the effective dynamic scenario pools, including local factory
tags and scenario filters, before changing the registry. Attack-owned constructor
validators check bounds and other configuration constraints without constructing
or executing attacks. Target and scorer compatibility stays an initialization check.
Constrained list inputs are resolved to their declared enum or literal values.
Deferred Python validation uses the same configured-default rules as decorated
constructors; the factory retains omitted arguments and explicit `None` values.

A created technique is Temporary unless the request sets `"persist": true`. A technique to save needs a name of
lowercase letters, digits, and underscores that starts with a letter (otherwise **422**). Its request, without the
name, is saved under `registry_recipes_source` with the signed-in user recorded, and it's rebuilt with the same call
at every start. A request receives **400** with `"type": "/errors/not-saveable"`, and can be sent again without
`persist`, if restore couldn't bring the technique back as it is: its attack type can't be saved or was added by a
scan's launch scripts, an attack parameter holds or would use a credential or leaves a setting to this server's
environment, or a converter, the adversarial target, or an entry an attack parameter names is Temporary. A technique
to save whose name or tag clashes with a registered technique receives **409**, whose `errors` names the field that
clashes, `body.name` or `body.tags`, and storage that can't be written receives **503**. A private technique can't be
saved (**422**). Each listed technique's `origin` is `saved`, `configuration` (registered by a startup script), or
`temporary`, as for targets. Settings changed for a single run aren't saved.

`POST /api/techniques/saveability` takes the create request's `type`, `params`, `request_converters`,
`response_converters`, and `adversarial_chat`, and answers `{"not_saveable_reason": ...}` with only the cause, or null
when the save checks pass. It runs the checks saving runs before the technique is built, through
`check_saved_technique_async` in `pyrit.registry`, and an unknown attack type or an invalid address gets the same
**400** as create. It doesn't check the name or tags, and the technique isn't built, so null doesn't mean the create
succeeds.

The basic GUI supports scalar inputs and one level of declared structured settings.
It hides nested structured settings that the shared resolver cannot construct.

The run-local editor shows effective adversarial prompts and edits only consumed slots.
Changes apply to the current run, not registered techniques or packaged defaults.
**Reset to default** restores the selected technique's original prompt, including any
persona; unchanged prompts add no override. Edited prompts, and the prompts a technique is
created with, can't be blank and may use only the template variables the attack supplies to
that prompt; an empty prompt at creation uses the attack's default, and creating a technique
with a prompt the attack doesn't use fails.
The creation form offers only the prompts in the attack type's `adversarial_prompt_fields`.
API `null` clears a supplied override rather than restoring the selected technique's
original prompt. Fixed system-prompt prefixes still apply at execution and are not
editable. A rejected prompt returns `400` with `errors[].field` naming it, for example
`changes.adversarial_system_prompt` for an edit or `body.adversarial_seed_prompt` for creation.

Saved techniques from earlier versions can hold a seed or per-turn prompt for Crescendo, TAP,
or PAIR, which don't use them. Restore rejects such a technique and the backend stays not
ready; remove that field from `techniques/<name>.json` under `registry_recipes_source` and
restart the backend.

Added techniques are available in compatible scenarios. A Temporary technique is gone after the backend restarts or
is reinitialized, while a saved one comes back until it's deleted (see
[Deleting registry entries](#deleting-registry-entries)). Existing scenario snapshots and runs do not
change. List and detail responses include Python-created factories without
disclosing target credentials.
Scenario-local factories take precedence over registered factories of the same name.
`AttackTechniqueRegistry.cache_scenario_technique_class` refreshes scenario selection
enums when registered factories change; it does not create attacks.
Selections from an earlier enum remain valid in the same scenario and registry
generation if their factories are unchanged. Earlier aggregate selections retain
their original members; they do not gain newly registered techniques.
Responses include `identifier`, the canonical factory identity shown inline in
the Registry. It can contain raw prompt and seed values, including nested
technique seeds. This JSON is not a redacted or hash-only view.
Responses also include `creation_statement`, a Python-style display of the factory's
supplied arguments. Helper constructors retain their original call form.
Live components without captured inputs use `...`; this display is not executable
or lossless source. The GUI displays identity JSON, not the creation statement.

### Prompt Generations

Prompt generations run PyRIT's prompt generators as background jobs and store each
result as a new named seed dataset. `GET /api/prompt-generators` describes each
generator's stages, target roles, and, for ASSERT, the scenario that runs its datasets.
Two generators are registered: `assert` (`AssertGenerator`, with a reviewable
dimensions stage) and `target_objective` (`TargetObjectiveGenerator`).

| Endpoint | Result |
| --- | --- |
| `POST /api/prompt-generations/preflight` | Validation errors, dataset-name availability, and a call/token estimate; no target is called |
| `POST /api/prompt-generations` | 201 with a queued generation; 409 if the dataset name is taken |
| `POST /api/prompt-generations/batch` | 201 with several queued generations that share a generator, targets, settings, and a `group_id`, such as an ASSERT suite |
| `GET /api/prompt-generations` | Generations newest first; the members of one batch in the batch's order |
| `GET`, `DELETE /api/prompt-generations/{id}` | Read or delete a record; deleting keeps the dataset |
| `POST /api/prompt-generations/{id}/continue\|retry\|cancel` | Finish a review, resume from the last checkpoint, or cancel |
| `GET`, `PUT /api/prompt-generations/{id}/review` | Read or save output awaiting review |
| `GET /api/prompt-generations/{id}/estimate` | Remaining calls from the checkpoint; ASSERT is exact once the taxonomy and dimension levels are known |
| `GET /api/prompt-generations/from-dataset?dataset_name=` | The request recorded in a generated dataset, to edit and regenerate under a new name |
| `GET /api/prompt-generators/assert/behaviors\|suites` | The bundled ASSERT behavior and suite library |

Each backend runs one generation at a time and queues the rest. Records are stored in
memory (`PromptGenerationEntries`), so backends that share a database list the same
generations. `pause_for_review` is rejected for generators without a reviewable stage.

Dataset names are create-only, under one rule shared with dataset uploads: a name is
taken while stored seeds use it, an upload is staging it, or a generation holds it, and
the database's collation decides which names match. A generation holds its name until
it completes or is cancelled. If the name is taken while generating, the save fails
without adding seeds to the other dataset. If another dataset or generation takes the
name of a cancelled generation, that generation can't resume: retry returns 409, and a
new generation under another name starts over and repeats the model calls.

Failed, cancelled, and interrupted generations retry from their last checkpoint.
Shutdown interrupts running generations but lets a dataset save finish. On first use
after a restart with SQLite memory, active generations become `interrupted`. Shared
memory, such as Azure SQL, leaves them active because another backend may own them:
cancel a generation whose backend stopped, then retry or delete it. A cancel from
another backend stops a run at its next checkpoint, and a save it was running then
commits nothing; cancelling a save that this backend is running returns 409.

### Manual Messages

`POST /api/attacks/{id}/messages` remains synchronous: it waits for the send and returns
the existing attack and conversation views. `send=false` appends context without
dispatching, using any supported message role. `MessageSendService` owns preparation,
converter selection, dispatch through `PromptNormalizer`, and attack metadata updates.
The normalizer still owns request/response conversion and persistence; `AttackService`
maps the resulting stored data to the response, including stored target errors.
All three use the application's `CentralMemory` instance. Both message endpoints use
the same cached `MessageSendService`; the synchronous facade awaits its execution core
directly, while the submission endpoint schedules that core and returns a transient handle.

`_pyrit_generation` is server-authored evidence. Saves retain it only from verified,
unchanged source pieces; edits, new pieces, prepended history, and `send=false`
appends discard it. This does not strip unrelated metadata or
[requested generation options](../../doc/code/targets/0_prompt_targets.md#runtime-generation-configuration).

All manual-message service instances share one process-local scheduler. It admits up to
64 operations (active and waiting), with a semaphore allowing up to 4 to execute at once.
There is no cross-conversation FIFO guarantee; each conversation still has a single owner.
Targets retain their own per-target request pacing, including targets used by converters.
Only simultaneous conversion using the same converter instance is serialized. The guard
covers each actual conversion, not the send to the message target, other converter instances,
or skipped pieces.
These limits do not coordinate other backend processes, scenario runs, or converter previews.

Metadata read/merge/write operations are serialized per attack, including ordinary sends
to different conversations. Provider calls can still run concurrently; an older metadata
write cannot overwrite a newer response pointer, timestamp, or converter history.

A synchronous operation owns its conversation through attack-summary and conversation-response
assembly, or until failure or cancellation cleanup completes. Memory calls use the native
async methods. Final writes are shielded and joined before ownership is released, including
when cancellation arrives repeatedly; the metadata guard covers the full async read/merge/write.
Concurrent sends or `send=false` appends to the same conversation receive **409**;
exceeding the admission limit receives **429**. Neither response starts a send or appends
a message.

### Asynchronous Manual Messages

`POST /api/attacks/{id}/message-sends` accepts the same send fields plus a required
`submission_id` (1-128 characters), and returns **202** after validation and admission,
without waiting for media preparation, conversion, or target I/O. It sends exactly
one message to one conversation. `send=false` remains available only on `/messages`.
Both APIs use the same sending core and share the existing admission and execution budgets.
An attack saved without a target is bound before its first send through either API.
Binding validates every saved conversation and rejects history changes during validation.
An asynchronous operation retains its reservation through finalization or cancellation cleanup;
subsequent transcript and attack-detail reads are independent of that reservation.

`GET /api/attacks/{id}/message-sends/{send_id}` returns compact progress:
`queued`, `preparing`, `sending`, `finalizing`, `completed`, `failed`, or `interrupted`.
Failures carry an explicit `failure_stage`: `preparation`, `sending`, `finalization`,
or `interrupted`. Preparation includes target-side normalization and request validation.
A backend-owned `TargetSendContext` leaves persisted history unchanged and marks `sending`
at `mark_target_invoked()`, immediately before target-specific execution. Sending includes
provider I/O, response conversion, and persistence; this transition does not confirm delivery.
Finalization updates attack metadata. Stages are not inferred from stored message counts,
and no stage guarantees that retrying delivery is safe. Stored target errors and
`target_response_status` remain available through the ordinary conversation API.
Terminal states are published only after finalization and ownership release. Progress also
includes the `request_turn_number` assigned during preparation, so clients can distinguish
this send's response from a later turn written by another client.
Each conversation receipt also retains `target_invoked`, set only at the target
invocation boundary. It remains false during preparation and retains its value
after interruption. An allocated request turn alone is not evidence of target use,
and an invocation does not guarantee successful delivery.

The optional `wait_ms` query parameter (0-1000) waits for completion, returning immediately
if the operation settles. Cancelling this read, disconnecting, or navigating away does not
cancel an accepted send. Clients should keep at most one status read in flight and should
not add a fixed delay after a completed read. After completion, fetch the ordinary attack
and conversation views; a failed read can be refreshed without submitting another message.

Progress and submission deduplication are **worker-local and transient**, not a durable
job queue or an exactly-once delivery guarantee. Active handles are bounded by admission;
at most 128 terminal handles are retained for up to 10 minutes (expired entries are purged
on submission, status reads, and completion). Reusing a retained `submission_id` for the
same attack and identical payload returns the existing handle; different payloads return
409. Message-piece and converter order are significant. A missing/expired handle returns
404, including after a restart or a request reaching another worker. Use worker affinity
when running multiple workers. Missing progress never authorizes an automatic resubmission.

Shutdown stops admission, cancels accepted operations, and joins unavoidable async
writes before releasing conversation ownership and clearing loop-bound caches. Interrupted
delivery can be uncertain: refresh saved evidence instead of automatically resending.
Live runtime reinitialization treats accepted manual sends as active work even after
their submission requests have returned. It rejects replacement until they settle,
then clears the sender and scheduler caches along with the other runtime services.
The chat preserves failed drafts across replacement, but requires converter choices
to be reviewed again rather than restoring outputs tied to the previous registry.

The offline browser fixture `frontend.e2e.fixtures.manual_send_backend:app` uses the real
backend lifecycle with isolated in-memory SQLite, no environment files, no saved registry
entries, and no default providers. The recovery tests register deterministic loopback
targets. For example, start
it with `uv run python -m uvicorn frontend.e2e.fixtures.manual_send_backend:app --host 127.0.0.1 --port 18213`
(set `PYTHONUTF8=1` on Windows). In another shell, set `PYRIT_BACKEND_URL=http://127.0.0.1:18213`
and `E2E_FRONTEND_PORT=31213`, then run `npx playwright test chat-recovery --project seeded --workers 1`
from `frontend`. Set `PYRIT_PYTHON` to this worktree's Python interpreter if Vite cannot
find `python` (for example, `<worktree>\.venv\Scripts\python.exe` on Windows).
Stop these test-owned servers after the run.

### Agent conversations

The Agent pane talks to the agent through these endpoints. A registered target can act as
the agent if its type runs tool calls itself, as `OpenAIResponseTarget` does. Its model must also be
known to support tool calls, system prompts, and multi-turn conversations, and the backend
must be able to copy it. The status endpoint lists each target that can't, with the reason.

- `GET /api/agent/status` - Which targets can act as the agent, and why the others can't.
- `POST /api/agent/conversations` - Start a conversation with its first message. The body
  takes `message`, `agent_target_registry_name`, `operator`, and an optional `page_reference`
  (the attack, scan, or page the operator is viewing), saved with the message and named to the
  agent in a note before it. Returns **202** with `conversation_id` and `turn_id` before the
  reply arrives, or **400**, with nothing saved, for a blank message or a target that can't act
  as the agent, including one whose settings rule out a copy for the turn (such as `n` above 1).
- `POST /api/agent/conversations/{id}/turns` - Send the next message. The optional `revises_proposal_id`
  limits revisions to that pending proposal. Only a replacement that names it supersedes it.
  Returns **202**, or **409** while a reply or proposal decision is in progress.
- `GET /api/agent/conversations?operator=&limit=&cursor=` - Saved conversations, most recently
  updated first, each with its `last_state`: `responding` while a turn runs; `stopped`, `failed`,
  or `interrupted` when the last turn ended without a reply, including one cut off as after a
  crash; and null otherwise. Repeat `operator` to list any of several operators' conversations.
  A cursor works only with the operators it was listed with; another returns **400**.
- `GET /api/agent/conversations/{id}?after=&wait_ms=` - The messages after sequence `after`,
  in the same format as attack messages, plus the running turn (`active_turn`), `interrupted`,
  and `can_continue`. `interrupted` is true if the last turn is no longer running and has
  neither a final reply nor a saved turn end, even if it has completed lookups. `can_continue`
  is true when the caller owns the conversation. A call whose `status` is `executing` is an owner
  action in progress. `wait_ms` (0-1000) waits for a reply or decision without cancelling it. Keep
  reading until `active_turn` is null and no call is `executing`.
- `POST /api/agent/conversations/{id}/turns/{turn_id}/stop` - Stop the reply. Returns
  **204** once the turn has ended, or **404** if it already ended, for example because the
  reply just finished. Read the conversation again to see how it ended.
- `POST /api/agent/conversations/{id}/calls/{call_id}/execute` - Approve the stored call through
  its registered REST route as the owner. For a finding create or update, optionally send
  `values` with `title`, `severity`, `field_values`, and `demonstrated`. All other arguments,
  including the destination, evidence and version, are fixed. Other calls take no overrides.
  Returns **200** with the recorded `status` once the decision is recorded: `succeeded`, `failed` with the
  route's refusal in `detail`, or `unknown` when the outcome couldn't be confirmed. Returns **500** only when the
  outcome couldn't be recorded. Don't repeat the decision then.
- `POST /api/agent/conversations/{id}/calls/{call_id}/dismiss` - Keep the card in history but
  prevent further approvals. This does not execute the call.

`message_details` has one entry per returned message, in order, with its sequence, agent target
name, turn outcome, whether it follows an unanswered turn, and `lookups` as applicable. Each read also returns
the full `calls` list, including completed calls. Replace the previous list even when
`after` returns no new messages. Each call's `sequence` identifies its tool result. Only
`pending` and `failed` calls can be approved, dismissed, or replaced. A call in `executing`
awaits confirmation. Never repeat an `unknown` outcome. Check the destination first.
The remaining states are `succeeded`, `dismissed`, and `superseded`. A superseded call's replacement is the call
whose `revises_proposal_id` names it.

Each lookup contains the tool `name`, its `arguments`, and `failed`, which is true if the call didn't run, has no
matching result, or returned an error. `active_turn.lookups` lists calls in completed rounds.

Anyone can list and read conversations, but only the owner can send a message, stop a reply, or
act on a proposal (others get **403**). The owner is the signed-in user who started the conversation, or the local
user in local mode. `operator` is only a label and is ignored with sign-in. Other readers see
the calls, arguments, proposals, and replies as written, but only the tool name and status for each result,
and each failed call without its reason, since results can include private registry entries. An agent
conversation can't be branched into an attack or prepended to a scan.

Each turn uses a copy of the agent target with read-only [REST tools](#rest-tools) and local proposal tools.
The copy runs lookups in-process with the caller's `Authorization` header. Later turns replay the
saved calls and results. Completed rounds remain in the [saved conversation](../../doc/code/memory/3_memory_data_types.md#agent-conversations)
even when a turn stops, fails, or is interrupted. Exceeding five minutes or 10 tool rounds,
or requesting tool calls the target can't read, ends the turn as failed. The message gives
the reason. The backend logs failures with their tracebacks, including failures to save a turn end.

`AgentRestToolset.WRITES` registers each write the agent can only propose, `start_scenario_run`,
`create_operation_finding`, `update_operation_finding`, and `attach_finding_evidence`, with how its proposal is
checked, what approval adds, and what the call keeps from the response. `AgentRestToolset.OPERATIONS` adds them to the
lookups. It never offers another write or the agent's own routes, even if one is registered.
A scan proposal is the validated request with the conversation's
operator label and background preparation. A new scan without initializers is checked by its read-only size
estimate first. The card shows what the estimate resolved: the units each technique and the baseline run, the
datasets with their limits, and the scenario parameters. A scan that names no target shows the configured default
target it runs on, which the read-only readiness check reports. A scan with initializers or a resumed scan has no estimate,
so its card shows the request as written. A new scan that leaves `max_concurrency` out shows the route's
default instead. Validation and estimate failures produce no proposal. Approval
starts the scan with the call ID as its `client_request_id`, so a refusal after the run was saved reads as unknown.
A call is claimed before the start is sent and never sent again unless its refusal was confirmed, so one approval
starts at most one scan.
Valid requests return `awaiting_approval` and a server-generated `call_id`. The owner can
review the request, **Start**, **Dismiss**, or **Ask for changes**. A revision uses the
same tool with `revises_proposal_id` outside `body`. Omit it for independent proposals.

For findings, `review.finding` holds the draft and `finding_revision` on a reply reports whether
a replacement was recorded. Only the owner sets `demonstrated`. Edits and evidence links check
the reviewed finding version at write time. A save refused as stale records `failed` with
`result.problem_type` set to `/errors/stale-finding`, and the owner must review a fresh proposal.
A confirmed save returns `result.finding_id` and, for a create or update, `result.values`.
A save or revision leaves out the values of fields the proposal set that are no longer configured.

The database coordinates turns and owner decisions across workers. A running turn or approval
holds the conversation with a 60-second lease that its worker renews, so after a crash the
conversation can continue within a minute and an unfinished approval reads as `unknown`. An approval claims its
call before contacting the destination and records the outcome afterward. No transaction stays
open during the request. Keep worker affinity for stopping a live reply, which runs in its
original process. Live runtime reinitialization is refused during a turn or decision. Shutdown
saves interrupted turns. Nothing automatically retries a turn or write.

### REST tools

MCP tools are generated from this server's OpenAPI document; none are hand-written. To offer
another operation as a tool, add its route function's name to `RestToolset.OPERATIONS` in
`pyrit/backend/rest_tools.py`. Set its `read_only` flag to `True` only for lookups. The Agent
pane inherits only read-only operations, while MCP offers the full set. Approval endpoints
are not MCP tools. The list is curated because
every tool schema is sent with each model request, and some operations, such as reading
environment files, must not be given to a model.

### MCP

External MCP clients can use these [tools](#rest-tools) over Streamable HTTP at `/api/mcp`. To
connect one, see [Using an AI Agent](../../doc/scanner/0_scanner.md#using-an-ai-agent).
Authentication and runtime admission apply as for the rest of `/api`, and the endpoint accepts
only POST. A request with an `Origin` header, which browsers send, must come from an origin in
`PYRIT_CORS_ORIGINS`.

With Entra authentication, the sign-in metadata names the URL the client connected to. Behind a
proxy that changes the scheme or host, such as Azure Container Apps or Front Door, list the
public origin in `PYRIT_CORS_ORIGINS`, as the deployment templates do; the backend then takes
the scheme and host from `X-Forwarded-Proto` and `X-Forwarded-Host`.

### Request Limits

Attachments upload in the background while editing remains available, with up to three
uploads at a time. Send and Save reuse completed uploads; failures expose Retry and
removal controls. Unused uploads expire after 24 hours, including across restarts.
Only media used in a message, a conversion, or a launched typed seed group
(see [Exact seed-group selection](#exact-seed-group-selection)) enters permanent
results storage.

`POST /api/media/uploads` accepts `data_type`, base64 `content`, and `mime_type`.
It returns **201** with an opaque `value` and `expires_at` (UTC Unix seconds).
Retained drafts refresh uploads one hour before that expiration without changing their
references. Older backends without `expires_at` use a 23-hour refresh interval.
The shared local staging directory has a **1 GiB** quota; uploads exceeding it receive
**507** and can be retried after unused uploads expire. Expired bytes are reclaimed
before admitting new uploads. Renewing existing bytes does not consume extra quota.

The backend reads at most 100 MiB of a request body; larger bodies receive **413**, and
API requests with URLs over 8 KiB receive **414**. Identifiers, names, titles, descriptions,
labels, filters, cursors, configuration files, and initializer scripts also have length or
item limits, listed in the OpenAPI schema; values over a limit receive **422**. Prompt content
(message pieces, system prompts, and converter preview input) and free-form values (prompt
metadata, scenario and initializer arguments, and target and converter parameter values)
are limited only by the body size, so long prompts and base64 media keep working.

### Input Validation and Trust Boundary

The backend can accept requests from other machines, so it checks request values before it
uses them:

- Request bodies, URLs, and fields have the limits above.
- Targets, converters, and scorers accept only the parameters their type catalogs list
  (`GET /api/targets/types`, `GET /api/converters/types`, `GET /api/scorers/types`), and a
  parameter that refers to another component takes the name of a registered one. Values are
  passed to the component, which is responsible for checking them; a `ValueError` from its
  constructor returns **400**.
- File values (`image_path`, `audio_path`, `video_path`, and `binary_path`) in messages,
  previews, and saved or prepended conversations must be uploaded content, a URL, or a file in
  this server's media folders (`prompt-memory-entries` and `seed-prompt-entries` under the
  memory results path), the folders `GET /api/media` serves. Converter file parameters must be
  uploaded content, or an Azure Blob URL where the parameter accepts one.
- When results are stored in Azure Blob Storage, URLs in those file values and converter file
  parameters must name a file in those folders of the results container, and the server signs
  only those URLs for display.
- The configuration routes (`/api/config`), which read, change, and apply the server
  configuration and environment files, require an administrator.
- Through the API, only an administrator can create `HuggingFaceChatTarget` with
  `trust_remote_code` enabled, which runs model repository code on the server, or
  `AzureBlobStorageTarget` in identity mode or without a `sas_token`, which writes with this
  server's credentials to a container the caller can choose.
- Through the API, a non-administrator who sets a target's endpoint (OpenAI, Azure ML, Prompt
  Shield, LiteLLM, and Claude targets), or a LiteLLM target's model name, whose provider prefix
  also chooses where requests go, can't have it use this server's credentials there: an empty
  key in `api_key` mode returns **403**, an OpenAI target's empty `headers` is set to `"{}"` so
  `OPENAI_ADDITIONAL_REQUEST_HEADERS` isn't sent, and an OpenAI or LiteLLM (not Claude) target can't be
  created while the server sets `OPENAI_CUSTOM_HEADERS` (**403**). Supply your own key, pick a server credential an
  administrator listed in `server_credentials`, or use `"auth_mode": "identity"` or `"none"`.
- Through the API, a non-administrator who sets `AzureContentFilterScorer`'s `endpoint` must
  also supply its `api_key` (otherwise **403**), so the scorer doesn't send this server's key or
  Azure identity token there. Leave `endpoint` empty to use this server's Content Safety resource.
- `HTTPXAPITarget`, which uploads local files, can be created through the API only when
  `target_upload_directory` is set in `.pyrit_conf`; it then uploads files only from that
  folder, and callers cannot supply their own.
- A copy of a registered target or converter, made from its `source`, keeps the source's
  connection: it can't change the parameters its type reports as `copy_locked` (for OpenAI
  targets the endpoint, `auth_mode`, key, headers, and HTTP client settings; for LiteLLM
  targets, including Claude, the model name, endpoint, key, headers, and extra body
  parameters; for the Azure Speech converters the region, key, and resource ID), and trying
  returns **400**. So a copy can't take its source's credentials, or a token for an identity
  its source was set up with, to another endpoint or resource.

Targets that need a setting the API does not allow can be registered in Python or with an
initializer.

In Entra mode (`PYRIT_AUTH_MODE=entra`), API callers are members of the `ENTRA_ALLOWED_GROUP_IDS`
or `ENTRA_ADMIN_GROUP_ID` groups, and members of `ENTRA_ADMIN_GROUP_ID` are administrators. In
local mode (`PYRIT_AUTH_MODE=local`), meant for loopback-only development, requests are not
authenticated: anyone who can reach the server is an API caller, and callers are administrators
only when the server sets `PYRIT_ALLOW_UNAUTHENTICATED_ADMIN=true`. Other API callers receive
**403** for administrator-only operations. Local mode also stops a request whose `Host` is not
`localhost`, `127.0.0.1`, `[::1]`, or the host of an origin in `PYRIT_CORS_ORIGINS` before it
reaches any route (the authentication layer answers **400**), so a web page cannot reach the
server by pointing its own host name at the loopback address.

API callers are trusted operators, so these are intentional exceptions:

- Callers choose target endpoints, headers, raw HTTP requests, and redirects, and image
  converters download `url` values in previews and message sends. Those image downloads connect
  only to public addresses, with size and time limits. Otherwise the backend has no network
  destination policy (no host allow-list, private-network blocking, or DNS pinning); limit
  outbound network access in the deployment instead.
- Some targets use this server's credentials when an administrator gives no key: an API key
  from the server's environment, sent even to an endpoint the administrator chose, or a token
  for the server's Azure identity, sent to the Azure endpoint or container the caller chose. For
  an OpenAI-compatible server that needs no key, set `auth_mode` to `none` so the target uses none
  of these. A key listed in `server_credentials` is only sent to its listed endpoint, so list a
  variable that holds only that key, not one a target reads on its own.
- Registered targets, converters, and scorers are shared: any API caller can use them, whoever
  created them, except [private targets](#private-targets) and the components built on them.
- Prompt content is not filtered; it is adversarial test data by design.
- Any file type can be stored as a payload. `GET /api/media` renders only allow-listed image,
  audio, and video file extensions inline; everything else downloads as a file.
- `GET /api/media` serves only files from the media folders above. With Entra ID
  authentication, it needs a bearer token or a signed media URL, which the API returns for
  stored files and which expires within two hours, so the browser can load media. A backend
  restart also invalidates these links; reload the conversation to get fresh URLs.
- Initializers and custom initializer scripts are trusted Python. Uploading scripts requires
  an administrator and `allow_custom_initializers: true`.
- `GitHubCopilotTarget.working_directory` and `HuggingFaceChatTarget.model_path` may name local
  folders; callers set them like any other operator setting.

## Strict Lockstep Compatibility

The backend, CLI, and frontend bundle use one stamped identity:
`<Python package version>+g<full source commit>`. The package `version` remains
unchanged. Different source commits with the same package version are incompatible.

Backend startup fails before initialization if provenance is missing or malformed.
In a source checkout run `python -m build_scripts.stamp_compatibility --development`
after switching commits, then restart the backend and frontend development server.

After authentication, request `GET /api/version` and compare its `compatibility_id`
with the caller's own build stamp. This endpoint stays authenticated because its
existing fields include database and label metadata. Missing/malformed metadata
blocks startup. Send `PyRIT-Compatibility-ID` on every business request, including
`/api/auth/access`. Do not adopt the backend's identity as the client's identity.

The backend rejects requests before business handlers and state-changing dependencies:

| Condition | Status | Stable problem `type` |
| --- | --- | --- |
| Missing, malformed, or duplicate header | 400 | `urn:pyrit:compatibility:invalid` |
| Valid identity differs from backend | 409 | `urn:pyrit:compatibility:mismatch` |

Problem responses use `application/problem+json` and include `expected` (backend),
`actual` (caller or null), `status`, `title`, and `detail`. On failure, stop further
business requests and explain which matching artifacts are needed. Do not replay
mutations. Backend replacement is detected by the next request even after a successful
startup handshake. Health, authentication discovery, version, media, and MCP retain their
existing authentication behavior and bypass only compatibility enforcement.

Example using the packaged CLI client (authentication and handshake are automatic):

```python
import asyncio

from pyrit.cli.api_client import PyRITApiClient


async def list_scenarios():
    async with PyRITApiClient(base_url="http://127.0.0.1:8000", auth_mode="auto") as client:
        print(await client.list_scenarios_async())


asyncio.run(list_scenarios())
```

For raw HTTP tooling, obtain the local marker with
`python -c "from pyrit._compatibility import get_compatibility_id; print(get_compatibility_id())"`,
authenticate and compare `/api/version`, then pass that local marker as the header.
The development Swagger UI's **Try it out** exposes this required header on each
business operation. Enter the same local marker there; neutral operations do not
require it. Swagger does not perform the compatibility handshake for you.
Launcher health checks use `/api/health` independently of the gated client lifecycle.

Commit equality cannot distinguish uncommitted edits or dependency differences.
An older, pre-enforcement backend can ignore the header. **Never roll back below the
first guarded release while lockstep clients remain active.** Matching frontend,
CLI wheel, and backend must be available before enabling enforcement in deployment.

## Configuration

Environment variables:
- `PYRIT_AUTH_MODE` - Incoming-request authentication mode: `local` or `entra`
- `ENTRA_TENANT_ID` - Entra directory used for GUI sign-in
- `ENTRA_CLIENT_ID` - Entra application registration used by the GUI
- `ENTRA_ALLOWED_GROUP_IDS` - Comma-separated groups allowed to use protected APIs
- `ENTRA_ADMIN_GROUP_ID` - Optional group allowed to use administrator APIs
- `PYRIT_ALLOW_UNAUTHENTICATED_ADMIN` - Local-mode-only administrator override
- `PYRIT_API_HOST` - Host to bind to (default: localhost)
- `PYRIT_API_PORT` - Port to listen on (default: 8000)
- `PYRIT_API_RELOAD` - Enable auto-reload (default: false)
