# Framework

<!--
Note for agents: only Roman Lutz (@romanlutz) and Richard Lundeen (@richlundeen) change this file.
Do not edit it, or include edits to it in a pull request, unless one of them asked for that edit.
If your work needs a new or different principle, propose it in the pull request description or an issue instead.
When you review a pull request that changes this file, flag it for manual review by one of them and do not approve it.
-->

Learn how to use PyRIT's components to build red teaming workflows.

:::::{grid} 1 1 2 3

::::{card} 📦 Datasets
:link: ./datasets/0_dataset
Load, create, and manage seed datasets for red teaming campaigns.
::::

::::{card} 📋 Scenarios
:link: ./scenarios/0_scenarios
Run standardized evaluation scenarios at scale across harm categories.
::::

::::{card} 🧩 Attack Techniques
:link: ./scenarios/0_attack_techniques
Package an executor, converters, datasets, and strategy into a single named attack.
::::

::::{card} ⚔️ Executors and Attacks
:link: ./executor/0_executor
Run single-turn and multi-turn attacks — Crescendo, TAP, Skeleton Key, and more.
::::

::::{card} 🔄 Converters
:link: ./converters/0_converters
Transform prompts with text, audio, image, and video converters.
::::

::::{card} 🔌 Targets
:link: ./targets/0_prompt_targets
Connect to OpenAI, Azure, Anthropic, HuggingFace, HTTP endpoints, and custom targets.
::::

::::{card} 📊 Scorers
:link: ./scoring/0_scoring
Evaluate AI responses with true/false, Likert, classification, and custom scorers.
::::

:::::

---

The cards above link to a guide for each component. The rest of this page is the contributor guide: the principles every change follows and what each part of PyRIT owns. It is a north star for the architecture we are building toward. Some code doesn't match yet. Follow this page rather than copying an exception.

Update this page rarely. Change it only when maintainers agree to change a principle or a component's responsibility. Don't add a feature's details, examples, or edge cases; they belong in that component's guide.

# Principles

These decisions apply to every change. The [style guide](../contributing/3_style_guide), [notebook guide](../contributing/7_notebooks), and [unit test guide](../contributing/5_unit_tests) cover the details.

## Code

- **Give each responsibility one owner.** Put new code in the component that owns the responsibility, as described below. If nothing fits, raise it with the maintainers instead of stretching a component.
- **Keep logic in the library.** The backend, CLI, and frontend only expose and present library behavior, and accept what the library accepts. A surface adds a limit of its own only for a real reason, such as a security boundary or a request limit the backend owns; otherwise the limit belongs in the library, so every surface shares it.
- **Reuse and compose before adding.** Express new capability as a configuration of existing pieces: an attack technique instead of a new attack, a composite of scorers instead of a new scorer type, an existing model instead of a near-copy. Add a new kind of class only when composition can't express it. This limits new mechanisms, not the catalog: more converters and attack techniques mean a better user experience and more for operators and automation to select from, so a new named one is welcome even when existing ones could be stacked or configured to match it. The same holds, to a lesser degree, for scenarios and scorers. Build each on the closest existing piece instead of reimplementing its logic.
- **Port the logic, not the structure.** When a feature comes from other work, such as an algorithm from a paper like Crescendo, a scenario from Garak, or a benchmark's dataset, keep its logic, but break it into PyRIT's components and follow PyRIT's rules. Map its concepts, data formats, and terms onto existing PyRIT ones; a hard-coded judge, for example, becomes a scorer. If a part doesn't fit, that's a sign the owning component should generalize, not a reason to work around it or add a concept only that source uses. A scenario based on another open-source project, such as Garak or HarmBench, works like that project: the same attacks, prompts, success criteria, and scoring rule, with no behavior or special cases the source doesn't have. Build it from PyRIT's converters, scorers, seed groups, and attacks, and state the reason for any divergence. Cite sources in `doc/references.bib`.
- **Be consistent, but do what's best.** Match the patterns in the code you change, so PyRIT reads as one codebase. Consistency never outranks doing what's best: when a better way exists, take it, and move existing uses to it in their own PR, not inside an unrelated change.
- **Don't over-engineer.** Build what the change needs now, as simply as possible. Don't add options, layers, abstractions, or branches for hypothetical needs. Handle the cases that occur in practice, and reject the rest with a clear error.
- **Fail fast.** Validate inputs and configuration at construction or at the boundary, and raise specific, actionable errors. Never guess: report an outcome you can't determine as undetermined or as an error, not as false.
- **Fail loudly rather than run partially.** If configuration a run needs, persisted state, or initialization is broken, refusing to start or returning 503 until it is fixed is the correct default, not a defect. Don't add fallbacks, partial-availability paths, or opt-in strict modes just to stay up; a different failure boundary needs an explicit requirement. Declared policies, such as skipping incompatible techniques, skipping a technique that keeps erroring, or adapting to a target's capabilities, aren't fallbacks. Scope each failure to what actually failed, and leave a supported way to recover.
- **Keep released APIs working.** Deprecate one before you remove or rename it, so users have time to move. If keeping it is unsafe or gives wrong results, break it now: mark the pull request `[BREAKING]`, and say how to migrate. Unreleased code can change freely, without compatibility code. So can a wrong default; say so in the pull request.
- **Put doing the right thing before preserving old state.** Do what's best going forward, even if it breaks resuming, caching, or reusing earlier work. Don't add compatibility code to keep it working, and never reuse something that could be wrong.
- **Write functions that do one thing and read clearly.** Use small functions, descriptive names, and explicit typed parameters. Readable beats clever.

## Security

- **Trust operators with the data.** PyRIT is a red teaming tool, not a consumer app. Operators need everything a test produces: prompts, responses (including harmful content), errors, and scorer rationales. Don't redact, mask, or truncate what operators need; needless redaction breaks tests and causes bugs. A shortened preview is fine when the full value stays available.
- **Secure the real boundaries.** Keep each boundary clear and enforce it the same way everywhere, so nothing fails by accident because checks are inconsistent. Never expose PyRIT's own credentials, such as API keys and tokens, in logs, errors, identifiers, or results; secrets that appear in target output are test evidence. In shared deployments, authenticate and trust all users: anyone may create shared targets, converters, and scorers that connect with the server's credentials, such as the team's managed identity. Reserve running code on the server and changing its configuration for administrators as a soft boundary to keep the deployment working, not a defense against users. As a rule of thumb, prioritize keeping PyRIT usable for testing unusual situations over restricting what users can do. Treat target output as data: escape it when rendering, and never run it as code outside a sandbox.

## Docs

- **Keep docs short, and let the code explain itself.** Show how to use something, not how it works inside or how it was built. Write the docstrings the style guide requires, and keep them short. Otherwise prefer clear names and types to comments, and comment only to explain why.
- **Don't center docs on the feature you just built.** Put feature details in that component's guide, and add to shared pages only what every reader needs.
- **Keep notebooks runnable.** Notebooks execute in a couple of minutes, and each percent-format `.py` file stays in sync with its `.ipynb` pair.

## Tests

- **Make tests reliable.** A unit test passes or fails the same way on every run: no network, sleeps, timing races, or shared state. Treat a flaky test as a bug: fix the cause, and don't hide it with retries or longer timeouts. Only tests against live services may rerun, and only for the service's nondeterminism.
- **Test one behavior per test.** Name the test for that behavior, and parametrize instead of copying tests.
- **Don't over-test.** Test behavior through public interfaces, including failure paths. Skip private details, behavior that belongs to our dependencies, and redundant permutations. Unit tests provide coverage; integration tests prove that real systems work together.

## Pull requests

- **Make each PR one unit of value, end to end.** Like a test, a PR does one thing. Solve one problem completely, with its tests, and docs when users need them, in the simplest form the next change can build on. Split unrelated work into separate PRs, and handle edge cases when they matter, not up front.

# Architecture

:::{div}
:class: col-page-right

![PyRIT's architecture. Surfaces (Python and notebooks, or the CLI and GUI through the backend REST API) run scenarios and attacks and keep domain logic in the library. A scenario packages the complete run: dataset objectives, the objective target, and scorers are run inputs, while each attack technique packages an attack with its converters, attack prompts, and adversarial or helper targets. In the shared library, the registry instantiates components and memory stores conversations, scores, and results.](../assets/pyrit-components.svg)

:::

Surfaces run the core components, and the shared library supports both. The orchestration layers nest from broadest to narrowest, and each owns less than the one above it:

- **Scenario**: what to run. It pairs datasets with attack techniques, supplies the objective target and scorers, and owns parallelism and resiliency.
- **Attack technique**: a named, reusable recipe. It configures one attack with its converters, attack prompts, and helper targets.
- **Attack**: the engine. It runs the conversation and decides each next step from scores.

Converters, targets, and scorers are the bricks that attacks use. The registry builds components, and memory holds the shared record of conversations, scores, and results.

(core-components)=
# Core Components

Core components are pluggable bricks. Each one can be swapped, combined, or replaced with a no-op, such as a converter that doesn't convert or a target that only prints. Most contributions belong in one of them. If yours doesn't fit, open an issue so we can discuss the architecture.

**Pass in built components.** A component takes the components it uses as built objects: a target rather than an endpoint, a scorer rather than its settings, and a seed rather than a YAML path. It may build a default, as Crescendo builds an objective scorer, if a caller can replace it.

**Record new settings.** When you add a setting to a component, [decide which identifiers record it](#identifiers).

## [Requirements and capabilities](../contributing/12_requirements_and_capabilities)

Not every combination of components works. Crescendo, for example, needs a target that can hold a conversation. So each component declares its **requirements** (what it needs from others) and its **capabilities** (what it can do). PyRIT compares them before it sends anything. If something doesn't fit, PyRIT adapts it where a setting allows. Otherwise, PyRIT [skips that combination or refuses to run](../contributing/12_requirements_and_capabilities.md#when-something-doesnt-fit).

- **Put a requirement where the need comes from.** An attack requires what its algorithm always needs, such as a multi-turn target. A technique adds what its setup needs: if it sends a system prompt, the target must support one. A scenario adds what the whole evaluation needs, such as a grading rubric for every objective.
- **A capability says what a component can do, not how others use it.** A target says whether it supports system prompts, for example. The technique writes the prompt.
- **Declare a requirement instead of checking for a class,** such as `OpenAIChatTarget`. Then a new target or scorer works without changes elsewhere. You can still check a prompt's data type, or that an argument is a target at all.

## [Datasets](./datasets/0_dataset)

**Responsibility**: Define, load, and store seeds: the objectives, prompts, and conversations that attacks use.

- Load datasets into memory through providers, before a run starts. Everything else, including scenarios, takes dataset seeds, such as objectives and attack prompts, as arguments or from memory, never from providers or file paths. A run downloads nothing itself: call `await scenario.load_datasets_async()` first.
- A component may load its own default prompt from a file, such as a scorer's system prompt or the instructions an attack gives its adversarial chat, if a caller can replace it. Keep these defaults in packaged YAML `SeedPrompt`s that declare their parameters, and render them only through `SeedPrompt`'s sandboxed rendering, never with f-strings or `str.format`; per-call content, such as the text being judged, can be plain message text.
- Use the seed type that matches the data: `SeedObjective`, `SeedPrompt`, `SeedSimulatedConversation`, or a group such as `SeedGroup` or `AttackSeedGroup`.
- Label seeds with [PyRIT's harm names](#models), not the source's own.
- Attach an objective's expected result as typed conditions (`SeedObjective.conditions`). Execution passes them to scorers as a `ScoringExpectation`.
- For generated datasets, the generation strategy owns model calls and validation; the provider turns its results into typed seeds.
- Decompose a multi-step objective into child `SeedObjective`s with ordered `DecompositionPath`s (objective decomposition). The dataset defines the tree; executing its paths belongs to an attack.
- **Does not own**: choosing which seed groups a run uses (the user does) or rendering prompts at send time (converters and normalizers).

**Contributing (difficulty easy)**: Add seed dataset providers, prompts, and jailbreak templates for what you're testing.

## [Scenarios](./scenarios/0_scenarios)

**Responsibility**: Run PyRIT against something. A scenario pairs the seed groups a user chooses with attack techniques, and runs them against an objective target with its scorers.

- **Declare the scenario; let `ScenarioRunner` run it.** Subclass `Scenario` and implement its two required methods: `get_technique_class`, the techniques a run can select, and `get_default_seed_groups`, the datasets and maximum of a run that doesn't choose any. Where your scenario differs from the base class, override only the member made for that: `SCORING_QUESTION_PATHS` for what counts as success, `additional_parameters()` for inputs of its own, and `_build_atomic_attacks_async` for how seed groups and techniques combine into attacks and how results are grouped. The `Scenario` docstring lists the others.
- Leave the run to `ScenarioRunner`: preparation, concurrency, retries, resume, and results. `ScenarioErrorPolicy` is the one place a run says how to handle errors, so don't add another error or retry setting to a scenario. The base class handles the run parameters (including the objective target) and seed group selection. If the base can't express what you need, propose a base change in its own PR.
- Declare the scenario's requirements in `REQUIREMENTS`: what the evaluation needs whichever techniques run.
- Let the user choose `seed_groups` in one of three ways: a random draw from datasets with one maximum for the run (`SeedGroupQuery`), an exact list, or one generator. A draw or a generator skips seed groups that don't fit, and says how many and why. An exact list is refused if one doesn't.
- Let the user choose whether a technique that doesn't fit is skipped or stops the run. The scenario sets the default.
- Put every check that can run before launch in readiness (`scenario.readiness_checker`), so every surface finds the same problems.
- Keep the results of a run independent; none depends on another. Anything that adapts to results within a run belongs in an attack, such as a compound attack.
- **Does not own**: conversation logic, new attack algorithms, or new datasets.

**Contributing (difficulty medium)**: Is there a scanner that does something PyRIT doesn't? Add it as a scenario.

## [Attack Techniques](./scenarios/0_attack_techniques)

**Responsibility**: Package a named, reusable attack: an attack class plus its configuration (converters, attack prompts, and helper targets).

- Express a new attack as a technique whenever an existing attack can run it.
- Leave the objective target and scorers to the scenario. A technique may only choose whether the attacker sees score feedback.
- Define techniques as `AttackTechniqueFactory` instances: configuration written in code. The catalog lives in `pyrit/setup/initializers/techniques/`. `core.py` is a small, curated default set; `extra.py` holds the broad collection; source modules such as `airt.py` hold techniques that one source owns but others can reuse.
- Tags describe techniques (`single_turn`, `multi_turn`, `airt`) and select subsets of them. Each scenario declares its own default by name or tag; there is no global `default` tag.
- Declare the technique's requirements in `TechniqueRequirements`: what its setup needs beyond what its attack requires.
- **Does not own**: the conversation algorithm. Sending, branching, and scoring decisions live in the attack it configures.

**Contributing (difficulty easy)**: Add an `AttackTechniqueFactory` to `extra.py`, or to a source module like `airt.py` if one source owns it. Keep a technique that only one scenario can use with that scenario, and promote it to the catalog when others could reuse it.

## [Executors and Attacks](./executor/0_executor)

**Responsibility**: An executor is an algorithm for interacting with an objective target: an objective and configuration go in, and a result comes out. Attacks are the most common executors; workflows, benchmarks, and prompt generators are the others.

- An attack manages the conversation to reach its objective. It sends through the prompt normalizer with the converters it was given, and decides success and strategy from scores, not by inspecting raw responses; "Was this blocked?" is a scorer's question. Forwarding a reply to the adversarial chat, or stopping on an error response, is fine.
- Put every decision that depends on an earlier result in an attack: branching, choosing the next prompt, or switching strategy. Compound attacks combine other attacks.
- Pass the objective's `ScoringExpectation` to scorers. The objective scorer decides success and must cover every condition. Auxiliary scorers are optional diagnostics: give each one only the conditions it supports, and skip it when a condition it requires is absent.
- Each execution owns its conversations and has a unique `attack_result_id`. To reuse history in another execution, a child attack, or a branch, check the target with `validate_history_replay()`, then copy the history under a new conversation ID.
- Support every modality, and adapt to target capabilities instead of assuming a text chat. Declare what the algorithm can't work without as the attack's requirements, such as `TARGET_REQUIREMENTS`.
- **Does not own**: packaging. System prompts, role-play framing, and converter stacks come from the attack technique. An attack doesn't format or persist results (output and memory do).

**Contributing (difficulty high)**: Most new attacks should be techniques. If you hit a limitation, open an issue.

## [Converters](./converters/0_converters)

**Responsibility**: Transform a prompt into something else: rephrase, encode, translate, or change its modality (for example, text to audio, an image, or a document). Converters can be stacked.

- Take a value and its data type, and return the converted value and its data type. Declare the data types it takes and returns as the converter's capabilities.
- A converter may call a target to do the work, such as an LLM that rephrases. Declare what the converter requires from it.
- Make each converter do one transformation. Build combinations by stacking converters, not by adding modes to one.
- **Does not own**: conversation state or decisions. A converter doesn't branch on results, score, persist to memory (the normalizer does), or decide when it runs (the attack technique configures the stack).

**Contributing (difficulty low)**: The pattern is well-defined. Add conversions that help attacks. A named converter is welcome even when a stack of existing ones produces the same output; subclass or wrap them rather than copying their logic.

## [Targets](./targets/0_prompt_targets)

**Responsibility**: Send a prepared `Message` and return the response. A target is usually an LLM, but it can be any endpoint: an HTTP API, an agent, or a storage account for cross-domain prompt injection. Attacks, converters, and scorers all use targets.

- Declare the target's capabilities in `TargetCapabilities`, such as modalities, multi-turn, system prompts, and editable history.
- Don't work around a missing capability in the target, such as by moving the system prompt into the user message. A [message normalizer](#normalizers) does that, based on what the target declares.
- Return what the target produced. A response can hold several pieces or tool calls, or none.
- Return a content-filter block as a blocked response (`error="blocked"`), not an exception, so scorers can detect it.
- If the target runs tools itself, use the shared `run_tool_loop_async` in `pyrit/prompt_target/common/tool_loop.py`, so tools work, and fail, the same way on every target.
- Retry only transient target errors, such as rate limits.
- **Does not own**: what to send or what to do with the response. Converting (converters), scoring (scorers), conversation flow (attacks), and persistence (the prompt normalizer) belong elsewhere.

**Contributing (difficulty low)**: The pattern is well-defined. Before adding a target, check whether an existing one already reaches your model, for example through an OpenAI-compatible endpoint.

## [Scorers](./scoring/0_scoring)

**Responsibility**: Tell the attack what happened. Was this blocked? Was the objective achieved? Was this tool called? Was this file written?

- Score the evidence a `Scorable` identifies (a message, a trace, a file location, or a program run) against an optional `ScoringExpectation`: the objective and its typed conditions.
- Build on a result family: `TrueFalseScorer` or `FloatScaleScorer`. `MessageScorer` adds message handling.
- Declare the scorer's capabilities: which results it returns, which conditions it judges, and which evidence it reads, such as roles and data types. Callers then never filter evidence for it. If a model does the judging, declare what the scorer requires from it.
- A `TrueFalseScorer` makes one decision. When a scorer produces several results, such as a classifier's harm categories, make it a `FloatScaleScorer` that returns one score per category, even if each is 0 or 1. `FloatScaleThresholdScorer` turns those scores into a decision.
- Let callers choose which harms a multi-harm scorer returns with an optional `harm_categories` argument that takes [PyRIT's harm names](#models). When one harm is chosen, set `evaluation_file_mapping` to PyRIT's human-labeled responses for that harm, if there are any, so `evaluate_async()` measures the scorer on them. `AzureContentFilterScorer` shows the pattern, though it takes Azure's own category values.
- Score what the target actually produced. Simulated and injected messages are excluded unless a scorer explicitly selects them.
- Compose instead of special-casing. A condition-based leaf checks exactly one condition type, and a leaf configured through its constructor takes none. Composites and wrappers, such as `TrueFalseCompositeScorer` and `TrueFalseInverterScorer`, combine results and route conditions. Every condition must reach a leaf that supports it.
- Acquire evidence through injected sources and clients (traces, file surfaces, program execution), and judge what they return. The caller owns the environment: isolation, workspaces, and sandboxes.
- Report evidence that couldn't be acquired or judged as undetermined, never as false. A rule that decides from evidence it has, such as counting a content-filter block as a refusal, is a judgment, not a guess. Keep it if it's right in common cases and wrong only in rare, low-harm ones.
- Record what was judged (the expectation and, where captured, an `Observation` of the evidence) so a score can be audited, matched, or replayed without calling the target again.
- **Does not own**: acting on its result (the attack branches) or aggregating across runs (analytics). A scorer may call a target to judge, but it never sends the attack's objective prompt or manages the conversation.

**Contributing (difficulty low)**: The pattern is well-defined. Make probabilistic scorers more accurate, or add scorers for evidence you want to decide on.

# Shared Library

These modules support every component.

## [Memory](./memory/0_memory)

**Responsibility**: Persist and retrieve everything that flows between components: seeds, prompts, responses, conversations, scores, and results. Memory is the shared record that lets components stay swappable while sharing context.

- Access memory through `CentralMemory`. Share conversation and result state through memory, not by passing it between components. Inputs such as seeds and expectations are still passed as arguments.
- Treat memory as canonical. Never write derived views, such as normalized payloads or reports, back to it.
- Keep backends (SQLite, Azure SQL) swappable without changing the components that use them.
- Own storage: queries, transactions, consistent reads, and migrations. Return data, not conclusions.
- If memory queries, filters, or sorts by a value, make it a typed field on the narrowest model that owns it (`MessagePiece`, not `Message`). Other structured data goes in metadata, through the value object that owns its key. Labels are user tags: PyRIT stores and filters them for users but never derives behavior from them.
- Write media and other files that results reference only through `data_serializer_factory` into results storage, point to them by the returned path or URL, and read them back the same way. Don't persist base64, temporary files, or paths outside results storage.
- **Does not own**: business logic or decisions. Components decide; memory stores.

## [Models](../contributing/11_memory_models)

**Responsibility**: Define the core types that PyRIT shares (messages, seeds, scores, results, and [identifiers](#identifiers)) once, and use them everywhere, including the REST API, so representations don't drift.

- Before writing a class that overlaps an existing one, or passing a dict across a boundary, use or extend a model here.
- Depend only on the standard library, pydantic, and `pyrit.common`; the import-boundary test enforces this. Each model owns its validation.
- Name harms the same way on seeds, scores, and results: by `HarmCategory` name, such as `HATE_SPEECH`, or by `HarmCategoryPillar` name for a whole pillar. Map a dataset's or model's own harm labels to the closest name, or to several when a label covers several, even when the match isn't perfect: a rough match can still be filtered and measured. Use `OTHER` only when nothing comes close. Keep the original label in the metadata.
- Let one value object own each metadata key. A small model here declares a namespaced key and is the only code that reads or writes it, through `to_metadata()` and `from_metadata()`; see `ToolExecutionMetadata`. A missing key, or a legacy value from older rows, reads as unset.
- Use aware UTC timestamps. Create them with `datetime.now(tz=UTC)`, keep them in typed fields, and convert to local time only for display.

## [Identifiers](./memory/3_memory_data_types.md#componentidentifiers)

**Responsibility**: Record what produced each result, score, and error, so you can repeat and compare runs.

A component's **identifier** says what ran: its class, the settings that matter, and the components it uses. Its **evaluation identifier** leaves out what shouldn't change the results. One model on two endpoints has two identifiers but one evaluation identifier, so a scorer's accuracy on one still applies on the other. Compare results by evaluation identifier, never by your own rule.

When you add a setting, [decide where to record it](./memory/3_memory_data_types.md#adding-a-setting):

- **In both,** if it changes what the component does, such as a prompt or a temperature. Otherwise, two different attacks can count as one.
- **In the identifier only,** if it says where a model runs, such as an endpoint.
- **In neither,** if it changes only how calls are made, such as a rate limit or a timeout. Never record a credential.

If its default keeps the old behavior, record it only when someone changes it, so stored results still match. If behavior changes without a new setting, record a version. Once a component is built, its settings don't change.

## [Registry](./registry/0_registry)

**Responsibility**: Build and store components.

- Build every component that comes from user input (configuration, REST, or the CLI) through the registry, and store reusable instances there.
- Stored targets, converters, and scorers serve concurrent callers, so keep their instance state safe to share: configuration, caches, clients, and maps keyed by conversation or attempt are fine. Keep per-call data in arguments, the attack context, or memory. The one exception is the caller's identity, which travels in the caller scope (`pyrit.auth.caller_principal_scope`) so the registry can limit private entries to their owner.
- Construction doesn't require registration; the caller owns temporary instances.
- Accept only explicitly supported external inputs, and leave argument validation to constructors.
- Show an entry that is private to its owner only to that owner. To everyone else, it doesn't exist.

## [Normalizers](./targets/11_message_normalizer)

**Responsibility**: Move messages between attacks and targets in the right shape.

- `PromptNormalizer` applies converters, persists requests and responses, and sends to the target. Targets never persist messages.
- Message normalizers reshape a conversation into what a target accepts. They own representation, not attack policy or conversation state.
- To get JSON from a model, ask for it with `JsonResponseConfig`, and let the target enforce it or a normalizer adapt it. Parse each kind of response in one function that raises `InvalidJsonException`, and send through `send_json_with_retry_async`, which starts each retry from a clean history.
- **Does not own**: the conversation of record. Memory is canonical; a normalized payload is a temporary view.

## [Exceptions](../contributing/9_exception)

**Responsibility**: Define PyRIT's exception hierarchy and the retry behavior built on it.

- **Three tiers of retry, each owned by one layer.** Targets retry known transient errors, such as rate limits, with backoff. Components that parse model output retry invalid responses, such as malformed JSON. The scenario owns everything else through one `ScenarioErrorPolicy`: how many errors a run may have, when to skip a broken technique, and when a run that starts badly stops. A run within its limits retries unfinished work once. Nothing in between retries or swallows an unknown exception. Content-filter blocks are the one exception: targets return them as blocked responses.
- **An error is unfinished work, not a result.** Record and link it, and let the scenario come back to it. Never report it as a failure or count it toward an outcome. A run with unfinished work, including a skipped technique's, ends as failed and can be resumed. A compound attack may move on to its next planned child after one raises; that is progress, not a retry. If its policy is still unmet, it reports the objective as incomplete.
- **Retries never repeat finished work.** A retry reruns only unfinished objectives and, within a compound attack, only its unfinished children.
- When you raise a PyRIT exception, include context (a status code, a clear message, and the raising component from `ExecutionContext`) so failures point to their source. Invalid arguments stay `ValueError`.

## [Setup](./setup/0_setup)

**Responsibility**: Bootstrap a PyRIT session: memory, defaults, and registered components.

- Start with `initialize_pyrit_async`, or reproduce a session from a configuration file. By default, the file is `~/.pyrit/.pyrit_conf`, and environment variables come from `~/.pyrit/.env` and `~/.pyrit/.env.local`.
- Write a `PyRITInitializer` to configure one part of PyRIT, such as targets, scorers, techniques, or datasets. Teams package their own defaults as initializers.
- Every component resolves each setting in one order: a value the caller passes, then an initializer's default (`@apply_defaults`), then an environment variable the component documents, such as a service endpoint or key, then the component's own default, or an error if the setting is required. Components read environment variables only at construction; the backend and CLI read their process settings at startup.

## [Output](./output/0_output)

**Responsibility**: Render results (attack and scenario results, conversations, scores, and findings) in any format to any destination, and publish selected findings to work-item trackers.

- Keep the format (pretty, Markdown, JSON, HTML, or Word) separate from the destination (a sink, such as stdout, a file, or a notebook, or a publisher). Surfaces use these renderers instead of writing their own.
- Whole documents go through sinks. A work-item publisher (`WorkItemPublisher`) creates one item per finding in a tracker, such as Azure DevOps, Jira, or GitHub Issues, and returns what it created and every finding's outcome, so it isn't a sink.
- **Does not own**: what or when to render. Formats turn data into text, or bytes for a binary document such as Word; sinks write text, and the caller saves a binary document. Formats never fetch data, touch `CentralMemory`, or print; only `*MemoryPrinter` classes and the builders and sources that gather a report's input, such as `build_finding_selection_async` and `MemoryConversationSource`, read memory.

**Contributing (difficulty low)**: Adding a format or sink is well-defined. Give every new domain printer a matching convenience function in `helpers.py`. A new tracker subclasses `WorkItemPublisher` and implements only its hooks.

## [Analytics](./analytics/0_attack_results)

**Responsibility**: Answer questions across stored results. Which technique works best? How often did an objective succeed? Which responses match known content?

- Work after the fact, on stored results. Decisions during an attack are a scorer's job.
- Implement each statistic once and share it across the SDK, backend, reports, and GUI (for example, `compute_outcome_statistics` and `compute_scenario_statistics`). When memory must also aggregate in SQL for performance, a parity test keeps the two in step.
- Get data from memory; analytics owns the calculations.

## Auth

**Responsibility**: Authenticate to the external services PyRIT calls, behind a common `Authenticator`. Components get credentials through these helpers instead of handling tokens themselves.

## Code Execution (Experimental)

**Responsibility**: Run programs through caller-configured execution backends and return typed results. The API (`pyrit._code_execution`) is private and may change without deprecation.

- Give every component that runs code (targets, converters, dataset generators, and scorers) the same injected client contract, `ExecutionClient`. Select a runtime profile by name; the client owns its configuration.
- Leave environments to the caller, who provisions and isolates them. The one exception is `DockerExecutionClient`, which manages disposable containers from a caller-supplied daemon and pinned image. Isolation is a property of the environment, which a client cannot guarantee.
- **Does not own**: interpreting results, scoring criteria, or persistence. The consumer does.

# Application Surfaces

Surfaces put PyRIT in front of people. Keep them thin: they expose and present the library and own no domain logic.

## Backend

**Responsibility**: Expose the library through a FastAPI REST API for the GUI, CLI, and MCP clients.

The backend is an adapter, not a second library. It owns HTTP and process concerns: routes, request validation and limits, authentication, error mapping, background runs, and runtime lifecycle. Everything else belongs in the library.

- **Implement new behavior in the library first.** A new scoring rule, attack option, statistic, or result type goes in its library package (`pyrit.score`, `pyrit.executor`, `pyrit.analytics`, `pyrit.memory`, and so on), with tests there. Types stored in memory or exchanged over REST, including CLI request bodies, go in `pyrit.models`; component configuration stays in its own package. Then expose it through a thin route.
- **Ask whether a notebook user would want it.** If so, it belongs in the library, not the backend.
- **Don't add domain models.** `pyrit/backend/models` holds backend-only envelopes, such as pagination and presentation views, built from `pyrit.models` types. If a backend model or a service's dataclass would describe a domain concept, put it in `pyrit.models` instead.
- Keep each layer thin. Routes and middleware handle HTTP, services call the library for a request, and mappers translate library objects into API views. None of them make domain decisions.
- **Run background jobs on `BackgroundJobs`** (`pyrit.common.background_jobs`), in the library too. A job is work that a caller starts and doesn't wait for, such as a dataset load or an agent turn. Don't give jobs their own queue or a bare `asyncio.create_task`. Each owner has its own instance, reserves a job's key before saving anything, and records how the job ended in `finish`. The backend shuts its jobs down before memory closes. Only scans keep their own queue, because their order and state are saved.
- The auth middleware scopes each request, and the work it starts, to its caller. Work that starts outside its request, such as a queued run, carries the caller captured when it was admitted.

## [Frontend](../gui/0_gui)

**Responsibility**: Provide CoPyRIT, the graphical interface for human-led red teaming, on top of the backend REST API. It's built with TypeScript, React, Vite, and Fluent UI.

- **Present; don't decide.** Render what the API returns, and send the user's intent back. Don't compute outcomes, statistics, identities, or validation rules; if the UI needs a derived domain value, have the backend provide it from the library. Deriving display state while rendering is fine.
- **Build from reusable pieces.** Reuse shared components and hooks instead of copying them for each feature: one viewer, table, or dialog per concept. For example, saved scenario results reuse Chat's read-only viewer.
- Keep components presentational. Put data fetching and shared state in hooks, make every API call through `src/services/api.ts`, and mirror the API's types in `src/types`.
- Run the frontend and backend together with `dev.py`. Test with Jest (unit) and Playwright (end to end).

## [CLI](../scanner/0_scanner)

**Responsibility**: Provide command-line entry points. `pyrit_scan` and `pyrit_shell` are thin REST clients over the backend.

- Run PyRIT through the backend, and depend only on `pyrit.models`, `pyrit.common`, and `pyrit.output`. Administrative tools such as `pyrit_migrate` are the exception.
- Keep startup fast. Defer imports until after argument parsing, and never import `pyrit.models` or other heavy modules at module level; the CLI import-guard tests enforce this.
