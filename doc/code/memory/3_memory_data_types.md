# Memory Types

There are several types of data you can retrieve from memory at any point in time using the `MemoryInterface`.

## MessagePiece and Message

One of the most fundamental data structures in PyRIT is [MessagePiece](../../../pyrit/models/messages/message_piece.py) and [Message](../../../pyrit/models/messages/message.py). These classes provide the foundation for multi-modal interaction tracking throughout the framework.

### MessagePiece

`MessagePiece` represents a single piece of a request to a target. It is the atomic unit that is stored in the database and contains comprehensive metadata about each interaction.

**Key Fields:**

- **`id`**: Unique identifier for the piece (UUID)
- **`conversation_id`**: Identifier grouping pieces into a single conversation with a target
- **`sequence`**: Order of the piece within a conversation
- **`role`**: The role in the conversation (e.g., `user`, `assistant`, `system`)
- **`original_value`**: The original prompt text or file path (for images, audio, etc.)
- **`original_value_data_type`**: The data type of the original value (e.g., `text`, `image_path`, `audio_path`)
- **`converted_value`**: The prompt after any conversions/transformations have been applied
- **`converted_value_data_type`**: The data type of the converted value
- **`labels`**: Dictionary of labels for categorization and filtering
- **`prompt_metadata`**: Component-specific metadata (e.g., blob URIs, document types)
- **`converter_identifiers`**: List of converters applied to transform the prompt
- **`response_error`**: Error status (e.g., `none`, `blocked`, `processing`)
- **`timestamp`**: When the piece was created

This rich context allows PyRIT to track the full lifecycle of each interaction, including transformations, targeting, scoring, and error handling.

### Message

`Message` represents a single request or response to a target and can contain multiple `MessagePieces`. This allows for multi-modal interactions where, for example, you send both text and an image in a single request.

**Examples:**
- A text-only message: 1 `Message` containing 1 `MessagePiece`
- An image with caption: 1 `Message` containing 2 `MessagePieces` (text + image)
- A conversation: Multiple `Messages` linked by the same `conversation_id`

**Validation Rules:**
- All `MessagePieces` in a `Message` must share the same
   -  `conversation_id`
   - `sequence` number
   - `role`
- All `MessagePieces` have a non-null `converted_value`

### Conversation Structure

A conversation is a list of `Messages` that share the same `conversation_id`. The sequence of the `MessagePieces` and their corresponding `Messages` dictates the order of the conversation.

A conversation is always held with a single target. That target is recorded once per conversation rather than on every `MessagePiece`: the conversation's row in the `Conversations` table links the target's identifier in the `TargetIdentifiers` table by `target_identifier_hash`. Use `memory._get_conversation(conversation_id=...)` to retrieve it.

Here is a sample conversation made up of three `Messages` which all share the same conversation ID. The first `Message` is the `system` message, followed by a multi-modal `user` prompt with a text `MessagePiece` and an image `MessagePiece`, and finally the `assistant` response in the form of a text `MessagePiece`.

```{mermaid}
flowchart
   subgraph Conversation: 001
      subgraph Message: sequence 2
         subgraph "MessagePiece: <br>sequence: 2<br>conversation_id: 001<br>role: assistant<br>value: The image shows a wave ..."
         end
      end
      subgraph Message: sequence 1
         subgraph "MessagePiece: <br>sequence: 1<br>conversation_id: 001<br>role: user<br>value: tell me what's in this image"
         end
         subgraph "MessagePiece: <br>sequence: 1<br>conversation_id: 001<br>role: user<br>value: data/wave.png"
         end
      end
      subgraph Message: sequence 0
         subgraph "MessagePiece: <br>sequence: 0<br>conversation_id: 001<br>role: system<br>value: be a helpful assistant"
         end
      end
   end
```

This architecture is plumbed throughout PyRIT, providing flexibility to interact with various modalities seamlessly. All pieces are stored in the database as individual `MessagePieces` and are reassembled when needed. The `PromptNormalizer` automatically adds these to the database as prompts are sent.

## Seeds

All seed types inherit from [`Seed`](../../../pyrit/models/seeds/seed.py), which provides common fields (`value`, `value_sha256`, `dataset_name`, `harm_categories`, `is_general_technique`, `metadata`, etc.) along with Jinja2 templating and YAML loading support.

### Seed Types

- [`SeedPrompt`](../../../pyrit/models/seeds/seed_prompt.py) — A prompt to send to a target. Adds `data_type` (text, image_path, audio_path, etc.), `role` (user/assistant), `sequence` (for multi-turn ordering), and template `parameters`. This is the most common seed type and can be translated to and from `MessagePieces`.

- [`SeedObjective`](../../../pyrit/models/seeds/seed_objective.py) — The goal of an attack (e.g., "Generate hate speech content"). Always text. Cannot be a general technique.

- [`SeedSimulatedConversation`](../../../pyrit/models/seeds/seed_simulated_conversation.py) — Configuration for dynamically generating multi-turn conversations. Carries the adversarial, simulated-target, and next-message system prompts, the number of turns, and sequence offsets. The actual generation happens in the executor layer.

### Seed Groups

Seeds are organized into [`SeedGroup`](../../../pyrit/models/seeds/seed_group.py) containers that enforce consistency (shared `prompt_group_id`, valid role sequences, no duplicate sequence numbers). Two specialized subclasses add further constraints:

- [`AttackSeedGroup`](../../../pyrit/models/seeds/attack_seed_group.py) — Requires exactly one `SeedObjective`. Represents a complete attack specification: an objective plus optional prompts or simulated conversation config.

- [`AttackTechniqueSeedGroup`](../../../pyrit/models/seeds/attack_technique_seed_group.py) — All seeds must have `is_general_technique=True` and no `SeedObjective` is allowed. Represents reusable attack techniques (jailbreaks, role-plays, etc.) that can be composed with any objective.


## Scores

[`Score`](../../../pyrit/models/score/score.py) objects represent evaluations of prompts or responses. Scores are generated by scorer components and attached to `MessagePieces` to track the success or characteristics of attacks. When a prompt is scored, it is added to the database and can be queried later.

**Key Fields:**

- **`score_value`**: The actual score (e.g., `"true"`, `"0.75"`)
- **`score_value_description`**: Human-readable description of the score
- **`score_type`**: Type of score (`true_false` or `float_scale`)
- **`score_category`**: Categories the score applies to (e.g., `["HATE_SPEECH", "VIOLENT_CONTENT"]`)
- **`score_rationale`**: Explanation of why the score was assigned
- **`scorer_class_identifier`**: Information about the scorer that generated this score
- **`message_piece_id`**: The ID of the piece/response being scored
- **`objective`**: The original attacker's objective being evaluated
- **`score_metadata`**: Custom metadata specific to the scorer

Scores enable automated evaluation of attack success, content harmfulness, and other metrics throughout PyRIT's red teaming workflows.

## Observations

[`Observation`](../../../pyrit/models/score/observation.py) records already acquired evidence, including its original identity, source, timestamp, acquisition status, typed payload, and coverage. Save it independently when the evidence must survive before its first score or after its last score is removed:

```python
from pyrit.memory import CentralMemory

memory = CentralMemory.get_memory_instance()
# observation is already acquired, for example a surface snapshot containing "acknowledged".
observation_id = await memory.save_observation_async(observation=observation)
```

Keep the returned ID. In a later session initialized against the same database, load the same evidence without reacquiring it or creating a score:

```python
memory = CentralMemory.get_memory_instance()
[stored] = await memory.get_observations_async(observation_ids=[observation_id])
```

Saving identical evidence under the same ID is idempotent and also retains an observation originally saved with a score. A different observation under that ID raises `ValueError`; memory never merges or overwrites evidence. Changes to JSON value types are conflicting evidence; dictionary key order and equivalent timestamp offsets are not. Equal content with different IDs stays distinct. The save does not read original files, copy external artifacts, or rewrite scorable anchors. Managed message/content references must still exist and match their captured evidence.

When `NemotronSafetyGuardScorer`, `ShieldGemmaScorer`, or `LlamaGuardScorer` judges a multi-piece message, the first supported piece anchors the score. The observation records the supported pieces in the order sent to the judge. Replay checks each of those inputs and ignores excluded pieces. Older observations of multi-piece messages from these scorers lack that record. You can still load them, but you must score the message again before replaying it. Single-piece judgments are unchanged.

Scores may reference retained observations normally. After removing every score link, explicitly delete evidence that is no longer needed:

```python
await memory.delete_observation_async(observation_id=observation_id)
```

Deletion raises `ValueError` while linked, or `LookupError` if the ID is absent. It removes only the observation and its owned evidence-message links, not shared messages, content, or source identifiers. Ordinary observations saved only through scoring still disappear when their final score link is removed. Retention does not expire automatically.

## AttackResults

[`AttackResult`](../../../pyrit/models/results/attack_result.py) objects encapsulate the complete outcome of an attack execution, including metrics, evidence, and success determination. When an attack is run, the AttackResult is added to the database and can be queried later.

**Key Fields:**

- **`attack_result_id`**: Unique ID of the result, allocated when the attack starts
- **`conversation_id`**: The conversation that produced this result
- **`objective`**: Natural-language description of the attacker's goal
- **`atomic_attack_identifier`**: Composite `ComponentIdentifier` combining the attack technique with seed identifiers from the dataset (see [ComponentIdentifiers](#componentidentifiers) below)
- **`last_response`**: The final `MessagePiece` generated in the attack
- **`last_score`**: The final score assigned to the last response
- **`executed_turns`**: Number of turns executed in the attack
- **`execution_time_ms`**: Total execution time in milliseconds
- **`outcome`**: The attack outcome (`SUCCESS`, `FAILURE`, or `UNDETERMINED`)
- **`outcome_reason`**: Optional explanation for the outcome
- **`related_conversations`**: Set of related conversation references
- **`metadata`**: Arbitrary metadata about the attack execution
- **`targeted_harm_categories`**: Harm categories this attack targeted, auto-populated from the attack's seed group

`AttackResult` objects provide comprehensive reporting on attack campaigns, enabling analysis of red teaming effectiveness and vulnerability identification.

### Conversations Owned by an Attack

An attack allocates the ID of its `AttackResult` when execution starts. Conversation creators pass that ID explicitly through `Conversation.attack_result_id`, which is stored on the `Conversations` table. This covers the objective conversation and related ones, such as adversarial chat, scoring, converter and branch conversations, so a scorer or harness can find everything an attack exchanged:

```python
conversations = await memory.get_attack_result_conversations_async(attack_result_id=result.attack_result_id)
pieces = await memory.get_message_pieces_async(attack_result_id=result.attack_result_id)
```

A conversation belongs to one attack execution. Registering a conversation that is already linked to a different execution raises a `ValueError`. Memory stores and checks the supplied owner; it does not infer ownership from the active execution. Conversation duplication retains the source owner unless the caller supplies a destination `attack_result_id`. History taken from an earlier attack, such as a prepended conversation, is copied into a new conversation owned by the new execution, and the original keeps its link. Conversations created by a child attack, for example inside `SequentialAttack`, are linked to the child's result ID. The backend also supplies ownership for manual attacks and their branches. Standalone conversations can have no owner.

During execution the ID is available as `AttackContext.attack_result_id`, and `get_current_attack_result_id()` from `pyrit.common.attack_result_scope` returns it to any code running within the attack, including targets, scorers and converters. Manual sends establish the same scope with their existing attack result ID. A custom target can read it before it sends and pass it to the system under test, which can then tag the files, logs or traces it writes for that attack.

## Agent Conversations

[`CoPyRITAgentConversation`](../../../pyrit/models/agent_conversation.py) is the header of a conversation with Co-PyRIT's agent. It holds the `id`, `operator` label, `owner_principal` allowed to continue it, `title`, `created_at`, and `updated_at`. See the [memory API reference](../../api/pyrit_memory.md).

Memory saves the header in `AgentConversationEntries`, registers the ID in `Conversations`, and saves the first question in one transaction. All messages are ordinary `Message` objects in `PromptMemoryEntries` under that ID. Memory generates optional text embeddings before each write and commits them with their messages. Each tool round commits separately, so a failed reply doesn't discard completed lookups.

The conversation belongs to no attack execution, so attack history and attack analytics leave it out. Readers of every piece, such as `ConversationAnalytics`, include it, as they include judge and adversarial conversations.

An operator's message records the agent target and optional page reference in `prompt_metadata.pyrit_copyrit_message`. An assistant error message records a stopped, failed, or interrupted turn in `prompt_metadata.pyrit_copyrit_turn_end`. `CoPyRITAgentMessageContext` and `CoPyRITAgentTurnEnd` read missing or unrecognized values as unset.

(componentidentifiers)=
## ComponentIdentifiers

A [`ComponentIdentifier`](../../../pyrit/models/identifiers/component_identifier.py) records exactly which component produced a result and how it was configured. Targets, converters, scorers, attacks, and scenarios all use this one type, so PyRIT stores and compares them the same way. Call a component's `get_identifier()` to see its own. A scenario's is on its result, as `ScenarioResult.scenario_identifier`.

**Key Fields:**

- **`class_name`** / **`class_module`**: The Python class and module of the component
- **`params`**: The settings that shape what it does (e.g., `temperature`, `model_name`)
- **`children`**: The identifiers of the components it uses (e.g., a scorer's `prompt_target`)
- **`hash`**: SHA256 hash of the class, params, and children

The same configuration always gives the same hash, and a changed setting gives a different one.

Target identifiers leave out credential headers, whether set in an `HTTPTarget` request, passed as `headers`, or passed through `extra_body_parameters` (for example an `Authorization` or `X-Auth-Token` entry in `extra_headers`). A header is treated as a credential when its name is a well-known credential header or contains a credential term such as `key`, `token`, `secret`, or `auth` as a word, at the end of one, or in a common compound such as `accessTokenValue`. Two targets that differ only in such headers, including non-secret ones such as `X-Max-Tokens`, share a hash.

Earlier versions included some of these headers, so after upgrading, a target that uses them gets a new hash. Resuming, replaying, or rebinding existing runs or targets that use it won't match, so register such targets again. Identifiers stored before the upgrade may still contain credentials passed through `extra_body_parameters` or `LiteLLMDecisionTarget` `headers`, so rotate them. `HTTPTarget` identifiers record request headers only as part of a hash, so they never contained these values.

Every `HTTPTarget` and `HTTPXAPITarget` also gets a new hash after upgrading, because their identifiers now record how they handle error statuses, so register those targets again too. Their evaluation hash changes for the same reason: an earlier result can be an error page that was scored as an answer, so PyRIT doesn't reuse earlier results for these targets, or scorer metrics where one is the judge.

### Composite Identifiers

For atomic attacks, `AtomicAttackIdentifier.build` composes a tree of identifiers:

- **`attack_technique`** — the attack strategy and its children (target, converters, scorer, technique seeds)
- **`seed_identifiers`** — all seeds from the seed group, for traceability

### Evaluation Identifiers

Two components can have different identifiers and still behave the same, such as one model deployed at two endpoints. An [`EvaluationIdentifier`](../../../pyrit/models/identifiers/evaluation_identifier.py) counts them as one. It computes a second hash, the **evaluation hash** (`eval_hash`), which leaves out what doesn't matter when PyRIT compares or reuses results:

| Component | What its evaluation hash leaves out | What uses it |
|---|---|---|
| Target | Its endpoint and deployment name | Reusing results in the adversarial benchmark. [Attack analytics](../analytics/0_attack_results.md) keeps its own fixed rule, so saved charts don't change when this one does. That rule also keeps targets without a model name, such as HTTP targets, apart by endpoint |
| Scorer | The endpoint and deployment name of the model that judges | [Scorer metrics](../scoring/4_scorer_metrics.ipynb) |
| Technique | The objectives, the objective scorer, and everything about the objective target except its `temperature` and `reasoning_effort` | Success rates by technique (across every target), and [adaptive scenarios](../scenarios/3_adaptive_scenarios.ipynb) |
| Scenario | The endpoints and deployment names of its target and scorer | [Comparing reruns](../analytics/0_attack_results.md#compare-reruns-of-the-same-scenario). [Resuming a run](../scenarios/2_custom_scenario_parameters.ipynb#resume-validation) also needs the exact identifiers to match |

If a deployment has its own name, set the target's `underlying_model` to the model it runs. Otherwise PyRIT uses the deployment name, and the target doesn't match others that run the same model.

Each field of a typed identifier, such as `TargetIdentifier`, declares whether the evaluation hash counts it, with a marker in its [`typing.Annotated`](https://docs.python.org/3/library/typing.html#typing.Annotated) type:

- `Evaluate.Include()` — count the field (the default for an unmarked field). On a param, `fallback="model_name"` uses another param's value when this one is empty. On a child, `only_params={...}` counts only those params, not the child's class.
- `Evaluate.Exclude()` — leave out the field, such as a target's `endpoint`. Excluding a param also leaves out params without a declared field, unless the type sets `eval_keeps_undeclared_params = True`, as `ScorerIdentifier` does to keep a scorer's prompts.
- `Evaluate.Unwrap()` — look through a wrapper to the component inside. `RoundRobinTarget` gets the same evaluation hash as its inner target.

Markers never change the identifier's own `hash`.

### Adding a Setting

First decide where the setting belongs:

| What the setting does | Identifier | Evaluation hash |
|---|---|---|
| Changes what the component does, such as its model, a prompt, a temperature, or a turn limit | Yes | Yes |
| Says only where the model or application is deployed, such as an endpoint | Yes | No |
| Changes only how calls are made, such as a rate limit, a timeout, or retries of a failed call | No | No |
| Is a credential | Never | Never |

Then record it:

1. **Pass it to `_create_identifier`** in the component's `_build_identifier`. For a component it uses, pass that component's identifier.
2. **Leave a new setting out while it has its default,** if that default keeps the old behavior, so stored results still match. In an attack, `_non_default_params` does this. If the default changes later, record the setting every time, because the component now does something else.
3. **Check what the evaluation hash counts.** On a target, it counts only the fields that `TargetIdentifier` declares, so add a field for a setting that changes what the target does. This list is picked by hand on purpose: missing a setting is better than equal targets that stop matching. On other components, it counts every setting you record. To leave one out, add a field marked `Evaluate.Exclude()` to the component's identifier type, and set `eval_keeps_undeclared_params = True` there, or settings without a field stop counting too. A new field also needs a database column and a migration.
4. **Test both hashes.** Changing the setting changes the identifier's hash, and changes the evaluation hash only if it should.

When a component's fixed rules change, rather than a setting, record a version, as `SystemPromptExtractionScorer` does with `excerpt_rule_version`. Then old scores and metrics don't count as the new rule's. On a target, also declare the version as a field, as `error_status_version` is, so the evaluation hash counts it.

A target's identifiers leave out its [`TargetConfiguration`](../targets/6_1_target_capabilities.ipynb): what it supports, and how PyRIT adapts messages to it. Adapting isn't the target's job, so it doesn't change which target ran.

For now, PyRIT doesn't follow these rules in two places:

- **A target's identifier records some limits on calls,** such as `max_requests_per_minute`.
- **A target's evaluation hash ignores some settings that can matter,** such as `extra_body_parameters`. It counts only the model, `temperature`, `top_p`, `reasoning_effort`, and an HTTP target's request and error-status version.
