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

An operator's message records the agent target, optional page reference, and optional proposal reference in `prompt_metadata.pyrit_copyrit_message`. An assistant error message records a stopped, failed, or interrupted turn in `prompt_metadata.pyrit_copyrit_turn_end`. `CoPyRITAgentMessageContext` and `CoPyRITAgentTurnEnd` read missing or unrecognized values as unset.

Memory saves a proposed change in `AgentCallEntries` in the same transaction as its tool round. The tool result references the call by ID. The call holds the validated arguments, status, and outcome. Only the conversation owner can approve or dismiss it.

The database admits one turn or approval at a time for a conversation, through a short lease that the worker running it renews. A confirmed refusal allows another attempt. An unknown outcome does not. Replacing a proposal requires its exact ID and leaves the earlier call in history.

(componentidentifiers)=
## ComponentIdentifiers

[`ComponentIdentifier`](../../../pyrit/models/identifiers/component_identifier.py) is an immutable snapshot of a component's behavioral configuration. A single type is used for all components — targets, scorers, converters, and attacks — enabling uniform storage and composition.

**Key Fields:**

- **`class_name`** / **`class_module`**: The Python class and module of the component
- **`params`**: Behavioral parameters (e.g., `temperature`, `model_name`)
- **`children`**: Named child identifiers for composition (e.g., a scorer's `prompt_target`)
- **`hash`**: Content-addressed SHA256 hash computed from class, params, and children

Identifiers are content-addressed: the same configuration always produces the same hash, and any change to params or children produces a different one. This is used throughout PyRIT to track which exact configuration produced a given result.

Target identifiers never record credentials, including credentials passed through `extra_body_parameters` (for example an `Authorization` entry in `extra_headers`). Earlier versions recorded those, so after upgrading, a target that passes credentials this way gets a new hash. Resuming, replaying, or rebinding existing runs or targets that use it won't match, so register such targets again. Identifiers stored before the upgrade may still contain those credentials, so rotate them.

### Composite Identifiers

For atomic attacks, `AtomicAttackIdentifier.build` composes a tree of identifiers:

- **`attack_technique`** — the attack strategy and its children (target, converters, scorer, technique seeds)
- **`seed_identifiers`** — all seeds from the seed group, for traceability

### Eval Hashing

[`EvaluationIdentifier`](../../../pyrit/models/identifiers/evaluation_identifier.py) subclasses wrap a `ComponentIdentifier` and compute a separate **eval hash** that strips operational params (like endpoint URLs) so the same logical configuration on different deployments produces the same hash. This enables grouping equivalent runs for evaluation comparison.

What feeds the eval hash is declared **on the strongly-typed identifier fields themselves**, via `Evaluate.*` markers attached as [`typing.Annotated`](https://docs.python.org/3/library/typing.html#typing.Annotated) metadata. This keeps the identifier classes the single source of truth — you change what an eval hash includes by editing the field, not a separate rules table:

- `Evaluate.Include()` — keep this field in the eval hash (the default for an unmarked field). On a param, `fallback="model_name"` substitutes another param's value when this one is empty. On a child, `only_params={...}` restricts the child subtree to those params.
- `Evaluate.Exclude()` — drop the field (param or child) from the eval hash. Operational target params like `endpoint`, `model_name`, and `max_requests_per_minute` are excluded this way. Excluding a param also drops params without a declared field, unless the type sets `eval_keeps_undeclared_params = True`, as `ScorerIdentifier` does to keep a scorer's prompts.
- `Evaluate.Unwrap()` — mark a wrapper passthrough slot (e.g. `TargetIdentifier.targets`). A multi-target like `RoundRobinTarget` is "looked through" to its inner target, so it eval-hashes the same as the bare inner target.

For example, `TargetIdentifier` excludes `endpoint` but includes `temperature`, and the `ObjectiveTargetEvaluationIdentifier` / `ScorerEvaluationIdentifier` / `AtomicAttackEvaluationIdentifier` subclasses derive their engine rules from these markers (via `derive_eval_config`). Markers affect **only** the eval hash — the identity `hash` always keeps distinct components (e.g. a wrapper vs. its inner target) distinct.
