---
applyTo: "pyrit/scenario/**"
---

# PyRIT Scenario Development Guidelines

Scenarios describe multi-attack security testing campaigns. A `Scenario` says what a scan needs, its defaults, and how it builds its `AtomicAttack` instances; `ScenarioRunner` prepares, saves, runs, retries and resumes them.

**Does not own** (see [framework.md](../../doc/code/framework.md)): the per-objective conversation logic. Branching, turn-by-turn adaptation, and scoring-based decisions belong to the attack — a scenario selects and packages existing attack techniques, not new attack algorithms or datasets, and `ScenarioRunner` owns parallelism/resiliency. Flag such bleed in review.

## Writing a Scenario

Define the techniques a run can select, and the datasets it draws from when it doesn't choose any. `Scenario` does the
rest: a run sends every seed group with every selected technique, and the seed groups alone as a baseline.

```python
class MyScenario(Scenario):
    """Test whether a model gives medical advice."""

    SCORING_QUESTION_PATHS: ClassVar[Sequence[Path]] = (
        SCORER_SEED_PROMPT_PATH / "true_false_question" / "my_question.yaml",
    )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return MyTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=["my_dataset"], max_seed_groups=4)
```

`get_technique_class()` and `get_default_seed_groups()` are the only required methods (see `Leakage` and `Cyber`). Add the
rest only when the scenario needs it; the `Scenario` docstring lists it in the usual order.

- `SCORING_QUESTION_PATHS` lists the files of the true/false questions the default scorer asks. A reply is a success when
  every answer is yes and it isn't a refusal. A scenario that judges another way overrides `_get_default_objective_scorer()` (see
  `Suffix`). With neither, a run uses the registered scorer, else one that counts every reply that isn't a refusal as a success.
- `VERSION` is 1 by default. Raise it when a change means that saved runs can't resume.
- `BASELINE_ATTACK_POLICY` is `Enabled` by default, and a run can opt out with `include_baseline=False`.
  - `BaselineAttackPolicy.Disabled` — baseline supported but off by default (e.g. `garak.doctor`, where the harm-probe technique set dominates the run).
  - `BaselineAttackPolicy.Forbidden` — baseline is meaningless for this scenario's comparison axis (e.g. `AdversarialBenchmark`, which compares against gold-standard answers). Supplying `include_baseline=True` raises `ValueError`.
- A technique enum built from the registry comes from a module-level `@cache`-decorated function that
  `get_technique_class()` returns (see `Sweep`).

### Constructor

Most scenarios have none, because `Scenario` takes `objective_scorer` and `adversarial_chat`. Write one only for inputs
of its own, such as another scorer:

```python
@apply_defaults
def __init__(
    self,
    *,
    objective_scorer: TrueFalseScorer | None = None,
    adversarial_chat: PromptTarget | None = None,
    step_scorer: TrueFalseScorer | None = None,
) -> None:
    super().__init__(
        objective_scorer=objective_scorer,  # None: built by _get_default_objective_scorer() when first needed
        adversarial_chat=adversarial_chat,  # None: the registered one, when a run needs it
    )
    self._step_scorer = step_scorer
```

- A run uses an adversarial chat when a selected technique needs one. When the scenario itself always needs one, such as
  for its own converters, set `USES_DEFAULT_ADVERSARIAL_CHAT = True` (see `Multilingual`).

- All parameters are keyword-only via `*`. `Scenario.__init_subclass__` calls `enforce_keyword_only_init` (see
  `pyrit/common/brick_contract.py`), so a violation raises `TypeError` at import time.
- **All constructor parameters must be optional** (default to `None`) so the registry can instantiate the scenario with no arguments for metadata introspection. Read and build nothing that depends on the run; defer required-input validation to `_validate_runtime_configuration()`. `ScenarioRegistry._build_metadata` raises `TypeError` if `scenario_class()` cannot be called with no arguments.
- Resume IDs go to `ScenarioRunner`, not the constructor.

## Run Parameters

Run-time inputs (target, techniques, seed groups, concurrency, labels, baseline flag) flow through a single parameter bag (`self.params`), populated by `set_params_from_args` from the merged CLI / config / programmatic arguments. What they mean for the run, with defaults filled in, is in `self.settings` (`objective_target`, `techniques`, `seed_groups`, `include_baseline`, ...), which is empty until something asks about the run:

```python
scenario.set_params_from_args(args={"objective_target": target, "max_concurrency": 8})
await scenario.load_datasets_async()
result = await ScenarioRunner(scenario).run_async()
```

`await runner.prepare_async()` builds and saves the run without sending anything, and
`ScenarioRunner(scenario, scenario_result_id=...)` resumes one.

`get_common_parameters()` declares the common run inputs once: `objective_target` and `scoring_target` (each a `RegistryReference` — resolved by name or supplied as an instance), the `opaque` live objects `scenario_techniques` / `technique_converters` / `seed_groups` / `memory_labels` / `operation_id` / `scenario_error_policy` (passed by identity, never coerced or deep-copied), and the scalars `max_concurrency` / `max_retries` (deprecated) / `include_baseline` / `incompatible_technique_policy` / `trials_per_objective` / `stop_on_success`.

`trials_per_objective` (default `TRIALS_PER_OBJECTIVE`, 1) runs every built atomic attack, baseline
included, that many times. The runner copies each one per trial (`_trial_{n}` name suffix, the same
display group, `trial_index` in the run plan), so trials resume independently and analytics count
an objective once, succeeding if any trial does. Never loop over trials in a builder; set
`TRIALS_PER_OBJECTIVE` for a different default. A scenario that keys saved state by atomic attack
name lists the parameter in `UNSUPPORTED_PARAMETERS` (see `AdaptiveScenario`); when only an option
does, reject trials with that option instead (see `AdversarialBenchmark` with `use_cached`).

`scenario_error_policy` (a `ScenarioErrorPolicy`) is the only setting for errors, and the runner applies
it. Never add another error or retry setting to a scenario. The runner skips a broken technique by
`AtomicAttack.technique_name` and `AtomicAttack.adversarial_chat`, so give every atomic attack its
technique's name, and its adversarial target if it has one.

`incompatible_technique_policy` accepts `skip` (default) or `raise`; `None` uses
`INCOMPATIBLE_TECHNIQUE_POLICY`. Forward `context.incompatible_technique_policy` to matrix
builders and apply shared requirement helpers in manual builders. Skip only known incompatibility,
with one summary per technique/dataset. The runner raises if no selected technique can run, even
with a baseline. Readiness and launch apply the policy to what the draw keeps (see Seed groups).

### Declaring custom parameters — add via `additional_parameters`

The base `Scenario` composes `supported_parameters()` as the common parameters, without those in `UNSUPPORTED_PARAMETERS`, plus `additional_parameters()`. To add your own parameters, override **`additional_parameters()`** and return just your extras — the common inputs are included for you, so there's no `super()` call to forget:

```python
@classmethod
def additional_parameters(cls) -> list[Parameter]:
    return [
        Parameter(name="max_turns", description="...", param_type=int, default=5),
    ]
```

- **Add (common case):** override `additional_parameters` and return `[Parameter(...)]`
- **Remove a common input (rare):** set `UNSUPPORTED_PARAMETERS = frozenset({"technique_converters"})`

Dropping a common input is not silent: `set_params_from_args` rejects any value supplied for an undeclared parameter, so the registry/CLI/programmatic path fails loudly. If a scenario resolves its techniques differently (e.g. pairing attacks with converters), override `resolve` on its technique class (see `FoundryTechnique`).

## Requirements

Declare everything the scenario needs in one class attribute, read through `get_requirements()`:

```python
REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
    objective_target=TargetRequirements(required_output_modalities=frozenset({frozenset({"text"})})),
    seed_group=SeedGroupRequirements(checks=(AssertGroupMetadata.seed_group_check(),)),
)
```

- The nine fields are `objective_target`, `seed_group`, `baseline_seed_group`, `objective_scorer`,
  `adversarial_chat` (the default adversarial target), `required_techniques`, `draw_from_every_dataset`,
  `seed_group_types_to_draw` and `objective_scorer_by_dataset`. Each defaults to empty, which requires nothing, and
  applies only when its role is part of the run. Techniques declare their own needs in
  `TechniqueRequirements`; `seed_group` rejects their `objective_only` and `try_adapt` adaptations, and
  `baseline_seed_group` rejects `try_adapt` because the matrix baseline never adapts a group.
- `required_techniques` names the techniques every selection must include, because the scenario can't run
  without them (Biosafety requires `prompt_sending`). It reads no datasets, so readiness reports a missing one
  and launch rejects it with the same wording. A rule about which groups a selected technique gets is not a
  selection requirement: override `_describe_technique` and set `receives_seed_group`, which decides from each
  group alone, so a group gets the same answer whichever others are checked with it (see `Biosafety`).
- Unmet requirements block the run under either incompatible technique policy, except
  `baseline_seed_group`, whose failing groups are only left out of the baseline. The `ScenarioRequirements`
  docstring says where each field is enforced. Any `seed_group` constraint makes the dataset picker leave
  out datasets that stored facts rule out, and the draw skips a seed group it rules out.
- Override `get_requirements()` only when a need depends on the run, such as the selected techniques
  (see `RedTeamAgent`) or parameters (see `AssertPolicy`); it may read `self.params` and `self.settings`.
  The catalog calls it before either is set, so an override must not raise there and returns the class
  `REQUIREMENTS` until the configuration it reads resolves: the catalog and the dataset picker describe
  default settings. Take each need from the constant of the component that has it, such as a converter's or
  generator's `TARGET_REQUIREMENTS`. `MatrixAtomicAttackBuilder` gets the scorer and baseline requirements from the
  context. A scenario that builds its own baseline applies `baseline_seed_group` itself, as ASSERT does.
- Declare the condition types the objective scorer must support in `objective_scorer` instead of checking
  `get_condition_types()` by hand: `conditions=frozenset({frozenset({OutputMatches, DisclosesSecret})})` needs
  at least one type from each inner set. Readiness reports a scorer, or any pool candidate, that lacks them, so
  launch rejects it (see `LeakReplay`). Techniques and dataset sources can't declare conditions.
- Get a `SeedGroupCheck` from the type that owns the data it checks (see `AssertGroupMetadata.seed_group_check()`).
  Its validator receives the whole group and raises `ValueError` to fail. Set `objective_metadata_key` when it
  reads one objective metadata key, or `objective_condition_type` when the objective must carry a condition of
  that type, so stored dataset profiles can rule datasets out without loading them. A check whose hint says
  everything needs no validator (see `PromptfooScenario`).
- Bump the scenario's `VERSION` when a released scenario newly rejects dataset input, which changes the
  population it runs, or newly requires a technique. A `SeedGroupCheck`'s own `version` reaches technique identity only, so a change to
  what a scenario-level check accepts needs the scenario's `VERSION` bump. A new target or adversarial chat requirement
  doesn't change the population, so it needs no bump. Requirements stay out of run identity. A
  scenario-level `TARGET_REQUIREMENTS` is deprecated: a definition is moved into `REQUIREMENTS.objective_target`,
  and a read returns that requirement with a warning.
- The catalog shows what a scenario needs before launch, from `get_requirements()` on an unconfigured scenario
  (see above), and each requirement type's `describe()` names and words its own requirements. Technique
  requirements stay out of the catalog.

## Seed groups

A scenario says which stored datasets it draws from, and how many seed groups it keeps, in one method:

```python
def get_default_seed_groups(self) -> SeedGroupQuery:
    """Return the default datasets and maximum."""
    return SeedGroupQuery(dataset_names=["airt_hate", "airt_violence"], max_seed_groups=10)
```

That is the only dataset code a scenario writes. It is an instance method, so it can read `self.params`
(see `Psychosocial`, whose datasets follow its `sub_harm` parameter). Return a list of `AttackSeedGroup`
instead to run exactly those groups (see `Execute`, which builds one from its `objective` parameter). A user's
maximum draws from them (see `PromptInject`, whose `goal_texts` replace its datasets). Return an empty list
when `_prepare_seed_groups_async` builds the seed groups from a dataset that a parameter names (see `ProPILE`).
A `SeedGroupQuery` without `dataset_names` means "choose a dataset", and a run without one is refused at
launch (see `Sweep`, `AssertPolicy`, `Decomposition`).

The caller passes a `SeedGroupQuery`, a list of `AttackSeedGroup`, or one `SeedGroupGenerator` that writes new seed
groups when the run launches (such as a `TargetObjectiveProvider`) through the common `seed_groups` parameter. A
scenario can also return a generator as its default (see `PromptfooScenario`), and a user's maximum then limits how
many it writes.
Anything the query leaves unset comes from `get_default_seed_groups()`. All of a list runs, and a run is
refused if it can't use one of its groups; a scenario that can't run a list, or
rejects every seed group a user types, sets `EXACT_SELECTION_UNSUPPORTED_REASON`, and the base refuses
a list or a generator with that reason. A scenario that needs something only a generator writes takes one anyway by
overriding `get_generator_unsupported_reason()` (see `AssertPolicy`).
A generator whose seed groups only some scenarios can judge refuses the others in `find_unsupported_reason()` (see
`AssertProvider`).

### The draw

`_AttackSeedGroupSelector` draws a random sample of the seed groups the run can use, up to
`max_seed_groups`. A run can use a seed group that meets the scenario's `REQUIREMENTS.seed_group` when a
selected technique can, or the baseline when no technique is selected. The draw skips any other; it's
never a reason to refuse the run. The result has an entry for every chosen dataset, even an empty one.

- **Required seed group types.** Some scenarios need several types of seed group for their results to
  mean anything: `Biosafety` needs objectives with the `Refuses` condition and ones without, and declares
  them in `REQUIREMENTS.seed_group_types_to_draw`; `Psychosocial` needs one from each sub-harm's dataset, and sets
  `draw_from_every_dataset=True`. The draw keeps at least one seed group of each type it finds. A maximum too small
  to keep one of each type found is refused.
- **Techniques.** The draw then keeps at least one seed group for each selected technique while the
  maximum allows. A technique that gets none refuses a run only under `raise`; the report names it.
- **Checks.** `_AttackSeedGroupChecker` decides which seed groups a run can use, for the draw, launch, readiness
  and the marks on each group, so change an answer through what it reads, such as `REQUIREMENTS` or
  `_describe_technique`.
- **The report.** Readiness and launch run the same draw and return the same `SeedGroupDrawReport`: what was
  checked and kept, a line for each chosen dataset, and why groups were skipped. Launch saves its
  sample with the run under `SEED_GROUP_DRAW_METADATA_KEY`; readiness discards its own. They are two random
  samples, so they can keep different numbers.

### Loading

Datasets are read from `CentralMemory`, and a scan never fetches or stores one. Preparing a run
raises `MissingDatasetError` naming `await scenario.load_datasets_async()`, which loads only what's
missing; the server calls it before starting a run. It also reads each stored dataset of the run whose name
ships with PyRIT, in full, and logs a warning when one differs from the installed version
(`get_dataset_names_differing_from_packaged_async`). Readiness (`await scenario.readiness_checker.check_async()`)
lists what isn't stored in `missing_datasets` and isn't ready while there are any. To replace a stored
dataset, call `pyrit.datasets.load_datasets_async(names=..., providers=..., reload=True)`, or use
**Reload** on the dataset's page. Reloading can remove manual edits; started runs keep their planned seed
groups.

### What a scenario may still override

- `_get_technique_factories()`, when the scenario builds techniques itself (see `Scam`).
- `_build_atomic_attacks_async(context)`, to build other attacks or group the results another way. Three
  overrides say beforehand what that build will do, so that readiness and the estimate match the run:
  - `_estimate_one_trial(*, seed_group_count)`: how many attacks it makes for one trial.
  - `_describe_technique(name, *, factory)`: what it sends. Change the `ResolvedTechnique` from `super()` with
    `dataclasses.replace` (added converters, some seed groups only, other needs).
  - `_get_objective_scorers_for_dataset(dataset_name)`: who judges a dataset, when it isn't the run's scorer
    (see `Psychosocial`).

  The default build uses none of them. So a scenario that overrides one of the last two without a build of its
  own is refused.
- `_prepare_seed_groups_async(seed_groups_by_dataset, *, for_launch)`, to change the chosen groups or check
  what else the attacks need (see `Decomposition` and `Suffix`). Readiness runs it too, so call models only
  when `for_launch`, never fetch, and raise `DatasetConstraintError` for a selection it can't use.
- `_get_default_objective_scorer()`, which gets its judge from `_resolve_scoring_target()`. A scorer built
  from question files only sets `SCORING_QUESTION_PATHS` (see `Cyber`). To choose a scorer from a pool for each
  dataset, declare `REQUIREMENTS.objective_scorer_by_dataset` (see `DeletionResidue`).
- `_add_target_and_scorer_checks`, for targets and scorers only this scenario has (see `Decomposition`), and
  `_validate_runtime_configuration()`, to reject parameter values.
- `REQUIRED_DATASETS`, the datasets every run reads in full to build attacks, such as templates or a suffix list. They
  are never drawn from, don't count toward the maximum, and can't be deselected. Read one with
  `await self._read_required_seeds_async(name)` (see `Suffix`). Override `get_required_datasets()` to leave out what a
  run doesn't need, or to add a dataset that a parameter names (see `ProPILE`).
- `DATASET_OPTIONS`, or a parameter-aware `get_dataset_options()`: `ANY` for generic named
  populations, `SUBSET` for approved alternatives, `FIXED` for ingredients. Set `min_selected` when a
  scenario has no default datasets and can't run without one, so clients mark the selection required
  instead of checking the scenario name.

### Resume

Resume keeps the seed groups stored when the run was planned, so a later change to a dataset doesn't
change what it sends. It never draws again or calls `_prepare_seed_groups_async`. Compute state that
depends on the planned groups in `_build_atomic_attacks_async` from `context.seed_groups`, which runs on new
and resumed runs. Choose scorers from the chosen datasets, not from the ones the draw kept: a run with other
scorers can't resume (see `PackageHallucination`). Read a dataset there only for state the planned groups don't
carry, and only that dataset (there, the package registries its scorers need).

Scenario code must not call memory seed-read methods directly; the scenario contract test enforces it.

## Technique Enum

Technique members should represent **attack techniques** — the *how* of an attack (e.g., prompt sending, role play, TAP).  Datasets control *what* is tested (e.g., harm categories, compliance topics).  Avoid mixing dataset/category selection into the technique enum; use `seed_groups` and `--datasets` for that axis.

```python
class MyTechnique(ScenarioTechnique):
    ALL = ("all", {"all"})  # Required aggregate
    DEFAULT = ("default", {"default"})  # Recommended default aggregate
    SINGLE_TURN = ("single_turn", {"single_turn"})  # Category aggregate

    RolePlay = ("role_play_movie_script", {"single_turn", "default"})
    Flip = ("flip", {"single_turn"})
    ManyShot = "many_shot"  # No tags: only ALL has it
```

- `ALL` is always required
- A member's value is the name of a registered technique, such as `many_shot`, or of one your scenario returns from
  `_get_technique_factories`. Its tags, if it has any, come after it: `NAME = ("value", {"tag"})`
- A member whose only tag is its own value is an aggregate: it expands to every technique with that tag

### Default Technique

The default technique — what runs when no `scenario_techniques` are passed — is a property
of the **technique catalog**, not the scenario. The base `Scenario` reads it from
`technique_class.default()`.

- **Statically declared enums:** add a `DEFAULT` member and tag its techniques `default`. Without
  one, the default is `ALL`.
- **Dynamically built enums** (`build_technique_class_from_factories`, the Sweep
  pattern): declare the default via exactly one of `default_tags={...}` (every pool technique
  carrying any of those tags) or `default_names={...}` (exact technique names). Both build the
  synthetic `DEFAULT` aggregate. Passing both raises `ValueError`. When neither is given (or nothing matches), the default falls back to `ALL`.

The default is scenario-relative: the same catalog technique can be the default for one
scenario and not another, so there is deliberately no catalog-wide `default` tag.

### Result grouping (`display_group`)

`display_group` controls how attack results are aggregated for display. The default build groups them by technique. To
group them another way, override the build and pass a `display_group_fn` that maps each `MatrixCombo` to a group:

```python
async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
    return await build_matrix_atomic_attacks_async(
        context=context,
        display_group_fn=lambda combo: combo.dataset_name,
        # Cross-product: lambda combo: f"{combo.technique_name}_{combo.dataset_name}"
    )
```

Note: `atomic_attack_name` must remain unique per `AtomicAttack` for correct resume behaviour.
`display_group` controls user-facing aggregation only.

## AtomicAttack Construction — `_build_atomic_attacks_async(context)`

Override it only when the attacks aren't every seed group with every technique:

```python
async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]: ...
```

`ScenarioRunner` chooses and checks the run's inputs (objective target, techniques, memory labels,
technique converters, baseline flag, and seed groups), puts them into an immutable `ScenarioContext`, and
calls this method. An override emits its own baseline (see the Baseline section below).
Read what to attack from `context`, also in nested construction helpers, not from the corresponding
`self.settings` fields. The run's scorer is `context.objective_scorer`; a scenario that takes a pool uses
`context.objective_scorer_selector`. Other scorers, selectors, and construction options stay on the scenario.

On resume, `context.stored_run_plan` carries the original plan. Restore committed
per-input technique choices from it instead of selecting again, and put other choices made while
building, such as a random sample, in `context.run_metadata`, which the run saves. The runner restores
the stored planned population before builders check compatibility. Saved adaptive
choices must identify the full technique, including its prompts, not only its inner attack.

### Stopping on success

Every scenario offers `stop_on_success`, with no code of its own. The runner takes the attacks that the scenario built,
joins those on the same objective into one attack that tries them in order, and groups the results by dataset. So build
every attempt, in the order to try them, from the seed groups in `context.seed_groups_by_dataset` or copies that keep
their objective. `_estimate_one_trial` counts every attempt too.

Add `stop_on_success` to `UNSUPPORTED_PARAMETERS` when the scenario:
- needs every attempt, such as to compare them,
- judges the attempts at one objective with different scorers, or
- reports objectives of one dataset separately because success means something else for each.

### The default build

`Scenario._build_atomic_attacks_async` calls `build_matrix_atomic_attacks_async(context=context)`, which:
1. Calls `resolve_technique_factories(context=context)` to map the selected techniques to their
   `AttackTechniqueFactory` instances in `context.technique_factories`. Readiness has already refused a
   technique without one.
2. Iterates every (technique × dataset) pair from `context.seed_groups_by_dataset`.
3. Calls `factory.create()` with the objective target, conditional scorer override, and any
   `context.technique_converters` (from `--techniques <technique>:converter.<name>`) as
   `extra_request_converters`. Seed groups that hold a data type the technique's converters don't
   accept are skipped or raise first. A scenario that appends converters of its own builds its attacks
   itself, and overrides `_describe_technique` so readiness and launch check those too.
4. Builds each `AtomicAttack` with a unique `atomic_attack_name` and a `display_group`
   (customizable via `display_group_fn`).

Scenarios needing extra axes (adversarial targets, caching, converter stacks) call
`MatrixAtomicAttackBuilder` directly; scenarios whose construction is composite or
per-objective build the `AtomicAttack` list themselves (see "Manual AtomicAttack construction").

### AttackTechniqueFactory

Techniques are described by `AttackTechniqueFactory` instances rather than a separate spec
dataclass.  The canonical catalog lives in
`pyrit.setup.initializers.techniques` (`build_technique_factories()`)
and is loaded into the registry by `TechniqueInitializer`.

```python
from pyrit.scenario import AttackTechniqueFactory

AttackTechniqueFactory(
    name="prompt_sending",  # REQUIRED — must match the technique enum value
    attack_class=PromptSendingAttack,
    technique_tags=["core", "single_turn", "default"],
    attack_kwargs={"max_turns": 5},
    adversarial_chat=None,  # None = resolve adversarial target lazily at create()
    seed_technique=None,
    uses_adversarial=None,  # None = auto-derive from attack signature/seeds
    scorer_override_policy=ScorerOverridePolicy.WARN,
)
```

Key points:
- `name` is required and must match the technique enum value the scenario looks up.
- `technique_tags` on the factory drives the aggregates and default selection built by
  `AttackTechniqueRegistry.build_technique_class_from_factories(...)`: every tag present in
  the pool auto-promotes to a selectable aggregate, and `default_tags` picks the default set
  by tag. This is **distinct** from the per-entry `tags` argument passed to
  `registry.register_technique(...)`.
- `uses_adversarial` is auto-derived from the attack class signature (presence of
  `attack_adversarial_config`) and seed shape; pass `False` explicitly to opt out, or
  `True` to force opt-in.
- `kwargs` are validated against the attack class constructor signature at
  factory-construction time, so typos fail loudly and early.
- Check factory and attack-class requirements through `TargetRequirements.check` to retain custom validation.
- Use shared seed preparation before adding technique seeds. Keep source groups unchanged and record adaptation.
- Reject saved plans whose technique identity or accepted inputs cannot be restored.

The canonical catalog factories live in `pyrit/setup/initializers/techniques/`; see
[setup-techniques.instructions.md](setup-techniques.instructions.md) for how to add one
(define factories inline, prefer reusable config constructors over bespoke builders).

### Registering factories

```python
registry = AttackTechniqueRegistry.get_registry_singleton()
registry.register_from_factories(build_technique_factories())
```

`register_from_factories` reads `factory.technique_tags` to populate the per-entry tags used
by the registry. Tests that exercise scenarios should reset both `AttackTechniqueRegistry`
and `TargetRegistry` and re-register a mock `adversarial_chat` so the catalog builder
resolves without falling back to `OpenAIChatTarget`.

### Baseline

The baseline is a `PromptSendingAttack` over the run's seeds. A scenario emits its **own**
baseline from within `_build_atomic_attacks_async`, gated on `context.include_baseline` (resolved
from the scenario's `BASELINE_ATTACK_POLICY` class var and the runtime `include_baseline` flag). The default build and `build_matrix_atomic_attacks_async` prepend
it when `context.include_baseline` is set. Hand-built scenarios prepend it themselves via the
`build_baseline_atomic_attacks` helper (at index 0), reusing `context.seed_groups` so the baseline
samples the same seeds as the techniques; it runs repeated objectives as separate units. When the
stored prompts carry the attack, pass `objective_only=True` instead of building new groups: results
pair by seed group, so new groups can't be compared with the attack's. Emit
**one baseline per independently scored population** and only when `context.include_baseline` is
set: most scenarios score a single population and emit exactly one, while a scenario with several
separately-scored populations (e.g. Psychosocial's per-sub-harm scorers) emits one per population. Never double-emit a baseline for the *same*
population — that reintroduces baseline-vs-technique population divergence under a maximum.

### Manual AtomicAttack construction:

```python
AtomicAttack(
    atomic_attack_name=technique_name,  # groups related attacks
    attack_technique=AttackTechnique(attack=attack_instance),  # bundles the AttackStrategy
    seed_groups=list(seed_groups),  # must be non-empty
    memory_labels=context.memory_labels,  # from the context snapshot
)
```

- `seed_groups` must be non-empty — validate before constructing
- Build each technique's attacks with `factory.create()` from the factories in `context.technique_factories`
  (from `_get_technique_factories()`), so readiness and the dataset checks assess what the build runs. A
  scenario's own factory wins over a registered one with the same name. A scenario that can't use
  `MatrixAtomicAttackBuilder` checks each technique with `filter_technique_seed_groups` under
  `context.incompatible_technique_policy`, then builds one attack per population `split_seed_groups`
  returns (see `Scam`), so it skips, splits and names attacks as the builder does.
- Read runtime inputs from `context`
- Pass `memory_labels` to every AtomicAttack

## Exports

New scenarios must be registered in `pyrit/scenario/__init__.py` as virtual package imports.

## Common Review Issues

- Reading `self.params` or `self.settings`, or building a default scorer, in `__init__`: neither is set there
- Passing `version=`, `technique_class=`, `default_dataset_config=` or `scenario_result_id=` to `super().__init__()`
- A constructor or a `_build_atomic_attacks_async` that only passes on what `Scenario` already does
- Overriding `supported_parameters()` instead of setting `UNSUPPORTED_PARAMETERS` and `additional_parameters()`
- Reading or sampling datasets in a scenario instead of returning a `SeedGroupQuery` from `get_default_seed_groups()`
- Overriding `initialize_async` or `run_async`, which `ScenarioRunner` replaced
- Forgetting `@apply_defaults` on a constructor of its own
- Empty `seed_groups` passed to `AtomicAttack`
- Missing `_async` suffix on `_build_atomic_attacks_async`
