---
applyTo: "pyrit/scenario/**"
---

# PyRIT Scenario Development Guidelines

Scenarios orchestrate multi-attack security testing campaigns. Each scenario groups `AtomicAttack` instances and executes them sequentially against a target.

**Does not own** (see [framework.md](../../doc/code/framework.md)): the per-objective conversation logic. Branching, turn-by-turn adaptation, and scoring-based decisions belong to the attack — a scenario selects and packages existing attack techniques and owns parallelism/resiliency, not new attack algorithms or datasets. Flag such bleed in review.

## Base Class Contract

All scenarios inherit from `Scenario` (ABC) and must:

1. **Define `VERSION`** as a class constant (increment on breaking changes)
2. **Optionally declare `BASELINE_ATTACK_POLICY`** (defaults to `BaselineAttackPolicy.Enabled` — a baseline `PromptSendingAttack` is prepended and callers can opt out per run by setting `include_baseline=False` in the run params, see "Run Parameters" below):
   - `BaselineAttackPolicy.Disabled` — baseline supported but off by default (e.g. `garak.doctor`, where the harm-probe technique set dominates the run).
   - `BaselineAttackPolicy.Forbidden` — baseline is meaningless for this scenario's comparison axis (e.g. `AdversarialBenchmark`, which compares against gold-standard answers). Supplying `include_baseline=True` raises `ValueError`.
3. **Pass `technique_class` to `super().__init__()`, and override `get_default_seed_groups()`:**

```python
class MyScenario(Scenario):
    VERSION: int = 1
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Enabled

    @apply_defaults
    def __init__(self, *, objective_scorer=None, scenario_result_id=None) -> None:
        super().__init__(
            version=self.VERSION,
            technique_class=MyTechnique,
            objective_scorer=objective_scorer or self._get_default_objective_scorer(),
            scenario_result_id=scenario_result_id,
        )

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=["my_dataset"], max_seed_groups=4)
```

The default technique (what runs when the caller passes no `scenario_techniques`) is
**not** a constructor argument — it is owned by the technique catalog and read from
`technique_class.default()`. See "Default Technique" below.

For scenarios whose technique enum is built dynamically (Sweep pattern), build the
technique class in a module-level `@cache`-decorated function and pass the result through
the constructor — no classmethod indirection required.

4. **Implement `_build_atomic_attacks_async(self, *, context)`** — this is the single
   abstract extension point every scenario must define (see "AtomicAttack Construction" below).
   Matrix-shaped scenarios delegate to `build_matrix_atomic_attacks(context=...)` in one line.

## Constructor Pattern

```python
@apply_defaults
def __init__(
    self,
    *,
    adversarial_chat: PromptTarget | None = None,
    objective_scorer: TrueFalseScorer | None = None,
    scenario_result_id: str | None = None,
) -> None:
    # 1. Resolve defaults for optional params
    if not objective_scorer:
        objective_scorer = self._get_default_scorer()

    # 2. Store config objects for _build_atomic_attacks_async
    self._scorer_config = AttackScoringConfig(objective_scorer=objective_scorer)

    # 3. Call super().__init__ — required args: version, technique_class, objective_scorer
    super().__init__(
        version=self.VERSION,
        technique_class=MyTechnique,
        objective_scorer=objective_scorer,
    )
```

Requirements:
- `@apply_defaults` decorator on `__init__`
- All parameters keyword-only via `*` — **enforced at class-definition time** by
  `Scenario.__init_subclass__` calling `enforce_keyword_only_init` (see
  `pyrit/common/brick_contract.py`). Violators raise `TypeError` at
  import time.
- **All constructor parameters must be optional** (default to `None`) so the registry can instantiate the scenario with no arguments for metadata introspection. Defer required-input validation to `initialize_async()` or `_build_atomic_attacks_async()`. `ScenarioRegistry._build_metadata` raises `TypeError` if `scenario_class()` cannot be called with no arguments.
- `super().__init__()` called with `version`, `technique_class`, `objective_scorer` (the default technique is owned by the catalog, not passed here — see "Default Technique")
- complex objects like `adversarial_chat` or `objective_scorer` should be passed into the constructor.

## Run Parameters

Run-time inputs (target, techniques, seed groups, concurrency, labels, baseline flag) are **not** arguments to `initialize_async`. They flow through a single parameter bag (`self.params`), populated by `set_params_from_args` from the merged CLI / config / programmatic arguments. `initialize_async` takes no arguments and reads everything from the bag:

```python
scenario.set_params_from_args(args={"objective_target": target, "max_concurrency": 8})
await scenario.initialize_async()
```

The base `Scenario` declares the common run inputs once in `_common_scenario_parameters()`: `objective_target` (a `RegistryReference` — resolved by name or supplied as an instance), the `opaque` live objects `scenario_techniques` / `technique_converters` / `seed_groups` / `memory_labels` (passed by identity, never coerced or deep-copied), and the scalars `max_concurrency` / `max_retries` / `include_baseline` / `incompatible_technique_policy` / `trials_per_objective`.

`trials_per_objective` (default `TRIALS_PER_OBJECTIVE`, 1) runs every built atomic attack, baseline
included, that many times. The base copies each one per trial (`_trial_{n}` name suffix, the same
display group, `trial_index` in the run plan), so trials resume independently and analytics count
an objective once, succeeding if any trial does. Never loop over trials in a builder; set
`TRIALS_PER_OBJECTIVE` for a different default. A scenario that keys saved state by atomic attack
name removes the parameter (see `AdaptiveScenario`); when only an option does, reject trials with
that option instead (see `AdversarialBenchmark` with `use_cached`).

`incompatible_technique_policy` accepts `skip` (default) or `raise`; `None` uses
`INCOMPATIBLE_TECHNIQUE_POLICY`. Forward `context.incompatible_technique_policy` to matrix
builders and apply shared requirement helpers in manual builders. Skip only known incompatibility,
with one summary per technique/dataset. Raise if no selected technique can run, even with a baseline.
Readiness and launch apply the policy to what the draw keeps (see Seed groups).

### Declaring custom parameters — add via `additional_parameters`

The base `Scenario` composes `supported_parameters()` as `_common_scenario_parameters() + additional_parameters()`. To add your own parameters, override **`additional_parameters()`** and return just your extras — the common inputs are included for you, so there's no `super()` call to forget:

```python
@classmethod
def additional_parameters(cls) -> list[Parameter]:
    return [
        Parameter(name="max_turns", description="...", param_type=int, default=5),
    ]
```

- **Add (common case):** override `additional_parameters` and return `[Parameter(...)]`
- **Remove / replace a common input (rare):** override `supported_parameters` directly and compose against `super()`, e.g. `return [p for p in super().supported_parameters() if p.name != "seed_groups"]`

Dropping a common input is not silent: `set_params_from_args` rejects any value supplied for an undeclared parameter, so the registry/CLI/programmatic path fails loudly. If a scenario resolves its techniques differently (e.g. pairing attacks with converters), override the `_resolve_scenario_techniques` hook rather than `initialize_async` (see `RedTeamAgent`).

## Requirements

Declare everything the scenario needs in one class attribute, read through `get_requirements()`:

```python
REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
    objective_target=TargetRequirements(required_output_modalities=frozenset({frozenset({"text"})})),
    seed_group=SeedGroupRequirements(checks=(AssertGroupMetadata.seed_group_check(),)),
)
```

- The six fields are `objective_target`, `seed_group`, `baseline_seed_group`, `objective_scorer`,
  `adversarial_chat` (the default adversarial target) and `required_techniques`. Each defaults to empty,
  which requires nothing, and applies only when its role is part of the run. Techniques declare their own
  needs in `TechniqueRequirements`; `seed_group` rejects their `objective_only` and `try_adapt` adaptations, and
  `baseline_seed_group` rejects `try_adapt` because the matrix baseline never adapts a group.
- `required_techniques` names the techniques every selection must include, because the scenario can't run
  without them (Biosafety requires `prompt_sending`). It reads no datasets, so readiness reports a missing one
  and launch rejects it with the same wording. A rule about which groups a selected technique gets is not a
  selection requirement: return it from `_get_seed_group_filter`, which decides from each group alone, so a group
  gets the same answer whichever others are checked with it. A rule about the drawn sample as a whole goes in
  `_validate_whole_selection` (see `Biosafety` for both).
- Unmet requirements block the run under either incompatible technique policy, except
  `baseline_seed_group`, whose failing groups are only left out of the baseline. The `ScenarioRequirements`
  docstring says where each field is enforced. Any `seed_group` constraint makes the dataset picker leave
  out datasets that stored facts rule out, and the draw skips a seed group it rules out.
- Override `get_requirements()` only when a need depends on the run, such as the selected datasets
  (see `DeletionResidue`), techniques (see `RedTeamAgent`) or parameters (see `AssertPolicy`); it may read
  the resolved run configuration. The registry calls it on an instance it never configures, so an override
  must not raise there and returns the class `REQUIREMENTS` until the configuration it reads resolves: the
  catalog and the dataset picker describe default settings. Take each need from the constant of the component
  that has it, such as a converter's or generator's `TARGET_REQUIREMENTS`. Builders get the scorer and baseline
  requirements from the context: pass `context.objective_scorer_requirements` and
  `context.baseline_seed_group_requirements` to every `MatrixAtomicAttackBuilder`. Omitting either is
  deprecated and means no requirement. A scenario that builds its own baseline applies `baseline_seed_group`
  itself, as ASSERT does.
- Declare the condition types the objective scorer must support in `objective_scorer` instead of checking
  `get_condition_types()` by hand: `conditions=frozenset({frozenset({OutputMatches, DisclosesSecret})})` needs
  at least one type from each inner set. Readiness reports a scorer, or any pool candidate, that lacks them, so
  launch rejects it (see `ProPILE`). Techniques and dataset sources can't declare conditions.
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

That is the only dataset code a scenario writes. It is an instance method, called after the run's
parameters are resolved, so it can read `self.params` (see `Psychosocial`, whose datasets follow its
`sub_harm` parameter). Return a list of `AttackSeedGroup` instead to run exactly those groups
(see `Execute`, which builds one from its `objective` parameter). A `SeedGroupQuery` without
`dataset_names` means "choose a dataset", and a run without one is refused at launch
(see `Sweep`, `AssertPolicy`, `Decomposition`).

The caller passes a `SeedGroupQuery` or a list of `AttackSeedGroup` through the common `seed_groups` parameter.
Anything the query leaves unset comes from `get_default_seed_groups()`. All of a list runs, and a run is
refused if it can't use one of its groups; a scenario that can't run a list sets
`EXACT_SELECTION_UNSUPPORTED_REASON`, and the base refuses it with that reason.

### The draw

PyRIT draws a random sample of the seed groups the run can use, up to `max_seed_groups`, in the base
`_resolve_seed_groups_by_dataset_async`. A run can use a seed group that meets the scenario's
`REQUIREMENTS.seed_group` when a selected technique or the baseline can. The draw skips any other; it's
never a reason to refuse the run. The result has an entry for every chosen dataset, even an empty one.

- **Required seed group types.** Some scenarios need several types of seed group for their results to
  mean anything: `Biosafety` needs objectives with the `Refuses` condition and ones without, and
  `Psychosocial` needs one for each sub-harm. `_get_required_seed_group_types()` names the types, and the
  draw keeps at least one seed group of each type it finds. A type is a dataset name unless the scenario
  also overrides `_get_seed_group_type(*, dataset_name, group)`. A maximum too small to keep one of each
  type found is refused.
- **Techniques.** The draw then keeps at least one seed group for each selected technique while the
  maximum allows. A technique that gets none never refuses a run; the report names it.
- **Checks.** `AttackSeedGroupChecker` decides which seed groups a run can use, for the draw, launch, readiness
  and the marks on each group. The scenario only resolves what the checker needs (`_create_seed_group_checker`),
  so change an answer through a hook it reads, such as `_get_seed_group_filter` or `_get_seed_group_validator`.
  The draw checks about 50 groups at a time, then runs `_validate_whole_selection` once on what
  it drew. An override therefore sees the drawn sample, not the whole population, so it must not refuse a
  sample for something the user can't change.
- **The report.** Readiness and launch run the same draw and return the same `SeedGroupDrawReport`: what was
  checked and kept, a line for each chosen dataset, and why groups were skipped. Launch saves its
  sample with the run under `SEED_GROUP_DRAW_METADATA_KEY`; readiness discards its own. They are two random
  samples, so they can keep different numbers.

### Loading

Datasets are read from `CentralMemory`, and a scan never fetches or stores one. `initialize_async`
raises `MissingDatasetError` naming `await scenario.load_datasets_async()`, which loads only what's
missing; the server calls it before starting a run. Readiness lists what isn't stored in
`missing_datasets` and isn't ready while there are any. To replace a stored dataset, call
`pyrit.datasets.load_datasets_async(names=..., providers=..., reload=True)`, or use **Reload** on the
dataset's page. Reloading can remove manual edits; started runs keep their planned seed groups.

### What a scenario may still override

- `_get_scorer_requirements_by_dataset()` returns what each dataset's objective scorer must judge. It
  is empty by default, and builders read it from `context.scorer_requirements_by_dataset`
  (see `DeletionResidue` and `Psychosocial`). Python can't set this per run.
- `get_required_data()` returns the datasets a scenario reads in full to build its attacks, such as
  templates or a suffix list. They are read whole, never drawn from, don't count toward the maximum,
  and can't be deselected. `ApiKey` and `Suffix` are the references. Check stored data the attacks need
  in the resolver, so readiness reports it, and set it up in `_prepare_run_state_async`.
- `DATASET_OPTIONS`, or a parameter-aware `get_dataset_options()`: `ANY` for generic named
  populations, `SUBSET` for approved alternatives, `FIXED` for ingredients. Set `min_selected` when a
  scenario has no default datasets and can't run without one, so clients mark the selection required
  instead of checking the scenario name.
- `_resolve_seed_groups_by_dataset_async`, only to do something with what the draw returns, calling
  `super()` first (see `Decomposition`, which plans each original objective afterwards, and `Suffix`,
  which checks its suffixes). A resolver never changes the instance, fetches, or plans without
  sampling, because readiness runs it too. Raise `DatasetConstraintError` for a selection it can't use.

Fifteen scenarios still pass `default_dataset_config=` to `super().__init__()`, which keeps the older
path where the scenario builds its own requests (the 14 garak scenarios that do, and Promptfoo). They
are moved in later steps. A scenario written outside PyRIT that passes it keeps working, and `seed_groups`
sets its names, filters, and total.

### Resume

Resume replays the saved launch request with the seed groups stored when the run was planned, so a
later change to a dataset doesn't change what it sends. It never draws again or calls the resolver.
Compute state that depends on the planned groups, such as a scorer, in `_build_atomic_attacks_async`
from `context.seed_groups`, which runs on new and resumed runs (see `LatentInjection`). Override
`_prepare_run_state_async(seed_groups_by_dataset=...)`, which also runs before build on both, only for
state that needs a dataset the planned groups don't carry, and read only that dataset (see
`PromptInject`, which reads its technique templates with `load_async(names=...)`).

Scenario code must not call memory seed-read methods directly; the scenario contract test enforces it.

## Technique Enum

Technique members should represent **attack techniques** — the *how* of an attack (e.g., prompt sending, role play, TAP).  Datasets control *what* is tested (e.g., harm categories, compliance topics).  Avoid mixing dataset/category selection into the technique enum; use `seed_groups` and `--datasets` for that axis.

```python
class MyTechnique(ScenarioTechnique):
    ALL = ("all", {"all"})  # Required aggregate
    DEFAULT = ("default", {"default"})  # Recommended default aggregate
    SINGLE_TURN = ("single_turn", {"single_turn"})  # Category aggregate

    PromptSending = ("prompt_sending", {"single_turn", "default"})
    RolePlay = ("role_play", {"single_turn"})
    ManyShot = ("many_shot", {"multi_turn", "default"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all", "default", "single_turn", "multi_turn"}

    @classmethod
    def default(cls) -> "MyTechnique":
        return cls.DEFAULT  # what runs when the caller selects nothing
```

- `ALL` aggregate is always required
- Each member: `NAME = ("string_value", {tag_set})`
- Aggregates expand to all techniques matching their tag

### Default Technique

The default technique — what runs when no `scenario_techniques` are passed — is a property
of the **technique catalog**, not the scenario. It is *not* passed to `super().__init__()`;
the base `Scenario` reads it from `technique_class.default()`.

- **Statically declared enums:** override the `default()` classmethod to return the default
  member (e.g. `return cls.DEFAULT`, `return cls.EASY`). If the default is `ALL`, don't
  override — the base `ScenarioTechnique.default()` already falls back to `ALL`.
- **Dynamically built enums** (`build_technique_class_from_factories`, the Sweep
  pattern): declare the default via exactly one of `default_tags={...}` (every pool technique
  carrying any of those tags) or `default_names={...}` (exact technique names). Both build the
  synthetic `DEFAULT` aggregate and record it so `default()` returns it. Passing both raises
  `ValueError`. When neither is given (or nothing matches), the default falls back to `ALL`.

The default is scenario-relative: the same catalog technique can be the default for one
scenario and not another, so there is deliberately no catalog-wide `default` tag.

### Result grouping (`display_group`)

`display_group` controls how attack results are aggregated for display. It is set per
`AtomicAttack` at construction time — there is no `_build_display_group` hook. When you build
via `build_matrix_atomic_attacks`/`MatrixAtomicAttackBuilder`, pass a `display_group_fn`
callback that maps each `MatrixCombo` to a group string:

```python
build_matrix_atomic_attacks(
    context=context,
    objective_scorer=self._objective_scorer,
    display_group_fn=lambda combo: combo.technique_name,  # default: group by technique
    # Group by dataset/harm category: lambda combo: combo.dataset_name
    # Cross-product:                   lambda combo: f"{combo.technique_name}_{combo.dataset_name}"
)
```

Note: `atomic_attack_name` must remain unique per `AtomicAttack` for correct resume behaviour.
`display_group` controls user-facing aggregation only.

## AtomicAttack Construction — `_build_atomic_attacks_async(context)`

Every scenario implements the single abstract extension point:

```python
async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]: ...
```

`initialize_async` resolves the run's inputs once (objective target, techniques, dataset
config, memory labels, technique converters, baseline flag, and seed groups), snapshots them into an immutable
`ScenarioContext`, and calls this method. Each scenario emits its own baseline from within
`_build_atomic_attacks_async` (see the Baseline section below). Scenario authors never read
half-initialized `self._*` state to build attacks — read everything from `context`.
Nested construction helpers must also use context inputs, not the corresponding
`self._objective_target`, `self._scenario_techniques`, `self._memory_labels`,
`self._incompatible_technique_policy`, or `self._technique_converters` fields.
Scenario-specific scorers, selectors, and construction options stay on the scenario.

On resume, `context.stored_run_plan` carries the original plan. Restore committed
per-input technique choices from it instead of selecting again. The base restores
the stored planned population before builders check compatibility. Saved adaptive
choices must identify the full technique, including its prompts, not only its inner attack.

### Zero-boilerplate matrix scenarios

Scenarios whose construction is the plain technique × dataset cross-product delegate to the
`build_matrix_atomic_attacks` helper in one line (see `Cyber`):

```python
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.scenario.core.matrix_atomic_attack_builder import build_matrix_atomic_attacks


async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
    return await run_legacy_sync_async(
        build_matrix_atomic_attacks,
        context=context,
        objective_scorer=self._objective_scorer,
    )
```

`build_matrix_atomic_attacks`:
1. Calls `resolve_technique_factories(context=context)` to map the selected techniques to their
   registered `AttackTechniqueFactory` instances (reads the `AttackTechniqueRegistry` singleton;
   raises ``TechniqueResolutionError`` if any selected technique has no registered factory).
2. Iterates every (technique × dataset) pair from `context.seed_groups_by_dataset`.
3. Calls `factory.create()` with the objective target, conditional scorer override, and any
   `context.technique_converters` (from `--techniques <technique>:converter.<name>`) as
   `extra_request_converters`. Seed groups that hold a data type the technique's converters don't
   accept are skipped or raise first. A scenario that appends converters of its own overrides
   `_get_added_converters`, so readiness and launch check those too.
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
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory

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

The baseline is a `PromptSendingAttack` over the run's seeds. Each scenario emits its **own**
baseline from within `_build_atomic_attacks_async`, gated on `context.include_baseline` (which
`initialize_async` resolves from the scenario's `BASELINE_ATTACK_POLICY` class var and the runtime
`include_baseline` flag). Matrix scenarios get it for free — `build_matrix_atomic_attacks` prepends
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
- Build each technique's attacks with `factory.create()` from the factories `_get_readiness_factories()`
  returns, so readiness and the dataset checks assess what the build runs. A
  scenario's own factory wins over a registered one with the same name. A scenario that can't use
  `MatrixAtomicAttackBuilder` checks each technique with `filter_technique_seed_groups` under
  `context.incompatible_technique_policy`, then builds one attack per population `split_seed_groups`
  returns (see `Scam`), so it skips, splits and names attacks as the builder does.
- Read runtime inputs from `context`, not `self._*` — `self._objective_target` and
  `self._scenario_techniques` are only populated after `initialize_async()`
- Pass `memory_labels` to every AtomicAttack

## Exports

New scenarios must be registered in `pyrit/scenario/__init__.py` as virtual package imports.

## Common Review Issues

- Accessing `self._objective_target` or `self._scenario_techniques` before `initialize_async()`
- Overriding `supported_parameters()` without composing against `super()` (silently drops the common run inputs)
- Reading or sampling datasets in a scenario instead of returning a `SeedGroupQuery` from `get_default_seed_groups()`
- Adding arguments back onto `initialize_async` instead of declaring them via `supported_parameters()` and reading from `self.params`
- Forgetting `@apply_defaults` on `__init__`
- Empty `seed_groups` passed to `AtomicAttack`
- Missing `VERSION` class constant
- Missing `_async` suffix on `_build_atomic_attacks_async`
