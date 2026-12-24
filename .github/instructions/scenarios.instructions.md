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
3. **Pass `technique_class` and `default_dataset_config` to `super().__init__()`:**

```python
class MyScenario(Scenario):
    VERSION: int = 1
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Enabled

    @apply_defaults
    def __init__(self, *, objective_scorer=None, scenario_result_id=None) -> None:
        super().__init__(
            version=self.VERSION,
            technique_class=MyTechnique,
            default_dataset_config=DatasetAttackConfiguration(sources=[DatasetSource(name="my_dataset")]),
            objective_scorer=objective_scorer or self._get_default_objective_scorer(),
            scenario_result_id=scenario_result_id,
        )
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
        default_dataset_config=DatasetAttackConfiguration(sources=[DatasetSource(name="my_dataset")]),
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
- `super().__init__()` called with `version`, `technique_class`, `default_dataset_config`, `objective_scorer` (the default technique is owned by the catalog, not passed here — see "Default Technique")
- complex objects like `adversarial_chat` or `objective_scorer` should be passed into the constructor.

## Run Parameters

Run-time inputs (target, techniques, dataset config, concurrency, labels, baseline flag) are **not** arguments to `initialize_async`. They flow through a single parameter bag (`self.params`), populated by `set_params_from_args` from the merged CLI / config / programmatic arguments. `initialize_async` takes no arguments and reads everything from the bag:

```python
scenario.set_params_from_args(args={"objective_target": target, "max_concurrency": 8})
await scenario.initialize_async()
```

The base `Scenario` declares the common run inputs once in `_common_scenario_parameters()`: `objective_target` (a `RegistryReference` — resolved by name or supplied as an instance), the `opaque` live objects `scenario_techniques` / `technique_converters` / `dataset_config` / `memory_labels` (passed by identity, never coerced or deep-copied), and the scalars `max_concurrency` / `max_retries` / `include_baseline` / `incompatible_technique_policy` / `trials_per_objective`.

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
Readiness and launch apply the policy to the whole selection before sampling (see Dataset Loading).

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
- **Remove / replace a common input (rare):** override `supported_parameters` directly and compose against `super()`, e.g. `return [p for p in super().supported_parameters() if p.name != "dataset_config"]`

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
  selection requirement: assess it in `_get_dataset_population_outcomes`, from each group alone, so a group
  gets the same answer whichever others are checked with it. A rule about the selection as a whole goes in
  `_validate_dataset_assessment_population`, which readiness and a new run's launch run before sampling (see
  `Biosafety` for both).
- Unmet requirements block the run under either incompatible technique policy, except
  `baseline_seed_group`, whose failing groups are only left out of the baseline. The `ScenarioRequirements`
  docstring says where each field is enforced. Any `seed_group` constraint makes the dataset picker leave
  out datasets that stored facts rule out; readiness and launch check the contents.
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

## Dataset Loading

Datasets are read from `CentralMemory`. New runs call `prepare_async()` before
reading. Reads, discovery, readiness, estimates, and resume must never fetch or store datasets.
Resolve parameter-dependent source names before preparation, not during seed reads.

### Basic — named datasets:
```python
DatasetAttackConfiguration(
    sources=[
        DatasetSource(name="harmbench"),
        DatasetSource(name="airt_hate", max_size=10),
        DatasetSource(name="team_objectives", max_size="all"),
    ],
    max_per_dataset=5,
    max_total=12,
)
```

With filtered populations of 100, 40, and 7 groups, selection has two steps:

| Dataset | Full population | After source cap |
| --- | --- | --- |
| `harmbench` | 100 | 5 (inherits `max_per_dataset`) |
| `airt_hate` | 40 | 10 (explicit `max_size`) |
| `team_objectives` | 7 | 7 (`"all"` removes the source cap) |

The total cap then samples 12 groups from these 22 groups. The split can be 3, 6,
and 3, for example; it is not balanced or guaranteed to cover every dataset.
A dataset with no selected groups keeps its key with an empty list.

### Advanced — custom subclass for filtering:
```python
class MyDatasetConfiguration(DatasetAttackConfiguration):
    def _build_attack_groups(self, seeds: list[Seed]) -> list[AttackSeedGroup]:
        return build_custom_groups(seeds)
```

Options:
- `sources` selects datasets by name. Source `max_size` overrides `max_per_dataset`;
  omitted, `None`, empty, and `"default"` mean inherit; `"all"` means no cap.
- All dataset limits use the same rule: omitted, `None`, empty, and `"default"` use the
  default; `"all"` removes that limit; a positive integer sets a cap.
- `max_per_dataset=5` is the named-objective default. `max_total="all"` leaves the
  combined selection uncapped. Apply source limits before the total limit.
- `DatasetSource(provider=...)` attaches a configured `SeedDatasetProvider` instance whose
  `dataset_name` must match the source name. It takes precedence over registry lookup.
  Configuration copies must preserve live providers by identity, not serialize or deep-copy them.
- Set the fetch policy on the configuration, for the whole scan.
  `fetch=DatasetFetchPolicy.IF_MISSING` prepares absent configured or registered datasets.
  `ALWAYS` fetches with `cache=False` and atomically replaces the complete stored dataset for
  a new run. A stored dataset with no configured or registered provider is generated again from
  the settings its prompt generation recorded (`get_recorded_generation_providers_async`) when it
  can be; otherwise it keeps its stored copy, and a warning names it and why. A missing one still
  fails. A filter miss must never trigger another fetch.
- With `IF_MISSING`, stored rows win even if a configured provider's inputs change.
  Refresh can remove manual edits; started runs keep their planned seeds. All provider results
  are fetched and checked before any dataset write. Candidates and retained sources must
  pass the same filters, custom grouping, and child/compound validators used by normal reads,
  without sampling. In scenarios with seed group requirements or required data, they must also pass
  the selection check launch uses; another scenario that needs it overrides `_prepare_datasets_async`
  (see `Biosafety`). Memory prepares copied candidates first, including checksums, attribution,
  timestamps, and media metadata. Commit that prepared snapshot without preparing it again.
  A fetch, preparation, grouping, or validation failure keeps every dataset unchanged.
  Media preparation may leave unreferenced files when validation fails; stored seed rows remain unchanged.
  Storage commits remain per dataset: a later write failure does not undo an earlier successful write.
  Generation count and selection limits are separate; filters and limits do not reduce the
  replacement. Use a new dataset name to keep another generated batch.
  Use one writer per name; concurrent runs can generate and store different batches.
- `seed_groups` and `seeds` are inline alternatives. They never use memory or providers.
- Validators run on full filtered populations before any sampling.
- For every scenario, launch then checks the full population against the selected techniques and the
  baseline under the incompatible technique policy, leaves out groups none of them can use with a warning
  that says why, and samples the rest, keeping one a selected technique can use. Readiness runs the same
  resolver with `apply_sampling=False`, so it fails where launch would; the run-size estimate only sizes
  the run. While launch would load or fetch a selected dataset again, readiness lists it in
  `datasets_loaded_at_launch` and leaves the selection to launch. A scenario that samples its own way
  reads the selection with `_read_checked_selection_async(warn_exclusions=apply_sampling)`, which runs the
  same check and warns at launch, and samples the result's `eligible` groups (see `AdversarialBenchmark`).
  Without a baseline, each of those is one a selected technique can use. With one, make each sample keep
  at least one group whose ID is in `coverage.usable_ids` (see `Psychosocial`). One that builds groups
  without the base resolver skips the check, unless its resolver calls `_check_dataset_population`
  (see `Execute`).
- A resolver only reads the selection and checks it: it never changes the instance, fetches, plans, or
  loads scorer data, because readiness runs it too. Raise `DatasetConstraintError` for a selection it
  can't use. Check stored data the attacks need there too, so readiness reports it (see `Suffix`), and set
  it up in `_prepare_run_state_async` (see below).
- Readiness can't see every launch check. These run only at launch: `max_total`'s and DeletionResidue's
  required-key coverage and Psychosocial's never-loaded sub-harm, which depend on sampling; the build's
  checks that the objective scorer can judge the objectives' conditions and its "no usable selected
  techniques" backstop; and fetching.
- Ingredients must remain complete. Prefer declaring them as required data: override
  `get_required_data()` to return a `ScenarioRequiredData`, assemble groups from
  `required_data.load_async()`, and limit them with `dataset_config.select_assembled_groups()`
  (a single source-free `DatasetAttackConfiguration`; sourced and compound configurations are rejected).
  Required data is prepared and refreshed like any source (fresh runs and explicit loads only,
  never estimates or resume). Every row that remains after filtering is read, without sampling
  or size caps, and required datasets can't be deselected. Required data stays in
  the dataset settings projection and scenario identity. `ApiKey` is the reference. Older
  scenarios that keep ingredients in `dataset_config` use `max_per_dataset="all"` and no finite
  source `max_size`; cap the assembled attack groups with `max_total`, not ingredient rows.
- Use `with_overrides()` instead of reconstructing a subclass or mutating its defaults.
- Clients and Python use `ScenarioDatasetRequest` through the common `dataset_overrides`
  parameter. `dataset_config` still replaces the default; overrides apply on top.
- Resolve parameter/technique-dependent names in `_resolve_default_dataset_config()`,
  before overrides, validation, and preparation. Do not rewrite user selections in validators.
- Declare `DATASET_OPTIONS` (or parameter-aware `get_dataset_options()`): `ANY` only for
  generic named populations, `SUBSET` for approved alternatives, `FIXED` for ingredients.
  The base `get_dataset_options()` reports `FIXED` for inline `seeds` / `seed_groups`, since
  named sources can't replace them; keep that in an override. Their limits and filters keep
  the declared capabilities. Set `min_selected`
  when a scenario has no default sources and can't run without one, so clients mark the
  selection required instead of checking the scenario name.
  Disable limits that would truncate ingredients. Compound source edits are ambiguous;
  preserve child shaping/caps and allow only supported global edits.
- Estimates expose `dataset_defaults`, `effective_datasets`, and `dataset_options`.
  These are response projections, not incoming edit state. Never read seeds for projections.
  The catalog reads options and defaults from registry metadata, never from an estimate.
- Explicit `load_datasets_async()` remains missing-only, regardless of the scan's policy.
  It does not refresh or change that policy.
- Resume replays the saved launch request with the seed groups stored when the run was planned;
  later changes to the population do not change the stored seed content. Referenced media files
  must still be available. Dataset names are checked by the stored identity.
- Resume never prepares or resamples datasets and doesn't call the seed resolver. Compute state
  that depends on the planned groups, such as a scorer, in `_build_atomic_attacks_async` from
  `context.seed_groups`, which runs on new and resumed runs (see `LatentInjection`). Override
  `_prepare_run_state_async(seed_groups_by_dataset=...)`, which also runs before build on new and resumed
  runs, only for state that needs a dataset the planned groups don't carry, and read only that dataset,
  never the population the groups already hold (see `PromptInject`, which reads its technique templates
  with `load_async(names=...)`).
- Keep custom shaping in `_build_attack_groups()` or `_build_groups_by_dataset_async()`.
  Reads use `_collect_seeds_for_dataset_async()` and must not fetch.
- Build synthesized prompts from those filtered seeds, not a second unfiltered memory query.
  Scenario code must not call memory seed-read methods directly; the scenario contract test enforces this.
- `dataset_names`, `max_dataset_size`, `auto_fetch`, `per_dataset()`, `DatasetFetchPolicy.NEVER`,
  `DatasetSource(fetch=...)`, and `--dataset-fetch never` are deprecated. API requests still accept
  `never` and per-source `fetch` without a warning, for saved presets and older clients.

`max_dataset_size` is an exact alias for `max_total`; it does not disable source caps.
To keep the old total-only selection of up to 10 groups, use
`max_per_dataset="all", max_total=10`. To remove both caps, set both to `"all"`;
`None` now uses the default, not unlimited selection.

## Technique Enum

Technique members should represent **attack techniques** — the *how* of an attack (e.g., prompt sending, role play, TAP).  Datasets control *what* is tested (e.g., harm categories, compliance topics).  Avoid mixing dataset/category selection into the technique enum; use `DatasetConfiguration` and `--dataset-names` for that axis.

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
population — that reintroduces baseline-vs-technique population divergence under `max_dataset_size`.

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
- Adding arguments back onto `initialize_async` instead of declaring them via `supported_parameters()` and reading from `self.params`
- Forgetting `@apply_defaults` on `__init__`
- Empty `seed_groups` passed to `AtomicAttack`
- Missing `VERSION` class constant
- Missing `_async` suffix on `_build_atomic_attacks_async`
