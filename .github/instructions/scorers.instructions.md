---
applyTo: "pyrit/score/**"
---

# PyRIT Scorer Development Guidelines

Scorers evaluate model responses against an objective and live under `pyrit/score/`. Style rules from `style-guide.instructions.md` (async `_async` suffix, keyword-only args, type hints, enums-over-Literals) still apply and are not repeated here.

**Does not own** (see [framework.md](../../doc/code/framework.md)): acting on its own result. A scorer evaluates a response and returns a score; branching on that score is the attack's job and aggregating scores across runs is analytics'. It may call a target to evaluate, but must not send the attack's objective prompt or manage the conversation. Flag such bleed in review.

## Constructor contract

`Scorer` subclasses MUST use the keyword-only constructor shape:

```python
class MyScorer(MessageTrueFalseScorer):
    def __init__(
        self,
        *,
        chat_target: PromptTarget,
        validator: ScorerPromptValidator | None = None,
    ) -> None:
        super().__init__(validator=validator or self._DEFAULT_VALIDATOR)
        self._prompt_target = chat_target
        self._judge = TargetJudge(target=chat_target, requirements=self.TARGET_REQUIREMENTS)
```

Requirements:

- All parameters after ``self`` are keyword-only (insert ``*`` immediately
  after ``self``). This is **enforced at class-definition time** by
  `Scorer.__init_subclass__` calling `enforce_keyword_only_init`
  (see `pyrit/common/brick_contract.py`). Non-conforming subclasses
  raise `TypeError` at import time.
- Message-family bases wire the validator. Their deprecated `chat_target` parameter and the
  one on `Scorer` only validate `TARGET_REQUIREMENTS` until removal in 1.4.0; they do not store
  a target or create a judge. New concrete target-backed scorers compose `TargetJudge`, which
  validates the requirements. Specialized service scorers validate at their concrete owner.
- Scorers render prompts, pass the effective expectation explicitly in `JudgmentRequest`, and
  convert the returned judgment. The judge delegates transport and retries; the response handler
  owns parsing. Raw `ObservationSource` implementations acquire evidence without criteria.
- `JudgmentRequest` is data only. Message scorers call `_capture_judgment_evidence` before
  sending it; other callers supply evidence references directly. The exchange consumes the request
  without reading the active message or expectation context.
- Preserve `get_chat_target()` for target discovery. Use `_score_piece_with_expectation_async`
  for migrated judge consumers; do not replace it with an objective-only hook.
- A legacy `_score_piece_async` override below a typed scorer raises `LegacyScorerHookError` (a
  `TypeError`) at construction, even if the subclass defines both hooks. Keep this fail-fast check:
  implicit dispatch through both hooks can skip or repeat custom policy.
- In-repo message leaves implement `_score_piece_with_expectation_async`. The objective-only
  `_score_piece_async` hook remains only so external scorers keep working until 2.0; do not add
  new in-repo uses of it.
- A leaf that declares a typed `CONDITION_TYPE` other than `MatchesObjective` must implement an
  expectation-aware hook. The standard pipeline rejects incompatible legacy hooks at construction.
  Custom pipeline overrides can evaluate expectations themselves; if they delegate typed criteria to
  a legacy hook, the runtime guard raises the same `LegacyScorerHookError`, without wrapping it.
  This also applies to direct `Scorer` subclasses. Legacy hooks support objective-based scoring until 2.0.

## Condition contract

- A condition-based leaf declares one `CONDITION_TYPE` subclass. The shared base requires exactly
  one condition of that type and provides `_get_required_condition` for typed access.
- A constructor-configured leaf leaves `CONDITION_TYPE = None`. It must not claim to consume a
  per-execution condition. All leaves reject unsupported conditions, including direct calls.
- When an option decides whether an instance requires a condition, override `_get_condition_type`
  and declare every condition an instance may require in `CONFIGURABLE_CONDITION_TYPES`, including
  inherited ones such as the validator's `MatchesObjective`, so the scorer catalog can describe the
  class without building it.
- Wrappers implement `_get_child_scorers()` and declare no criterion. The base derives coverage
  through `get_condition_types()`. Wrappers must cover every input condition and pass each child
  only its supported subset, preserving objective context. Shared validation checks every child
  before scoring. Wrappers that transform context expose the same inputs through
  `_get_child_expectations()` for preflight.
- A class `CONDITION_TYPE` takes precedence over the validator's `is_objective_required`,
  which only lets an undeclared scorer require `MatchesObjective`. The scorer validates that
  condition before evidence acquisition; the validator does not independently require an objective.
  `SelfAskGeneralFloatScaleScorer` uses that flag by default. A custom validator can select a
  constructor-configured rubric without an objective requirement.
- Do not override the derived capability API, add plural declarations, or repeat missing/duplicate
  condition checks in leaves. Use shared selection helpers; leaves cannot read sibling conditions.
- Objective-only defaults are resolved before routing. Do not infer missing conditions from a
  filtered child input.
- Objective scoring owns required coverage. Optional auxiliary selection is an orchestration
  policy, not a permissive leaf mode. Generic flat helpers validate each root independently.

## Output guarantees

These are the scorer's capabilities. See
[Scorer Capabilities](../../doc/code/scoring/9_scorer_capabilities.ipynb), including how to add one.

- `CAPABILITIES` names only the result family every instance returns: `TrueFalseScorer` and
  `FloatScaleScorer` declare it, and subclasses inherit it unchanged. Class creation rejects any
  other entry, both families together, or a subclass that drops its base's family.
- A scorer promises float feedback (`PRESERVES_FLOAT_SCALE_VALUE`) only by overriding
  `_preserves_float_scale_value()`, which may depend on configuration. Scoring then rejects a
  complete true/false result without a finite `[0, 1]` `FloatFeedback` value, and score reuse
  requires stored feedback, so attacks that rank by feedback can rely on it.

## Identity

In `_build_identifier`, record every setting that can change a score, such as prompts, patterns, and
thresholds. When the scorer's fixed rules change, record a version, such as `excerpt_rule_version` in
`SystemPromptExtractionScorer`. PyRIT looks up published metrics by the scorer's evaluation hash, so if
something is missing, the scorer shows another scorer's accuracy. See
[Adding a Setting](../../doc/code/memory/3_memory_data_types.md#adding-a-setting).

## Harm categories

[framework.md](../../doc/code/framework.md) says how PyRIT names harms and when to use `OTHER`. In a scorer:

- `score_category` says what was measured: a harm's `HarmCategory` or `HarmCategoryPillar` name, or a plain word for anything else, such as `refusal`. Never use the model's or the scorer's name.
- The scorer owns the mapping from its model's labels to harm names, as a fixed table such as `_AEGIS_HARM_CATEGORIES` in `NemotronSafetyGuardScorer`. When users can supply their own labels, put the harm name on what they supply, as `ShieldGemmaGuideline.harm_category` does. Record the mapping in the identifier.
- Keep the model's own labels in the score's metadata, through a value object in `pyrit/models/score`, such as `AzureContentSafetyCategory`.
- A scorer that reports several harms takes `harm_categories: list[str] | None = None`, where `None` means all of them. Reject an empty list and any name the scorer can't report. Return the chosen scores in the scorer's usual order, record the choice in the identifier, and leave a judge model's prompt unchanged.
- When a `FloatScaleScorer` that judges responses reports one harm, set `self.evaluation_file_mapping = find_harm_eval_dataset_files(harm_category)`. It returns `None` when PyRIT has no labeled responses for that harm. Leave a `TrueFalseScorer`'s default mapping alone, even when its category is a harm: true/false scorers are measured on objectives.
- Unlike `AzureContentFilterScorer`, don't override `evaluate_async` to refuse several harms. Evaluation matches scores by harm name, so a caller can pass one harm's dataset to a scorer that reports several.

## Common pitfalls

- Forgetting ``*`` after ``self`` — the new check will surface this at
  import time with the exact list of positional parameters that need to be
  made keyword-only.
- Calling ``super().__init__`` with positional args — the base
  ``Scorer.__init__`` is already keyword-only, so positional calls raise
  ``TypeError`` at runtime. Always forward via kwargs.
