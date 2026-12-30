---
applyTo: "pyrit/executor/attack/**"
---

# PyRIT AttackStrategy Development Guidelines

`AttackStrategy` subclasses (single-turn attacks like `PromptSendingAttack`, multi-turn attacks like `RedTeamingAttack`, etc.) are pluggable bricks orchestrated by `AttackExecutor` and the `Scenario` framework. Style rules from `style-guide.instructions.md` (async `_async` suffix, keyword-only args, type hints, enums-over-Literals) still apply and are not repeated here.

**Does not own** (see [framework.md](../../doc/code/framework.md)): packaging the attack. Prepended/system prompts, role-play framing, and the converter stack are passed in as configuration by the **attack technique** — an attack must accept them as parameters, not assemble them itself (e.g. `RolePlayAttack` building its own prompt scaffolding is attack-technique work bleeding into the executor). It also must not branch on raw responses (use a scorer), build a component that a caller can't replace, or format/persist results itself (output/memory). Flag such bleed in review.

## Constructor contract

`AttackStrategy` subclasses MUST follow the keyword-only constructor shape:

```python
class MyAttack(AttackStrategy[MyContext, MyResult]):
    def __init__(
        self,
        *,
        objective_target: PromptTarget,
        custom_param: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            objective_target=objective_target,
            context_type=MyContext,
            **kwargs,
        )
```

Requirements:

- All parameters after ``self`` are keyword-only (insert ``*`` immediately
  after ``self``). This is **enforced at class-definition time** by
  `AttackStrategy.__init_subclass__` calling `enforce_keyword_only_init`
  (see `pyrit/common/brick_contract.py`). Non-conforming subclasses
  raise `TypeError` at import time.
- ``super().__init__(...)`` must be invoked with at minimum
  ``objective_target`` and ``context_type``.
- ``AttackTechniqueFactory`` already rejects ``**kwargs`` in attack
  ``__init__`` at factory-registration time
  (`pyrit/scenario/attack_techniques/attack_technique_factory.py`); the new
  ``__init_subclass__`` check is complementary — the factory check catches
  scenarios-side wiring mistakes, the subclass check catches the
  ``__init__`` shape at class-definition time.

## Requirements

Declare what the algorithm always needs from its target, scorer, and adversarial chat on the class, as
[Technique Requirements](../../doc/code/scenarios/6_technique_requirements.ipynb) shows. What only one
setup needs belongs to its attack technique.

## Identity

In `_build_identifier`, record every setting that shapes the conversation and that the base class doesn't
already record: prompts, templates, limits, and any other scorer or target the attack uses. If one is
missing, two different attacks count as the same technique. If a new setting's default keeps the old
behavior, pass it through `_non_default_params`, which leaves it out at its default, so stored results
still match. If you change a recorded setting's default, record the setting every time instead. See
[Adding a Setting](../../doc/code/memory/3_memory_data_types.md#adding-a-setting).

## Common pitfalls

- Forgetting ``*`` after ``self`` — the new check will surface this at
  import time with the exact list of positional parameters that need to be
  made keyword-only.
- Calling ``super().__init__`` with positional arguments — the base
  ``AttackStrategy.__init__`` is already keyword-only, so positional calls
  raise ``TypeError`` at runtime. Always forward via kwargs.
