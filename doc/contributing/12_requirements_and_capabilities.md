# 12. Requirements and Capabilities

Not every combination of PyRIT components works. Crescendo needs a target that can hold a conversation. Tree of Attacks (TAP) needs a scorer whose results it can rank. Without a check, a bad combination fails partway through a run. Or it finishes, but tests something other than what you asked for.

So components say what they need (**requirements**) and what they can do (**capabilities**). Shared checks compare the two, usually before PyRIT sends anything.

An attack runs the conversation. A technique is a named setup of one attack. A scenario runs techniques against a target, using seed groups: an objective and any prompts that go with it.

:::{div}
:class: col-page-right

![Components say what they need, targets and scorers say what they can do, and a shared check decides whether to run, adapt, skip, or refuse](../assets/requirements-and-capabilities.svg)

:::

A component can be on both sides. A scorer that asks a model to judge needs things from that model, and offers verdicts to the attack that uses it.

## Guides

Each guide has examples you can run.

| Guide | What it covers |
|---|---|
| [Target Capabilities](../code/targets/6_1_target_capabilities.ipynb) | What a target can do, what others can require of it, and how it adapts |
| [Scorer Capabilities](../code/scoring/9_scorer_capabilities.ipynb) | What a scorer returns and can judge, and what it needs from its own model |
| [Technique Requirements](../code/scenarios/6_technique_requirements.ipynb) | What one setup of an attack needs from its target, scorer, and seed groups |
| [Scenario Requirements](../code/scenarios/7_scenario_requirements.ipynb) | What a whole evaluation needs, and what happens when something doesn't fit |

Converters say which data types they accept and return in `SUPPORTED_INPUT_TYPES` and `SUPPORTED_OUTPUT_TYPES`.

## When checks run

:::{div}
:class: col-page-right

![Checks run when you create a component, before launch, at launch, and during the run](../assets/requirements-when-checked.svg)

:::

Readiness checks everything you picked, including every selected seed group. Launch alone checks the random sample, the attacks it builds, and data it downloads, so a run that looks ready can still be refused then.

## Rules to follow

- **Whoever has the need declares it.** If an attack's algorithm always needs it, declare it on the attack. If only one setup does, use the technique. If the whole evaluation does, use the scenario.
- **Capabilities describe the component, not how it's used.** A target says whether it supports system prompts. It has no rules about what they say, because another run may be using the same target.
- **Accept adapted support unless it would change the test.** Use `required` by default. Use `native_required` only when adapting would change what you're testing. For example, a test of whether a target leaks its system prompt means nothing if that prompt was moved into the user message.
- **Check what a component can do, not which class it is.** Checking a data type or an abstract base class is fine.
- **A check only reports.** A setting decides what happens next: `CapabilityHandlingPolicy` on the target, `try_adapt` on the technique, or [`incompatible_technique_policy`](../code/scenarios/1_common_scenario_parameters.ipynb#incompatible-techniques) on the run. Two needs have no such setting, and the run is refused if they aren't met: a scenario's own needs, and what an attack needs from its adversarial chat.
- **Check as soon as the facts are known,** using the seed groups the run will use.

## Add a new need

1. **Look for one that exists** in `TargetRequirements`, `ScorerRequirements`, or `SeedGroupRequirements`.
2. **If nothing fits, add it:**
   - For a target, add a `CapabilityName` and the matching `TargetCapabilities` field.
   - For a scorer, add a `ScorerCapabilityName`, and have `Scorer.capabilities` report it.
   - For a seed group, write a `SeedGroupCheck`. A seed group has nothing to declare, because the check reads its seeds.
3. **Describe it in plain words,** in the check's `description` or in `_CAPABILITY_PHRASES` next to the requirements class. A new scorer capability also needs a `_MISSING_CAPABILITY` entry. People see a scenario's needs in the GUI and in `pyrit_scan list-scenarios`.
4. **Test both answers:** a component that fits, and one that doesn't.
