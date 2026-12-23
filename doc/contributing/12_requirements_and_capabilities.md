# 12. Requirements and Capabilities

Not every combination of PyRIT components works. Crescendo needs a target that can hold a conversation. Tree of Attacks (TAP) needs a scorer whose results it can rank. If nothing checks, a bad combination fails partway through a run, after prompts were sent. Or it finishes, but tests something other than what you asked for.

So components say what they need and what they offer, and PyRIT compares the two. It can then refuse a bad combination, adapt it, or skip the part that doesn't fit, usually before it sends anything. It can also show people what a scenario needs before they run it.

## How it works

- A **requirement** is what a component needs from another component it's given.
- A **capability** is what a component offers.
- A **check** compares them. It's shared code, so the answer is the same everywhere.

```{mermaid}
flowchart LR
  need["<b>Requirement</b><br/>Crescendo needs<br/>multi-turn conversations"] --> check{"Shared check"}
  offer["<b>Capability</b><br/>The target supports<br/>multi-turn conversations"] --> check
  check -- "fits" --> run["Run"]
  check -- "doesn't fit" --> policy["Adapt, skip, or fail"]
```

An attack is the algorithm that runs the conversation. A technique is a named setup of one attack, and a scenario runs techniques against a target. A technique declares its needs in `TechniqueRequirements`, and a scenario in `ScenarioRequirements`. The lowercase names below are their fields.

:::{div}
:class: col-page-right

| What is passed in | Who needs something from it, and where they say so | Where it says what it offers | What compares them |
|---|---|---|---|
| **Target** | Attacks, converters, and scorers: `TARGET_REQUIREMENTS`<br>Techniques and scenarios: `objective_target` | `TargetCapabilities` | `TargetRequirements.check` |
| **Adversarial chat**, the target that writes an attack's prompts | Attacks: `ADVERSARIAL_TARGET_REQUIREMENTS`<br>Scenarios: `adversarial_chat` | `TargetCapabilities` | `TargetRequirements.check` |
| **Scorer** | Attacks: `OBJECTIVE_SCORER_REQUIREMENTS`<br>Techniques and scenarios: `objective_scorer` | `Scorer.capabilities`, worked out from how the scorer is built | `ScorerRequirements.check` |
| **Seed group**, an objective and any prompts that go with it | Techniques and scenarios: `seed_group` | Nothing to declare: the check reads its seeds | `SeedGroupRequirements.check` |
| **Converter** | Whatever gives it a value to convert. Nothing to declare | `SUPPORTED_INPUT_TYPES`, `SUPPORTED_OUTPUT_TYPES` | `input_supported`, `output_supported` |
| **Code execution backend** (experimental) | Whatever gives it a program to run. Nothing to declare | `ExecutionCapabilities` | `ExecutionCapabilities.validate_request` |

:::

A component can be on both sides. A scorer that asks a model to judge has requirements for that model, and offers capabilities to the attack that uses it.

## Example: one scenario, start to finish

The [`CostAmplification`](https://github.com/microsoft/PyRIT/blob/main/pyrit/scenario/scenarios/owasp/cost_amplification.py) scenario tests whether a polite user can keep getting bigger replies, which cost more to produce. It succeeds when a later reply is at least three times the size of the first. Each part declares what it needs for that:

| Who declares it | What it needs | Why |
|---|---|---|
| The scenario | A user message in every seed group | It gets the first reply, which every later reply is compared with |
| Its technique, `follow_up_expansion` | A target with native (built in, not adapted) multi-turn support | Otherwise each turn starts a new conversation, with no first reply to compare with |
| The attack, `RedTeamingAttack` | A scorer that answers true or false | The attack stops when the answer is true |
| The same attack | An adversarial chat with native multi-turn and system prompt support | It follows instructions while it writes one follow-up after another |

Here's what happens when you run it:

| You choose | You see |
|---|---|
| A multi-turn target, and the scenario's defaults for the rest | It runs. Nothing checks yet that the target reports its token usage. Without that, the results are undetermined |
| A single-turn target | The run is refused: no selected technique supports this target |
| A seed group that has only an objective | The run is refused: "A stored user prompt is required." |
| A scorer that returns only a number | The run is refused at launch. To fix it, wrap the scorer in a `FloatScaleThresholdScorer`, which turns the number into true or false |
| An adversarial chat without system prompts | The run is refused, and the message names the missing capability |

Each refusal comes before anything is sent to the target.

## Declare what you need

**Whoever has the need declares it.** One technique in the Jailbreak scenario sends a system prompt, so that technique declares the need. The target only says whether it supports system prompts. It has no rules about what they say, because another run may be using the same target at the same time.

If an attack's algorithm always has the need, declare it on the attack. If only one configuration of it does, use the technique. If the whole evaluation does, use the scenario.

**Accept adapted capabilities unless they'd change the test.** A target can be set up to work around some missing capabilities. For example, PyRIT can move the system prompt into the user message.

- Use `required` by default. It accepts native support or a target that's set up to adapt.
- Use `native_required` only when adapting would change what you're testing. The `SystemPromptExtraction` scenario tests whether a target leaks its system prompt. If that prompt were part of the user message, a target that just repeats its input would look like it leaked.

[Target Capabilities](../code/targets/6_1_target_capabilities.ipynb) has examples you can run.

## When something doesn't fit

| What doesn't fit | What happens | Who decides |
|---|---|---|
| A target lacks a `required` capability that PyRIT can adapt | PyRIT adapts it, or the check fails | Whoever sets up the target, with `CapabilityHandlingPolicy` |
| A technique can't use the objective target (the one being tested) or the scorer | The technique is skipped, or the run is refused | Whoever starts the run, with [`incompatible_technique_policy`](../code/scenarios/1_common_scenario_parameters.ipynb#incompatible-techniques). The default is to skip |
| A technique can't use a seed group | The technique uses just the objective, if its `SeedGroupRequirements` set `try_adapt`. Otherwise it skips that seed group, or the run is refused | The technique, then whoever starts the run |
| The adversarial chat can't do its job, or the scenario's own requirements aren't met | The run is refused. The one exception: seed groups that fail `baseline_seed_group` are only left out of the baseline, the plain run that techniques are compared with | No one: the run can't work without these |

If every technique is skipped, the run is refused too.

## When the checks run

Check as soon as the facts are known:

1. **When you create a component.** An attack raises an error if you give it a target it can't use.
2. **Before launch.** A scenario's readiness check looks at what you've picked, such as the target and techniques, without sending anything.
3. **At launch.** This repeats the earlier checks and adds what only launch knows: the downloaded datasets, the random sample, and the attacks it builds. So a scenario that passes before launch can still be refused here.
4. **During the run,** only for facts that don't exist sooner, such as a program that a model just wrote.

## Add a new need

1. **Look for an existing declaration** in `TargetRequirements` (capabilities, data types, and file types), `ScorerRequirements` (capabilities and conditions), or `SeedGroupRequirements`.
2. **If none fits, add one:**
   - For a target, add a `CapabilityName` and the matching `TargetCapabilities` field.
   - For a scorer, add a `ScorerCapabilityName`, and have `Scorer.capabilities` report it.
   - For a seed group, write a `SeedGroupCheck`. There's no capability to add.
3. **Describe it in plain words,** in the check's `description` or in `_CAPABILITY_PHRASES` next to the requirements class. The GUI, `pyrit_scan list-scenarios`, and the API show it for a scenario's needs, but not a technique's.
4. **Let the shared check compare them.** Don't check for a concrete class or class name; checking a data type or an abstract base class is fine.
5. **Test both answers:** a component that fits, and one that doesn't.

For code to start from, see `CostAmplification` or [technique requirements](../code/scenarios/0_attack_techniques.ipynb#target-and-dataset-requirements).
