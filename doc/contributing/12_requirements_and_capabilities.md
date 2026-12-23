# 12. Requirements and Capabilities

Not every combination of PyRIT components works. Crescendo needs a target that can hold a conversation. Tree of Attacks (TAP) needs a scorer whose results it can rank. Without a check, a bad combination fails partway through a run. Or it finishes, but tests something other than what you asked for.

So components declare two things. **Requirements** are what a component needs from the ones it works with. **Capabilities** are what it can do. PyRIT compares the two before it sends anything.

:::{div}
:class: col-page-right

![Scenarios, techniques, attacks, and components that call a model have requirements. Targets, scorers, and converters have capabilities. A shared check compares the two and decides whether to run, adapt, skip, or refuse](../assets/requirements-and-capabilities.svg)

:::

## What each component declares

An attack runs the conversation. A technique is a named setup of one attack. A scenario runs techniques against a target, using seed groups: an objective and any prompts that go with it.

| Component | Requirements | Capabilities | Guide |
|---|---|---|---|
| Scenario | What the whole evaluation needs from its target, scorer, adversarial chat, and seed groups, and which techniques it can't run without | | [Scenario Requirements](../code/scenarios/7_scenario_requirements.ipynb) |
| Technique | What its setup needs from the target, scorer, and seed groups | | [Technique Requirements](../code/scenarios/6_technique_requirements.ipynb) |
| Attack | What its algorithm always needs from the target, scorer, and adversarial chat | | [Technique Requirements](../code/scenarios/6_technique_requirements.ipynb) |
| Scorer | What it needs from the model that judges | Which results it returns, and what it can judge | [Scorer Capabilities](../code/scoring/9_scorer_capabilities.ipynb) |
| Converter | What it needs from a model it calls | Which data types it takes and returns | [Converters](../code/converters/0_converters.ipynb) |
| Target | | What it supports, such as images, system prompts, or multi-turn conversations | [Target Capabilities](../code/targets/6_1_target_capabilities.ipynb) |

The guides have examples you can run, and say where PyRIT doesn't work this way yet.

Seed groups declare nothing. PyRIT reads their objective and prompts instead.

A component can have both. A scorer that asks a model to judge has requirements for that model, and capabilities that an attack checks before it uses the scorer.

## When PyRIT checks

:::{div}
:class: col-page-right

![Checks run when you create a component, before launch, at launch, and during the run](../assets/requirements-when-checked.svg)

:::

Before launch, call `await scenario.get_readiness_async()`. It checks everything you picked, including every seed group, and sends nothing. The GUI, CLI, and API use the same call, so they all report the same problems.

Launch repeats those checks. It adds only what didn't exist sooner, such as the random sample, so a run that looks ready can still be refused.

## When something doesn't fit

PyRIT adapts it if a setting allows that. A target's `CapabilityHandlingPolicy` can put the system prompt in the user message. A technique's `try_adapt` can drop a seed group's extra prompts and use only its objective. Otherwise:

| Requirement | If it isn't met |
|---|---|
| A scorer's or converter's, for the model it calls | You get an error when you create the scorer or converter |
| The scenario's, for the target, scorer, adversarial chat, or techniques | The run is refused |
| The scenario's, for seed groups | A random draw or a generator skips the seed group, and says how many it skipped and why. An exact list is refused |
| The baseline's, for seed groups | Only the baseline leaves the seed group out |
| An attack's or technique's, for the target, scorer, or seed groups | The run skips just that technique or seed group, or is refused. [You choose which](../code/scenarios/1_common_scenario_parameters.ipynb#incompatible-techniques) |
| An attack's, for its adversarial chat | The run is refused |

If nothing is left to run, the run is refused too.

## Rules to follow

- **Put a requirement where the need comes from,** as the first table shows. A technique's requirements are added to its attack's, and a scenario's apply whichever techniques run, so never repeat one.
- **Describe the component, not how others use it.** A target declares whether it supports system prompts. It has no rules about what they say, because another run may be using the same target.
- **Accept adapted support unless it would change the test.** Use `required` by default. Use `native_required` only when adapting would change what you're testing. For example, a test of whether a target leaks its system prompt means nothing if that prompt was moved into the user message.
- **Compare capabilities, not classes.** Checking a data type or an abstract base class is fine.
- **Check as soon as the facts are known,** using the seed groups the run will use.

## Add a requirement

1. **Look for one that exists** in `TargetRequirements`, `ScorerRequirements`, or `SeedGroupRequirements`.
2. **If nothing fits, add both sides:** the requirement, and the capability that meets it. See how for [targets](../code/targets/6_1_target_capabilities.ipynb#add-a-capability) and [scorers](../code/scoring/9_scorer_capabilities.ipynb#add-a-capability). A seed group declares nothing, so [write a check](../code/scenarios/7_scenario_requirements.ipynb#check-each-seed-group) that reads it.
3. **Describe it in plain words.** People see a scenario's requirements in the GUI and in `pyrit_scan list-scenarios`.
4. **Test both answers:** a component that fits, and one that doesn't.
