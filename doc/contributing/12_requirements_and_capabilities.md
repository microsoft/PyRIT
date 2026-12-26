# 12. Requirements and Capabilities

Not every combination of PyRIT components works. Crescendo needs a target that can hold a conversation. Tree of Attacks (TAP) needs a scorer whose results it can rank. Without a check, a bad combination fails partway through a run. Or it finishes, but tests something other than what you asked for.

So components declare two things. **Requirements** are what a component needs from the ones it works with. **Capabilities** are what it can do. PyRIT compares the two before it sends anything.

:::{div}
:class: col-page-right

![Scenarios, techniques, attacks, and components that call a model have requirements. Targets, scorers, and converters have capabilities. A shared check compares the two and decides whether to run, adapt, skip, or refuse](../assets/requirements-and-capabilities.svg)

:::

## What each component declares

An attack runs the conversation. Some attacks use an adversarial chat, a model that writes their prompts. A technique is a named setup of one attack. A scenario runs techniques against a target, using seed groups: an objective and any prompts that go with it. You pick them with a random draw from datasets, an exact list, or a generator that writes new ones.

| Component | Requirements | Capabilities | Guide |
|---|---|---|---|
| Scenario | What the whole evaluation needs from its target, scorer, adversarial chat, and seed groups, and which techniques it can't run without | | [Scenario Requirements](../code/scenarios/7_scenario_requirements.ipynb) |
| Technique | What its setup needs from the target, scorer, adversarial chat, and seed groups | | [Technique Requirements](../code/scenarios/6_technique_requirements.ipynb) |
| Attack | What its algorithm always needs from the target, scorer, and adversarial chat | | [Technique Requirements](../code/scenarios/6_technique_requirements.ipynb) |
| Scorer | What it needs from the model that judges | Which results it returns, and what it can judge | [Scorer Capabilities](../code/scoring/9_scorer_capabilities.ipynb) |
| Converter | What it needs from a model it calls | Which data types it takes and returns | [Converters](../code/converters/0_converters.ipynb) |
| Target | | What it supports, such as images, system prompts, or multi-turn conversations | [Target Capabilities](../code/targets/6_1_target_capabilities.ipynb) |

The guides have examples you can run, and say where PyRIT doesn't work this way yet.

Seed groups declare nothing. PyRIT reads their objective and prompts instead. For example, a technique's converters must take the data types in the prompts, and the scorer must be able to judge any result that the objective expects.

## When PyRIT checks

:::{div}
:class: col-page-right

![Checks run when you create a component, before launch, at launch, and during the run](../assets/requirements-when-checked.svg)

:::

Before launch, load your datasets, then call `await scenario.readiness_checker.check_async()`. It checks everything you picked and sends nothing. If you picked a random draw, it draws a sample and says what it kept and skipped. The GUI, CLI, and API use the same call, so they all report the same problems.

Launch repeats those checks, draws its own sample, and builds the attacks. A problem there can still stop a run that looked ready.

## When something doesn't fit

PyRIT adapts it if a setting allows that. With a `CapabilityHandlingPolicy`, a message normalizer can put the system prompt in the user message, unless the requirement asks for native support. A technique's `try_adapt` can drop a seed group's extra prompts and use only its objective. Otherwise:

| Requirement | If it isn't met |
|---|---|
| A scorer's or converter's, for the model it calls | You get an error when you create the scorer or converter |
| The scenario's, for the target, scorer, adversarial chat, or techniques | The run is refused |
| The scenario's, for seed groups | A random draw or a generator skips the seed group, and says how many it skipped and why. An exact list is refused |
| The baseline's, for seed groups | Only the baseline, the plain run that techniques are compared with, leaves the seed group out |
| An attack's or technique's, for the target or scorer | The run skips just that technique, or is refused. [You choose which](../code/scenarios/1_common_scenario_parameters.ipynb#incompatible-techniques) |
| A technique's, for seed groups | Just that technique skips the seed group. If you chose to stop instead, a random draw leaves the seed group out, and an exact list is refused |
| An attack's or technique's, for its adversarial chat | The run is refused |

Two more things can go wrong:

- **None of the techniques you picked can use a seed group,** or the scorer can't judge a result that its objective expects. A random draw or a generator skips it, even if the baseline could use it, and an exact list is refused.
- **None of the techniques you picked can run.** The run is refused. A baseline alone isn't enough.

## Rules to follow

The framework has [the main rules](../code/framework.md#requirements-and-capabilities). Two more:

- **Don't repeat a requirement.** A technique's requirements are added to its attack's, and a scenario's apply whichever techniques run.
- **Use `required` by default.** It also accepts a target whose messages PyRIT can adapt. Use `native_required` only when adapting would change what you're testing. For example, a test of whether a target leaks its system prompt means nothing if that prompt was moved into the user message.

## Add a requirement

1. **Look for one that exists** in `TargetRequirements`, `ScorerRequirements`, or `SeedGroupRequirements`.
2. **If nothing fits, add both sides:** the requirement, and the capability that meets it. See how for [targets](../code/targets/6_1_target_capabilities.ipynb#add-a-capability) and [scorers](../code/scoring/9_scorer_capabilities.ipynb#add-a-capability). A seed group declares nothing, so [write a check](../code/scenarios/7_scenario_requirements.ipynb#check-each-seed-group) that reads it.
3. **Describe it in plain words.** People see a scenario's requirements in the GUI and in `pyrit_scan list-scenarios`.
4. **Test both answers:** a component that fits, and one that doesn't.
