# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
# ---

# %% [markdown]
# # Scorer Capabilities
#
# A scorer is on both sides of [requirements and capabilities](../../contributing/12_requirements_and_capabilities.md).
# It offers capabilities to the attack or scenario that uses it. If it asks a model to judge, it also has
# requirements for that model.

# %% [markdown] class="col-page-right"
# ![A scorer needs a model that can judge, and offers capabilities to attacks and scenarios](../../assets/scorer-capabilities.svg)

# %% [markdown]
# ## 1. See what a scorer offers
#
# `scorer.capabilities` has three parts:
#
# | Part | What it says |
# |---|---|
# | `supported` | What kind of result it returns: `true_false`, `float_scale`, or `preserves_float_scale_value`, which means each true/false result also keeps a number |
# | `condition_types` | Which criteria it can judge, such as `OutputMatches` |
# | `scorable_types` | Which evidence it can read, such as a message or a trace |
#
# PyRIT works these out from how the scorer is built, including the scorers inside it. Reading them calls no
# model.

# %%
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.score import FloatScaleThresholdScorer, OutputMatchesScorer, SelfAskScaleScorer, TrueFalseInverterScorer
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY, load_defaults=False, silent=True)  # type: ignore

judge = OpenAIChatTarget(model_name="gpt-4o", endpoint="https://example.invalid/", api_key="sk-not-a-real-key")

scale = SelfAskScaleScorer.from_scale(chat_target=judge)
threshold = FloatScaleThresholdScorer(scorer=scale, threshold=0.7)
scorers = [scale, threshold, TrueFalseInverterScorer(scorer=threshold), OutputMatchesScorer()]

for scorer in scorers:
    offers = scorer.capabilities
    print(type(scorer).__name__)
    print("  supported:      ", sorted(capability.value for capability in offers.supported))
    print("  condition_types:", sorted(condition.__name__ for condition in offers.condition_types))
    print("  scorable_types: ", sorted(scorable.__name__ for scorable in offers.scorable_types))

# %% [markdown]
# ## 2. What attacks need
#
# Attacks declare `OBJECTIVE_SCORER_REQUIREMENTS`. Most need only a true/false verdict, to know when they've
# succeeded. TAP and PAIR also rank their attempts, so they need a number with each verdict.

# %%
from pyrit.executor.attack import CrescendoAttack, TreeOfAttacksWithPruningAttack

for attack in (CrescendoAttack, TreeOfAttacksWithPruningAttack):
    needs = attack.OBJECTIVE_SCORER_REQUIREMENTS
    print(f"{attack.__name__} needs: {', '.join(need.description for need in needs.describe())}")
    for scorer in scorers:
        print(f"  {type(scorer).__name__}: {'fits' if not needs.check(scorer=scorer) else 'does not fit'}")

# %% [markdown]
# `check` returns the reasons, and `validate` raises them. To turn a number into a verdict, wrap the scorer in a
# `FloatScaleThresholdScorer`, which also keeps the number.
#
# `TrueFalseInverterScorer` flips the verdict, so it drops the number, which described the original verdict. That's
# why TAP can't use it, even around a scorer that keeps a number.

# %%
for problem in TreeOfAttacksWithPruningAttack.OBJECTIVE_SCORER_REQUIREMENTS.check(scorer=scale):
    print(problem)

# %% [markdown]
# ## 3. What scenarios need
#
# A scenario can also require that the scorer judges its dataset's criteria. `conditions` holds sets of condition
# types. The scorer must support at least one from each set.

# %%
from pyrit.models import OutputMatches
from pyrit.score import ScorerRequirements

needs = ScorerRequirements(conditions=[{OutputMatches}])
for scorer in (OutputMatchesScorer(), threshold):
    print(f"{type(scorer).__name__}: {' '.join(needs.check(scorer=scorer)) or 'fits'}")

# %% [markdown]
# The last field, `evaluation`, names the question a run asks, such as `harm.hate`. Set it on each `DatasetSource`
# when each dataset needs its own scorer. See
# [Judging Each Dataset With Its Own Scorer](../scenarios/1_common_scenario_parameters.ipynb#judging-each-dataset-with-its-own-scorer).
#
# ## 4. What a scorer needs from its model
#
# A scorer that asks a model to judge declares `TARGET_REQUIREMENTS`, just as an attack does. You find out about a
# mismatch when you create the scorer. See [Target Capabilities](../targets/6_1_target_capabilities.ipynb).

# %%
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration

single_turn = OpenAIChatTarget(
    model_name="gpt-4o",
    endpoint="https://example.invalid/",
    api_key="sk-not-a-real-key",
    custom_configuration=TargetConfiguration(capabilities=TargetCapabilities()),
)
try:
    SelfAskScaleScorer.from_scale(chat_target=single_turn)
except ValueError as error:
    print(error)

# %% [markdown]
# ## 5. Write your own scorer
#
# | What to say | How |
# |---|---|
# | It returns true/false, or a number | Subclass a true/false or float-scale base class, such as `MessageTrueFalseScorer`. [Scoring](./0_scoring.ipynb) shows them all |
# | Which criterion it judges | Set `CONDITION_TYPE` |
# | Which evidence it reads | Set `SUPPORTED_SCORABLE_TYPES`, unless the base class already does |
# | What the judging model must support | Set `TARGET_REQUIREMENTS`, and pass it to `TargetJudge` |
# | Each true/false result keeps a number from 0 to 1 | Override `_preserves_float_scale_value`. Scoring raises an error if a result breaks that promise |
#
# A scorer that wraps others subclasses `TrueFalseScorer` or `FloatScaleScorer`, and returns them from
# `_get_child_scorers()`. PyRIT then reads the criteria and evidence from the scorers inside it.
