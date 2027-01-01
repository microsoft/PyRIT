import { buildParametersFromForm, getInitialFormValues } from '@/components/Parameters/parameterForm'
import {
  buildScenarioConfig,
  initialScenarioConfigState,
  uniqueTechniqueOptions,
  type BuildScenarioConfigResult,
  type ScenarioConfigFields,
  type ScenarioConfigFormState,
} from '@/components/Scenarios/scenarioConfigForm'
import { scenarioDynamicParameters } from '@/components/Scenarios/scenarioLaunchRequest'
import { untouchedPresetScenarioParams } from '@/components/Scenarios/scenarioPresetSeed'
import { generationDraft, savedGeneration } from '@/components/Scenarios/seedGroupGeneration'
import type {
  RegisteredScenario,
  ScenarioPreset,
  ScenarioPresetLaunchDefaults,
} from '@/types'

/**
 * Preset-specific form logic: the translation between a stored `ScenarioPreset`
 * and the scenario-config form state shared with the launch form. The launch
 * form never sees a preset, so none of this belongs in `scenarioConfigForm`.
 *
 * Every scenario-owned field on a preset is tri-state: an explicit value pins it,
 * and an omitted field means "whatever the scenario defaults to at run time". The
 * editor has to prefill omitted fields to render a control for them, so it writes a
 * field back only when the operator moved it off that default or the document already
 * pinned it. Round-tripping a preset through the editor otherwise freezes this
 * deployment's current defaults into the document on the first unrelated edit.
 */

/**
 * Parameters the preset stores that this editor renders no control for — a key the
 * scenario no longer declares, or one of the common parameters the launch form owns.
 * They are carried through untouched rather than dropped on an unrelated edit.
 */
export function uneditableScenarioParams(
  scenario: RegisteredScenario,
  preset: ScenarioPreset | null,
): Record<string, unknown> {
  const stored = preset?.scenario_params
  if (!stored) {
    return {}
  }
  const editable = new Set(scenarioDynamicParameters(scenario).map((parameter) => parameter.name))
  return Object.fromEntries(Object.entries(stored).filter(([name]) => !editable.has(name)))
}

/**
 * Expands a stored preset into editable form state. Fields the preset omits
 * mean "use the scenario default", so they fall back to the same initial state
 * the launch form starts from.
 *
 * Every pinned technique is kept, including tokens the selector renders no checkbox for —
 * an aggregate, a converter-qualified token, or a technique this deployment dropped. The
 * selector shows those as dismissible tags; filtering them here would replace the whole
 * selection with this scenario's defaults the moment an operator edited the description.
 */
export function presetToConfigState(
  scenario: RegisteredScenario,
  preset: ScenarioPreset,
): ScenarioConfigFormState {
  const defaults = initialScenarioConfigState(scenario)
  const pinned = preset.techniques ?? []
  const generation = savedGeneration(preset.seed_groups)
  return {
    techniques: pinned.length > 0 ? pinned : defaults.techniques,
    includeBaseline: scenario.baseline_policy === 'forbidden'
      ? false
      : preset.include_baseline ?? defaults.includeBaseline,
    seed_groups: preset.seed_groups && !('generator' in preset.seed_groups) ? preset.seed_groups : defaults.seed_groups,
    generation: generation && generationDraft(generation, scenario.seed_group_generators),
    scenarioParamValues: getInitialFormValues(
      scenarioDynamicParameters(scenario),
      preset.scenario_params ?? null,
    ),
  }
}

/** Preserve unchanged stored values before parsing edits for either preview or save. */
export function buildPresetScenarioConfig(
  scenario: RegisteredScenario,
  state: ScenarioConfigFormState,
  previous: ScenarioPreset | null,
): BuildScenarioConfigResult {
  const parameters = scenarioDynamicParameters(scenario)
  const untouched = untouchedPresetScenarioParams(
    previous?.scenario_params,
    parameters,
    state.scenarioParamValues,
  )
  const result = buildScenarioConfig({
    techniques: state.techniques,
    dynamicParameters: parameters.filter(
      (parameter) => !Object.prototype.hasOwnProperty.call(untouched, parameter.name),
    ),
    scenarioParamValues: state.scenarioParamValues,
    seed_groups: state.seed_groups,
    generation: state.generation,
    includeBaseline: state.includeBaseline,
  })
  if (!result.ok || Object.keys(untouched).length === 0) {
    return result
  }
  return {
    ok: true,
    config: {
      ...result.config,
      scenario_params: { ...result.config.scenario_params, ...untouched },
    },
  }
}

/** The preset fields edited alongside the scenario configuration. */
interface PresetFields {
  description: string
  /** The registered objective scorer name, or `null` to use the scenario default. */
  objectiveScorer: string | null
}

interface PresetIdentity extends PresetFields {
  name: string
  scenarioName: string
}

interface PresetWriteContext {
  scenario: RegisteredScenario
  /** The document being edited, or `null` when creating. A field it already pins stays pinned. */
  previous: ScenarioPreset | null
}

interface ScenarioOwnedDefaults {
  techniques: string[]
  includeBaseline: boolean
  scenarioParams: Record<string, unknown>
}

/** What the scenario would resolve each field to on its own, i.e. what pinning nothing means. */
function scenarioOwnedDefaults(scenario: RegisteredScenario): ScenarioOwnedDefaults {
  const parameters = scenarioDynamicParameters(scenario)
  const built = parameters.length > 0
    ? buildParametersFromForm(parameters, getInitialFormValues(parameters))
    : null
  return {
    techniques: uniqueTechniqueOptions(scenario).defaultTechniques,
    includeBaseline: scenario.baseline_policy !== 'forbidden' && scenario.include_baseline_by_default,
    // A scenario whose untouched form cannot resolve (a required parameter with no
    // default) has no implicit value to compare against, so every key counts as edited.
    scenarioParams: built?.ok ? built.parameters ?? {} : {},
  }
}

/** Both sides originate from `buildParametersFromForm`, so a structural compare is sound. */
function matchesDefault(value: unknown, fallback: unknown): boolean {
  return JSON.stringify(value) === JSON.stringify(fallback)
}

/**
 * Compares technique selections as sets, because the two sides are ordered differently:
 * the selector appends in click order while the scenario lists its defaults in registry
 * order, and the backend resolves either through a set. A structural compare would treat
 * a reorder as an edit and pin the whole default list, costing the preset its tracking.
 */
function matchesTechniques(value: string[], fallback: string[]): boolean {
  if (value.length !== fallback.length) {
    return false
  }
  const sortedFallback = [...fallback].sort()
  return [...value].sort().every((name, index) => name === sortedFallback[index])
}

function presetScenarioParams(
  config: ScenarioConfigFields,
  { scenario, previous }: PresetWriteContext,
  defaults: Record<string, unknown>,
): Record<string, unknown> | null {
  const stored = previous?.scenario_params ?? {}
  const edited = Object.entries(config.scenario_params ?? {})
    .filter(([name, value]) => (
      Object.prototype.hasOwnProperty.call(stored, name) || !matchesDefault(value, defaults[name])
    ))
  const merged = {
    ...Object.fromEntries(edited),
    ...uneditableScenarioParams(scenario, previous),
  }
  return Object.keys(merged).length > 0 ? merged : null
}

/** Everything a preset stores except its name and scenario. */
export type PresetSettings = Omit<ScenarioPreset, 'name' | 'scenario_name'>

/** Keeps launch defaults this editor has no control for and drops the section when it is empty. */
function presetLaunchDefaults(
  objectiveScorer: string | null,
  previous: ScenarioPreset | null,
): ScenarioPresetLaunchDefaults | null {
  const merged: ScenarioPresetLaunchDefaults = { ...(previous?.launch_defaults ?? {}) }
  if (objectiveScorer) {
    merged.objective_scorer = objectiveScorer
  } else {
    delete merged.objective_scorer
  }
  const pinned = Object.entries(merged).filter(([, value]) => value != null)
  return pinned.length > 0 ? Object.fromEntries(pinned) : null
}

/**
 * Combines the preset's identity with the resolved scenario config, keeping fields the
 * operator left at the scenario's default unset so the preset keeps tracking them.
 */
export function configToPreset(
  { name, scenarioName, description, objectiveScorer }: PresetIdentity,
  config: ScenarioConfigFields,
  context: PresetWriteContext,
): ScenarioPreset {
  return {
    name,
    scenario_name: scenarioName,
    ...configToPresetSettings({ description, objectiveScorer }, config, context),
  }
}

/**
 * The settings `configToPreset` writes, for a new preset whose name is chosen only when it
 * is saved. A field left at the scenario's default stays unset.
 */
export function configToPresetSettings(
  { description, objectiveScorer }: PresetFields,
  config: ScenarioConfigFields,
  context: PresetWriteContext,
): PresetSettings {
  const { scenario, previous } = context
  const defaults = scenarioOwnedDefaults(scenario)
  const preset: PresetSettings = {}

  const trimmedDescription = description.trim()
  if (trimmedDescription.length > 0) {
    preset.description = trimmedDescription
  }
  // The GUI no longer reads `show_in_scanner`, but an edit must not drop what the document stores.
  if (previous?.show_in_scanner != null) {
    preset.show_in_scanner = previous.show_in_scanner
  }
  // The server stamps `author` once, at create. Editing rebuilds the document from
  // form state, so without carrying it forward every edit would erase it.
  if (previous?.author != null) {
    preset.author = previous.author
  }
  if (previous?.techniques != null || !matchesTechniques(config.techniques, defaults.techniques)) {
    preset.techniques = config.techniques
  }
  // A forbidden baseline renders the checkbox disabled and forced off, so the form value
  // carries no operator intent — only whatever the document already said.
  const includeBaseline = scenario.baseline_policy === 'forbidden'
    ? previous?.include_baseline
    : config.include_baseline
  if (
    includeBaseline != null
    && (previous?.include_baseline != null || includeBaseline !== defaults.includeBaseline)
  ) {
    preset.include_baseline = includeBaseline
  }
  if (config.seed_groups) {
    preset.seed_groups = config.seed_groups
  }
  const scenarioParams = presetScenarioParams(config, context, defaults.scenarioParams)
  if (scenarioParams) {
    preset.scenario_params = scenarioParams
  }
  const launchDefaults = presetLaunchDefaults(objectiveScorer, previous)
  if (launchDefaults) {
    preset.launch_defaults = launchDefaults
  }
  return preset
}
