import { buildParametersFromForm, type ParameterFormValue } from '@/components/Parameters/parameterForm'
import type {
  Parameter,
  RegisteredComponentReference,
  RegisteredScenario,
  RunScenarioRequest,
  ScenarioDatasetOptions,
  ScenarioDatasetSettings,
  ScenarioRunSizeEstimateRequest,
  SeedGroupSelectionEntry,
  SeedGroupQuery,
  TechniqueOverride,
} from '@/types'

import type { DatasetSettingProblem } from './datasetPresentation'
import { parseGenerationDraft, type SeedGroupGenerationDraft } from './seedGroupGeneration'

/**
 * Common/opaque parameters the base scenario declares via
 * `scenario_parameters.get_common_parameters` (plus Execute's `local_technique_factory`),
 * hidden from the dynamic scenario-specific parameter list. The launch form exposes a
 * purpose-built control for most (target, techniques, datasets, labels, operation,
 * concurrency, retries, baseline); `technique_converters` and the configured
 * `scoring_target` have none.
 *
 * `incompatible_technique_policy`, `trials_per_objective`, and `stop_on_success` are deliberately absent:
 * they have no purpose-built controls, so their dynamic fields are the only way to set them.
 */
const COMMON_SCENARIO_PARAMETER_NAMES: ReadonlySet<string> = new Set([
  'objective_target',
  'scoring_target',
  'scenario_techniques',
  'technique_converters',
  'local_technique_factory',
  'seed_groups',
  'memory_labels',
  'operation_id',
  'max_concurrency',
  'max_retries',
  'include_baseline',
])

export const MIN_MAX_CONCURRENCY = 1
export const MAX_MAX_CONCURRENCY = 100
export const MIN_MAX_RETRIES = 0
export const MAX_MAX_RETRIES = 20
export const DEFAULT_MAX_CONCURRENCY = 10
export const DEFAULT_MAX_RETRIES = 0
export const CONVERSATION_PARAMETER_NAMES = new Set(['prepended_conversation_id', 'apply_converters_to_prepended_history'])
export const OBJECTIVE_PARAMETER_NAMES = new Set(['objective', 'harm_categories'])

export function supportsParameter(scenario: RegisteredScenario, name: string): boolean {
  return scenario.supported_parameter_names.includes(name)
}

/** Whether a newly generated dataset can be selected: the scenario takes datasets and accepts any dataset name. */
export function acceptsAnyNamedDataset(scenario: RegisteredScenario, options: ScenarioDatasetOptions): boolean {
  return supportsParameter(scenario, 'seed_groups') && options.supports_overrides && options.mode === 'any'
}

/** A scenario that checks stored contents offers only the server's compatible choices, without general dataset actions. */
export function usesCompatibleDatasetPicker(scenario: RegisteredScenario): boolean {
  return scenario.dataset_options?.compatible_only === true
}

/** Whether the scenario declares that a launch needs datasets selected, such as one without defaults. */
export function requiresDatasetSelection(scenario: RegisteredScenario): boolean {
  return (scenario.dataset_options?.min_selected ?? 0) > 0
}

/**
 * The library's message for fewer datasets than a declared minimum, worded as ``_get_selection_problem``
 * in pyrit/scenario/core/scenario_settings.py words it. The server enforces the minimum; the form shows this
 * on the dataset picker, since the server checks other fields first and its rejection can be about one of them.
 */
export function minimumSelectionMessage(minimum: number): string {
  return minimum === 1 ? 'Select a dataset.' : `Select at least ${minimum} datasets.`
}

function linkedDatasetLabel(name: string): string {
  return name !== '' && name === name.trim() ? name : JSON.stringify(name)
}

/**
 * Why a link's dataset names can't launch, or null. A scenario without dataset input, or with fixed
 * sources, can't take them; other names, including blank ones, are left for the server to validate.
 */
export function linkedDatasetProblem(names: readonly string[], takesLinkedDatasets: boolean): string | null {
  if (names.length === 0) return null
  if (!takesLinkedDatasets) {
    return `This scenario can't take the linked datasets: ${names.map(linkedDatasetLabel).join(', ')}.`
  }
  return null
}

/** Why the form left out linked names that a compatible-only scenario's listing omits. */
export function omittedLinkedDatasetsMessage(names: readonly string[]): string {
  const labels = names.map(linkedDatasetLabel).join(', ')
  return names.length === 1
    ? `The linked dataset ${labels} isn't a stored dataset this scenario can use, so it wasn't selected.`
    : `The linked datasets ${labels} aren't stored datasets this scenario can use, so they weren't selected.`
}

/**
 * The scenario-specific parameters the launch form and the preset editor render, without the
 * common ones. Both forms share this one filter so a field hidden from one stays hidden from the other.
 */
export function scenarioDynamicParameters(scenario: RegisteredScenario): Parameter[] {
  return scenario.supported_parameters.filter(
    (parameter) => supportsParameter(scenario, parameter.name)
      && !COMMON_SCENARIO_PARAMETER_NAMES.has(parameter.name),
  )
}

/**
 * Whether a launch has datasets to prepare: dataset input, or default or fixed sources even without overrides.
 * A scan with neither, such as one using only inline seeds, keeps its eager launch.
 */
export function usesScenarioDatasets(scenario: RegisteredScenario, defaults: ScenarioDatasetSettings): boolean {
  return supportsParameter(scenario, 'seed_groups') || scenario.default_datasets.length > 0
    || defaults.required_datasets.length > 0 || defaults.dataset_names.length > 0
}

/**
 * The one effective launch configuration. The estimate and the run request are
 * both built from it, so the preview always describes what gets launched.
 */
export interface ScenarioLaunchInput {
  scenario: RegisteredScenario
  targetName: string
  adversarialTargetName: string
  scoringTargetName?: string
  techniques: string[]
  dynamicParameters: Parameter[]
  scenarioParamValues: Record<string, ParameterFormValue>
  /**
   * Preset values sent verbatim over the built form values: parameters the form has no
   * control for, and rendered ones whose field is untouched.
   */
  presetScenarioParams?: Record<string, unknown>
  seedGroupEdits: SeedGroupQuery
  /** The exact list, sent in place of the query; null while the form draws from datasets. */
  seedGroupList?: SeedGroupSelectionEntry[] | null
  /** What to write when the scan starts, sent in place of the query; null while the form doesn't generate. */
  seedGroupGeneration?: SeedGroupGenerationDraft | null
  /** Every dataset setting the table reports it can't use. */
  datasetProblems: readonly DatasetSettingProblem[]
  /**
   * Launch only: why the picker has fewer datasets than the scenario's declared minimum (see
   * `minimumSelectionMessage`). The estimate leaves it to the server, which may reject another field first.
   */
  datasetSelectionError?: string | null
  /** Why the linked dataset names can't launch; see `linkedDatasetProblem`. */
  linkedDatasetError?: string | null
  /** Save the run first and load its datasets while it starts, so Launch doesn't wait for providers. */
  prepareDatasetsInBackground?: boolean
  includeBaseline: boolean
  techniqueOverride?: TechniqueOverride | undefined
  techniqueEditError?: string | undefined
  supportsPrependedConversation?: boolean
  supportsPrompt?: boolean
  objectiveScorer?: RegisteredComponentReference | null
  scorerError?: string | undefined
  operationId: string | null
  maxConcurrency: number
  maxRetries: number
  labels: Record<string, string>
}

/** The launch form section a problem's Go to link moves to. */
export type LaunchProblemField = 'target' | 'scorer' | 'techniques' | 'datasets' | 'adversarialTarget'

/** One reason the form can't launch; a null field has no section to go to. */
export interface LaunchProblem {
  field: LaunchProblemField | null
  message: string
  /**
   * The datasets control that owns the problem: the picker for too few datasets, or the limit with an invalid
   * value. Without one, Go to datasets moves to the Datasets section.
   */
  datasetControl?: 'picker' | 'limit'
}

export type BuildEstimateRequestResult =
  | { ok: true, request: ScenarioRunSizeEstimateRequest }
  | { ok: false, problems: LaunchProblem[] }

export type BuildRunRequestResult =
  | { ok: true, request: RunScenarioRequest }
  | { ok: false, problems: LaunchProblem[] }

const PROBLEM_FIELD_ORDER: readonly (LaunchProblemField | null)[] = [
  'target', 'scorer', 'techniques', 'datasets', 'adversarialTarget', null,
]

/** Problems grouped by field in the list's order, keeping the order checks found them within each field. */
export function orderedProblems(problems: LaunchProblem[]): LaunchProblem[] {
  return [...problems].sort((left, right) =>
    PROBLEM_FIELD_ORDER.indexOf(left.field) - PROBLEM_FIELD_ORDER.indexOf(right.field))
}

/**
 * Why the technique selection can't launch, worded the same in the Techniques section and the launch list.
 * The server reads an empty technique list as the scenario's defaults, so sending one would run techniques the
 * operator didn't pick; an empty selection is refused instead.
 */
export function techniqueSelectionProblem(scenario: RegisteredScenario, techniques: readonly string[]): string | null {
  if (!supportsParameter(scenario, 'scenario_techniques')) return null
  if (techniques.length === 0) return 'Select at least one attack technique.'
  const limit = scenario.max_concrete_techniques
  if (limit != null && techniques.length > limit) return `Select at most ${limit} concrete technique(s).`
  return null
}

export function buildEstimateRequest({
  scenario,
  targetName,
  adversarialTargetName,
  scoringTargetName,
  techniques,
  dynamicParameters,
  scenarioParamValues,
  presetScenarioParams = {},
  seedGroupEdits,
  seedGroupList = null,
  seedGroupGeneration = null,
  datasetProblems,
  includeBaseline,
  techniqueOverride,
  techniqueEditError,
  supportsPrependedConversation = true,
  supportsPrompt = true,
  objectiveScorer,
  scorerError,
  linkedDatasetError,
}: ScenarioLaunchInput): BuildEstimateRequestResult {
  const problems: LaunchProblem[] = []
  const addProblem = (field: LaunchProblemField | null, message: string | null | undefined): void => {
    if (message) problems.push({ field, message })
  }
  // Without a dataset to draw from, a scenario that writes its own seed groups does that.
  const sendsQuery = supportsParameter(scenario, 'seed_groups') && seedGroupList === null && seedGroupGeneration === null
    && (!scenario.generates_default_seed_groups || (seedGroupEdits.dataset_names?.length ?? 0) > 0)
  addProblem('techniques', techniqueSelectionProblem(scenario, techniques))
  if (sendsQuery) {
    for (const problem of datasetProblems) problems.push({ field: 'datasets', ...problem })
  }
  if (seedGroupList?.length === 0) addProblem('datasets', 'Add at least one seed group.')
  const generated = seedGroupGeneration && parseGenerationDraft(seedGroupGeneration)
  for (const error of generated?.errors ?? []) addProblem('datasets', error)
  if (seedGroupGeneration?.targetName === '') addProblem('datasets', 'Select a generation target.')
  addProblem(null, linkedDatasetError)
  addProblem(null, techniqueEditError)
  addProblem('scorer', scorerError)

  let scenarioParams: Record<string, unknown> | null = null
  if (dynamicParameters.length > 0) {
    const history = scenarioParamValues.prepended_conversation_id
    const prompt = scenarioParamValues.prompt
    if (!supportsPrompt && typeof prompt === 'string' && prompt.trim()) {
      addProblem(null, 'This technique cannot send a separate prompt. Clear the prompt or select a compatible technique.')
    }
    if (!supportsPrependedConversation && typeof history === 'string' && history.trim()) {
      addProblem(null, 'This technique does not support a prepended conversation. Clear the saved conversation before launch.')
    }
    // Each parameter is built on its own, since the builder stops at its first failure and the list names them all.
    const built: Record<string, unknown> = {}
    for (const parameter of dynamicParameters) {
      if (!supportsPrependedConversation && CONVERSATION_PARAMETER_NAMES.has(parameter.name)) continue
      if (!supportsPrompt && parameter.name === 'prompt') continue
      const result = buildParametersFromForm([parameter], scenarioParamValues)
      if (result.ok) Object.assign(built, result.parameters)
      else addProblem(null, result.error)
    }
    if (Object.keys(built).length > 0) scenarioParams = built
  }

  if (problems.length > 0) return { ok: false, problems: orderedProblems(problems) }
  const request: ScenarioRunSizeEstimateRequest = {}
  if (scoringTargetName) request.scoring_target_name = scoringTargetName
  if (objectiveScorer) request.objective_scorer = objectiveScorer
  if (techniqueOverride) request.technique_override = techniqueOverride
  if (supportsParameter(scenario, 'scenario_techniques')) {
    request.techniques = techniques
  }
  if (supportsParameter(scenario, 'include_baseline')) {
    request.include_baseline = includeBaseline
  }
  if (supportsParameter(scenario, 'objective_target') && targetName) {
    request.target_name = targetName
  }
  if (scenario.uses_default_adversarial_target && adversarialTargetName) {
    request.adversarial_target_name = adversarialTargetName
  }
  if (seedGroupList !== null) {
    request.seed_groups = seedGroupList
  } else if (generated?.generation) {
    request.seed_groups = generated.generation
  } else if (sendsQuery && Object.keys(seedGroupEdits).length > 0) {
    request.seed_groups = seedGroupEdits
  }
  const sentPresetParams = Object.fromEntries(Object.entries(presetScenarioParams).filter(
    ([name]) => supportsPrependedConversation || !CONVERSATION_PARAMETER_NAMES.has(name),
  ))
  const mergedScenarioParams = Object.keys(sentPresetParams).length > 0
    ? { ...(scenarioParams ?? {}), ...sentPresetParams }
    : scenarioParams
  if (mergedScenarioParams) {
    request.scenario_params = mergedScenarioParams
  }
  return { ok: true, request }
}

/**
 * The run request is the estimate request plus the run-only settings, never a separate interpretation.
 * Every problem comes back at once, so Launch scan can list them all.
 */
export function buildRunRequest(input: ScenarioLaunchInput): BuildRunRequestResult {
  const problems: LaunchProblem[] = []
  if (supportsParameter(input.scenario, 'objective_target') && !input.targetName) {
    problems.push({ field: 'target', message: 'Select a target.' })
  }
  const estimateResult = buildEstimateRequest(input)
  if (!estimateResult.ok) problems.push(...estimateResult.problems)
  if (input.datasetSelectionError) {
    problems.push({ field: 'datasets', message: input.datasetSelectionError, datasetControl: 'picker' })
  }
  if (
    supportsParameter(input.scenario, 'max_concurrency') && (
      !Number.isInteger(input.maxConcurrency)
      || input.maxConcurrency < MIN_MAX_CONCURRENCY
      || input.maxConcurrency > MAX_MAX_CONCURRENCY
    )
  ) {
    problems.push({
      field: null,
      message: `Max concurrency must be an integer from ${MIN_MAX_CONCURRENCY} to ${MAX_MAX_CONCURRENCY}.`,
    })
  }
  if (
    supportsParameter(input.scenario, 'max_retries') && (
      !Number.isInteger(input.maxRetries)
      || input.maxRetries < MIN_MAX_RETRIES
      || input.maxRetries > MAX_MAX_RETRIES
    )
  ) {
    problems.push({
      field: null,
      message: `Max retries must be an integer from ${MIN_MAX_RETRIES} to ${MAX_MAX_RETRIES}.`,
    })
  }
  if (!estimateResult.ok || problems.length > 0) return { ok: false, problems: orderedProblems(problems) }

  const request: RunScenarioRequest = {
    scenario_name: input.scenario.scenario_name,
    ...estimateResult.request,
  }
  if (input.prepareDatasetsInBackground) request.prepare_in_background = true
  if (input.operationId) request.operation_id = input.operationId
  if (supportsParameter(input.scenario, 'max_concurrency')) {
    request.max_concurrency = input.maxConcurrency
  }
  if (supportsParameter(input.scenario, 'max_retries')) {
    request.max_retries = input.maxRetries
  }
  if (supportsParameter(input.scenario, 'memory_labels')) {
    request.labels = input.labels
  }
  return { ok: true, request }
}
