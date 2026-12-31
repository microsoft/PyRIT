import { getInitialFormValues, type ParameterFormValue } from '@/components/Parameters/parameterForm'
import type {
  Parameter,
  RegisteredScenario,
  RunScenarioRequest,
  ScenarioPresetResponse,
  ScenarioTechniqueSummary,
  SeedGroupQuery,
  TargetInstance,
} from '@/types'
import { exactSeedGroup, type ExactSeedGroup } from '@/components/Datasets/exactSeedGroups'
import { sameTarget } from '@/utils/targetIdentity'

import type { DatasetSettingProblem } from './datasetPresentation'
import { copiedErrorSetting, type ScenarioErrorSetting } from './scenarioErrorSetting'
import { DEFAULT_MAX_CONCURRENCY } from './scenarioLaunchRequest'
import { generationDraft, savedGeneration, type SeedGroupGenerationDraft } from './seedGroupGeneration'

export interface TechniqueOptions {
  techniques: ScenarioTechniqueSummary[]
  defaultTechniques: string[]
}

export function uniqueTechniqueOptions(scenario: RegisteredScenario): TechniqueOptions {
  const aggregateNames = new Set(scenario.aggregate_techniques)
  const summariesByName = new Map(
    scenario.technique_summaries.map((summary) => [summary.name, summary]),
  )
  const techniques: ScenarioTechniqueSummary[] = []
  const seen = new Set<string>()
  for (const name of scenario.all_techniques) {
    if (!aggregateNames.has(name) && !seen.has(name)) {
      techniques.push(summariesByName.get(name) ?? { name, description: null, tags: [] })
      seen.add(name)
    }
  }
  const concreteNames = new Set(techniques.map((technique) => technique.name))
  const defaultTechniques = scenario.default_techniques.filter((name) => concreteNames.has(name))
  if (defaultTechniques.length === 0 && concreteNames.has(scenario.default_technique)) {
    defaultTechniques.push(scenario.default_technique)
  }
  return { techniques, defaultTechniques }
}

export interface SelectableTechnique extends ScenarioTechniqueSummary {
  isBaseline: boolean
  disabled: boolean
}

/** Where a scan gets its seed groups: drawn from datasets, a list that all runs, or written when it starts. Only the open tab's are sent. */
export type SeedGroupTab = 'random' | 'exact' | 'generate'

/**
 * The ways a scenario can take its seed groups. A preset can't hold an exact list. The selected tab always shows,
 * so a saved choice the scenario can't use can be left for one that it can.
 */
export function scenarioSeedGroupTabs(
  scenario: RegisteredScenario, { exactList, selected }: { exactList: boolean, selected: SeedGroupTab },
): SeedGroupTab[] {
  const usable = {
    random: true,
    exact: exactList && scenario.exact_selection.unsupported_reason === null,
    generate: scenario.seed_group_generators.length > 0,
  }
  return (['random', 'exact', 'generate'] as const).filter((tab) => usable[tab] || tab === selected)
}

/** The related launch-form fields that change together through explicit actions. */
export interface ScenarioLaunchFormState {
  targetName: string
  adversarialTargetName: string
  selectedTechniques: string[]
  baselineChecked: boolean
  seedGroupTab: SeedGroupTab
  seedGroupEdits: SeedGroupQuery
  exactSeedGroups: readonly ExactSeedGroup[]
  generation: SeedGroupGenerationDraft
  datasetProblems: DatasetSettingProblem[]
  maxConcurrency: number
  /** Null leaves it to the server, whose initializers may set one. */
  scenarioErrorPolicy: ScenarioErrorSetting | null
  scenarioParamValues: Record<string, ParameterFormValue>
}

/** Technique selection rules fixed for one scenario. */
export interface ScenarioLaunchFormRules {
  /** Concrete technique names in display order. */
  techniqueNames: string[]
  maxConcreteTechniques: number | null
  singleTechnique: boolean
  /** Seeded preset tokens with no checkbox of their own; kept verbatim across reselection. */
  presetTokens?: ReadonlySet<string>
}

export type ScenarioLaunchFormAction =
  | { type: 'setTarget', name: string }
  | { type: 'setAdversarialTarget', name: string }
  | { type: 'setTechnique', name: string, checked: boolean }
  | { type: 'replaceTechniques', names: string[] }
  | { type: 'keepAvailableTechniques' }
  | { type: 'setBaseline', checked: boolean }
  | { type: 'toggleTag', memberNames: string[], includesBaseline: boolean, select: boolean }
  | { type: 'clearTechniques', includesBaseline: boolean }
  | { type: 'setSeedGroupEdits', edits: SeedGroupQuery }
  | { type: 'setSeedGroupTab', tab: SeedGroupTab }
  | { type: 'changeExactSeedGroups', change: (seedGroups: readonly ExactSeedGroup[]) => readonly ExactSeedGroup[] }
  | { type: 'setGeneration', generation: SeedGroupGenerationDraft }
  | { type: 'setDatasetProblems', problems: DatasetSettingProblem[] }
  | { type: 'setMaxConcurrency', value: number }
  | { type: 'setScenarioErrorPolicy', policy: ScenarioErrorSetting | null }
  | { type: 'setParam', name: string, value: ParameterFormValue }
  | { type: 'clearPrependedConversation' }

interface InitialFormInput {
  scenario: RegisteredScenario
  targets: TargetInstance[]
  defaultObjectiveTarget: TargetInstance | null
  adversarialTargets: TargetInstance[]
  defaultAdversarialTarget: TargetInstance | null
  defaultTechniques: string[]
  dynamicParameters: Parameter[]
  initialConversationId: string
  /** The preset pre-filling the form, or null for none. Seeds initial state only. */
  preset?: ScenarioPresetResponse | null
  /** Techniques already resolved from the preset; falls back to the scenario defaults. */
  seededTechniques?: string[]
  /** A saved run to start from. Its values win over the preset's. Seeds initial state only. */
  initialRun?: RunScenarioRequest | undefined
  /**
   * Dataset names a link preselected. When given, they replace the datasets from the saved run or preset, and the
   * form opens on them; the query's other settings, such as the maximum, still apply.
   */
  datasetNames?: readonly string[]
}

function defaultTargetName(target: TargetInstance | null, available: TargetInstance[]): string {
  return target && available.some((candidate) => sameTarget(candidate, target)) ? target.target_registry_name : ''
}

function initialSeedGroups(
  saved: RunScenarioRequest['seed_groups'],
  datasetNames: readonly string[] | undefined,
  generators: readonly string[],
): Pick<ScenarioLaunchFormState, 'seedGroupTab' | 'seedGroupEdits' | 'exactSeedGroups' | 'generation'> {
  const generation = savedGeneration(saved)
  const query = saved && !Array.isArray(saved) && !('generator' in saved) ? saved : {}
  const savedTab = generation ? 'generate' : Array.isArray(saved) ? 'exact' : 'random'
  return {
    seedGroupTab: datasetNames === undefined ? savedTab : 'random',
    seedGroupEdits: datasetNames === undefined ? query : { ...query, dataset_names: [...datasetNames] },
    exactSeedGroups: Array.isArray(saved) ? saved.map((entry) => exactSeedGroup(entry)) : [],
    generation: generationDraft(generation, generators),
  }
}

export function initialScenarioLaunchForm({
  scenario,
  targets,
  defaultObjectiveTarget,
  adversarialTargets,
  defaultAdversarialTarget,
  defaultTechniques,
  dynamicParameters,
  initialConversationId,
  preset = null,
  seededTechniques,
  initialRun,
  datasetNames,
}: InitialFormInput): ScenarioLaunchFormState {
  return {
    targetName: initialRun ? initialRun.target_name ?? '' : defaultTargetName(defaultObjectiveTarget, targets),
    adversarialTargetName: initialRun
      ? initialRun.adversarial_target_name ?? ''
      : defaultTargetName(defaultAdversarialTarget, adversarialTargets),
    selectedTechniques: seededTechniques ?? defaultTechniques,
    baselineChecked: scenario.baseline_policy !== 'forbidden'
      && (initialRun?.include_baseline ?? preset?.preset.include_baseline ?? scenario.include_baseline_by_default),
    ...initialSeedGroups(
      initialRun?.seed_groups ?? preset?.preset.seed_groups, datasetNames, scenario.seed_group_generators,
    ),
    datasetProblems: [],
    maxConcurrency: initialRun?.max_concurrency ?? DEFAULT_MAX_CONCURRENCY,
    scenarioErrorPolicy: copiedErrorSetting(initialRun),
    scenarioParamValues: getInitialFormValues(dynamicParameters, {
      ...(preset?.preset.scenario_params ?? {}),
      ...(initialRun?.scenario_params ?? {}),
      ...(initialConversationId ? { prepended_conversation_id: initialConversationId } : {}),
    }),
  }
}

/** True when selecting every named technique would go over the scenario's technique limit. */
export function exceedsTechniqueLimit(
  selected: string[],
  added: Iterable<string>,
  maxConcreteTechniques: number | null,
): boolean {
  return maxConcreteTechniques != null && new Set([...selected, ...added]).size > maxConcreteTechniques
}

function selectTechnique(
  current: string[],
  name: string,
  checked: boolean,
  rules: ScenarioLaunchFormRules,
): string[] {
  if (!checked) return current.filter((selected) => selected !== name)
  if (rules.singleTechnique) return [name]
  if (rules.maxConcreteTechniques != null && current.length >= rules.maxConcreteTechniques) return current
  return current.includes(name) ? current : [...current, name]
}

export function reduceScenarioLaunchForm(
  state: ScenarioLaunchFormState,
  action: ScenarioLaunchFormAction,
  rules: ScenarioLaunchFormRules,
): ScenarioLaunchFormState {
  switch (action.type) {
    case 'setTarget':
      return { ...state, targetName: action.name }
    case 'setAdversarialTarget':
      return { ...state, adversarialTargetName: action.name }
    case 'setTechnique':
      return { ...state, selectedTechniques: selectTechnique(state.selectedTechniques, action.name, action.checked, rules) }
    case 'replaceTechniques':
      return { ...state, selectedTechniques: action.names }
    case 'keepAvailableTechniques':
      return {
        ...state,
        selectedTechniques: state.selectedTechniques.filter((name) =>
          rules.techniqueNames.includes(name) || rules.presetTokens?.has(name)),
      }
    case 'setBaseline':
      return { ...state, baselineChecked: action.checked }
    case 'toggleTag': {
      if (action.select && exceedsTechniqueLimit(state.selectedTechniques, action.memberNames, rules.maxConcreteTechniques)) {
        return state
      }
      const selected = new Set(state.selectedTechniques)
      for (const name of action.memberNames) {
        if (action.select) selected.add(name)
        else selected.delete(name)
      }
      return {
        ...state,
        selectedTechniques: [
          ...rules.techniqueNames.filter((name) => selected.has(name)),
          ...state.selectedTechniques.filter((name) =>
            rules.presetTokens?.has(name) && !rules.techniqueNames.includes(name)),
        ],
        baselineChecked: action.includesBaseline ? action.select : state.baselineChecked,
      }
    }
    case 'clearTechniques':
      return {
        ...state,
        selectedTechniques: [],
        baselineChecked: action.includesBaseline ? false : state.baselineChecked,
      }
    case 'setSeedGroupEdits':
      return { ...state, seedGroupEdits: action.edits }
    case 'setSeedGroupTab':
      return { ...state, seedGroupTab: action.tab }
    case 'changeExactSeedGroups':
      return { ...state, exactSeedGroups: action.change(state.exactSeedGroups) }
    case 'setGeneration':
      return { ...state, generation: action.generation }
    case 'setDatasetProblems':
      return { ...state, datasetProblems: action.problems }
    case 'setMaxConcurrency':
      return { ...state, maxConcurrency: action.value }
    case 'setScenarioErrorPolicy':
      return { ...state, scenarioErrorPolicy: action.policy }
    case 'setParam':
      return { ...state, scenarioParamValues: { ...state.scenarioParamValues, [action.name]: action.value } }
    case 'clearPrependedConversation':
      return {
        ...state,
        scenarioParamValues: {
          ...state.scenarioParamValues,
          prepended_conversation_id: '',
          apply_converters_to_prepended_history: 'false',
        },
      }
  }
}
