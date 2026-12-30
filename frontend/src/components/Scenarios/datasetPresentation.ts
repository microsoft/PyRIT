import { counted } from '@/components/Datasets/datasetFacts'
import type {
  DatasetInfo,
  RegisteredScenario,
  ScenarioDatasetOptions,
  ScenarioDatasetSettings,
  ScenarioRunSizeEstimateResponse,
  SeedGroupQuery,
} from '@/types'

/** One dataset setting that can't be used, naming the limit control when the limit is the problem. */
export interface DatasetSettingProblem {
  message: string
  datasetControl?: 'limit'
}

/**
 * The scenario's declared dataset defaults, or a stand-in built from its legacy fields.
 *
 * A run's estimate projects these per selection. Until a form has one, the scenario's default run stands in, so
 * the launch form and the preset editor read both from here rather than each carrying its own copy.
 */
export function scenarioDatasetDefaults(
  scenario: RegisteredScenario, estimate: ScenarioRunSizeEstimateResponse | null = null,
): ScenarioDatasetSettings {
  const defaults = estimate?.dataset_defaults ?? scenario.dataset_defaults ?? {
    required_datasets: [],
    dataset_names: scenario.default_datasets,
    harm_categories: [],
    data_types: [],
    max_seed_groups: scenario.default_run_size.dataset_limit.value ?? 'all',
  }
  // A selection can need only some of the datasets the scenario lists as required.
  const required = (estimate ?? scenario.default_run_size).effective_datasets?.required_datasets
  return { ...defaults, required_datasets: required ?? defaults.required_datasets }
}

/** The scenario's declared dataset capabilities, or a permissive stand-in when it declares none. */
export function scenarioDatasetOptions(scenario: RegisteredScenario): ScenarioDatasetOptions {
  return scenario.dataset_options ?? {
    mode: 'any',
    allowed_names: [],
    total_limit: scenario.default_run_size.dataset_limit.state !== 'not_applicable',
    supports_overrides: true,
    filters: true,
  }
}

export function datasetTotalLimit(
  query: SeedGroupQuery, defaults: ScenarioDatasetSettings,
): ScenarioDatasetSettings['max_seed_groups'] {
  return query.max_seed_groups ?? defaults.max_seed_groups
}

/** The datasets a query reads: the scenario's required ones, then the query's, or else the default ones. */
export function queriedDatasetNames(query: SeedGroupQuery, defaults: ScenarioDatasetSettings): string[] {
  const chosen = query.dataset_names ?? defaults.dataset_names
  return [...defaults.required_datasets, ...chosen.filter((name) => !defaults.required_datasets.includes(name))]
}

/** Whether a dataset that isn't stored can be loaded from a registered provider. */
export function datasetHasProvider(dataset: DatasetInfo | undefined): boolean {
  return Boolean(dataset?.provider_available)
}

/**
 * The selected datasets a load can't fetch: not stored and with nothing to download them from. A load plans the
 * whole selection, so any one of them fails it before anything is fetched. None are reported while the catalog
 * listing is loading or has failed, because a dataset it doesn't list yet may still be stored.
 */
export function datasetsNeedingImport(
  names: readonly string[], datasets: DatasetInfo[], listingReady: boolean,
): string[] {
  if (!listingReady) return []
  return names.filter((name) => {
    const dataset = datasets.find((item) => item.name === name)
    return !dataset?.loaded && !datasetHasProvider(dataset)
  })
}

export function parseCaseLimit(text: string): number | null {
  const value = text.trim()
  const number = Number(value)
  return /^\d+$/.test(value) && Number.isSafeInteger(number) && number > 0 ? number : null
}

export function datasetSize(dataset: DatasetInfo | undefined): string {
  if (!dataset?.loaded) return 'Not loaded'
  return dataset.seed_group_count != null ? counted(dataset.seed_group_count, 'seed group') : 'Loaded'
}

export function datasetChoices(
  datasets: DatasetInfo[], defaults: readonly string[], options: ScenarioDatasetOptions,
): string[] {
  const names = new Set([...datasets.map((item) => item.name), ...defaults])
  return [...names].filter((name) => options.mode === 'any' || options.allowed_names.includes(name)).sort()
}

const ORIGIN_LABELS: Readonly<Record<string, string>> = {
  generated: 'Generated',
  local: 'Local files',
  remote: 'Remote provider',
  user: 'User',
  unknown: 'Unknown',
}

/** The display name of a seed origin, shared by the dataset catalog and the scanner. */
export function datasetOriginLabel(origin: string): string {
  return ORIGIN_LABELS[origin] ?? origin
}

export function datasetNameWithOrigin(name: string, dataset: DatasetInfo | undefined): string {
  const origins = [...new Set(dataset?.origins ?? [])]
  return `${name} (${(origins.length > 0 ? origins : ['unknown']).map(datasetOriginLabel).join(', ')})`
}

export function datasetFacts(datasets: DatasetInfo[], names: string[]) {
  const loaded = datasets.filter((item) => item.loaded && names.includes(item.name))
  return {
    loaded,
    allLoaded: names.length > 0 && loaded.length === names.length,
  }
}
