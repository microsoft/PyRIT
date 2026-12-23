import { counted } from '@/components/Datasets/datasetFacts'
import type {
  DatasetFetchPolicy,
  DatasetInfo,
  RegisteredScenario,
  ScenarioDatasetOptions,
  ScenarioDatasetRequest,
  ScenarioDatasetSettings,
  ScenarioDatasetSourceInput,
  ScenarioDatasetSourceSettings,
} from '@/types'

/** A limit control in the dataset table: Maximum objectives (`total`) or one dataset's objective limit. */
export type DatasetLimitKey = 'total' | `source:${string}`

/** One dataset setting that can't be used, with the limit control that owns it when a limit is the problem. */
export interface DatasetSettingProblem {
  message: string
  limitKey: DatasetLimitKey | null
}

/**
 * The scenario's declared dataset defaults, or a stand-in built from its legacy fields.
 *
 * A run's estimate projects these per selection; a form with no estimate in hand (the
 * preset editor) still needs the same baseline, so both read it from here rather than
 * each carrying its own copy of the fallback.
 */
export function scenarioDatasetDefaults(scenario: RegisteredScenario): ScenarioDatasetSettings {
  return scenario.dataset_defaults ?? {
    sources: scenario.default_datasets.map(
      (name) => ({ name, max_size: 'all', fetch: 'if_missing', configured_provider: false }),
    ),
    max_per_dataset: 'all',
    max_total: scenario.default_run_size.dataset_limit.value ?? 'all',
    fetch: 'if_missing',
    filters: {},
  }
}

/** The scenario's declared dataset capabilities, or a permissive stand-in when it declares none. */
export function scenarioDatasetOptions(scenario: RegisteredScenario): ScenarioDatasetOptions {
  return scenario.dataset_options ?? {
    mode: 'any',
    allowed_names: [],
    per_dataset_limit: true,
    total_limit: scenario.default_run_size.dataset_limit.state !== 'not_applicable',
    supports_overrides: true,
    filters: true,
  }
}

export function datasetTotalLimit(
  request: ScenarioDatasetRequest, defaults: ScenarioDatasetSettings,
): ScenarioDatasetSettings['max_total'] {
  return typeof request.max_total === 'number' || request.max_total === 'all'
    ? request.max_total : defaults.max_total
}

/**
 * The scanner's two loading choices: Cached (`if_missing`) unless the scan regenerates (`always`). A request
 * that leaves the policy unset runs with the scenario's default, so the choice shows that default.
 */
export function datasetLoadingChoice(
  request: ScenarioDatasetRequest, defaults: ScenarioDatasetSettings,
): Exclude<DatasetFetchPolicy, 'never'> {
  const policy = request.fetch && request.fetch !== 'default' ? request.fetch : defaults.fetch
  return policy === 'always' ? 'always' : 'if_missing'
}

/**
 * A saved dataset request as the scanner sends it: only the scan-level policy. The deprecated
 * per-source `fetch` is dropped and `never` reads as Cached, so the form shows what it launches.
 */
export function withScanLevelLoading(request: ScenarioDatasetRequest): ScenarioDatasetRequest {
  const result: ScenarioDatasetRequest = { ...request }
  if (request.sources) {
    result.sources = request.sources.map((source) => {
      const kept: ScenarioDatasetSourceInput = { ...source }
      delete kept.fetch
      return kept
    })
  }
  if (request.fetch === 'never') result.fetch = 'if_missing'
  return result
}

function datasetCanDownload(
  dataset: DatasetInfo | undefined, settings: ScenarioDatasetSourceSettings | undefined,
): boolean {
  return Boolean(dataset?.provider_available || settings?.configured_provider)
}

/**
 * Whether Regenerate gets a fresh copy of a dataset: from a registered or configured provider, or by
 * generating it again with its saved settings.
 */
export function datasetCanRefresh(
  dataset: DatasetInfo | undefined, settings: ScenarioDatasetSourceSettings | undefined,
): boolean {
  return datasetCanDownload(dataset, settings) || Boolean(dataset?.regeneration_available)
}

/** Whether Regenerate generates a dataset again with its saved settings, because no provider downloads it. */
export function datasetRegenerates(
  dataset: DatasetInfo | undefined, settings: ScenarioDatasetSourceSettings | undefined,
): boolean {
  return Boolean(dataset?.regeneration_available) && !datasetCanDownload(dataset, settings)
}

/**
 * The selected datasets a load can't fetch: not stored and with nothing to download them from. A load plans the
 * whole selection, so any one of them fails it before anything is fetched. None are reported while the catalog
 * listing is loading or has failed, because a dataset it doesn't list yet may still be stored.
 */
export function datasetsNeedingImport(
  names: readonly string[], datasets: DatasetInfo[],
  settingsFor: (name: string) => ScenarioDatasetSourceSettings | undefined, listingReady: boolean,
): string[] {
  if (!listingReady) return []
  return names.filter((name) => {
    const dataset = datasets.find((item) => item.name === name)
    return !dataset?.loaded && !datasetCanRefresh(dataset, settingsFor(name))
  })
}

export function parseCaseLimit(text: string): number | null {
  const value = text.trim()
  const number = Number(value)
  return /^\d+$/.test(value) && Number.isSafeInteger(number) && number > 0 ? number : null
}

export function datasetSize(
  dataset: DatasetInfo | undefined, limit: ScenarioDatasetSettings['max_total'],
): string {
  const count = dataset?.loaded ? dataset.seed_group_count : null
  if (limit === 'all') return count != null
    ? counted(count, 'seed group')
    : dataset?.loaded ? 'Loaded' : 'Not loaded'
  return count != null
    ? `Up to ${Math.min(limit, count).toLocaleString()} of ${count.toLocaleString()}`
    : `Up to ${limit.toLocaleString()}`
}

export function datasetChoices(
  datasets: DatasetInfo[], defaults: ScenarioDatasetSourceSettings[], options: ScenarioDatasetOptions,
): string[] {
  const names = new Set([...datasets.map((item) => item.name), ...defaults.map((item) => item.name)])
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
