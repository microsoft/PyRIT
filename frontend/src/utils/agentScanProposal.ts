import type { AgentCall, AgentScanEstimate } from '@/types'

/** The registered operation that starts a scan; its request body is the call's `arguments.body`. */
export const SCAN_OPERATION = 'start_scenario_run'

const SCENARIO_DEFAULT = 'Scenario default'
// Fields that change neither what runs nor how it's scored, so the card leaves them out.
const UNSHOWN_FIELDS: ReadonlySet<string> = new Set(['max_retries', 'prepare_in_background'])
// Fields the card shows in a row of their own or within another row.
const DESCRIBED_FIELDS: ReadonlySet<string> = new Set([
  'scenario_name', 'target_name', 'techniques', 'datasets', 'dataset_names', 'max_dataset_size', 'dataset_filters',
  'include_baseline', 'max_concurrency', 'adversarial_target_name', 'scoring_target_name', 'initializers',
  'initializer_args', 'scenario_params', 'scenario_result_id', 'operation_id', 'labels', 'technique_override',
  'objective_scorer', 'seed_group_selection', 'example_selection',
])
// How the legacy `example_selection` names a stored entry's dataset.
const NAMED_DATASET_KEY = 'dataset:named:'
const UNNAMED_DATASET_KEY = 'dataset:unnamed'
const UNNAMED_DATASET = 'seeds without a dataset name'

type Row = readonly [string, string]

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return typeof value === 'object' && value !== null && !Array.isArray(value) ? value as Record<string, unknown> : undefined
}

function strings(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item: unknown): item is string => typeof item === 'string') : []
}

/** A value as words: lists joined by commas, and objects as `name: value` pairs. */
function readable(value: unknown): string {
  if (typeof value === 'string') return value
  if (Array.isArray(value)) return value.map(readable).join(', ')
  const record = asRecord(value)
  if (record) return Object.entries(record).map(([name, item]: [string, unknown]) => `${name}: ${readable(item)}`).join(', ')
  return String(value)
}

/** A row for a field the request sets, or none. */
function row(label: string, value: unknown): Row[] {
  if (value === undefined || value === null || value === '') return []
  const record = asRecord(value)
  if ((Array.isArray(value) && value.length === 0) || (record && Object.keys(record).length === 0)) return []
  return [[label, readable(value)]]
}

/**
 * A dataset limit as the scan route reads it, trimmed and lowercased with integer strings as numbers: a number,
 * `all`, or `default` for the scenario's own, as when unset; null for a value it reads as none of these.
 */
function limit(value: unknown): number | 'all' | 'default' | null {
  const read = typeof value === 'string' ? value.trim().toLowerCase() : value
  if (read === undefined || read === null || read === '' || read === 'default') return 'default'
  if (read === 'all') return 'all'
  if (typeof read === 'number') return Number.isInteger(read) ? read : null
  // Python's int() also reads a sign, leading zeros, and digit-separating underscores.
  return typeof read === 'string' && /^[+-]?\d+(_\d+)*$/.test(read) ? Number(read.replace(/_/g, '')) : null
}

/** A limit in words, nothing for the scenario's default, or the value as written when it can't be read. */
function limitWords(value: unknown, label: string, words: (read: number | 'all') => string): string[] {
  const read = limit(value)
  if (read === 'default') return []
  return [read === null ? `${label}: ${readable(value)}` : words(read)]
}

/** A fetch policy as the scan route reads it, trimmed and lowercased; undefined when left to the scenario. */
function fetchPolicy(value: unknown): unknown {
  const read = typeof value === 'string' ? value.trim().toLowerCase() : value
  return read === null || read === '' || read === 'default' ? undefined : read
}

/**
 * Each dataset source's name, with its limit and any other setting it makes in parentheses, so Start never runs a
 * source setting the card doesn't show.
 */
function datasetNames(request: Record<string, unknown>, datasets: Record<string, unknown> | undefined): string[] {
  const sources = Array.isArray(datasets?.sources) ? datasets.sources.map(asRecord) : []
  const named = sources.flatMap((source: Record<string, unknown> | undefined): string[] => {
    if (typeof source?.name !== 'string') return []
    const { max_size: maxSize, fetch: sourceFetch, ...others } = source
    const fetched = fetchPolicy(sourceFetch)
    const settings = [
      ...limitWords(maxSize, 'limit', (read: number | 'all') => (read === 'all' ? 'all' : `at most ${read}`)),
      ...(fetched === undefined ? [] : [`fetch: ${readable(fetched)}`]),
      ...Object.entries(others)
        .filter(([name, value]: [string, unknown]) => name !== 'name' && value != null)
        .map(([name, value]: [string, unknown]) => `${name}: ${readable(value)}`),
    ]
    return [settings.length > 0 ? `${source.name} (${settings.join(', ')})` : source.name]
  })
  return named.length > 0 ? named : strings(request.dataset_names)
}

function seedGroups(count: number): string {
  return `${count} ${count === 1 ? 'seed group' : 'seed groups'}`
}

/**
 * The exact seed groups a request runs in place of its scenario's datasets, under `seed_group_selection` or the
 * legacy `example_selection` an older backend reads; undefined when it lists none.
 */
function exactSeedGroups(request: Record<string, unknown>): unknown[] | undefined {
  const lists = [asRecord(request.seed_group_selection)?.seed_groups, asRecord(request.example_selection)?.examples]
    .filter((list: unknown): list is unknown[] => Array.isArray(list))
  return lists.length > 0 ? lists.flat() : undefined
}

/** A stored entry's dataset, by its `dataset_name` or legacy `selection_key`; an entry of another shape as written. */
function storedDataset(entry: unknown): string {
  const record = asRecord(entry)
  if (record && 'dataset_name' in record) {
    return typeof record.dataset_name === 'string' ? record.dataset_name : UNNAMED_DATASET
  }
  const key = record?.selection_key
  if (typeof key !== 'string') return readable(entry)
  if (key === UNNAMED_DATASET_KEY) return UNNAMED_DATASET
  return key.startsWith(NAMED_DATASET_KEY) ? key.slice(NAMED_DATASET_KEY.length) : key
}

/** Each dataset stored entries come from, in list order, with how many of its seed groups run. */
function storedSources(entries: readonly unknown[]): string[] {
  const counts = new Map<string, number>()
  for (const entry of entries) {
    const dataset = storedDataset(entry)
    counts.set(dataset, (counts.get(dataset) ?? 0) + 1)
  }
  return [...counts].map(([dataset, count]: [string, number]) => `${dataset} (${seedGroups(count)})`)
}

/** A typed seed group's objective, with its harm categories and how many turns it sends. */
function typedSeedGroup(entry: Record<string, unknown>): string {
  const harms = strings(entry.harm_categories)
  const turns = Array.isArray(entry.turns) ? entry.turns.length : 0
  const details = [
    ...(harms.length > 0 ? [harms.join(', ')] : []),
    ...(turns > 0 ? [`${turns} ${turns === 1 ? 'turn' : 'turns'}`] : []),
  ]
  const objective = readable(entry.objective)
  return details.length > 0 ? `${objective} (${details.join(' · ')})` : objective
}

/** The objective limits, or the exact seed groups, then the baseline when the request sets it, and the concurrency. */
function objectives(
  request: Record<string, unknown>, datasets: Record<string, unknown> | undefined, exactCount: number | undefined,
  routeConcurrency: number | undefined,
): string {
  const limits = [
    ...(exactCount === undefined ? [] : [`exactly ${seedGroups(exactCount)}`]),
    ...limitWords(datasets?.max_per_dataset, 'per-dataset limit',
      (read: number | 'all') => (read === 'all' ? 'all per dataset' : `${read} per dataset`)),
    ...limitWords(datasets?.max_total ?? request.max_dataset_size, 'total limit',
      (read: number | 'all') => (read === 'all' ? 'all objectives' : `${read} in total`)),
  ]
  const concurrency = typeof request.max_concurrency === 'number' ? request.max_concurrency : routeConcurrency
  const parts = [
    ...(limits.length > 0 ? limits : [SCENARIO_DEFAULT]),
    ...(typeof request.include_baseline === 'boolean'
      ? [request.include_baseline ? 'with baseline' : 'without baseline'] : []),
    ...(concurrency === undefined ? [] : [`${concurrency} at a time`]),
  ]
  const line = parts.join(' · ')
  return line.charAt(0).toUpperCase() + line.slice(1)
}

/** Each initializer, with its arguments in parentheses. */
function initializers(request: Record<string, unknown>): string[] {
  const args = asRecord(request.initializer_args) ?? {}
  const names = [...new Set([...strings(request.initializers), ...Object.keys(args)])]
  return names.map((name: string) => {
    const nameArgs = asRecord(args[name])
    return nameArgs && Object.keys(nameArgs).length > 0 ? `${name} (${readable(nameArgs)})` : name
  })
}

/** The technique an override edits and the fields it changes; an override of another shape as written. */
function techniqueOverride(value: unknown): unknown {
  const override = asRecord(value)
  if (typeof override?.source_name !== 'string') return value
  const changed = Object.keys(asRecord(override.changes) ?? {})
  return changed.length > 0 ? `${override.source_name}, changing ${changed.join(', ')}` : override.source_name
}

/** The scorer's registry name; a reference of another shape as written. */
function scorerName(value: unknown): unknown {
  const name = asRecord(value)?.registry_name
  return typeof name === 'string' ? name : value
}

/** The scan request a proposed `start_scenario_run` call runs. */
export function scanRequest(call: AgentCall): Record<string, unknown> {
  return asRecord(call.arguments.body) ?? {}
}

/** The scenario a proposed request runs and its target, in one line. */
export function scanHeadline(request: Record<string, unknown>): string {
  const scenario = typeof request.scenario_name === 'string' ? request.scenario_name : 'Scan'
  return typeof request.target_name === 'string' ? `${scenario} on ${request.target_name}` : scenario
}

function attacks(count: number): string {
  return `${count} ${count === 1 ? 'attack' : 'attacks'}`
}

/** How many attacks a proposed scan runs, with any range and note, as the backend estimated it. */
export function describeScanEstimate(estimate: AgentScanEstimate): string {
  const { estimated_attack_count: count, minimum_attack_count: minimum, maximum_attack_count: maximum, note } = estimate
  const range = minimum != null && maximum != null && minimum !== maximum ? `${minimum}–${maximum}` : null
  const prefix = estimate.status === 'exact' ? '' : 'About '
  const amount = count !== null ? `${prefix}${attacks(count)}${range === null ? '' : ` (${range})`}`
    : range !== null ? `${range} attacks` : `Not estimated (${estimate.status})`
  return note ? `${amount} · ${note}` : amount
}

/**
 * What a proposed `start_scenario_run` request runs, as label and value rows: its scenario, target,
 * techniques, datasets, and objectives, then a row for each other setting it makes. Limits and fetch
 * policies are read as the scan route reads them, and a value the card can't read is shown as written. A
 * field the request leaves out uses the scenario's default and adds no row, except the concurrency the route
 * runs a new scan at, which the review gives. An unknown field is still listed, so Start never runs a setting
 * the card doesn't show. Start sets the operator label itself. An exact list of seed groups replaces the
 * scenario's datasets, so its stored entries are counted by dataset and its typed ones listed by objective.
 */
export function describeScanRequest(request: Record<string, unknown>, review: AgentCall['review'] = {}): Row[] {
  const datasets = asRecord(request.datasets)
  const techniques = strings(request.techniques)
  const exact = exactSeedGroups(request)
  // Told apart as the backend tells them, by whether the entry has an objective.
  const typed: Array<Record<string, unknown>> = []
  const stored: unknown[] = []
  for (const entry of exact ?? []) {
    const record = asRecord(entry)
    if (record !== undefined && 'objective' in record) typed.push(record)
    else stored.push(entry)
  }
  const names = [...datasetNames(request, datasets), ...storedSources(stored)]
  const datasetFetch = fetchPolicy(datasets?.fetch)
  const labels = Object.fromEntries(
    Object.entries(asRecord(request.labels) ?? {}).filter(([label]: [string, unknown]) => label !== 'operator'),
  )
  const unknown = Object.entries(request).filter(([name, value]: [string, unknown]) =>
    !DESCRIBED_FIELDS.has(name) && !UNSHOWN_FIELDS.has(name) && value !== undefined && value !== null)
  return [
    ['Scenario', typeof request.scenario_name === 'string' ? request.scenario_name : 'Not set'],
    ['Target', typeof request.target_name === 'string' ? request.target_name : 'Not set'],
    ['Techniques', techniques.length > 0 ? techniques.join(', ') : SCENARIO_DEFAULT],
    ['Datasets', names.length > 0 ? names.join(', ') : exact ? 'None' : SCENARIO_DEFAULT],
    ['Objectives', objectives(request, datasets, exact?.length, review.max_concurrency)],
    ...row('Typed seed groups', typed.map(typedSeedGroup).join('\n')),
    ...row('Dataset filters', datasets?.filters ?? request.dataset_filters),
    ...(datasetFetch === 'always' ? [['Refresh datasets', 'Yes'] as const] : row('Dataset fetch', datasetFetch)),
    ...row('Technique override', techniqueOverride(request.technique_override)),
    ...row('Objective scorer', scorerName(request.objective_scorer)),
    ...row('Adversarial target', request.adversarial_target_name),
    ...row('Scoring target', request.scoring_target_name),
    ...row('Initializers', initializers(request)),
    ...row('Scenario parameters', request.scenario_params),
    ...row('Resumes scan', request.scenario_result_id),
    ...row('Operation', request.operation_id),
    ...row('Labels', labels),
    ...row('Other settings', Object.fromEntries(unknown)),
  ]
}
