const SCENARIO_DEFAULT = 'Scenario default'
// Fields that change neither what runs nor how it's scored, so the card leaves them out.
const UNSHOWN_FIELDS: ReadonlySet<string> = new Set(['max_retries', 'prepare_in_background'])
// Fields the card shows in a row of their own or within another row.
const DESCRIBED_FIELDS: ReadonlySet<string> = new Set([
  'scenario_name', 'target_name', 'techniques', 'datasets', 'dataset_names', 'max_dataset_size', 'dataset_filters',
  'include_baseline', 'max_concurrency', 'adversarial_target_name', 'scoring_target_name', 'initializers',
  'initializer_args', 'scenario_params', 'scenario_result_id', 'operation_id', 'labels', 'technique_override',
  'objective_scorer',
])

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

/** A dataset limit as the request gives it: a number, `all`, or `default` for the scenario's. */
function limit(value: unknown): number | 'all' | null {
  if (typeof value === 'number') return value
  return value === 'all' ? 'all' : null
}

function datasetNames(request: Record<string, unknown>, datasets: Record<string, unknown> | undefined): string[] {
  const sources = Array.isArray(datasets?.sources) ? datasets.sources.map(asRecord) : []
  const named = sources.flatMap((source: Record<string, unknown> | undefined): string[] => {
    if (typeof source?.name !== 'string') return []
    const sourceLimit = limit(source.max_size)
    if (sourceLimit === null) return [source.name]
    return [sourceLimit === 'all' ? `${source.name} (all)` : `${source.name} (at most ${sourceLimit})`]
  })
  return named.length > 0 ? named : strings(request.dataset_names)
}

/** The objective limits, then the baseline and concurrency when the request sets them. */
function objectives(request: Record<string, unknown>, datasets: Record<string, unknown> | undefined): string {
  const perDataset = limit(datasets?.max_per_dataset)
  const total = limit(datasets?.max_total ?? request.max_dataset_size)
  const limits = [
    ...(perDataset === null ? [] : [perDataset === 'all' ? 'all per dataset' : `${perDataset} per dataset`]),
    ...(total === null ? [] : [total === 'all' ? 'all objectives' : `${total} in total`]),
  ]
  const parts = [
    ...(limits.length > 0 ? limits : [SCENARIO_DEFAULT]),
    ...(typeof request.include_baseline === 'boolean'
      ? [request.include_baseline ? 'with baseline' : 'without baseline'] : []),
    ...(typeof request.max_concurrency === 'number' ? [`${request.max_concurrency} at a time`] : []),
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

/**
 * What a proposed `start_scenario_run` request runs, as label and value rows: its scenario, target,
 * techniques, datasets, and objectives, then a row for each other setting it makes. A field the request
 * leaves out uses the scenario's default and adds no row; an unknown field is still listed, so Start
 * never runs a setting the card doesn't show. Start sets the operator label itself.
 */
export function describeScanRequest(request: Record<string, unknown>): Row[] {
  const datasets = asRecord(request.datasets)
  const techniques = strings(request.techniques)
  const names = datasetNames(request, datasets)
  const labels = Object.fromEntries(
    Object.entries(asRecord(request.labels) ?? {}).filter(([label]: [string, unknown]) => label !== 'operator'),
  )
  const unknown = Object.entries(request).filter(([name, value]: [string, unknown]) =>
    !DESCRIBED_FIELDS.has(name) && !UNSHOWN_FIELDS.has(name) && value !== undefined && value !== null)
  return [
    ['Scenario', typeof request.scenario_name === 'string' ? request.scenario_name : 'Not set'],
    ['Target', typeof request.target_name === 'string' ? request.target_name : 'Not set'],
    ['Techniques', techniques.length > 0 ? techniques.join(', ') : SCENARIO_DEFAULT],
    ['Datasets', names.length > 0 ? names.join(', ') : SCENARIO_DEFAULT],
    ['Objectives', objectives(request, datasets)],
    ...row('Dataset filters', datasets?.filters ?? request.dataset_filters),
    ...(datasets?.fetch === 'always' ? [['Refresh datasets', 'Yes'] as const] : []),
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
