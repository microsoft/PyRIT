import type {
  AgentCall, AgentScanEstimate, ScenarioDatasetSourceSettings, ScenarioRunSizeComponent, TargetInstance,
} from '@/types'

/** The registered operation that starts a scan; its request body is the call's `arguments.body`. */
export const SCAN_OPERATION = 'start_scenario_run'

type Row = readonly [string, string]

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return typeof value === 'object' && value !== null && !Array.isArray(value) ? value as Record<string, unknown> : undefined
}

/** A value as words: lists joined by commas, and objects as `name: value` pairs. */
function readable(value: unknown): string {
  if (typeof value === 'string') return value
  if (Array.isArray(value)) return value.map(readable).join(', ')
  const record = asRecord(value)
  if (record) return Object.entries(record).map(([name, item]: [string, unknown]) => `${name}: ${readable(item)}`).join(', ')
  return String(value)
}

/** A row for a value with something in it, or none. */
function row(label: string, value: unknown): Row[] {
  if (value === undefined || value === null || value === '') return []
  const record = asRecord(value)
  if ((Array.isArray(value) && value.length === 0) || (record && Object.keys(record).length === 0)) return []
  return [[label, readable(value)]]
}

/** A dataset with the limit the estimate resolved, when there is one. */
function datasetSource({ name, max_size: maxSize }: ScenarioDatasetSourceSettings): string {
  return maxSize === 'all' ? name : `${name} (at most ${maxSize})`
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

/** The target the scan runs on: the one it names, or the configured default by its registry name when registered. */
function scanTarget(
  request: Record<string, unknown>, review: AgentCall['review'], targets: readonly TargetInstance[],
): string {
  if (typeof request.target_name === 'string') return request.target_name
  const fallback = review.default_target
  if (!fallback) return 'Not set'
  const registered = targets.find((target: TargetInstance) => target.identifier.hash === fallback.hash)
  return `${registered?.target_registry_name ?? fallback.model_name ?? fallback.class_name} (default)`
}

/**
 * What a proposed scan runs, as label and value rows: its scenario, its targets, scorer, and Operation as the request
 * names them, then what its run size estimate resolved, so the card shows what the scan route will run rather than
 * reading the request again. Without an estimate, as for a scan with initializers or a resumed scan, the estimate
 * rows are left out, and the card shows the request as written.
 */
export function describeScanReview(
  request: Record<string, unknown>, review: AgentCall['review'] = {}, targets: readonly TargetInstance[] = [],
): Row[] {
  const rows: Row[] = [
    ['Scenario', typeof request.scenario_name === 'string' ? request.scenario_name : 'Not set'],
    ['Target', scanTarget(request, review, targets)],
    ...row('Adversarial target', request.adversarial_target_name),
    ...row('Scoring target', request.scoring_target_name),
    ...row('Objective scorer', asRecord(request.objective_scorer)?.registry_name),
    ...row('Operation', request.operation_id),
  ]
  const { estimate } = review
  if (!estimate) return rows
  const datasets = estimate.effective_datasets
  const limits = [
    ...(datasets && datasets.max_per_dataset !== 'all' ? [`${datasets.max_per_dataset} per dataset`] : []),
    ...(datasets && datasets.max_total !== 'all' ? [`${datasets.max_total} in total`] : []),
  ]
  const concurrency = typeof request.max_concurrency === 'number' ? request.max_concurrency : review.max_concurrency
  const objectives = [...(limits.length > 0 ? limits : ['All']), ...(concurrency === undefined ? [] : [`${concurrency} at a time`])]
  return [
    ...rows,
    ...row('Runs', (estimate.components ?? [])
      .map(({ label, count }: ScenarioRunSizeComponent) => `${label}: ${count}`).join(' + ')),
    ...row('Datasets', (datasets?.sources ?? []).map(datasetSource)),
    ['Objectives', objectives.join(' · ')],
    ...row('Dataset filters', datasets?.filters),
    ...row('Scenario parameters', estimate.effective_parameters),
    ['Estimate', describeScanEstimate(estimate)],
  ]
}
