import { scenariosApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type {
  ScenarioPresetResponse, ScenarioReadiness, ScenarioRunSizeEstimateRequest, ScenarioRunSizeEstimateResponse,
} from '@/types'

/**
 * Readiness roles a preset can be held to. A preset names no target or scorer, so their issues belong
 * to whoever launches it.
 */
const PRESET_ISSUE_ROLES = new Set(['configuration', 'datasets'])

/** Why the library says this preset configuration can't launch, one message per issue. */
export function presetReadinessProblems(readiness: ScenarioReadiness): string[] {
  return readiness.issues
    .filter((issue) => PRESET_ISSUE_ROLES.has(issue.role))
    .map((issue) => `${issue.reason} ${issue.remediation}`.trim())
}

/**
 * Asks readiness why a preset configuration can't launch. The run-size estimate only counts, so readiness
 * is the one place these reasons come from. A rejected or failed request is its own reason.
 */
export async function checkPresetReadiness(
  scenarioName: string,
  request: ScenarioRunSizeEstimateRequest,
  signal: AbortSignal,
): Promise<string[]> {
  try {
    return presetReadinessProblems(await scenariosApi.getReadiness(scenarioName, request, signal))
  } catch (err: unknown) {
    if (signal.aborted) throw err
    return [toApiError(err).detail]
  }
}

export interface PresetRunSizes {
  /** Keyed by preset name. Null when the preset has advisory issues or its estimate failed. */
  runSizes: Map<string, ScenarioRunSizeEstimateResponse | null>
  /** One `name: detail` message for each preset that can't launch or couldn't be sized. */
  failures: string[]
}

/** Keeps displayed estimates while unchanged preset definitions are revalidated. */
export function retainPresetRunSizes(
  items: ScenarioPresetResponse[],
  previous: ScenarioPresetResponse[],
): ScenarioPresetResponse[] {
  const previousByName = new Map(previous.map((item) => [item.preset.name, item]))
  return items.map((item) => {
    const saved = previousByName.get(item.preset.name)
    return saved && JSON.stringify({ ...saved, run_size: null }) === JSON.stringify({ ...item, run_size: null })
      ? { ...item, run_size: item.run_size ?? saved.run_size }
      : item
  })
}

function presetRequest(item: ScenarioPresetResponse): ScenarioRunSizeEstimateRequest {
  return {
    ...(item.preset.techniques !== undefined ? { techniques: item.preset.techniques } : {}),
    ...(item.preset.datasets != null ? { datasets: item.preset.datasets } : {}),
    ...(item.preset.include_baseline !== undefined ? { include_baseline: item.preset.include_baseline } : {}),
    ...(item.preset.scenario_params !== undefined ? { scenario_params: item.preset.scenario_params } : {}),
  }
}

/**
 * Estimates each preset with its own techniques, datasets, and parameters, and asks readiness whether it can
 * launch. Presets with advisory issues are skipped because this deployment cannot resolve them.
 */
export async function estimatePresetRunSizes(
  items: ScenarioPresetResponse[],
  signal: AbortSignal,
): Promise<PresetRunSizes> {
  const outcomes = await Promise.all(items.map(async (item) => {
    const name = item.preset.name
    if (item.issues.length > 0) return { name, runSize: null, failure: null }
    const request = presetRequest(item)
    const [estimate, readiness] = await Promise.allSettled([
      scenariosApi.estimateRun(item.preset.scenario_name, request, signal),
      checkPresetReadiness(item.preset.scenario_name, request, signal),
    ])
    if (signal.aborted) throw new DOMException('Aborted', 'AbortError')
    const problems = readiness.status === 'fulfilled' ? readiness.value : [toApiError(readiness.reason).detail]
    // Readiness names why a preset can't launch. The estimate's own error is shown only when readiness found
    // nothing, so a problem both reject appears once.
    const reasons = problems.length > 0 || estimate.status === 'fulfilled'
      ? problems
      : [toApiError(estimate.reason).detail]
    return {
      name,
      runSize: estimate.status === 'fulfilled' ? estimate.value : null,
      failure: reasons.length > 0 ? `${name}: ${reasons.join(' ')}` : null,
    }
  }))
  return {
    runSizes: new Map<string, ScenarioRunSizeEstimateResponse | null>(
      outcomes.map((outcome) => [outcome.name, outcome.runSize]),
    ),
    failures: outcomes.flatMap((outcome) => (outcome.failure ? [outcome.failure] : [])),
  }
}
