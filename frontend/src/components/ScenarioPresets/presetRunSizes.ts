import { presetReadinessProblems } from '@/components/Scenarios/scenarioReadiness'
import { readinessErrorMessage, readinessFailure } from '@/hooks/useReadinessCheck'
import { scenariosApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type {
  ScenarioPresetResponse, ScenarioReadiness, ScenarioRunSizeEstimateRequest, ScenarioRunSizeEstimateResponse,
} from '@/types'

export interface PresetChecks {
  /** Keyed by preset name. Null when the preset has advisory issues or its estimate failed. */
  runSizes: Map<string, ScenarioRunSizeEstimateResponse | null>
  /** One `name: detail` message for each preset that can't launch, couldn't be checked, or couldn't be sized. */
  problems: string[]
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

/** The preset's configuration, and the objective scorer it names, as one launch request without a target. */
function presetRequest(item: ScenarioPresetResponse): ScenarioRunSizeEstimateRequest {
  return {
    ...(item.preset.techniques !== undefined ? { techniques: item.preset.techniques } : {}),
    ...(item.preset.seed_groups != null ? { seed_groups: item.preset.seed_groups } : {}),
    ...(item.preset.include_baseline !== undefined ? { include_baseline: item.preset.include_baseline } : {}),
    ...(item.preset.scenario_params !== undefined ? { scenario_params: item.preset.scenario_params } : {}),
    ...(item.objective_scorer ? { objective_scorer: item.objective_scorer } : {}),
  }
}

/** The promise's outcome, which never rejects, so a request can wait without an unhandled rejection. */
function settle<T>(promise: Promise<T>): Promise<PromiseSettledResult<T>> {
  return Promise.allSettled([promise]).then(([outcome]) => outcome)
}

/**
 * Why the preset's saved scorer can't be used, in the words the launch dialog's readiness uses. The server binds the
 * saved name, so a name it left unbound, with no other issue, isn't registered here and can't be sent to readiness.
 */
function unregisteredScorerReasons(item: ScenarioPresetResponse): string[] {
  const name = item.preset.launch_defaults?.objective_scorer
  if (!name || item.objective_scorer) return []
  return [`Objective scorer '${name}' is not registered in this deployment. `
    + `Update the objective scorer in scenario preset '${item.preset.name}', or override it for this launch.`]
}

/** Why the preset can't launch, or why readiness couldn't check, as the preset editor words them. */
function readinessReasons(item: ScenarioPresetResponse, readiness: PromiseSettledResult<ScenarioReadiness>): string[] {
  const found = readiness.status === 'rejected'
    ? [readinessErrorMessage(readinessFailure(readiness.reason), 'this preset')]
    : presetReadinessProblems({
      readiness: readiness.value,
      techniques: item.resolved_techniques?.map((technique) => technique.name) ?? item.preset.techniques ?? [],
      namesObjectiveScorer: Boolean(item.objective_scorer),
    })
  return [...unregisteredScorerReasons(item), ...found]
}

/**
 * Asks readiness whether each preset can launch, with its own techniques, datasets, parameters and objective scorer,
 * and estimates its size. Presets with advisory issues are skipped because this deployment cannot resolve them.
 */
export async function checkPresets(
  items: ScenarioPresetResponse[],
  signal: AbortSignal,
): Promise<PresetChecks> {
  const pending = items.filter((item) => item.issues.length === 0).map((item) => ({
    item,
    estimate: settle(scenariosApi.estimateRun(item.preset.scenario_name, presetRequest(item), signal)),
  }))
  // The readiness checks run one at a time, as a suite's entries do, so a page of presets doesn't send them all at
  // once; the estimates only size, so they run together.
  const answered: (typeof pending[number] & { readiness: PromiseSettledResult<ScenarioReadiness> })[] = []
  for (const entry of pending) {
    const { item } = entry
    answered.push({
      ...entry,
      readiness: await settle(scenariosApi.getReadiness(item.preset.scenario_name, presetRequest(item), signal)),
    })
  }
  const outcomes = await Promise.all(answered.map(async ({ item, estimate: sizing, readiness }) => {
    const name = item.preset.name
    const estimate = await sizing
    // Readiness names why a preset can't launch; the estimate only sizes. The estimate's error is shown only when
    // readiness found nothing, so a problem both reject appears once.
    const problems = readinessReasons(item, readiness)
    const reasons = problems.length > 0 || estimate.status === 'fulfilled'
      ? problems
      : [toApiError(estimate.reason).detail]
    return {
      name,
      runSize: estimate.status === 'fulfilled' ? estimate.value : null,
      problem: reasons.length > 0 ? `${name}: ${reasons.join(' ')}` : null,
    }
  }))
  const runSizes = new Map<string, ScenarioRunSizeEstimateResponse | null>(
    items.map((item) => [item.preset.name, null]),
  )
  for (const outcome of outcomes) runSizes.set(outcome.name, outcome.runSize)
  return {
    runSizes,
    problems: outcomes.flatMap((outcome) => (outcome.problem ? [outcome.problem] : [])),
  }
}
