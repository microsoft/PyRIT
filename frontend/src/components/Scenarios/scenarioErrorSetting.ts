import type { RunScenarioRequest, ScenarioErrorPolicy } from '@/types'

/** How a run handles errors: a policy, or the deprecated `max_retries` of a copied run that has no policy. */
export type ScenarioErrorSetting = ScenarioErrorPolicy | { max_retries: number }

/** The setting of the run a form copies, or null when there is none. */
export function copiedErrorSetting(run: RunScenarioRequest | null | undefined): ScenarioErrorSetting | null {
  if (run?.scenario_error_policy) return run.scenario_error_policy
  return run?.max_retries == null ? null : { max_retries: run.max_retries }
}

/** The request fields for a setting. Null sends none, which leaves it to the server. */
export function errorSettingFields(
  setting: ScenarioErrorSetting | null,
): Pick<RunScenarioRequest, 'scenario_error_policy' | 'max_retries'> {
  if (!setting) return {}
  return 'max_retries' in setting ? setting : { scenario_error_policy: setting }
}
