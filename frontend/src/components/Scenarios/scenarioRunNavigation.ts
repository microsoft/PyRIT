import { suiteExecutionRoutePath } from '@/components/ScenarioSuites/suiteRoutes'

const LAUNCH_PATH = '/scanner/launch'

/** The configure page's way back to the Launch tab. */
export const BACK_TO_LAUNCH_LABEL = 'Back to Launch'

/** Where the run page was opened from, carried in router location state. */
export interface ScenarioRunNavigationState extends ScenarioLaunchNavigationState {
  fromScenarioHistory?: boolean
  scenarioHistorySearch?: string
  scenarioName?: string
  suiteExecutionId?: string
  suiteName?: string
  operationId?: string
  operationName?: string
  attackHistorySearch?: string
}

/** The Launch tab's query, such as its search and open modules, carried in router location state to the configure page. */
export interface ScenarioLaunchNavigationState {
  launchSearch?: string
}

interface ScenarioRunBackLink {
  readonly path: string
  readonly label: string
  /** Router state for the link, so the launched scenario still returns to the Launch view it was opened from. */
  readonly state?: ScenarioLaunchNavigationState
}

/** Return to the Launch tab as it was when a scenario was opened from it. */
export function launchBackPath(state: ScenarioLaunchNavigationState | null): string {
  const search = state?.launchSearch
  return search?.startsWith('?') ? `${LAUNCH_PATH}${search}` : LAUNCH_PATH
}

/** Return to the preset run, operation, history filters, or scanner that opened the run. */
export function scenarioRunBackLink(state: ScenarioRunNavigationState | null): ScenarioRunBackLink {
  if (state?.suiteExecutionId) {
    return {
      path: suiteExecutionRoutePath(state.suiteExecutionId),
      label: `Back to ${state.suiteName ?? 'preset run'}`,
    }
  }
  if (state?.operationId) {
    return {
      path: `/operations/${encodeURIComponent(state.operationId)}`,
      label: `Back to ${state.operationName ?? 'operation'}`,
    }
  }
  if (state?.attackHistorySearch !== undefined) {
    return { path: `/attack/history${state.attackHistorySearch}`, label: 'Back to attacks' }
  }
  if (state?.fromScenarioHistory || state?.scenarioHistorySearch) {
    return { path: `/scanner/history${state.scenarioHistorySearch ?? ''}`, label: 'Back to scans' }
  }
  if (state?.scenarioName) {
    return {
      path: `${LAUNCH_PATH}/${encodeURIComponent(state.scenarioName)}`,
      label: 'Back to scenario',
      state: state.launchSearch === undefined ? {} : { launchSearch: state.launchSearch },
    }
  }
  return { path: LAUNCH_PATH, label: BACK_TO_LAUNCH_LABEL }
}
