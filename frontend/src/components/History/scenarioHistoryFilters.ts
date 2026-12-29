import type { ScenarioRunState } from '@/types'
import { UUID_PATTERN } from '@/utils/routeParams'

export interface ScenarioHistoryFilters {
  scenarioNames: string[]
  statuses: ScenarioRunState[]
  operator: string[]
  operationId: string[]
  otherLabels: string[]
  labelSearchText: string
  referenceId: string
}

export const DEFAULT_SCENARIO_HISTORY_FILTERS: ScenarioHistoryFilters = {
  scenarioNames: [],
  statuses: [],
  operator: [],
  operationId: [],
  otherLabels: [],
  labelSearchText: '',
  referenceId: '',
}

const SCENARIO_RUN_STATE_VALUES = {
  CREATED: 'CREATED',
  QUEUED: 'QUEUED',
  IN_PROGRESS: 'IN_PROGRESS',
  COMPLETED: 'COMPLETED',
  FAILED: 'FAILED',
  CANCELLED: 'CANCELLED',
} as const satisfies Record<ScenarioRunState, ScenarioRunState>

export const SCENARIO_RUN_STATES: readonly ScenarioRunState[] = Object.values(SCENARIO_RUN_STATE_VALUES)

const RUN_STATES = new Set<string>(SCENARIO_RUN_STATES)

/** Shows a run state such as `IN_PROGRESS` as `In progress`. */
export function formatState(value: string): string {
  return value.toLowerCase().replace(/_/g, ' ').replace(/^\w/, (letter: string) => letter.toUpperCase())
}

/** Whether the ID filter is empty or a complete ID, so runs can be read with it. */
export function hasValidReferenceId(filters: ScenarioHistoryFilters): boolean {
  return !filters.referenceId || UUID_PATTERN.test(filters.referenceId)
}

export function scenarioHistoryFiltersFromSearchParams(
  params: URLSearchParams,
): ScenarioHistoryFilters {
  const statuses = params
    .getAll('status')
    .filter((status): status is ScenarioRunState => RUN_STATES.has(status))
  return {
    scenarioNames: params.getAll('scenario'),
    statuses,
    operator: params.getAll('operator'),
    operationId: params.getAll('operation_id'),
    otherLabels: params.getAll('label'),
    labelSearchText: params.get('labelSearch') ?? '',
    referenceId: params.get('id') ?? '',
  }
}

export function scenarioHistoryFiltersToSearchParams(
  filters: ScenarioHistoryFilters,
): URLSearchParams {
  const params = new URLSearchParams()
  for (const scenarioName of filters.scenarioNames) params.append('scenario', scenarioName)
  for (const status of filters.statuses) params.append('status', status)
  for (const operator of filters.operator) params.append('operator', operator)
  for (const operationId of filters.operationId) params.append('operation_id', operationId)
  for (const label of filters.otherLabels) params.append('label', label)
  if (filters.labelSearchText) params.set('labelSearch', filters.labelSearchText)
  if (filters.referenceId) params.set('id', filters.referenceId)
  return params
}
