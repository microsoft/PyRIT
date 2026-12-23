import type { OperationSummary } from '@/types'

export interface OperationFilters {
  targets: string[]
  operators: string[]
  search: string
}

export const DEFAULT_OPERATION_FILTERS: OperationFilters = { targets: [], operators: [], search: '' }

export type OperationSortColumn = 'name' | 'date'

export interface OperationSort {
  column: OperationSortColumn
  direction: 'ascending' | 'descending'
}

export const DEFAULT_OPERATION_SORT: OperationSort = { column: 'date', direction: 'descending' }

export function operationFiltersFromSearchParams(params: URLSearchParams): OperationFilters {
  return {
    targets: params.getAll('target'),
    operators: params.getAll('operator'),
    search: params.get('search') ?? '',
  }
}

export function operationFiltersToSearchParams(filters: OperationFilters): URLSearchParams {
  const params = new URLSearchParams()
  for (const target of filters.targets) params.append('target', target)
  for (const operator of filters.operators) params.append('operator', operator)
  if (filters.search) params.set('search', filters.search)
  return params
}

/** The times an operation spans: its activity, or its creation when nothing was run. */
export function operationSpan({ activity, created_at }: OperationSummary): { start: string; end: string } {
  return { start: activity.first_activity_at ?? created_at, end: activity.last_activity_at ?? created_at }
}

function includesAny(names: string[], selected: string[]): boolean {
  return selected.length === 0 || selected.some((name: string) => names.includes(name))
}

/** Keeps operations that match every filter. The text can appear in the name, targets, or operators. */
export function filterOperations(operations: OperationSummary[], filters: OperationFilters): OperationSummary[] {
  const query = filters.search.trim().toLowerCase()
  return operations.filter(({ name, activity }: OperationSummary) => (
    includesAny(activity.target_models, filters.targets)
    && includesAny(activity.operators, filters.operators)
    && [name, ...activity.target_models, ...activity.operators]
      .some((text: string) => text.toLowerCase().includes(query))
  ))
}

function compareOperations(left: OperationSummary, right: OperationSummary, column: OperationSortColumn): number {
  if (column === 'name') return left.name.localeCompare(right.name, 'en', { numeric: true })
  const a = operationSpan(left)
  const b = operationSpan(right)
  return Date.parse(a.end) - Date.parse(b.end) || Date.parse(a.start) - Date.parse(b.start)
}

export function sortOperations(operations: OperationSummary[], { column, direction }: OperationSort): OperationSummary[] {
  const sign = direction === 'ascending' ? 1 : -1
  return [...operations].sort((left: OperationSummary, right: OperationSummary) => (
    sign * compareOperations(left, right, column) || compareOperations(left, right, 'name')
  ))
}
