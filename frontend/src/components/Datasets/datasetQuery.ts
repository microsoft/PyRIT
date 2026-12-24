import type { DatasetInfo } from '@/types'
import { datasetQueryName } from '@/utils/routeParams'

const SEARCH_PARAM = 'q'
const MODALITY_PARAM = 'modality'
const HARM_CATEGORY_PARAM = 'harm_category'
const ORIGIN_PARAM = 'origin'
const UNLABELED_PARAM = 'unlabeled'
const SORT_PARAM = 'sort'

export const DATASET_SORTS = [
  'name',
  'name_desc',
  'seed_groups_desc',
  'seed_groups',
] as const

export type DatasetSort = (typeof DATASET_SORTS)[number]

const DEFAULT_DATASET_SORT: DatasetSort = 'name'

export const DATASET_SORT_LABELS: Record<DatasetSort, string> = {
  name: 'Name (A-Z)',
  name_desc: 'Name (Z-A)',
  seed_groups_desc: 'Most seed groups',
  seed_groups: 'Fewest seed groups',
}

export interface DatasetCatalogQuery {
  readonly view?: 'memory' | 'available' | 'all'
  readonly search: string
  readonly modalities: readonly string[]
  readonly harmCategories: readonly string[]
  readonly unlabeled: boolean
  /** Seed origins such as `generated` or `remote`; a dataset matches if any of its seeds has one. */
  readonly origins: readonly string[]
  readonly sort: DatasetSort
}

export const DEFAULT_DATASET_CATALOG_QUERY: DatasetCatalogQuery = {
  search: '',
  modalities: [],
  harmCategories: [],
  unlabeled: false,
  origins: [],
  sort: DEFAULT_DATASET_SORT,
}

export function isDatasetSort(value: string): value is DatasetSort {
  return DATASET_SORTS.some((sort) => sort === value)
}

/** Reads catalog search, facets, and sort from the page query. */
export function catalogQueryFromSearchParams(params: URLSearchParams): DatasetCatalogQuery {
  const sortValue = params.get(SORT_PARAM)
  return {
    ...(params.get('view') === 'available' ? { view: 'available' as const }
      : params.get('view') === 'all' ? { view: 'all' as const } : {}),
    search: params.get(SEARCH_PARAM) ?? '',
    modalities: [...new Set(params.getAll(MODALITY_PARAM))],
    harmCategories: [...new Set(params.getAll(HARM_CATEGORY_PARAM))],
    unlabeled: params.get(UNLABELED_PARAM) === 'true',
    origins: [...new Set(params.getAll(ORIGIN_PARAM))],
    sort: sortValue != null && isDatasetSort(sortValue) ? sortValue : DEFAULT_DATASET_SORT,
  }
}

/** Encodes catalog search, facets, and sort, omitting filters that are already the default. */
export function catalogQueryToSearchParams(query: DatasetCatalogQuery): URLSearchParams {
  const params = new URLSearchParams()
  if (query.view && query.view !== 'memory') params.set('view', query.view)
  if (query.search) params.set(SEARCH_PARAM, query.search)
  for (const modality of new Set(query.modalities)) params.append(MODALITY_PARAM, modality)
  for (const category of new Set(query.harmCategories)) params.append(HARM_CATEGORY_PARAM, category)
  if (query.unlabeled) params.set(UNLABELED_PARAM, 'true')
  for (const origin of new Set(query.origins)) params.append(ORIGIN_PARAM, origin)
  if (query.sort !== DEFAULT_DATASET_SORT) params.set(SORT_PARAM, query.sort)
  return params
}

export function catalogQueryIsDefault(query: DatasetCatalogQuery): boolean {
  return query.search === ''
    && (query.view == null || query.view === 'memory')
    && query.modalities.length === 0
    && query.harmCategories.length === 0
    && !query.unlabeled
    && query.origins.length === 0
    && query.sort === DEFAULT_DATASET_SORT
}

export function datasetsForView(
  datasets: readonly DatasetInfo[],
  view: DatasetCatalogQuery['view'] = 'memory',
): DatasetInfo[] {
  return datasets.filter((dataset: DatasetInfo) =>
    view === 'all' || (view === 'available' ? dataset.provider_available : dataset.loaded),
  )
}

/** Apply the API's library-owned aliases without interpreting storage tokens here. */
export function normalizeDatasetModality(modality: string, aliases: Readonly<Record<string, string>>): string {
  const alias = Object.prototype.hasOwnProperty.call(aliases, modality) ? aliases[modality] : undefined
  return alias ?? modality
}

function usesProviderFacets(dataset: DatasetInfo, view: DatasetCatalogQuery['view']): boolean {
  return view !== 'memory' && view != null && dataset.provider_available
}

export function datasetModalities(dataset: DatasetInfo, view: DatasetCatalogQuery['view'] = 'memory'): string[] {
  const values = usesProviderFacets(dataset, view) ? dataset.provider?.modalities ?? [] : dataset.modalities
  return [...new Set(values.map((value: string) => normalizeDatasetModality(value, dataset.modality_aliases ?? {})))]
}

export function datasetHarmCategories(dataset: DatasetInfo, view: DatasetCatalogQuery['view'] = 'memory'): string[] {
  return usesProviderFacets(dataset, view) ? dataset.provider?.harm_categories ?? [] : dataset.harm_categories
}

function matchesSearch(name: string, search: string): boolean {
  const query = search.trim().toLowerCase()
  if (!query) return true
  return name.toLowerCase().includes(query)
}

function matchesModalities(dataset: DatasetInfo, query: DatasetCatalogQuery): boolean {
  if (query.modalities.length === 0) return true
  const values = datasetModalities(dataset, query.view)
  return query.modalities.some((modality: string) =>
    values.includes(normalizeDatasetModality(modality, dataset.modality_aliases ?? {})),
  )
}

function matchesHarm(dataset: DatasetInfo, query: DatasetCatalogQuery): boolean {
  const harmSelected = query.harmCategories.length > 0 || query.unlabeled
  if (!harmSelected) return true
  const categories = datasetHarmCategories(dataset, query.view)
  const categoryMatch = query.harmCategories.some((category) => categories.includes(category))
  const unlabeledMatch = query.unlabeled && !usesProviderFacets(dataset, query.view)
    && dataset.has_unlabeled_harm_categories
  return categoryMatch || unlabeledMatch
}

function matchesOrigins(dataset: DatasetInfo, origins: readonly string[]): boolean {
  if (origins.length === 0) return true
  return origins.some((origin) => dataset.origins?.includes(origin) === true)
}

function countSort(sort: DatasetSort): 'asc' | 'desc' | null {
  switch (sort) {
    case 'seed_groups':
      return 'asc'
    case 'seed_groups_desc':
      return 'desc'
    default:
      return null
  }
}

function compareCounts(left: number | null, right: number | null, direction: 'asc' | 'desc'): number {
  if (left == null && right == null) return 0
  if (left == null) return 1
  if (right == null) return -1
  return direction === 'asc' ? left - right : right - left
}

function compareNames(left: DatasetInfo, right: DatasetInfo, direction: 'asc' | 'desc'): number {
  const nameOrder = left.name.localeCompare(right.name, 'en', { sensitivity: 'base' })
  const directed = direction === 'asc' ? nameOrder : -nameOrder
  if (directed !== 0) return directed
  return datasetQueryName(left).localeCompare(datasetQueryName(right), 'en')
}

/** Returns catalog rows matching the query. Unknown counts sort after known counts. */
export function filterDatasets(
  datasets: readonly DatasetInfo[],
  query: DatasetCatalogQuery,
): DatasetInfo[] {
  const matched: DatasetInfo[] = []
  for (const dataset of datasetsForView(datasets, query.view)) {
    if (!matchesSearch(dataset.name, query.search)) continue
    if (!matchesModalities(dataset, query)) continue
    if (!matchesHarm(dataset, query)) continue
    if (!matchesOrigins(dataset, query.origins)) continue
    matched.push(dataset)
  }

  const countDirection = countSort(query.sort)
  const nameDirection = query.sort === 'name_desc' ? 'desc' : 'asc'
  return matched.sort((left, right) => {
    if (countDirection) {
      const countOrder = compareCounts(left.seed_group_count, right.seed_group_count, countDirection)
      if (countOrder !== 0) return countOrder
    }
    return compareNames(left, right, countDirection ? 'asc' : nameDirection)
  })
}
