import { useCallback, useEffect, useRef, useState } from 'react'

import type { SeedBrowserQuery } from '@/components/Datasets/seedGroupQuery'
import { datasetsApi } from '@/services/api'
import { toApiError, type ApiError } from '@/services/errors'
import type { SeedGroupDetailResponse, SeedGroupListResponse } from '@/types'

import { useAutoRefresh } from './useAutoRefresh'

interface SeedGroupPageState {
  readonly page: SeedGroupListResponse | null
  readonly loading: boolean
  readonly error: ApiError | null
  readonly retry: () => void
  /** Refetch a row's media link after a signed one expires; resolves to the new URL. */
  readonly refreshPreviewMedia: (groupId: string, mediaId: string) => Promise<string | undefined>
}

interface SeedGroupDetailState {
  readonly detail: SeedGroupDetailResponse | null
  readonly loading: boolean
  readonly error: ApiError | null
  readonly notFound: boolean
  readonly retry: () => void
  /** Refetch one member's display URL. Other members, and any newer seed group, keep their URLs. */
  readonly refreshDisplayUrls: (memberId: string) => Promise<string | null>
}

function listRequestKey(datasetName: string | null, query: SeedBrowserQuery, generation: string, revision: number): string {
  return [
    generation,
    String(revision),
    JSON.stringify(datasetName),
    query.search,
    query.modalities.join('\0'),
    query.seedTypes.join('\0'),
    query.harmCategories.join('\0'),
    String(query.limit),
    query.cursor ?? '',
    query.cursorRepeated ? 'repeated' : '',
  ].join('\n')
}

/**
 * Loads one page of seed groups. No dataset (null), a repeated cursor, or a
 * stale response is not shown. A new search, filter, or page keeps the current
 * rows on screen until the next page arrives; a dataset or runtime change drops them. A new
 * `revision`, counted per saved change, reads the shown page again and keeps its rows meanwhile.
 */
export function useSeedGroups(
  datasetName: string | null,
  query: SeedBrowserQuery,
  generation: string,
  revision = 0,
): SeedGroupPageState {
  const requestKey = listRequestKey(datasetName, query, generation, revision)
  const scope = `${generation}\n${JSON.stringify(datasetName)}`
  const [activeRequest, setActiveRequest] = useState(requestKey)
  const [activeScope, setActiveScope] = useState(scope)
  const [page, setPage] = useState<SeedGroupListResponse | null>(null)
  const [loading, setLoading] = useState(datasetName !== null && !query.cursorRepeated)
  const [error, setError] = useState<ApiError | null>(null)
  const [refresh, setRefresh] = useState({ version: 0, quiet: false })
  const pending = useRef(false)

  if (activeRequest !== requestKey) {
    setActiveRequest(requestKey)
    setActiveScope(scope)
    if (activeScope !== scope || query.cursorRepeated) setPage(null)
    setError(null)
    setLoading(datasetName !== null && !query.cursorRepeated)
    // Only a re-read of the shown request is quiet; a new request that fails must not keep the old rows.
    if (refresh.quiet) setRefresh((current) => ({ ...current, quiet: false }))
  }

  useEffect(() => {
    if (datasetName === null || query.cursorRepeated) return
    const controller = new AbortController()
    pending.current = true
    const load = async (): Promise<void> => {
      try {
        const response = await datasetsApi.listSeedGroups({
          dataset_name: datasetName,
          limit: query.limit,
          ...(query.cursor != null ? { cursor: query.cursor } : {}),
          ...(query.search ? { search: query.search } : {}),
          modality: query.modalities,
          seed_type: query.seedTypes,
          harm_category: query.harmCategories,
        }, controller.signal)
        if (controller.signal.aborted) return
        setPage(response)
        setError(null)
      } catch (err: unknown) {
        if (controller.signal.aborted) return
        const apiError = toApiError(err)
        if (!refresh.quiet || (apiError.status != null && apiError.status < 500)) setPage(null)
        setError(apiError)
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
          pending.current = false
        }
      }
    }
    void load()
    return () => {
      controller.abort()
      pending.current = false
    }
  }, [requestKey, refresh, datasetName, query, generation])

  const retry = useCallback(() => {
    setLoading(datasetName !== null && !query.cursorRepeated)
    setError(null)
    setRefresh((current) => ({ version: current.version + 1, quiet: false }))
  }, [query.cursorRepeated, datasetName])
  useAutoRefresh(() => {
    if (!pending.current) setRefresh((current) => ({ version: current.version + 1, quiet: true }))
  }, datasetName !== null && !query.cursorRepeated && !loading)

  const refreshPreviewMedia = useCallback(async (groupId: string, mediaId: string): Promise<string | undefined> => {
    if (datasetName === null) throw new Error('Choose a dataset to refresh a seed group.')
    const detail = await datasetsApi.getSeedGroupDetail(groupId, datasetName)
    return detail.members.find((member) => member.id === mediaId)?.value_url ?? undefined
  }, [datasetName])

  return { page, loading, error, retry, refreshPreviewMedia }
}

function detailRequestKey(datasetName: string | null, groupId: string | null, generation: string): string {
  return `${generation}\n${JSON.stringify(datasetName)}\n${groupId ?? ''}`
}

function refreshAborted(): DOMException {
  return new DOMException('The seed group changed before the link refreshed.', 'AbortError')
}

/**
 * Loads stored members for one seed group in the selected dataset.
 * Detail from another seed group, dataset, or runtime is not reused.
 */
export function useSeedGroupDetail(
  datasetName: string | null,
  groupId: string | null,
  groupRepeated: boolean,
  generation: string,
): SeedGroupDetailState {
  const requestKey = detailRequestKey(datasetName, groupId, generation)
  const [activeRequest, setActiveRequest] = useState(requestKey)
  const [detail, setDetail] = useState<SeedGroupDetailResponse | null>(null)
  const [loading, setLoading] = useState(groupId != null && !groupRepeated && datasetName !== null)
  const [error, setError] = useState<ApiError | null>(null)
  const [notFound, setNotFound] = useState(false)
  const [refresh, setRefresh] = useState({ version: 0, quiet: false })
  const pending = useRef(false)
  const lifecycleRef = useRef<AbortController | null>(null)
  const lifecycleKeyRef = useRef(requestKey)
  const memberRefreshRef = useRef(new Map<string, AbortController>())

  if (activeRequest !== requestKey) {
    setActiveRequest(requestKey)
    setDetail(null)
    setError(null)
    setNotFound(false)
    setLoading(groupId != null && !groupRepeated && datasetName !== null)
  }

  useEffect(() => {
    const controller = new AbortController()
    lifecycleKeyRef.current = requestKey
    lifecycleRef.current = controller
    const members = memberRefreshRef.current
    const stopMembers = (): void => {
      for (const child of members.values()) child.abort()
      members.clear()
    }
    controller.signal.addEventListener('abort', stopMembers)
    const load = async (): Promise<void> => {
      if (datasetName === null || !groupId || groupRepeated) return
      pending.current = true
      try {
        const response = await datasetsApi.getSeedGroupDetail(groupId, datasetName, controller.signal)
        if (controller.signal.aborted) return
        setDetail(response)
        setError(null)
        setNotFound(false)
      } catch (err: unknown) {
        if (controller.signal.aborted) return
        const apiError = toApiError(err)
        if (!refresh.quiet || (apiError.status != null && apiError.status < 500)) setDetail(null)
        if (apiError.status === 404) {
          setNotFound(true)
          setError(null)
        } else {
          setNotFound(false)
          setError(apiError)
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
          pending.current = false
        }
      }
    }
    void load()
    return () => {
      controller.abort()
      pending.current = false
      controller.signal.removeEventListener('abort', stopMembers)
      if (lifecycleRef.current === controller) lifecycleRef.current = null
    }
  }, [requestKey, refresh, datasetName, groupId, groupRepeated, generation])

  const retry = useCallback(() => {
    setLoading(groupId != null && !groupRepeated && datasetName !== null)
    setError(null)
    setNotFound(false)
    setRefresh((current) => ({ version: current.version + 1, quiet: false }))
  }, [groupId, groupRepeated, datasetName])
  useAutoRefresh(() => {
    if (!pending.current) setRefresh((current) => ({ version: current.version + 1, quiet: true }))
  }, datasetName !== null && groupId != null && !groupRepeated && !loading)

  const refreshDisplayUrls = useCallback(async (memberId: string): Promise<string | null> => {
    if (datasetName === null || !groupId || groupRepeated) {
      throw new Error('Choose a dataset to refresh a seed group.')
    }
    const lifecycle = lifecycleRef.current
    if (lifecycle == null || lifecycle.signal.aborted) throw refreshAborted()
    const requestedKey = requestKey
    const requestedGroupId = groupId
    memberRefreshRef.current.get(memberId)?.abort()
    const controller = new AbortController()
    memberRefreshRef.current.set(memberId, controller)
    const followLifecycle = (): void => { controller.abort() }
    lifecycle.signal.addEventListener('abort', followLifecycle)
    const stillCurrent = (): boolean => (
      lifecycleRef.current === lifecycle
      && lifecycleKeyRef.current === requestedKey
      && !lifecycle.signal.aborted
      && !controller.signal.aborted
    )
    try {
      const response = await datasetsApi.getSeedGroupDetail(groupId, datasetName, controller.signal)
      if (!stillCurrent() || response.group_id !== requestedGroupId) throw refreshAborted()
      const refreshed = response.members.find((item) => item.id === memberId)
      if (refreshed == null) return null
      if (!stillCurrent()) throw refreshAborted()
      setDetail((current) => {
        if (!stillCurrent() || current == null || current.group_id !== requestedGroupId) return current
        let changed = false
        const members = current.members.map((item) => {
          if (item.id !== memberId || item.value_url === refreshed.value_url) return item
          changed = true
          return { ...item, value_url: refreshed.value_url }
        })
        // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- the map callback sets changed; TS narrowing cannot see assignments inside callbacks
        if (!changed) return current
        return { ...current, members }
      })
      if (!stillCurrent()) throw refreshAborted()
      return refreshed.value_url ?? null
    } catch (err: unknown) {
      if (!stillCurrent()) throw refreshAborted()
      throw err
    } finally {
      lifecycle.signal.removeEventListener('abort', followLifecycle)
      if (memberRefreshRef.current.get(memberId) === controller) memberRefreshRef.current.delete(memberId)
    }
  }, [groupId, groupRepeated, requestKey, datasetName])

  return { detail, loading, error, notFound, retry, refreshDisplayUrls }
}
