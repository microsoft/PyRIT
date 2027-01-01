import { act, renderHook, waitFor } from '@testing-library/react'

import { targetsApi } from '@/services/api'
import { useRuntime } from '@/hooks/useRuntime'
import { makeTarget } from '@/test-utils/targetFixtures'

import { useTargetRegistry } from './useTargetRegistry'

jest.mock('@/services/api', () => ({
  targetsApi: { listTargets: jest.fn() },
}))
jest.mock('@/hooks/useRuntime', () => ({ useRuntime: jest.fn() }))

const listTargets = jest.mocked(targetsApi.listTargets)
const runtime = jest.mocked(useRuntime)
const first = makeTarget({ target_registry_name: 'first' })
const second = makeTarget({ target_registry_name: 'second' })
const sdkTarget = makeTarget({ target_registry_name: 'demo', target_type: 'TextTarget' })

describe('useTargetRegistry', () => {
  beforeEach(() => {
    jest.resetAllMocks()
    runtime.mockReturnValue({ ready: true, state: 'ready', generation: 'first' })
  })

  it('loads every page and removes duplicate registry names', async () => {
    listTargets.mockResolvedValueOnce({
      items: [first], pagination: { limit: 200, has_more: true, next_cursor: 'next' },
    }).mockResolvedValueOnce({
      items: [first, second], pagination: { limit: 200, has_more: false },
    })
    const { result } = renderHook(useTargetRegistry)
    await waitFor(() => expect(result.current.loading).toBe(false))
    expect(result.current.targets).toEqual([first, second])
    expect(result.current.isEmpty).toBe(false)
    expect(listTargets).toHaveBeenLastCalledWith(200, 'next')
  })

  it('skips SDK-only targets without losing the remaining registry pages', async () => {
    listTargets.mockResolvedValueOnce({
      items: [sdkTarget], pagination: { limit: 200, has_more: true, next_cursor: 'after-demo' },
    }).mockResolvedValueOnce({
      items: [first], pagination: { limit: 200, has_more: false },
    })
    const { result } = renderHook(useTargetRegistry)
    await waitFor(() => expect(result.current.loading).toBe(false))
    expect(result.current.targets).toEqual([first])
    expect(result.current.isEmpty).toBe(false)
    expect(listTargets).toHaveBeenLastCalledWith(200, 'after-demo')
  })

  it('treats a registry containing only SDK targets as empty for GUI choices', async () => {
    listTargets.mockResolvedValue({
      items: [sdkTarget], pagination: { limit: 200, has_more: false },
    })
    const { result } = renderHook(useTargetRegistry)
    await waitFor(() => expect(result.current.isEmpty).toBe(true))
    expect(result.current.targets).toEqual([])
  })

  it('does not reintroduce an SDK-only target through updates or full synchronization', async () => {
    let complete: ((response: Awaited<ReturnType<typeof targetsApi.listTargets>>) => void) | undefined
    listTargets.mockReturnValueOnce(new Promise((resolve) => { complete = resolve }))
    const { result } = renderHook(useTargetRegistry)
    act(() => {
      result.current.rememberTarget(first)
      result.current.rememberTarget({ ...sdkTarget, target_registry_name: first.target_registry_name })
    })
    expect(result.current.targets).toEqual([])
    await act(async () => {
      if (!complete) throw new Error('Registry request did not start')
      complete({ items: [first, second], pagination: { limit: 200, has_more: false } })
    })
    expect(result.current.targets).toEqual([second])
    act(() => result.current.synchronizeTargets([sdkTarget, first]))
    expect(result.current.targets).toEqual([first])
  })

  it('reports incomplete pagination and retries rather than using a partial registry', async () => {
    listTargets.mockResolvedValue({
      items: [first], pagination: { limit: 200, has_more: true, next_cursor: 'stuck' },
    })
    const { result } = renderHook(useTargetRegistry)
    await waitFor(() => expect(result.current.error).not.toBeNull())
    expect(result.current.loading).toBe(false)
    expect(result.current.targets).toEqual([])
    expect(result.current.isEmpty).toBe(false)
    listTargets.mockResolvedValue({
      items: [second], pagination: { limit: 200, has_more: false },
    })
    act(() => result.current.refresh())
    await waitFor(() => expect(result.current.loading).toBe(false))
    expect(result.current.error).toBeNull()
    expect(result.current.targets).toEqual([second])
  })

  it('reports loading when the runtime generation changes before the new list lands', async () => {
    let complete!: (response: Awaited<ReturnType<typeof targetsApi.listTargets>>) => void
    listTargets.mockReturnValueOnce(new Promise((resolve) => { complete = resolve }))
    runtime.mockReturnValue({ ready: true, state: 'ready', generation: 'first' })
    const { result, rerender } = renderHook(useTargetRegistry)
    act(() => { complete({ items: [first], pagination: { limit: 200, has_more: false } }) })
    await waitFor(() => expect(result.current.loading).toBe(false))
    expect(result.current.targets).toEqual([first])

    // The runtime reinitializes: the new fetch hangs, and the old targets
    // must not stay selectable as if they belonged to the new generation.
    listTargets.mockReturnValueOnce(new Promise(() => {}))
    runtime.mockReturnValue({ ready: true, state: 'ready', generation: 'second' })
    act(() => { rerender() })

    expect(result.current.loading).toBe(true)
  })

  it.each([false, true])('settles failed loads and allows retry (previous generation loaded: %s)', async (
    previousGenerationLoaded: boolean,
  ) => {
    if (previousGenerationLoaded) {
      listTargets.mockResolvedValueOnce({ items: [first], pagination: { limit: 200, has_more: false } })
    }
    let fail: ((cause: Error) => void) | undefined
    listTargets.mockReturnValueOnce(new Promise((_, reject) => { fail = reject }))
    const { result, rerender } = renderHook(useTargetRegistry)
    if (previousGenerationLoaded) {
      await waitFor(() => expect(result.current.loading).toBe(false))
      runtime.mockReturnValue({ ready: true, state: 'ready', generation: 'second' })
      rerender()
    }
    expect(result.current.loading).toBe(true)
    await act(async () => {
      if (!fail) throw new Error('Registry request did not start')
      fail(new Error('Registry unavailable'))
    })
    expect(result.current.loading).toBe(false)
    expect(result.current.error).toBe('Registry unavailable')
    expect(result.current.targets).toEqual(previousGenerationLoaded ? [first] : [])
    expect(result.current.isEmpty).toBe(false)

    listTargets.mockResolvedValueOnce({ items: [second], pagination: { limit: 200, has_more: false } })
    act(() => result.current.refresh())
    expect(result.current.loading).toBe(true)
    expect(result.current.error).toBeNull()
    await waitFor(() => expect(result.current.loading).toBe(false))
    expect(result.current.targets).toEqual([second])
    expect(result.current.error).toBeNull()
    expect(result.current.isEmpty).toBe(false)
  })

  it('keeps newer selections when an earlier registry load completes', async () => {
    let complete!: (response: Awaited<ReturnType<typeof targetsApi.listTargets>>) => void
    listTargets.mockReturnValueOnce(new Promise((resolve) => { complete = resolve }))
    const { result } = renderHook(useTargetRegistry)
    const updatedFirst = makeTarget({ target_registry_name: 'first', identifier_hash: 'new-hash' })
    act(() => {
      result.current.rememberTarget(updatedFirst)
      result.current.rememberTarget(second)
    })
    await act(async () => {
      complete({ items: [first], pagination: { limit: 200, has_more: false } })
    })
    expect(result.current.targets).toEqual([updatedFirst, second])

    listTargets.mockResolvedValue({ items: [], pagination: { limit: 200, has_more: false } })
    act(() => result.current.refresh())
    await waitFor(() => expect(result.current.loading).toBe(false))
    expect(result.current.targets).toEqual([])
  })

  it('keeps the place of a target that is updated', async () => {
    listTargets.mockResolvedValue({ items: [first, second], pagination: { limit: 200, has_more: false } })
    const { result } = renderHook(useTargetRegistry)
    await waitFor(() => expect(result.current.loading).toBe(false))
    const updatedFirst = makeTarget({ target_registry_name: 'first', identifier_hash: 'new-hash' })

    act(() => result.current.rememberTarget(updatedFirst))

    expect(result.current.targets).toEqual([updatedFirst, second])
  })

  it.each([false, true])('ignores an older request after a full reload (failed: %s)', async (failed: boolean) => {
    let finish: (() => void) | undefined
    listTargets.mockReturnValueOnce(new Promise((resolve, reject) => {
      finish = () => {
        if (failed) reject(new Error('Old failure'))
        else resolve({ items: [first], pagination: { limit: 200, has_more: false } })
      }
    }))
    const { result } = renderHook(useTargetRegistry)
    act(() => result.current.synchronizeTargets([second]))
    await act(async () => {
      if (!finish) throw new Error('Registry request did not start')
      finish()
    })
    expect(result.current.targets).toEqual([second])
    expect(result.current.loading).toBe(false)
    expect(result.current.error).toBeNull()
  })

  it('confirms an empty registry only after a complete successful load', async () => {
    let finish: ((response: Awaited<ReturnType<typeof targetsApi.listTargets>>) => void) | undefined
    listTargets.mockReturnValueOnce(new Promise((resolve) => { finish = resolve }))
    const { result } = renderHook(useTargetRegistry)
    expect(result.current.isEmpty).toBe(false)
    await act(async () => {
      if (!finish) throw new Error('Registry load did not start')
      finish({ items: [], pagination: { limit: 200, has_more: false } })
    })
    expect(result.current.isEmpty).toBe(true)
    expect(listTargets).toHaveBeenCalledTimes(1)
  })

  it('does not treat an empty first page as an empty registry', async () => {
    listTargets.mockResolvedValueOnce({
      items: [], pagination: { limit: 200, has_more: true, next_cursor: 'next' },
    }).mockResolvedValueOnce({
      items: [first], pagination: { limit: 200, has_more: false },
    })
    const { result } = renderHook(useTargetRegistry)
    await waitFor(() => expect(result.current.loading).toBe(false))
    expect(result.current.isEmpty).toBe(false)
    expect(result.current.targets).toEqual([first])
    expect(listTargets).toHaveBeenCalledTimes(2)
  })

  it('does not reuse a previous runtime generation as confirmation of an empty registry', async () => {
    listTargets.mockResolvedValueOnce({ items: [], pagination: { limit: 200, has_more: false } })
    const { result, rerender } = renderHook(useTargetRegistry)
    await waitFor(() => expect(result.current.isEmpty).toBe(true))
    let finish: ((response: Awaited<ReturnType<typeof targetsApi.listTargets>>) => void) | undefined
    listTargets.mockReturnValueOnce(new Promise((resolve) => { finish = resolve }))
    runtime.mockReturnValue({ ready: true, state: 'ready', generation: 'second' })
    rerender()
    expect(result.current.isEmpty).toBe(false)
    await act(async () => {
      if (!finish) throw new Error('New generation load did not start')
      finish({ items: [first], pagination: { limit: 200, has_more: false } })
    })
    expect(result.current.isEmpty).toBe(false)
  })

  it('does not confirm empty while refreshing or after a failed refresh', async () => {
    listTargets.mockResolvedValueOnce({ items: [], pagination: { limit: 200, has_more: false } })
    const { result } = renderHook(useTargetRegistry)
    await waitFor(() => expect(result.current.isEmpty).toBe(true))
    let fail: ((cause: Error) => void) | undefined
    listTargets.mockReturnValueOnce(new Promise((_, reject) => { fail = reject }))
    act(() => { result.current.refresh() })
    expect(result.current.isEmpty).toBe(false)
    await act(async () => {
      if (!fail) throw new Error('Registry refresh did not start')
      fail(new Error('Registry unavailable'))
    })
    expect(result.current.error).not.toBeNull()
    expect(result.current.isEmpty).toBe(false)
  })

  it('does not fetch or confirm empty when the runtime is unavailable', () => {
    runtime.mockReturnValue({ ready: false, state: 'unavailable', generation: 'first' })
    const { result } = renderHook(useTargetRegistry)
    expect(result.current.isEmpty).toBe(false)
    expect(listTargets).not.toHaveBeenCalled()
  })
})
