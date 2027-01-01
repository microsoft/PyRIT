import { act, renderHook, waitFor } from '@testing-library/react'

import { capabilities } from '@/test-utils/promptGenerationFixtures'
import { makeTarget } from '@/test-utils/targetFixtures'
import type { ScenarioReadiness } from '@/types'

import {
  type Readiness, readinessRetryable, RegisteredTargetsContext, useReadinessCheck,
} from './useReadinessCheck'

interface Props {
  request: string | null
  enabled?: boolean
}

const READY: ScenarioReadiness = { bindings: [], issues: [] }
const BLOCKED: ScenarioReadiness = {
  bindings: [],
  issues: [{ role: 'datasets', component: 'ds_a', reason: 'No usable seed groups.', remediation: 'Select another dataset.' }],
}

function renderCheck(check: jest.Mock, initialProps: Props, delayMs = 0) {
  return renderHook(
    ({ request, enabled = true }: Props) => useReadinessCheck({
      request, requestKey: request, check, enabled, delayMs,
    }),
    { initialProps },
  )
}

describe('useReadinessCheck', () => {
  afterEach(() => {
    jest.useRealTimers()
  })

  it('checks only the last request after edits settle', async () => {
    jest.useFakeTimers()
    const check = jest.fn().mockResolvedValue(READY)
    const { result, rerender } = renderCheck(check, { request: 'a' }, 300)

    rerender({ request: 'ab' })
    act(() => { jest.advanceTimersByTime(200) })
    rerender({ request: 'abc' })
    act(() => { jest.advanceTimersByTime(299) })
    expect(check).not.toHaveBeenCalled()
    expect(result.current.readiness).toEqual({ state: 'loading' })

    await act(async () => { jest.advanceTimersByTime(1) })

    expect(check).toHaveBeenCalledTimes(1)
    expect(check).toHaveBeenCalledWith('abc', expect.any(AbortSignal))
    expect(result.current.readiness).toEqual({ state: 'ready', readiness: READY })
  })

  it('drops the answer for an earlier request and reads as loading until the current one arrives', async () => {
    let answerFirst: (readiness: ScenarioReadiness) => void = () => undefined
    let answerSecond: (readiness: ScenarioReadiness) => void = () => undefined
    const check = jest.fn()
      .mockReturnValueOnce(new Promise((resolve) => { answerFirst = resolve }))
      .mockReturnValueOnce(new Promise((resolve) => { answerSecond = resolve }))
    const { result, rerender } = renderCheck(check, { request: 'first' })

    rerender({ request: 'second' })
    await act(async () => { answerFirst(BLOCKED) })

    expect(result.current.readiness).toEqual({ state: 'loading' })
    // The earlier answer stays shown, so a form can keep what it found.
    expect(result.current.shown).toEqual(BLOCKED)
    await act(async () => { answerSecond(READY) })
    expect(result.current.readiness).toEqual({ state: 'ready', readiness: READY })
    expect(result.current.shown).toEqual(READY)
  })

  it('shows no answer after a failed check', async () => {
    const check = jest.fn().mockRejectedValue({ isAxiosError: true, response: { status: 503, data: { detail: 'Busy.' } } })
    const { result } = renderCheck(check, { request: 'first' })

    await waitFor(() => expect(result.current.readiness).toEqual({ state: 'error', detail: 'Busy.', status: 503 }))
    expect(result.current.shown).toBeNull()
  })

  it('takes a refused launch as the answer until the request changes or is checked again', async () => {
    const check = jest.fn().mockResolvedValue(READY)
    const { result, rerender } = renderCheck(check, { request: 'first' })
    await waitFor(() => expect(result.current.readiness.state).toBe('ready'))
    const refused = { isAxiosError: true, response: { status: 400, data: { detail: 'Expired.' } } }

    act(() => { result.current.refuse(refused) })
    expect(result.current.readiness).toEqual({ state: 'error', detail: 'Expired.', status: 400 })
    expect(check).toHaveBeenCalledTimes(1)

    act(() => { result.current.retry() })
    await waitFor(() => expect(result.current.readiness.state).toBe('ready'))

    act(() => { result.current.refuse(refused) })
    rerender({ request: 'second' })
    await waitFor(() => expect(result.current.readiness.state).toBe('ready'))
    expect(check).toHaveBeenLastCalledWith('second', expect.any(AbortSignal))
  })

  it('keeps one check in flight: a change waits for it, then checks only the latest request', async () => {
    let answerFirst: (readiness: ScenarioReadiness) => void = () => undefined
    const check = jest.fn()
      .mockReturnValueOnce(new Promise((resolve) => { answerFirst = resolve }))
      .mockResolvedValueOnce(READY)
    const { result, rerender } = renderCheck(check, { request: 'first' })
    const firstSignal = check.mock.calls[0]?.[1] as AbortSignal

    rerender({ request: 'second' })
    rerender({ request: 'third' })
    // The server finishes a check the form moved past, so it isn't aborted and nothing else is sent yet.
    expect(check).toHaveBeenCalledTimes(1)
    expect(firstSignal.aborted).toBe(false)

    await act(async () => { answerFirst(BLOCKED) })

    await waitFor(() => expect(result.current.readiness).toEqual({ state: 'ready', readiness: READY }))
    expect(check).toHaveBeenCalledTimes(2)
    expect(check).toHaveBeenLastCalledWith('third', expect.any(AbortSignal))
  })

  it('checks again when what any registered target supports changes, not when the targets are only listed again', async () => {
    const check = jest.fn().mockResolvedValueOnce(BLOCKED).mockResolvedValueOnce(READY)
    const target = makeTarget({
      target_registry_name: 'only_in_a_preset', capabilities: capabilities({ supports_multi_turn: false }),
    })
    let targets = [makeTarget({ target_registry_name: 'other' }), target]
    const { result, rerender } = renderHook(
      () => useReadinessCheck({ request: 'a', requestKey: 'a', check, enabled: true }),
      { wrapper: ({ children }) => (
        <RegisteredTargetsContext.Provider value={targets}>{children}</RegisteredTargetsContext.Provider>
      ) },
    )
    await waitFor(() => expect(result.current.readiness).toEqual({ state: 'ready', readiness: BLOCKED }))

    targets = [...targets]
    rerender()
    expect(result.current.readiness).toEqual({ state: 'ready', readiness: BLOCKED })

    targets = [targets[0], { ...target, capabilities: capabilities({ supports_multi_turn: true }) }]
    rerender()
    expect(result.current.readiness).toEqual({ state: 'loading' })
    await waitFor(() => expect(result.current.readiness).toEqual({ state: 'ready', readiness: READY }))
    expect(check).toHaveBeenCalledTimes(2)
  })

  it('stops the check in flight when the form goes away', () => {
    const check = jest.fn().mockReturnValue(new Promise(() => undefined))
    const { unmount } = renderCheck(check, { request: 'a' })
    const signal = check.mock.calls[0]?.[1] as AbortSignal

    unmount()

    expect(signal.aborted).toBe(true)
  })

  it('checks nothing while disabled or before the form can build a request', () => {
    const check = jest.fn()
    const { result, rerender } = renderCheck(check, { request: 'a', enabled: false })
    expect(result.current.readiness).toEqual({ state: 'idle' })

    rerender({ request: null })
    expect(result.current.readiness).toEqual({ state: 'idle' })
    expect(check).not.toHaveBeenCalled()
  })

  it('reports a rejected request with its field errors and a server failure as retryable', async () => {
    const check = jest.fn()
      .mockRejectedValueOnce({ isAxiosError: true, response: { status: 422, data: {
        detail: 'Request validation failed', errors: [{ field: 'body.max_turns', message: 'Value error, too small' }],
      } } })
      .mockRejectedValueOnce({ isAxiosError: true, response: { status: 503, data: { detail: 'Try again later.' } } })
      .mockResolvedValueOnce(READY)
    const { result } = renderCheck(check, { request: 'a' })

    await waitFor(() => expect(result.current.readiness.state).toBe('error'))
    expect(result.current.readiness).toEqual({
      state: 'error', detail: 'Request validation failed: max_turns: too small', status: 422,
    })
    expect(readinessRetryable(result.current.readiness)).toBe(false)

    act(() => result.current.retry())
    await waitFor(() => expect(result.current.readiness).toEqual({ state: 'error', detail: 'Try again later.', status: 503 }))
    expect(readinessRetryable(result.current.readiness)).toBe(true)

    act(() => result.current.retry())
    await waitFor(() => expect(result.current.readiness).toEqual({ state: 'ready', readiness: READY }))
    expect(check).toHaveBeenCalledTimes(3)
  })

  it.each<[string, Readiness, boolean]>([
    ['a network failure', { state: 'error', detail: 'Network Error', status: null }, true],
    ['a ready answer', { state: 'ready', readiness: READY }, false],
    ['a check in flight', { state: 'loading' }, false],
  ])('treats %s as retryable: %s', (_name, readiness, retryable) => {
    expect(readinessRetryable(readiness)).toBe(retryable)
  })
})
