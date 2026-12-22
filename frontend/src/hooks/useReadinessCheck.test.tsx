import { act, renderHook, waitFor } from '@testing-library/react'

import type { ScenarioReadiness } from '@/types'

import { readinessRetryable, useReadinessCheck } from './useReadinessCheck'

interface Request {
  target_name: string
}

const FIRST: Request = { target_name: 'target-a' }
const SECOND: Request = { target_name: 'target-b' }
const READY: ScenarioReadiness = { bindings: [], issues: [] }
const SERVER_ERROR = { isAxiosError: true, response: { status: 503, data: { detail: 'Try again later.' } } }

const check = jest.fn<Promise<ScenarioReadiness>, [Request, AbortSignal]>()

interface Props {
  request: Request | null
  requestKey: string | null
  enabled?: boolean
  delayMs?: number
}

function renderReadiness(initialProps: Props) {
  return renderHook(
    ({ request, requestKey, enabled = true, delayMs }: Props) => useReadinessCheck({
      request, requestKey, check, enabled, delayMs,
    }),
    { initialProps },
  )
}

beforeEach(() => {
  check.mockReset()
})

afterEach(() => {
  jest.useRealTimers()
})

describe('useReadinessCheck', () => {
  it('reads as loading until the answer for the current request arrives and ignores a late earlier one', async () => {
    let answerFirst: (readiness: ScenarioReadiness) => void = () => undefined
    check
      .mockReturnValueOnce(new Promise((resolve) => { answerFirst = resolve }))
      .mockResolvedValueOnce(READY)
    const { result, rerender } = renderReadiness({ request: FIRST, requestKey: 'first' })
    const firstSignal = check.mock.calls[0]?.[1]

    rerender({ request: SECOND, requestKey: 'second' })
    expect(result.current.readiness).toEqual({ state: 'loading' })
    await act(async () => { answerFirst({ bindings: [], issues: [{ role: 'configuration', component: 'x', reason: 'Old.', remediation: '' }] }) })
    expect(firstSignal?.aborted).toBe(true)
    await waitFor(() => expect(result.current.readiness).toEqual({ state: 'ready', readiness: READY }))
    expect(check).toHaveBeenLastCalledWith(SECOND, expect.any(AbortSignal))
  })

  it('checks a rebuilt request with the same key only once', async () => {
    check.mockResolvedValue(READY)
    const { result, rerender } = renderReadiness({ request: FIRST, requestKey: 'first' })
    await waitFor(() => expect(result.current.readiness.state).toBe('ready'))

    rerender({ request: { ...FIRST }, requestKey: 'first' })

    expect(result.current.readiness.state).toBe('ready')
    expect(check).toHaveBeenCalledTimes(1)
  })

  it('waits for the delay after the last change before checking', () => {
    jest.useFakeTimers()
    check.mockResolvedValue(READY)
    const { rerender } = renderReadiness({ request: FIRST, requestKey: 'first', delayMs: 300 })
    act(() => { jest.advanceTimersByTime(200) })
    rerender({ request: SECOND, requestKey: 'second', delayMs: 300 })
    act(() => { jest.advanceTimersByTime(200) })
    expect(check).not.toHaveBeenCalled()

    act(() => { jest.advanceTimersByTime(100) })

    expect(check).toHaveBeenCalledTimes(1)
    expect(check).toHaveBeenCalledWith(SECOND, expect.any(AbortSignal))
  })

  it('does not check while disabled or without a request', () => {
    const { result, rerender } = renderReadiness({ request: FIRST, requestKey: 'first', enabled: false })
    expect(result.current.readiness).toEqual({ state: 'idle' })
    rerender({ request: null, requestKey: null })
    expect(result.current.readiness).toEqual({ state: 'idle' })
    expect(check).not.toHaveBeenCalled()
  })

  it('reports the HTTP status and field errors of a failed check', async () => {
    check.mockRejectedValue({
      isAxiosError: true,
      response: { status: 422, data: { detail: 'Invalid request.', errors: [{ field: 'body.target_name', message: 'Required.' }] } },
    })

    const { result } = renderReadiness({ request: FIRST, requestKey: 'first' })

    await waitFor(() => expect(result.current.readiness).toEqual(
      { state: 'error', detail: 'Invalid request.: target_name: Required.', status: 422 }))
  })

  it('retries a server failure but not a rejected request', async () => {
    check
      .mockRejectedValueOnce(SERVER_ERROR)
      .mockRejectedValueOnce({ isAxiosError: true, response: { status: 400, data: { detail: 'Unknown technique.' } } })
    const { result } = renderReadiness({ request: FIRST, requestKey: 'first' })
    await waitFor(() => expect(result.current.readiness).toEqual(
      { state: 'error', detail: 'Try again later.', status: 503 }))
    expect(readinessRetryable(result.current.readiness)).toBe(true)

    act(() => result.current.retry())

    expect(result.current.readiness).toEqual({ state: 'loading' })
    await waitFor(() => expect(result.current.readiness).toEqual(
      { state: 'error', detail: 'Unknown technique.', status: 400 }))
    expect(readinessRetryable(result.current.readiness)).toBe(false)
    expect(check).toHaveBeenCalledTimes(2)
  })

  it('aborts an unanswered check on retry and ignores its late answer', async () => {
    let answerFirst: (readiness: ScenarioReadiness) => void = () => undefined
    check
      .mockReturnValueOnce(new Promise((resolve) => { answerFirst = resolve }))
      .mockReturnValueOnce(new Promise(() => undefined))
    const { result } = renderReadiness({ request: FIRST, requestKey: 'first' })
    const firstSignal = check.mock.calls[0]?.[1]

    act(() => result.current.retry())
    await act(async () => { answerFirst(READY) })

    expect(firstSignal?.aborted).toBe(true)
    expect(result.current.readiness).toEqual({ state: 'loading' })
  })
})
