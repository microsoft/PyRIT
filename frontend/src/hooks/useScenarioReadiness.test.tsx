import { act, renderHook, waitFor } from '@testing-library/react'

import { scenariosApi } from '@/services/api'
import type { ScenarioReadiness, ScenarioRunSizeEstimateRequest } from '@/types'

import { readinessRetryable, useScenarioReadiness } from './useScenarioReadiness'

jest.mock('@/services/api', () => ({ scenariosApi: { getReadiness: jest.fn() } }))
const getReadiness = jest.mocked(scenariosApi.getReadiness)

const FIRST: ScenarioRunSizeEstimateRequest = { target_name: 'target-a' }
const SECOND: ScenarioRunSizeEstimateRequest = { target_name: 'target-b' }
const READY: ScenarioReadiness = { bindings: [], issues: [] }

interface Props {
  request: ScenarioRunSizeEstimateRequest | null
  requestKey: string | null
  enabled?: boolean
}

function renderReadiness(initialProps: Props) {
  return renderHook(
    ({ request, requestKey, enabled = true }: Props) => useScenarioReadiness({
      scenarioName: 'airt.jailbreak', request, requestKey, enabled,
    }),
    { initialProps },
  )
}

beforeEach(() => {
  getReadiness.mockReset()
})

describe('useScenarioReadiness', () => {
  it('reads as loading until the answer for the current request arrives and ignores a late earlier one', async () => {
    let answerFirst: (readiness: ScenarioReadiness) => void = () => undefined
    getReadiness
      .mockReturnValueOnce(new Promise((resolve) => { answerFirst = resolve }))
      .mockResolvedValueOnce(READY)
    const { result, rerender } = renderReadiness({ request: FIRST, requestKey: 'first' })
    await waitFor(() => expect(getReadiness).toHaveBeenCalledTimes(1))
    const firstSignal = getReadiness.mock.calls[0]?.[2]

    rerender({ request: SECOND, requestKey: 'second' })
    expect(result.current.readiness).toEqual({ state: 'loading' })
    await act(async () => { answerFirst({ bindings: [], issues: [{ role: 'configuration', component: 'x', reason: 'Old.', remediation: '' }] }) })
    expect(firstSignal?.aborted).toBe(true)
    await waitFor(() => expect(result.current.readiness).toEqual({ state: 'ready', readiness: READY }))
    expect(getReadiness).toHaveBeenLastCalledWith('airt.jailbreak', SECOND, expect.any(AbortSignal))
  })

  it('checks a rebuilt request with the same key only once', async () => {
    getReadiness.mockResolvedValue(READY)
    const { result, rerender } = renderReadiness({ request: FIRST, requestKey: 'first' })
    await waitFor(() => expect(result.current.readiness.state).toBe('ready'))

    rerender({ request: { ...FIRST }, requestKey: 'first' })

    expect(result.current.readiness.state).toBe('ready')
    expect(getReadiness).toHaveBeenCalledTimes(1)
  })

  it('does not check while disabled or without a request', () => {
    const { result, rerender } = renderReadiness({ request: FIRST, requestKey: 'first', enabled: false })
    expect(result.current.readiness).toEqual({ state: 'idle' })
    rerender({ request: null, requestKey: null })
    expect(result.current.readiness).toEqual({ state: 'idle' })
    expect(getReadiness).not.toHaveBeenCalled()
  })

  it('retries a server failure but not a rejected request', async () => {
    getReadiness
      .mockRejectedValueOnce({ isAxiosError: true, response: { status: 503, data: { detail: 'Try again later.' } } })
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
    expect(getReadiness).toHaveBeenCalledTimes(2)
  })
})
