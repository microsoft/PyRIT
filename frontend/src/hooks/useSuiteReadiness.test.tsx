import { renderHook, waitFor } from '@testing-library/react'

import { scenarioSuitesApi } from '@/services/api'
import type { ScenarioReadiness, ScenarioSuiteReadinessRequest } from '@/types'

import { useSuiteReadiness } from './useSuiteReadiness'

jest.mock('@/services/api', () => ({ scenarioSuitesApi: { getReadiness: jest.fn() } }))
const getReadiness = jest.mocked(scenarioSuitesApi.getReadiness)

const FIRST: ScenarioSuiteReadinessRequest = { expected_version: 'v1', entries: [] }
const SECOND: ScenarioSuiteReadinessRequest = { expected_version: 'v1', entries: [], target_name: 'objective-target' }
const READY: ScenarioReadiness = { bindings: [], issues: [] }

beforeEach(() => {
  getReadiness.mockReset()
})

describe('useSuiteReadiness', () => {
  it('reads as loading until the answer for the current request arrives', async () => {
    let answerSecond: (readiness: ScenarioReadiness) => void = () => undefined
    getReadiness
      .mockResolvedValueOnce(READY)
      .mockReturnValueOnce(new Promise((resolve) => { answerSecond = resolve }))
    const { result, rerender } = renderHook(
      ({ request }: { request: ScenarioSuiteReadinessRequest }) => useSuiteReadiness('nightly', request, true),
      { initialProps: { request: FIRST } },
    )
    await waitFor(() => expect(result.current).toEqual({ state: 'ready', readiness: READY }))

    rerender({ request: SECOND })
    expect(result.current).toEqual({ state: 'loading' })
    answerSecond(READY)
    await waitFor(() => expect(result.current.state).toBe('ready'))
    expect(getReadiness).toHaveBeenLastCalledWith('nightly', SECOND, expect.any(AbortSignal))
  })

  it('reports the HTTP status of a failed check so callers can tell a changed suite apart', async () => {
    getReadiness.mockRejectedValue({ isAxiosError: true, response: { status: 409, data: { detail: 'Suite changed.' } } })

    const { result } = renderHook(() => useSuiteReadiness('nightly', FIRST, true))

    await waitFor(() => expect(result.current).toEqual({ state: 'error', detail: 'Suite changed.', status: 409 }))
  })

  it('does not check while disabled', () => {
    const { result } = renderHook(() => useSuiteReadiness('nightly', FIRST, false))

    expect(result.current).toEqual({ state: 'loading' })
    expect(getReadiness).not.toHaveBeenCalled()
  })
})
