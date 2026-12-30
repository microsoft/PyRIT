import { act, renderHook, waitFor } from '@testing-library/react'

import { scenarioSuitesApi } from '@/services/api'
import { capabilities } from '@/test-utils/promptGenerationFixtures'
import { makeTarget } from '@/test-utils/targetFixtures'
import type { ScenarioReadiness, ScenarioSuiteReadinessRequest, TargetInstance } from '@/types'

import { useSuiteReadiness } from './useSuiteReadiness'

jest.mock('@/services/api', () => ({ scenarioSuitesApi: { getReadiness: jest.fn() } }))
const getReadiness = jest.mocked(scenarioSuitesApi.getReadiness)

const FIRST: ScenarioSuiteReadinessRequest = { expected_version: 'v1', entries: [] }
const SECOND: ScenarioSuiteReadinessRequest = { expected_version: 'v1', entries: [], target_name: 'objective-target' }
const READY: ScenarioReadiness = { bindings: [], issues: [] }
const SERVER_ERROR = { isAxiosError: true, response: { status: 503, data: { detail: 'Try again later.' } } }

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
      ({ request }: { request: ScenarioSuiteReadinessRequest }) => useSuiteReadiness('nightly', request, [], true),
      { initialProps: { request: FIRST } },
    )
    await waitFor(() => expect(result.current.readiness).toEqual({ state: 'ready', readiness: READY }))

    rerender({ request: SECOND })
    expect(result.current.readiness).toEqual({ state: 'loading' })
    answerSecond(READY)
    await waitFor(() => expect(result.current.readiness.state).toBe('ready'))
    expect(getReadiness).toHaveBeenLastCalledWith('nightly', SECOND, expect.any(AbortSignal))
  })

  it.each([
    ['the objective target', 'objective-target', SECOND],
    ['the server default adversarial target', 'adversarial_chat', SECOND],
    ['the server default scoring target', 'objective_scorer_chat', SECOND],
    ['the selected adversarial target', 'adversary', { ...SECOND, adversarial_target_name: 'adversary' }],
    ['the selected scoring target', 'judge', { ...SECOND, scoring_target_name: 'judge' }],
  ])('checks again when what %s supports changes, but not for other targets', async (_role, used, request) => {
    getReadiness.mockResolvedValue(READY)
    const target = (name: string, multiTurn: boolean) => makeTarget({
      target_registry_name: name, capabilities: capabilities({ supports_multi_turn: multiTurn }),
    })
    const { rerender } = renderHook(
      ({ targets }: { targets: TargetInstance[] }) => useSuiteReadiness('nightly', request, targets, true),
      { initialProps: { targets: [target(used, true), target('other', true)] } },
    )
    await waitFor(() => expect(getReadiness).toHaveBeenCalledTimes(1))

    rerender({ targets: [target(used, true), target('other', false)] })
    expect(getReadiness).toHaveBeenCalledTimes(1)
    rerender({ targets: [target(used, false), target('other', false)] })
    await waitFor(() => expect(getReadiness).toHaveBeenCalledTimes(2))
  })

  it('reports the HTTP status of a failed check so callers can tell a changed suite apart', async () => {
    getReadiness.mockRejectedValue({ isAxiosError: true, response: { status: 409, data: { detail: 'Suite changed.' } } })

    const { result } = renderHook(() => useSuiteReadiness('nightly', FIRST, [], true))

    await waitFor(() => expect(result.current.readiness).toEqual({ state: 'error', detail: 'Suite changed.', status: 409 }))
  })

  it('does not check while disabled', () => {
    const { result } = renderHook(() => useSuiteReadiness('nightly', FIRST, [], false))

    expect(result.current.readiness).toEqual({ state: 'loading' })
    expect(getReadiness).not.toHaveBeenCalled()
  })

  it('checks the current request again on retry and reads as loading until that answer arrives', async () => {
    let answerRetry: (readiness: ScenarioReadiness) => void = () => undefined
    getReadiness
      .mockRejectedValueOnce(SERVER_ERROR)
      .mockReturnValueOnce(new Promise((resolve) => { answerRetry = resolve }))
    const { result } = renderHook(() => useSuiteReadiness('nightly', FIRST, [], true))
    await waitFor(() => expect(result.current.readiness).toEqual({ state: 'error', detail: 'Try again later.', status: 503 }))

    act(() => result.current.retry())

    expect(result.current.readiness).toEqual({ state: 'loading' })
    answerRetry(READY)
    await waitFor(() => expect(result.current.readiness).toEqual({ state: 'ready', readiness: READY }))
    expect(getReadiness).toHaveBeenCalledTimes(2)
    expect(getReadiness).toHaveBeenLastCalledWith('nightly', FIRST, expect.any(AbortSignal))
  })

  it('waits for an unanswered check on retry, then checks again and ignores the earlier answer', async () => {
    let answerFirst: (readiness: ScenarioReadiness) => void = () => undefined
    getReadiness
      .mockReturnValueOnce(new Promise((resolve) => { answerFirst = resolve }))
      .mockReturnValueOnce(new Promise(() => undefined))
    const { result } = renderHook(() => useSuiteReadiness('nightly', FIRST, [], true))
    const firstSignal = getReadiness.mock.calls[0]?.[2]

    act(() => result.current.retry())
    expect(getReadiness).toHaveBeenCalledTimes(1)
    await act(async () => { answerFirst(READY) })

    expect(firstSignal?.aborted).toBe(false)
    expect(getReadiness).toHaveBeenCalledTimes(2)
    expect(result.current.readiness).toEqual({ state: 'loading' })
  })
})
