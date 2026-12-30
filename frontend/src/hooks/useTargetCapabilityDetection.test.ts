import { act, renderHook } from '@testing-library/react'

import { targetsApi } from '@/services/api'
import { makeTarget } from '@/test-utils/targetFixtures'
import type { TargetInstance } from '@/types'
import { TARGET_DETECTION_POLL_INTERVAL_MS, useTargetCapabilityDetection } from './useTargetCapabilityDetection'

jest.mock('@/services/api', () => ({
  targetsApi: { detectCapabilities: jest.fn(), listTargets: jest.fn() },
}))

const detectCapabilities = jest.mocked(targetsApi.detectCapabilities)
const listTargets = jest.mocked(targetsApi.listTargets)

const first = makeTarget({ target_registry_name: 'first', target_type: 'OpenAIChatTarget' })
const second = makeTarget({ target_registry_name: 'second', target_type: 'OpenAIChatTarget' })
const detectedFirst: TargetInstance = {
  ...first, capabilities: { ...first.capabilities, supports_multi_turn: false }, capabilities_detected: true,
}

const waiting = (target: TargetInstance): TargetInstance => ({ ...target, capability_detection_state: 'waiting' })
const checking = (target: TargetInstance): TargetInstance => ({ ...target, capability_detection_state: 'checking' })

/** What the server lists from now on. */
function serve(...items: TargetInstance[]): void {
  listTargets.mockResolvedValue({ items, pagination: { limit: 200, has_more: false } })
}

async function pollAsync(): Promise<void> {
  await act(() => jest.advanceTimersByTimeAsync(TARGET_DETECTION_POLL_INTERVAL_MS))
}

function renderDetection() {
  const onTargetDetected = jest.fn()
  const view = renderHook(
    ({ generation }) => useTargetCapabilityDetection({ generation, onTargetDetected }),
    { initialProps: { generation: 'generation-1' } },
  )
  const states = (): Record<string, string> => Object.fromEntries(
    Object.entries(view.result.current.results).map(([name, result]) => [name, result.state]),
  )
  return { ...view, onTargetDetected, states }
}

describe('useTargetCapabilityDetection', () => {
  beforeEach(() => {
    jest.useFakeTimers()
    detectCapabilities.mockReset()
    detectCapabilities.mockImplementation((target) => Promise.resolve(waiting(target)))
    listTargets.mockReset()
  })
  afterEach(() => { jest.useRealTimers() })

  it('should follow each started detection until the server has finished it', async () => {
    const { result, onTargetDetected, states } = renderDetection()
    serve(checking(first), waiting(second))

    await act(async () => { void result.current.start([first, second]) })
    expect(states()).toEqual({ first: 'Checking...', second: 'Waiting' })
    expect(result.current.running).toBe(true)

    serve(detectedFirst, checking(second))
    await pollAsync()
    expect(states()).toEqual({ first: 'Saved', second: 'Checking...' })
    expect(onTargetDetected.mock.calls).toEqual([[detectedFirst, first, true]])
    expect(result.current.detectedTargets.first).toBe(detectedFirst)

    serve(detectedFirst, { ...second, capability_detection_error: 'Provider unavailable' })
    await pollAsync()
    expect(result.current.results.second).toEqual({ state: 'Failed', requested: true, error: 'Provider unavailable' })
    expect(result.current.detectedTargets.second.capability_detection_error).toBe('Provider unavailable')
    expect(onTargetDetected).toHaveBeenCalledTimes(1)
    expect(result.current.running).toBe(false)

    listTargets.mockClear()
    await pollAsync()
    expect(listTargets).not.toHaveBeenCalled()
  })

  it('should start round robins last, so they use the results of their inner targets', async () => {
    const roundRobin = makeTarget({
      target_registry_name: 'pool', target_type: 'RoundRobinTarget', inner_targets: [first, second],
    })
    const { result } = renderDetection()
    serve(first, roundRobin, second)

    await act(async () => { void result.current.start([first, roundRobin, second]) })

    expect(detectCapabilities.mock.calls.map(([target]) => target)).toEqual([first, second, roundRobin])
  })

  it('should show a detection that already runs without treating it as started here', async () => {
    const { result, onTargetDetected, states } = renderDetection()
    serve(checking(first), second)

    await act(async () => { result.current.follow([checking(first), second]) })
    expect(states()).toEqual({ first: 'Checking...' })
    expect(result.current.running).toBe(false)

    serve(detectedFirst, second)
    await pollAsync()
    expect(states()).toEqual({})
    expect(result.current.detectedTargets.first).toBe(detectedFirst)
    expect(onTargetDetected).toHaveBeenCalledWith(detectedFirst, checking(first), false)
    expect(detectCapabilities).not.toHaveBeenCalled()
  })

  it('should keep a detection started here running when the page then loads the target it checks', async () => {
    const { result, onTargetDetected } = renderDetection()
    serve(checking(first))
    await act(async () => { void result.current.start([first]) })

    await act(async () => { result.current.follow([checking(first)]) })
    expect(result.current.results.first).toEqual({ state: 'Checking...', requested: true })
    expect(result.current.running).toBe(true)

    serve(detectedFirst)
    await pollAsync()
    expect(result.current.results.first).toEqual({ state: 'Saved', requested: true })
    expect(onTargetDetected.mock.calls).toEqual([[detectedFirst, first, true]])
  })

  it('should follow each loaded copy of a target once, since a list keeps its old state', async () => {
    const { result, states } = renderDetection()
    const loaded = checking(first)
    serve({ ...first, capability_detection_error: 'Provider unavailable' })
    await act(async () => { result.current.follow([loaded]) })
    expect(states()).toEqual({})
    expect(result.current.detectedTargets.first.capability_detection_error).toBe('Provider unavailable')
    listTargets.mockClear()

    await act(async () => { result.current.follow([loaded, second]) })
    expect(states()).toEqual({})
    expect(listTargets).not.toHaveBeenCalled()

    serve(checking(first))
    await act(async () => { result.current.follow([checking(first)]) })
    expect(states()).toEqual({ first: 'Checking...' })
  })

  it('should not finish a detection from a list requested before it started', async () => {
    let answer!: () => void
    listTargets.mockImplementationOnce(() => new Promise((resolve) => {
      answer = () => resolve({ items: [first, second], pagination: { limit: 200, has_more: false } })
    }))
    const { result, states } = renderDetection()
    await act(async () => { result.current.follow([checking(first), waiting(second)]) })

    await act(async () => { void result.current.start([first]) })
    serve(checking(first), second)
    await act(async () => { answer() })

    expect(states()).toEqual({ first: 'Waiting' })
    await pollAsync()
    expect(states()).toEqual({ first: 'Checking...' })
  })

  it('should keep the failure of a start while the server still checks that target', async () => {
    const { result } = renderDetection()
    serve(checking(first))
    await act(async () => { result.current.follow([checking(first)]) })
    detectCapabilities.mockRejectedValueOnce(new Error('Request failed'))

    await act(async () => { void result.current.start([first]) })
    await pollAsync()

    expect(result.current.results.first).toEqual({ state: 'Failed', requested: true, error: 'Request failed' })
  })

  it('should keep following through a failed read', async () => {
    const { result, states } = renderDetection()
    listTargets.mockRejectedValueOnce(new Error('Network Error'))

    await act(async () => { void result.current.start([first]) })
    expect(states()).toEqual({ first: 'Waiting' })

    serve(detectedFirst)
    await pollAsync()
    expect(states()).toEqual({ first: 'Saved' })
  })

  it.each([
    ['deleted', []],
    ['replaced', [{ ...detectedFirst, identifier: { ...first.identifier, hash: 'another-target' } }]],
    ['replaced by one with the same identity', [first]],
  ])('should fail a detection whose target was %s', async (_, items) => {
    const { result, onTargetDetected } = renderDetection()
    serve(...items)

    await act(async () => { void result.current.start([first]) })

    expect(result.current.results.first).toEqual({
      state: 'Failed', requested: true, error: 'The target was deleted or replaced.',
    })
    expect(onTargetDetected).not.toHaveBeenCalled()
  })

  it('should stop following when the backend restarts', async () => {
    const { result, rerender, states, onTargetDetected } = renderDetection()
    serve(checking(first))
    await act(async () => { void result.current.start([first]) })

    rerender({ generation: 'generation-2' })
    expect(states()).toEqual({})
    expect(result.current.running).toBe(false)
    serve(detectedFirst)
    await pollAsync()

    expect(states()).toEqual({})
    expect(onTargetDetected).not.toHaveBeenCalled()
  })
})
