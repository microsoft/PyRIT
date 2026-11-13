import { act, renderHook, waitFor } from '@testing-library/react'

import { agentApi } from '@/services/api'
import { useRuntime } from '@/hooks/useRuntime'
import { makeTarget } from '@/test-utils/targetFixtures'
import type { AgentStatus, TargetInstance } from '@/types'

import { useAgentStatus } from './useAgentStatus'

jest.mock('@/services/api', () => ({
  agentApi: { getStatus: jest.fn() },
}))
jest.mock('@/hooks/useRuntime', () => ({ useRuntime: jest.fn() }))

const getStatus = jest.mocked(agentApi.getStatus)
const runtime = jest.mocked(useRuntime)
const STATUS: AgentStatus = {
  available: false,
  unavailable_reason: "This Co-PyRIT server can't run agent conversations yet.",
  eligible_target_names: ['copilot'],
  excluded_targets: [],
}

describe('useAgentStatus', () => {
  beforeEach(() => {
    jest.resetAllMocks()
    runtime.mockReturnValue({ ready: true, state: 'ready', generation: 'first' })
    getStatus.mockResolvedValue(STATUS)
  })

  it('should read the status once the runtime is ready', async () => {
    runtime.mockReturnValue({ ready: false, state: 'connecting', generation: '' })
    const { result, rerender } = renderHook(useAgentStatus, { initialProps: [] as TargetInstance[] })
    expect(getStatus).not.toHaveBeenCalled()
    expect(result.current.loading).toBe(true)

    runtime.mockReturnValue({ ready: true, state: 'ready', generation: 'first' })
    rerender([])

    await waitFor(() => expect(result.current.loading).toBe(false))
    expect(result.current.status).toEqual(STATUS)
    expect(result.current.error).toBeNull()
  })

  it('should report a failed read and read again only on Retry', async () => {
    getStatus.mockRejectedValueOnce(new Error('Network down'))
    const { result } = renderHook(useAgentStatus, { initialProps: [] as TargetInstance[] })
    await waitFor(() => expect(result.current.error).toBe('Network down'))
    expect(result.current.status).toBeNull()
    expect(getStatus).toHaveBeenCalledTimes(1)

    act(() => { result.current.retry() })
    expect(result.current.loading).toBe(true)

    await waitFor(() => expect(result.current.status).toEqual(STATUS))
    expect(result.current.error).toBeNull()
    expect(getStatus).toHaveBeenCalledTimes(2)
  })

  it('should read again when the runtime generation or the target list changes', async () => {
    const targets = [makeTarget({ target_registry_name: 'copilot' })]
    const { result, rerender } = renderHook(useAgentStatus, { initialProps: targets })
    await waitFor(() => expect(result.current.loading).toBe(false))
    rerender(targets)
    expect(getStatus).toHaveBeenCalledTimes(1)

    runtime.mockReturnValue({ ready: true, state: 'ready', generation: 'second' })
    rerender(targets)
    await waitFor(() => expect(getStatus).toHaveBeenCalledTimes(2))

    rerender([...targets, makeTarget({ target_registry_name: 'chat' })])
    await waitFor(() => expect(getStatus).toHaveBeenCalledTimes(3))
  })

  it('should ignore a read that a newer read replaced', async () => {
    let resolveFirst: (status: AgentStatus) => void = () => {}
    getStatus.mockReturnValueOnce(new Promise((resolve) => { resolveFirst = resolve }))
    const { result } = renderHook(useAgentStatus, { initialProps: [] as TargetInstance[] })

    act(() => { result.current.retry() })
    await waitFor(() => expect(result.current.status).toEqual(STATUS))
    await act(async () => { resolveFirst({ ...STATUS, eligible_target_names: ['stale'] }) })

    expect(result.current.status).toEqual(STATUS)
  })
})
