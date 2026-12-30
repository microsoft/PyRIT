import type { ReactNode } from 'react'

import { act, renderHook } from '@testing-library/react'

import type { TargetReference } from '@/types'
import { readUserPreferences } from '@/utils/userPreferences'

import { AgentPaneProvider, useAgentPane } from './useAgentPane'
import { UserPreferencesProvider } from './useUserPreferences'

const AGENT_TARGET: TargetReference = { registryName: 'agent', identifierHash: 'agent-hash' }

function wrapper({ children }: { children: ReactNode }) {
  return (
    <UserPreferencesProvider accountKey="tenant:alice">
      <AgentPaneProvider>{children}</AgentPaneProvider>
    </UserPreferencesProvider>
  )
}

describe('useAgentPane', () => {
  beforeEach(() => {
    window.localStorage.clear()
    jest.clearAllMocks()
  })

  it('should remember open state, width, target, and the open conversation after a refresh, but not the draft', () => {
    const first = renderHook(() => useAgentPane(), { wrapper })
    act(() => {
      first.result.current.setOpen(true)
      first.result.current.setWidth(520)
      first.result.current.setPreferences({ target: AGENT_TARGET })
      first.result.current.setPreferences({ conversationId: 'c1' })
      first.result.current.setDraft('Unsent question')
    })
    expect(readUserPreferences('tenant:alice').agentPane).toEqual({
      open: true, width: 520, target: AGENT_TARGET, conversationId: 'c1',
    })
    expect(JSON.stringify(window.localStorage)).not.toContain('Unsent question')
    first.unmount()

    const { result } = renderHook(() => useAgentPane(), { wrapper })
    expect(result.current.open).toBe(true)
    expect(result.current.width).toBe(520)
    expect(result.current.target).toEqual(AGENT_TARGET)
    expect(result.current.conversationId).toBe('c1')
    expect(result.current.draft).toBe('')
  })

  it('should keep the saved width at 240px or more', () => {
    const { result } = renderHook(() => useAgentPane(), { wrapper })

    act(() => { result.current.setWidth(100) })

    expect(result.current.width).toBe(240)
    expect(readUserPreferences('tenant:alice').agentPane?.width).toBe(240)
  })
})
