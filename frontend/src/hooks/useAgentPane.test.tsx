import { useState } from 'react'
import type { ChangeEvent, ReactNode } from 'react'

import { act, render, renderHook, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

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

function DraftBox({ page }: { page: string }) {
  const { draft, setDraft } = useAgentPane()
  return (
    <label>
      {`${page} draft`}
      <input value={draft} onChange={(event: ChangeEvent<HTMLInputElement>) => { setDraft(event.target.value) }} />
    </label>
  )
}

function TwoPages() {
  const [page, setPage] = useState('Attacks')
  return (
    <>
      <button onClick={() => { setPage('Datasets') }}>Datasets</button>
      {page === 'Attacks' ? <DraftBox key="attacks" page="Attacks" /> : <DraftBox key="datasets" page="Datasets" />}
    </>
  )
}

describe('useAgentPane', () => {
  beforeEach(() => {
    window.localStorage.clear()
    jest.clearAllMocks()
  })

  it('should start collapsed at the default width with no target, conversation, or draft', () => {
    const { result } = renderHook(() => useAgentPane(), { wrapper })

    expect(result.current.open).toBe(false)
    expect(result.current.width).toBe(390)
    expect(result.current.target).toBeNull()
    expect(result.current.conversationId).toBeNull()
    expect(result.current.draft).toBe('')
  })

  it('should remember open state, width, target, and the open conversation after a refresh, but not the draft', () => {
    const first = renderHook(() => useAgentPane(), { wrapper })
    act(() => {
      first.result.current.setOpen(true)
      first.result.current.setWidth(520)
      first.result.current.setTarget(AGENT_TARGET)
      first.result.current.setConversationId('c1')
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

  it('should keep the draft when the page under the provider changes', async () => {
    const user = userEvent.setup()
    render(<TwoPages />, { wrapper })

    await user.type(screen.getByLabelText('Attacks draft'), 'Unsent question')
    await user.click(screen.getByRole('button', { name: 'Datasets' }))

    expect(screen.getByLabelText('Datasets draft')).toHaveValue('Unsent question')
  })

  it('should keep the saved width at 240px or more', () => {
    const { result } = renderHook(() => useAgentPane(), { wrapper })

    act(() => { result.current.setWidth(100) })

    expect(result.current.width).toBe(240)
    expect(readUserPreferences('tenant:alice').agentPane?.width).toBe(240)
  })
})
