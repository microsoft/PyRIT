import { createContext, useCallback, useContext, useMemo, useState } from 'react'
import type { Dispatch, ReactNode, SetStateAction } from 'react'

import type { AgentPanePreferences, TargetReference, UserPreferences } from '@/types'
import { AGENT_PANE_DEFAULT_WIDTH_PX, AGENT_PANE_MIN_WIDTH_PX } from '@/utils/agentPaneWidth'

import { useUserPreferences } from './useUserPreferences'

interface AgentPaneProviderProps {
  children: ReactNode
}

interface AgentPaneContextValue extends AgentPanePreferences {
  readonly draft: string
  setOpen: (open: boolean) => void
  setWidth: (width: number) => void
  setTarget: (target: TargetReference | null) => void
  setConversationId: (conversationId: string | null) => void
  setDraft: Dispatch<SetStateAction<string>>
}

const DEFAULT_AGENT_PANE: AgentPanePreferences = {
  open: false, width: AGENT_PANE_DEFAULT_WIDTH_PX, target: null, conversationId: null,
}

const AgentPaneContext = createContext<AgentPaneContextValue | null>(null)

/**
 * Agent pane state above every route; open state, width, target, and the open conversation are saved,
 * the draft only in memory.
 */
export function AgentPaneProvider({ children }: AgentPaneProviderProps) {
  const { preferences, updatePreferences } = useUserPreferences()
  const [draft, setDraft] = useState('')
  const saved = preferences.agentPane ?? DEFAULT_AGENT_PANE

  const update = useCallback((change: Partial<AgentPanePreferences>): void => {
    updatePreferences((current: UserPreferences) => ({
      ...current,
      agentPane: { ...(current.agentPane ?? DEFAULT_AGENT_PANE), ...change },
    }))
  }, [updatePreferences])
  const setOpen = useCallback((open: boolean): void => { update({ open }) }, [update])
  const setWidth = useCallback((width: number): void => {
    update({ width: Math.max(AGENT_PANE_MIN_WIDTH_PX, Math.round(width)) })
  }, [update])
  const setTarget = useCallback((target: TargetReference | null): void => { update({ target }) }, [update])
  const setConversationId = useCallback((conversationId: string | null): void => {
    update({ conversationId })
  }, [update])

  const value = useMemo<AgentPaneContextValue>(() => ({
    ...saved, draft, setOpen, setWidth, setTarget, setConversationId, setDraft,
  }), [saved, draft, setOpen, setWidth, setTarget, setConversationId])

  return <AgentPaneContext.Provider value={value}>{children}</AgentPaneContext.Provider>
}

// eslint-disable-next-line react-refresh/only-export-components
export function useAgentPane(): AgentPaneContextValue {
  const context = useContext(AgentPaneContext)
  if (context === null) throw new Error('The Agent pane requires AgentPaneProvider.')
  return context
}
