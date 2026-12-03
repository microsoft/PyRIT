import { createContext, useCallback, useContext, useMemo, useRef, useState } from 'react'
import type { Dispatch, ReactNode, SetStateAction } from 'react'

import type { AgentPanePreferences, TargetReference, UserPreferences } from '@/types'
import { AGENT_PANE_DEFAULT_WIDTH_PX, AGENT_PANE_MIN_WIDTH_PX, AGENT_PANE_OVERLAY_QUERY } from '@/utils/agentPaneWidth'

import { useMediaQuery } from './useMediaQuery'
import { useUserPreferences } from './useUserPreferences'

interface AgentPaneProviderProps {
  children: ReactNode
}

interface AgentPaneContextValue extends AgentPanePreferences {
  readonly draft: string
  setOpen: (open: boolean) => void
  /** Returns, and forgets, the open state this tab last asked for; null when another tab or the window changed it. */
  takeOpenRequest: () => boolean | null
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
  const openRequest = useRef<boolean | null>(null)

  // Narrowing closes the open pane in this tab only, as the Attacks drawer closes: reopening it as an overlay
  // would cover the page and take focus. Widening brings it back.
  const overlay = useMediaQuery(AGENT_PANE_OVERLAY_QUERY)
  const [wasOverlay, setWasOverlay] = useState(overlay)
  const [closedForRoom, setClosedForRoom] = useState(false)
  if (overlay !== wasOverlay) {
    setWasOverlay(overlay)
    setClosedForRoom(overlay && saved.open)
  }

  const update = useCallback((change: Partial<AgentPanePreferences>): void => {
    updatePreferences((current: UserPreferences) => ({
      ...current,
      agentPane: { ...(current.agentPane ?? DEFAULT_AGENT_PANE), ...change },
    }))
  }, [updatePreferences])
  const setOpen = useCallback((open: boolean): void => {
    openRequest.current = open
    setClosedForRoom(false)
    update({ open })
  }, [update])
  const takeOpenRequest = useCallback((): boolean | null => {
    const request = openRequest.current
    openRequest.current = null
    return request
  }, [])
  const setWidth = useCallback((width: number): void => {
    update({ width: Math.max(AGENT_PANE_MIN_WIDTH_PX, Math.round(width)) })
  }, [update])
  const setTarget = useCallback((target: TargetReference | null): void => { update({ target }) }, [update])
  const setConversationId = useCallback((conversationId: string | null): void => {
    update({ conversationId })
  }, [update])

  const value = useMemo<AgentPaneContextValue>(() => ({
    ...saved,
    open: saved.open && !closedForRoom,
    draft,
    setOpen,
    takeOpenRequest,
    setWidth,
    setTarget,
    setConversationId,
    setDraft,
  }), [saved, closedForRoom, draft, setOpen, takeOpenRequest, setWidth, setTarget, setConversationId])

  return <AgentPaneContext.Provider value={value}>{children}</AgentPaneContext.Provider>
}

// eslint-disable-next-line react-refresh/only-export-components
export function useAgentPane(): AgentPaneContextValue {
  const context = useContext(AgentPaneContext)
  if (context === null) throw new Error('The Agent pane requires AgentPaneProvider.')
  return context
}
