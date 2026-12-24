import { createContext, useCallback, useContext, useMemo, useRef, useState } from 'react'
import type { Dispatch, ReactNode, SetStateAction } from 'react'

import type {
  AgentCall, AgentFindingDraft, AgentPanePreferences, AgentProposalRevision, UserPreferences,
} from '@/types'
import { carryFindingEdits } from '@/utils/agentFindingProposal'
import {
  AGENT_PANE_DEFAULT_WIDTH_PX, AGENT_PANE_MIN_WIDTH_PX, AGENT_PANE_OVERLAY_QUERY, agentPaneWidthBounds,
} from '@/utils/agentPaneWidth'
import { ownValue } from '@/utils/findingFields'

import type { MeasuredElement } from './useMeasuredElement'
import { useMediaQuery } from './useMediaQuery'
import { useUserPreferences } from './useUserPreferences'

interface AgentPaneProviderProps {
  children: ReactNode
}

interface AgentPaneContextValue extends AgentPanePreferences {
  readonly draft: string
  readonly setWorkspace: Dispatch<SetStateAction<MeasuredElement | null>>
  readonly workspaceElement: HTMLElement | undefined
  readonly overlay: boolean
  readonly bounds: ReturnType<typeof agentPaneWidthBounds>
  readonly drawnWidth: number
  setDragWidth: (width: number | null) => void
  setOpen: (open: boolean) => void
  /** Returns, and forgets, the open state this tab last asked for; null when another tab or the window changed it. */
  takeOpenRequest: () => boolean | null
  setWidth: (width: number) => void
  setPreferences: (change: Partial<Pick<AgentPanePreferences, 'target' | 'conversationId'>>) => void
  setDraft: Dispatch<SetStateAction<string>>
  /** The owner's unsaved edits of proposed findings, by proposal ID. */
  readonly findingDrafts: Readonly<Record<string, AgentFindingDraft>>
  /** Keeps a proposal's unsaved edits, or forgets them with null. */
  setFindingDraft: (proposalId: string, draft: AgentFindingDraft | null) => void
  /** Starts each open finding revision among `calls` from the unsaved edits of the proposal it revises. */
  carryFindingDrafts: (calls: readonly AgentCall[]) => void
  readonly revision: AgentProposalRevision | null
  setRevision: Dispatch<SetStateAction<AgentProposalRevision | null>>
}

const DEFAULT_AGENT_PANE: AgentPanePreferences = {
  open: false, width: AGENT_PANE_DEFAULT_WIDTH_PX, target: null, conversationId: null,
}

const AgentPaneContext = createContext<AgentPaneContextValue | null>(null)

/**
 * Agent pane state above every route; open state, width, target, and the open conversation are saved,
 * the drafts and the proposal a message asks to change only in memory.
 */
export function AgentPaneProvider({ children }: AgentPaneProviderProps) {
  const { preferences, updatePreferences } = useUserPreferences()
  const [draft, setDraft] = useState('')
  const [findingDrafts, setFindingDrafts] = useState<Readonly<Record<string, AgentFindingDraft>>>({})
  const [revision, setRevision] = useState<AgentProposalRevision | null>(null)
  const saved = preferences.agentPane ?? DEFAULT_AGENT_PANE
  const openRequest = useRef<boolean | null>(null)

  // Narrowing closes the open pane in this tab only, as the Attacks drawer closes: reopening it as an overlay
  // would cover the page and take focus. Widening brings it back.
  const overlay = useMediaQuery(AGENT_PANE_OVERLAY_QUERY)
  const [workspace, setWorkspace] = useState<MeasuredElement | null>(null)
  // The pane and toasts follow the drag, but the preference changes only on release.
  const [dragWidth, setDragWidth] = useState<number | null>(null)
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
  const setFindingDraft = useCallback((proposalId: string, next: AgentFindingDraft | null): void => {
    setFindingDrafts((current: Readonly<Record<string, AgentFindingDraft>>) => {
      if (next !== null) return { ...current, [proposalId]: next }
      if (ownValue(current, proposalId) === undefined) return current
      return Object.fromEntries(
        Object.entries(current).filter(([id]: [string, AgentFindingDraft]) => id !== proposalId),
      )
    })
  }, [])
  const carryFindingDrafts = useCallback((calls: readonly AgentCall[]): void => {
    setFindingDrafts((current: Readonly<Record<string, AgentFindingDraft>>) => carryFindingEdits(current, calls))
  }, [])

  const value = useMemo<AgentPaneContextValue>(() => {
    const bounds = agentPaneWidthBounds(workspace?.width || Number.POSITIVE_INFINITY, overlay)
    return {
      ...saved,
      open: saved.open && !closedForRoom,
      setWorkspace,
      workspaceElement: workspace?.element,
      overlay,
      bounds,
      drawnWidth: Math.min(bounds.max, Math.max(bounds.min, dragWidth ?? saved.width)),
      setDragWidth,
      draft,
      setOpen,
      takeOpenRequest,
      setWidth,
      setPreferences: update,
      setDraft,
      findingDrafts,
      setFindingDraft,
      carryFindingDrafts,
      revision,
      setRevision,
    }
  }, [
    saved, closedForRoom, workspace, overlay, dragWidth, draft, setOpen, takeOpenRequest, setWidth, update, findingDrafts,
    setFindingDraft, carryFindingDrafts, revision,
  ])

  return <AgentPaneContext.Provider value={value}>{children}</AgentPaneContext.Provider>
}

// eslint-disable-next-line react-refresh/only-export-components
export function useAgentPane(): AgentPaneContextValue {
  const context = useContext(AgentPaneContext)
  if (context === null) throw new Error('The Agent pane requires AgentPaneProvider.')
  return context
}
