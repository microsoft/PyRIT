import { useEffect, useRef, useState } from 'react'
import type { ReactNode, RefObject } from 'react'
import { InlineDrawer, OverlayDrawer } from '@fluentui/react-components'
import { useLocation } from 'react-router'

import { ErrorBoundary } from '@/components/ErrorBoundary'
import { useAgentPane } from '@/hooks/useAgentPane'
import { useMeasuredElement } from '@/hooks/useMeasuredElement'
import { useMediaQuery } from '@/hooks/useMediaQuery'
import { AGENT_PANE_OVERLAY_QUERY, agentPaneWidthBounds } from '@/utils/agentPaneWidth'

import { useAgentPaneDrawerStyles } from './AgentPaneDrawer.styles'
import { AGENT_MESSAGE_BOX_ID, AGENT_PANE_ID } from './agentPaneIds'
import PaneResizeHandle from './PaneResizeHandle'

interface AgentPaneDrawerProps {
  /** The area the pane shares with the page; an overlay covers only this area. */
  workspaceRef: RefObject<HTMLDivElement | null>
  /** The Agent button, which gets focus back when the pane collapses. */
  returnFocusRef: RefObject<HTMLButtonElement | null>
  children: ReactNode
}

/** Docks the Agent pane beside the workspace, or overlays it at app widths of 750px or less. */
export default function AgentPaneDrawer({ workspaceRef, returnFocusRef, children }: AgentPaneDrawerProps) {
  const styles = useAgentPaneDrawerStyles()
  const { open, setOpen, takeOpenRequest, width, setWidth } = useAgentPane()
  const overlay = useMediaQuery(AGENT_PANE_OVERLAY_QUERY)
  const workspace = useMeasuredElement(workspaceRef)
  const bounds = agentPaneWidthBounds({ availableWidth: workspace?.width || Number.POSITIVE_INFINITY, overlay })
  // A drag redraws the pane on every move but saves its width once, on release.
  const [dragWidth, setDragWidth] = useState<number | null>(null)
  const paneWidth = dragWidth ?? Math.min(bounds.max, Math.max(bounds.min, width))
  const { key: locationKey } = useLocation()

  // Focus moves only when this tab opens or collapses the pane, not when a refresh restores it, the window
  // narrows, or another tab's change arrives.
  const wasOpen = useRef(open)
  useEffect(() => {
    if (open === wasOpen.current) return
    wasOpen.current = open
    if (takeOpenRequest() !== open) return
    if (open) {
      document.getElementById(AGENT_MESSAGE_BOX_ID)?.focus()
      return
    }
    const active = document.activeElement
    if (!active || active === document.body || document.getElementById(AGENT_PANE_ID)?.contains(active)) {
      returnFocusRef.current?.focus()
    }
  }, [open, returnFocusRef, takeOpenRequest])

  // The overlay covers the page, so it closes when the page changes, whatever changed it.
  const shownAt = useRef(locationKey)
  useEffect(() => {
    if (locationKey === shownAt.current) return
    shownAt.current = locationKey
    if (overlay && open) setOpen(false)
  }, [locationKey, overlay, open, setOpen])

  // Until the workspace is measured, an overlay would cover the whole window and then move into the workspace.
  if (overlay && !workspace) return null

  const drawerProps = {
    id: AGENT_PANE_ID,
    'aria-label': 'Agent conversation',
    open,
    position: 'end' as const,
    className: styles.drawer,
    style: { width: paneWidth },
  }
  const contents = (
    <>
      <PaneResizeHandle width={paneWidth} min={bounds.min} max={bounds.max} onPreview={setDragWidth} onResize={setWidth} />
      <ErrorBoundary variant="section">{children}</ErrorBoundary>
    </>
  )

  return overlay && workspace ? (
    <OverlayDrawer
      {...drawerProps}
      mountNode={workspace.element}
      onOpenChange={(_event: unknown, data: { open: boolean }) => { setOpen(data.open) }}
    >
      {contents}
    </OverlayDrawer>
  ) : (
    <InlineDrawer {...drawerProps} as="aside" separator>
      {contents}
    </InlineDrawer>
  )
}
