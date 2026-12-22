import { useEffect, useRef } from 'react'
import type { ReactNode, RefObject } from 'react'
import { Drawer } from '@fluentui/react-components'
import { useLocation } from 'react-router'

import { ErrorBoundary } from '@/components/ErrorBoundary'
import { useAgentPane } from '@/hooks/useAgentPane'

import { useAgentPaneStyles } from './AgentPane.styles'
import { AGENT_PANE_ID, focusAgentMessageBox } from './agentPaneIds'
import PaneResizeHandle from './PaneResizeHandle'

interface AgentPaneDrawerProps {
  /** The Agent button, which gets focus back when the pane collapses. */
  returnFocusRef: RefObject<HTMLButtonElement | null>
  children: ReactNode
}

/** Docks the Agent pane beside the workspace, or overlays it at app widths of 750px or less. */
export default function AgentPaneDrawer({ returnFocusRef, children }: AgentPaneDrawerProps) {
  const styles = useAgentPaneStyles()
  const {
    open, setOpen, takeOpenRequest, overlay, workspaceElement, bounds, drawnWidth, setDragWidth, setWidth,
  } = useAgentPane()
  const { key: locationKey } = useLocation()

  // Focus moves only when this tab opens or collapses the pane, not when a refresh restores it, the window
  // narrows, or another tab's change arrives.
  const wasOpen = useRef(open)
  useEffect(() => {
    if (open === wasOpen.current) return
    wasOpen.current = open
    if (takeOpenRequest() !== open) return
    if (open) {
      focusAgentMessageBox()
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
  if (overlay && !workspaceElement) return null

  return (
    <Drawer
      id={AGENT_PANE_ID}
      as="aside"
      aria-label="Agent conversation"
      type={overlay ? 'overlay' : 'inline'}
      mountNode={workspaceElement}
      position="end"
      separator
      open={open}
      onOpenChange={(_event: unknown, data: { open: boolean }) => { setOpen(data.open) }}
      className={styles.drawer}
      style={{ width: drawnWidth }}
    >
      <PaneResizeHandle width={drawnWidth} min={bounds.min} max={bounds.max} onPreview={setDragWidth} onResize={setWidth} />
      <ErrorBoundary variant="section">{children}</ErrorBoundary>
    </Drawer>
  )
}
