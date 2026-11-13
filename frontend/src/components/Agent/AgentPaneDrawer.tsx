import { useEffect, useRef, useState } from 'react'
import type { ReactNode, RefObject } from 'react'
import { InlineDrawer, OverlayDrawer } from '@fluentui/react-components'

import { useAgentPane } from '@/hooks/useAgentPane'
import { useMeasuredElement } from '@/hooks/useMeasuredElement'
import { useMediaQuery } from '@/hooks/useMediaQuery'
import { AGENT_PANE_OVERLAY_QUERY, agentPaneWidthBounds, clampAgentPaneWidth } from '@/utils/agentPaneWidth'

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
  const { open, setOpen, width, setWidth } = useAgentPane()
  const overlay = useMediaQuery(AGENT_PANE_OVERLAY_QUERY)
  const workspace = useMeasuredElement(workspaceRef)
  const space = { availableWidth: workspace?.width || Number.POSITIVE_INFINITY, overlay }
  const bounds = agentPaneWidthBounds(space)
  // A drag redraws the pane on every move but saves its width once, on release.
  const [dragWidth, setDragWidth] = useState<number | null>(null)
  const paneWidth = dragWidth ?? clampAgentPaneWidth({ width, ...space })

  // Focus moves only when the operator opens or collapses the pane, not when a refresh restores it.
  const wasOpen = useRef(open)
  useEffect(() => {
    if (open === wasOpen.current) return
    wasOpen.current = open
    if (open) {
      document.getElementById(AGENT_MESSAGE_BOX_ID)?.focus()
      return
    }
    const active = document.activeElement
    if (!active || active === document.body || document.getElementById(AGENT_PANE_ID)?.contains(active)) {
      returnFocusRef.current?.focus()
    }
  }, [open, returnFocusRef])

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
      {children}
    </>
  )

  return overlay ? (
    <OverlayDrawer
      {...drawerProps}
      {...(workspace ? { mountNode: workspace.element } : {})}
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
