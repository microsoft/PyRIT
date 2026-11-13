import { useEffect, useRef } from 'react'
import type { ReactNode, RefObject } from 'react'
import { InlineDrawer, OverlayDrawer } from '@fluentui/react-components'

import { useAgentPane } from '@/hooks/useAgentPane'
import { useMeasuredElement } from '@/hooks/useMeasuredElement'
import { useMediaQuery } from '@/hooks/useMediaQuery'
import { AGENT_PANE_OVERLAY_QUERY, clampAgentPaneWidth } from '@/utils/agentPaneWidth'

import { useAgentPaneDrawerStyles } from './AgentPaneDrawer.styles'
import { AGENT_MESSAGE_BOX_ID, AGENT_PANE_ID } from './agentPaneIds'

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
  const { open, setOpen, width } = useAgentPane()
  const overlay = useMediaQuery(AGENT_PANE_OVERLAY_QUERY)
  const workspace = useMeasuredElement(workspaceRef)
  const paneWidth = workspace?.width
    ? clampAgentPaneWidth({ width, availableWidth: workspace.width, overlay })
    : width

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

  return overlay ? (
    <OverlayDrawer
      {...drawerProps}
      {...(workspace ? { mountNode: workspace.element } : {})}
      onOpenChange={(_event: unknown, data: { open: boolean }) => { setOpen(data.open) }}
    >
      {children}
    </OverlayDrawer>
  ) : (
    <InlineDrawer {...drawerProps} as="aside" separator>
      {children}
    </InlineDrawer>
  )
}
