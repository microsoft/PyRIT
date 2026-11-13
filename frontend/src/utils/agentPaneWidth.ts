/** The narrowest the Agent pane is drawn or saved. */
export const AGENT_PANE_MIN_WIDTH_PX = 240
export const AGENT_PANE_DEFAULT_WIDTH_PX = 390
/** At app widths of 750px or less the pane overlays the workspace; above that it docks beside it. */
export const AGENT_PANE_OVERLAY_QUERY = '(max-width: 750px)'

const AGENT_PANE_MAX_WIDTH_PX = 600
const AGENT_PANE_ROOMY_MIN_WIDTH_PX = 300
const DOCKED_WORKSPACE_MIN_WIDTH_PX = 320

interface AgentPaneWidthInput {
  readonly width: number
  /** The width the workspace and the pane share. */
  readonly availableWidth: number
  readonly overlay: boolean
}

/**
 * The width to draw the pane at: the saved width, kept within what the space allows.
 * A docked pane leaves the workspace 320px when it can, and never drops below 240px.
 */
export function clampAgentPaneWidth({ width, availableWidth, overlay }: AgentPaneWidthInput): number {
  const dockedLimit = Math.max(AGENT_PANE_MIN_WIDTH_PX, availableWidth - DOCKED_WORKSPACE_MIN_WIDTH_PX)
  const max = Math.min(availableWidth, AGENT_PANE_MAX_WIDTH_PX, overlay ? availableWidth : dockedLimit)
  const min = Math.min(AGENT_PANE_ROOMY_MIN_WIDTH_PX, max)
  return Math.min(max, Math.max(min, width))
}
