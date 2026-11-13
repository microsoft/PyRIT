/** The narrowest the Agent pane is drawn or saved. */
export const AGENT_PANE_MIN_WIDTH_PX = 240
export const AGENT_PANE_DEFAULT_WIDTH_PX = 390
/** At app widths of 750px or less the pane overlays the workspace; above that it docks beside it. */
export const AGENT_PANE_OVERLAY_QUERY = '(max-width: 750px)'

const AGENT_PANE_MAX_WIDTH_PX = 600
const AGENT_PANE_ROOMY_MIN_WIDTH_PX = 300
const DOCKED_WORKSPACE_MIN_WIDTH_PX = 320

interface AgentPaneSpace {
  /** The width the workspace and the pane share; Infinity before it's measured. */
  readonly availableWidth: number
  readonly overlay: boolean
}

interface AgentPaneWidthInput extends AgentPaneSpace {
  readonly width: number
}

/** The narrowest and widest the pane can be drawn in the given space. */
export interface AgentPaneWidthBounds {
  readonly min: number
  readonly max: number
}

/**
 * The widths the space allows: at most 600px, and a docked pane leaves the workspace 320px
 * when it can. The pane is at least 300px when there's room, and never below 240px when docked.
 */
export function agentPaneWidthBounds({ availableWidth, overlay }: AgentPaneSpace): AgentPaneWidthBounds {
  const dockedLimit = Math.max(AGENT_PANE_MIN_WIDTH_PX, availableWidth - DOCKED_WORKSPACE_MIN_WIDTH_PX)
  const max = Math.min(availableWidth, AGENT_PANE_MAX_WIDTH_PX, overlay ? availableWidth : dockedLimit)
  return { min: Math.min(AGENT_PANE_ROOMY_MIN_WIDTH_PX, max), max }
}

/** The width to draw the pane at: the saved width, kept within what the space allows. */
export function clampAgentPaneWidth({ width, ...space }: AgentPaneWidthInput): number {
  const { min, max } = agentPaneWidthBounds(space)
  return Math.min(max, Math.max(min, width))
}
