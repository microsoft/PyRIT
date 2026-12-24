/** Element IDs shared by the Agent button, the pane, and its message box. */
export const AGENT_PANE_ID = 'agent-pane'
export const AGENT_MESSAGE_BOX_ID = 'agent-message-box'

export function focusAgentMessageBox(): void {
  document.getElementById(AGENT_MESSAGE_BOX_ID)?.focus()
}
