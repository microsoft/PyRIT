import type {
  ActiveAgentTurn, AgentConversationResponse, AgentPanePreferences, BackendMessage, BackendMessagePiece,
} from '@/types'
import { AGENT_PANE_DEFAULT_WIDTH_PX } from '@/utils/agentPaneWidth'
import { DEFAULT_USER_PREFERENCES, writeUserPreferences } from '@/utils/userPreferences'

const SAVED_AT = '2026-11-19T00:00:00Z'

/** Saves the local account's Agent pane settings, as a refresh finds them. */
export function saveAgentPane(agentPane: Partial<AgentPanePreferences>): void {
  writeUserPreferences('local', {
    ...DEFAULT_USER_PREFERENCES,
    agentPane: { open: false, width: AGENT_PANE_DEFAULT_WIDTH_PX, target: null, conversationId: null, ...agentPane },
  })
}

/** A saved agent message with one text piece; `overrides` change the piece. */
export function message(
  sequence: number, role: string, text: string, overrides: Partial<BackendMessagePiece> = {},
): BackendMessage {
  return {
    turn_number: sequence, role, created_at: SAVED_AT, message_pieces: [{
      id: `piece-${sequence}`, sequence, role, timestamp: SAVED_AT, original_value_data_type: 'text',
      original_value: text, converted_value_data_type: 'text', converted_value: text, scores: [], response_error: 'none',
      ...overrides,
    }],
  }
}

interface ReadOwner {
  readonly id?: string
  readonly operator?: string
  readonly canContinue?: boolean
}

/** A read of conversation `id`: its messages, its running turn, and whether the reader can continue it. */
export function read(
  messages: BackendMessage[], activeTurn: ActiveAgentTurn | null = null, interrupted = false,
  { id = 'c1', operator = 'alice', canContinue = true }: ReadOwner = {},
): AgentConversationResponse {
  return {
    conversation: { id, title: 'Hello', operator, created_at: SAVED_AT, updated_at: SAVED_AT },
    messages, active_turn: activeTurn, interrupted, can_continue: canContinue,
  }
}
