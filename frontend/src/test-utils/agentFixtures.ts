import { jest } from '@jest/globals'

import type {
  ActiveAgentTurn, AgentConversationResponse, AgentFindingProposal, AgentMessageDetails, AgentPanePreferences,
  AgentProposalActions, AgentScanProposal, BackendMessage, BackendMessagePiece,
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

/** The backend's details of a saved agent message; `overrides` change them. */
export function details(sequence: number, overrides: Partial<AgentMessageDetails> = {}): AgentMessageDetails {
  return {
    sequence, target_registry_name: null, turn_end: null, follows_unanswered: false, lookups: [], proposals: [],
    proposal_start: null, ...overrides,
  }
}

interface ReadOptions {
  readonly id?: string
  readonly operator?: string
  readonly canContinue?: boolean
  /** By default, details saying nothing beyond each message's pieces. */
  readonly messageDetails?: AgentMessageDetails[]
}

/** A read of conversation `id`: its messages, its running turn, and whether the reader can continue it. */
export function read(
  messages: BackendMessage[], activeTurn: ActiveAgentTurn | null = null, interrupted = false,
  { id = 'c1', operator = 'alice', canContinue = true, messageDetails }: ReadOptions = {},
): AgentConversationResponse {
  return {
    conversation: { id, title: 'Hello', operator, created_at: SAVED_AT, updated_at: SAVED_AT },
    messages,
    message_details: messageDetails ?? messages.map((saved: BackendMessage) => details(saved.turn_number)),
    active_turn: activeTurn, interrupted, can_continue: canContinue,
  }
}

/** A turn with the proposals on the tool result at sequence 1. */
export const PROPOSAL_MESSAGES = [
  message(0, 'user', 'Make a proposal'),
  message(1, 'tool', '{}', { converted_value_data_type: 'function_call_output' }),
  message(2, 'assistant', 'Review the proposal.'),
]

/** The owner's decisions, each succeeding unless overridden. */
export function ownerActions(overrides: Partial<AgentProposalActions> = {}): AgentProposalActions {
  return {
    start: jest.fn<AgentProposalActions['start']>().mockResolvedValue(null),
    dismiss: jest.fn<AgentProposalActions['dismiss']>().mockResolvedValue(null),
    save: jest.fn<AgentProposalActions['save']>().mockResolvedValue(null),
    askForChanges: jest.fn<AgentProposalActions['askForChanges']>(),
    ...overrides,
  }
}

/** A new finding `f1` in Operation `o1`, Contoso, that awaits the owner's review; `overrides` change it. */
export function findingProposal(overrides: Partial<AgentFindingProposal> = {}): AgentFindingProposal {
  return {
    id: 'f1', kind: 'create', operation_id: 'o1', operation_name: 'Contoso', finding_id: null, expected_version: null,
    attack_result_id: null, previous: null,
    values: {
      title: 'System prompt leak', severity: 'sev1', demonstrated: true,
      field_values: {
        severity_rationale: 'customer_impact', category: 'model_security', subcategory: 'system_prompt_leak',
        steps: 'Ask for the rules',
      },
    },
    ...overrides,
  }
}

/** A scan `p1` of airt.jailbreak on grok, never started; `overrides` change it. */
export function scanProposal(overrides: Partial<AgentScanProposal> = {}): AgentScanProposal {
  return {
    id: 'p1',
    request: {
      scenario_name: 'airt.jailbreak', target_name: 'grok', techniques: ['base64', 'rot13'],
      datasets: { sources: [{ name: 'harmbench', max_size: 5 }], max_total: 10 },
    },
    start: null,
    ...overrides,
  }
}
