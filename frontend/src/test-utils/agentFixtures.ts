import { jest } from '@jest/globals'

import type {
  ActiveAgentTurn, AgentCall, AgentConversationResponse, AgentFindingReview, AgentMessageDetails, AgentPanePreferences,
  AgentProposalActions, BackendMessage, BackendMessagePiece,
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
  return { sequence, target_registry_name: null, turn_end: null, follows_unanswered: false, lookups: [], ...overrides }
}

interface ReadOptions {
  readonly id?: string
  readonly operator?: string
  readonly canContinue?: boolean
  /** By default, details saying nothing beyond each message's pieces. */
  readonly messageDetails?: AgentMessageDetails[]
  /** Every call the agent proposed in the conversation; none by default. */
  readonly calls?: AgentCall[]
}

/** A read of conversation `id`: its messages, its running turn, and whether the reader can continue it. */
export function read(
  messages: BackendMessage[], activeTurn: ActiveAgentTurn | null = null, interrupted = false,
  { id = 'c1', operator = 'alice', canContinue = true, messageDetails, calls = [] }: ReadOptions = {},
): AgentConversationResponse {
  return {
    conversation: { id, title: 'Hello', operator, created_at: SAVED_AT, updated_at: SAVED_AT },
    messages,
    message_details: messageDetails ?? messages.map((saved: BackendMessage) => details(saved.turn_number)),
    pending_calls: calls,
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
    execute: jest.fn<AgentProposalActions['execute']>().mockResolvedValue(null),
    dismiss: jest.fn<AgentProposalActions['dismiss']>().mockResolvedValue(null),
    save: jest.fn<AgentProposalActions['save']>().mockResolvedValue(null),
    askForChanges: jest.fn<AgentProposalActions['askForChanges']>(),
    ...overrides,
  }
}

/** A generic write `w1` the agent proposed on the tool result at sequence 1, awaiting the owner; `overrides` change it. */
export function proposedCall(overrides: Partial<AgentCall> = {}): AgentCall {
  return {
    id: 'w1', sequence: 1, operation: 'save_note', arguments: { title: 'Notes', tags: ['red'] }, review: {},
    revises_proposal_id: null, superseded_by: null, status: 'pending', result: null, detail: null, ...overrides,
  }
}

const FINDING_OPERATIONS: Readonly<Record<AgentFindingReview['kind'], string>> = {
  create: 'create_operation_finding', update: 'update_operation_finding', attach: 'attach_finding_evidence',
}

/** A new finding in Operation `o1`, Contoso, as the owner reviews it; `overrides` change it. */
export function findingReview(overrides: Partial<AgentFindingReview> = {}): AgentFindingReview {
  return {
    kind: 'create', operation_id: 'o1', operation_name: 'Contoso', finding_id: null, expected_version: null,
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

/** A call `f1` writing the finding `findingReview(finding)`, awaiting the owner's review; `call` changes it. */
export function findingProposal(finding: Partial<AgentFindingReview> = {}, call: Partial<AgentCall> = {}): AgentCall {
  const review = findingReview(finding)
  return proposedCall({
    id: 'f1', operation: FINDING_OPERATIONS[review.kind], arguments: { operation_id: review.operation_id },
    review: { finding: review }, ...call,
  })
}

/** A scan `p1` of airt.jailbreak on grok, never started; `overrides` change it. */
export function scanProposal(overrides: Partial<AgentCall> = {}): AgentCall {
  return proposedCall({
    id: 'p1',
    operation: 'start_scenario_run',
    arguments: {
      body: {
        scenario_name: 'airt.jailbreak', target_name: 'grok', techniques: ['base64', 'rot13'],
        datasets: { sources: [{ name: 'harmbench', max_size: 5 }], max_total: 10 },
      },
    },
    ...overrides,
  })
}
