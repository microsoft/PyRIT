import { details, findingProposal, scanProposal } from '@/test-utils/agentFixtures'
import type {
  AgentConversationItem, AgentLookup, AgentProposalStart, BackendMessage, BackendMessagePiece,
} from '@/types'

import { agentConversationItems, INTERRUPTED_TURN_TEXT } from './agentConversationItems'

const TIMESTAMP = '2026-11-30T00:00:00Z'

type PieceSpec = Omit<BackendMessagePiece, 'id'>

const piece = (dataType: string, value: string, overrides: Partial<BackendMessagePiece> = {}): PieceSpec => ({
  original_value_data_type: dataType, original_value: value, converted_value_data_type: dataType, converted_value: value,
  scores: [], response_error: 'none', ...overrides,
})

const text = (value: string, overrides: Partial<BackendMessagePiece> = {}): PieceSpec => piece('text', value, overrides)

const call = (callId: string, name: string, overrides: Partial<BackendMessagePiece> = {}): PieceSpec =>
  piece('function_call', JSON.stringify({ type: 'function_call', call_id: callId, name, arguments: '{}' }), overrides)

const output = (callId: string): PieceSpec =>
  piece('function_call_output', JSON.stringify({ type: 'function_call_output', call_id: callId, output: '{}' }))

const REASONING = JSON.stringify({ type: 'reasoning', summary: [{ type: 'summary_text', text: 'Checking the targets' }] })

const lookup = (name: string, args: Record<string, unknown> = {}, failed = false): AgentLookup =>
  ({ name, arguments: args, failed })

function message(turn: number, role: string, ...pieces: PieceSpec[]): BackendMessage {
  return {
    turn_number: turn, role, created_at: TIMESTAMP,
    message_pieces: pieces.map((spec: PieceSpec, index: number) => ({ id: `piece-${turn}-${index}`, ...spec })),
  }
}

function shownValue(item: AgentConversationItem): unknown {
  if (item.kind === 'lookups') return item.lookups
  if (item.kind !== 'proposals') return item.text
  return item.proposals
}

const shown = (items: AgentConversationItem[]): Array<[string, unknown]> =>
  items.map((item: AgentConversationItem): [string, unknown] => [item.kind, shownValue(item)])

describe('agentConversationItems', () => {
  it("should group each turn's lookups into one item, in order, where the turn's first call is", () => {
    const items = agentConversationItems([
      message(0, 'user', text('Which targets do I have?')),
      message(1, 'assistant', piece('reasoning', REASONING), text('Let me check.'), call('c1', 'list_targets')),
      message(2, 'tool', output('c1')),
      message(3, 'assistant', piece('reasoning', REASONING), call('c2', 'get_target'), call('c3', 'get_target')),
      message(4, 'tool', output('c2')),
      message(5, 'tool', output('c3')),
      message(6, 'assistant', piece('reasoning', REASONING), text('You have grok and claude.')),
      message(7, 'user', text('Any attacks?')),
      message(8, 'assistant', call('c4', 'list_attacks')),
      message(9, 'tool', output('c4')),
      message(10, 'assistant', text('None yet.')),
    ], [
      details(1, { lookups: [lookup('list_targets', { limit: 50 })] }),
      details(3, { lookups: [lookup('get_target', { name: 'grok' }), lookup('get_target', { name: 'claude' }, true)] }),
      details(8, { lookups: [lookup('list_attacks')] }),
    ], [], [])

    expect(shown(items)).toEqual([
      ['operator', 'Which targets do I have?'],
      ['reply', 'Let me check.'],
      ['lookups', [
        lookup('list_targets', { limit: 50 }), lookup('get_target', { name: 'grok' }),
        lookup('get_target', { name: 'claude' }, true),
      ]],
      ['reply', 'You have grok and claude.'],
      ['operator', 'Any attacks?'],
      ['lookups', [lookup('list_attacks')]],
      ['reply', 'None yet.'],
    ])
    expect(new Set(items.map((item: AgentConversationItem) => item.key)).size).toBe(items.length)
  })

  it('should show a turn that ended without a reply by its turn end, with the outcome the backend read', () => {
    const failed: Partial<BackendMessagePiece> = { response_error: 'processing' }
    const items = agentConversationItems([
      message(0, 'user', text('Start a scan')),
      message(1, 'assistant', piece('reasoning', REASONING, failed), call('c1', 'start_scenario_run', failed)),
      message(2, 'assistant', text('The model asked for tools that could not run.', failed)),
      message(3, 'user', text('Try again')),
      message(4, 'assistant', text('Stopped', failed)),
    ], [
      details(1, { lookups: [lookup('start_scenario_run', {}, true)] }),
      details(4, { turn_end: 'stopped' }),
    ], [], [])

    expect(items.slice(1).map((item: AgentConversationItem) => item.kind === 'turnEnd' ? [item.text, item.outcome] : item.kind))
      .toEqual(['lookups', ['The model asked for tools that could not run.', null], 'operator', ['Stopped', 'stopped']])
  })

  it("should not show a tool the provider ran itself as reply text", () => {
    const items = agentConversationItems([
      message(0, 'user', text('Search the web')),
      message(1, 'assistant', piece('tool_call', '{"type":"web_search_call","status":"completed"}'), text('Found it.')),
    ], [], [], [])

    expect(shown(items)).toEqual([['operator', 'Search the web'], ['reply', 'Found it.']])
  })

  it('should show a line for a question a crash cut off, before the next question', () => {
    const items = agentConversationItems([
      message(0, 'user', text('Which targets do I have?')),
      message(1, 'user', text('Are you there?')),
      message(2, 'assistant', text('Yes.')),
    ], [details(1, { follows_unanswered: true })], [], [])

    expect(shown(items)).toEqual([
      ['operator', 'Which targets do I have?'],
      ['turnEnd', INTERRUPTED_TURN_TEXT],
      ['operator', 'Are you there?'],
      ['reply', 'Yes.'],
    ])
    expect(items[1]).toMatchObject({ outcome: 'interrupted' })
  })
})

describe('agentConversationItems with proposals', () => {
  it('should group proposals after the reply and omit separate decision messages', () => {
    const started: AgentProposalStart = { proposal_id: 'p1', status: 'started', scenario_result_id: 's1' }
    const first = scanProposal({ start: started })
    const second = scanProposal({ id: 'p2' })
    const finding = findingProposal()
    const items = agentConversationItems([
      message(0, 'user', text('Plan two scans and record the leak')),
      message(1, 'assistant', call('c1', 'start_scenario_run'), call('c2', 'start_scenario_run'), call('c3', 'propose_finding')),
      message(2, 'tool', output('c1')),
      message(3, 'tool', output('c2')),
      message(4, 'tool', output('c3')),
      message(5, 'assistant', text('Press Start on either, and review the finding.')),
      message(6, 'assistant', text('You pressed Start on the agent\'s proposal.')),
      message(7, 'assistant', text('You started scan s1 from the agent\'s proposal.')),
      message(8, 'assistant', text('You dismissed the agent\'s proposal.')),
      message(9, 'user', text('Is it running?')),
    ], [
      details(2, { proposals: [first] }),
      details(3, { proposals: [second] }),
      details(4, { finding_proposals: [finding] }),
      details(6, { proposal_start: { proposal_id: 'p1', status: 'starting', scenario_result_id: null } }),
      details(7, { proposal_start: started }),
      details(8, { proposal_decision: { proposal_id: 'p2', status: 'dismissed' } }),
    ], [], [])

    expect(shown(items)).toEqual([
      ['operator', 'Plan two scans and record the leak'],
      ['reply', 'Press Start on either, and review the finding.'],
      ['proposals', [first, second, finding]],
      ['operator', 'Is it running?'],
    ])
  })
})
