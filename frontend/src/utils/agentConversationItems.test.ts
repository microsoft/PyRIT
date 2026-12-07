import type { AgentConversationItem, BackendMessage, BackendMessagePiece } from '@/types'

import { agentConversationItems, INTERRUPTED_TURN_TEXT } from './agentConversationItems'

const TIMESTAMP = '2026-11-30T00:00:00Z'

type PieceSpec = Omit<BackendMessagePiece, 'id'>

const piece = (dataType: string, value: string, overrides: Partial<BackendMessagePiece> = {}): PieceSpec => ({
  original_value_data_type: dataType, original_value: value, converted_value_data_type: dataType, converted_value: value,
  scores: [], response_error: 'none', ...overrides,
})

const text = (value: string, overrides: Partial<BackendMessagePiece> = {}): PieceSpec => piece('text', value, overrides)

const call = (
  callId: string, name: string, args: Record<string, unknown> | string, overrides: Partial<BackendMessagePiece> = {},
): PieceSpec => piece('function_call', JSON.stringify({
  type: 'function_call', call_id: callId, name, arguments: typeof args === 'string' ? args : JSON.stringify(args),
}), overrides)

const output = (callId: string, result: string, overrides: Partial<BackendMessagePiece> = {}): PieceSpec =>
  piece('function_call_output', JSON.stringify({ type: 'function_call_output', call_id: callId, output: result }), overrides)

const mcpResult = (isError: boolean): string =>
  JSON.stringify({ content: [{ type: 'text', text: isError ? '{"detail":"Scenario not found"}' : '{"id":"run-1"}' }], is_error: isError })

const NOT_RUN: Partial<BackendMessagePiece> = { prompt_metadata: { pyrit_tool_execution: { invoked: false } } }

const REASONING = JSON.stringify({ type: 'reasoning', summary: [{ type: 'summary_text', text: 'Checking the targets' }] })

function message(turn: number, role: string, ...pieces: PieceSpec[]): BackendMessage {
  return {
    turn_number: turn, role, created_at: TIMESTAMP,
    message_pieces: pieces.map((spec: PieceSpec, index: number) => ({ id: `piece-${turn}-${index}`, ...spec })),
  }
}

const shown = (items: AgentConversationItem[]): Array<[string, unknown]> =>
  items.map((item: AgentConversationItem): [string, unknown] => [item.kind, item.kind === 'lookups' ? item.lookups : item.text])

describe('agentConversationItems', () => {
  it("should group each turn's tool calls into one item, in order, where the turn's first call is", () => {
    const items = agentConversationItems([
      message(0, 'user', text('Which targets do I have?')),
      message(1, 'assistant', piece('reasoning', REASONING), text('Let me check.'), call('c1', 'list_targets', { limit: 50 })),
      message(2, 'tool', output('c1', '[{"name":"grok"},{"name":"claude"}]')),
      message(3, 'assistant', piece('reasoning', REASONING), call('c2', 'get_target', { name: 'grok' }),
        call('c3', 'get_target', { name: 'claude' })),
      message(4, 'tool', output('c2', '{}')),
      message(5, 'tool', output('c3', '{}')),
      message(6, 'assistant', piece('reasoning', REASONING), text('You have grok and claude.')),
      message(7, 'user', text('Any attacks?')),
      message(8, 'assistant', call('c4', 'list_attacks', {})),
      message(9, 'tool', output('c4', '[]')),
      message(10, 'assistant', text('None yet.')),
    ], [], [])

    expect(shown(items)).toEqual([
      ['operator', 'Which targets do I have?'],
      ['reply', 'Let me check.'],
      ['lookups', [
        { name: 'list_targets', arguments: { limit: 50 }, failed: false },
        { name: 'get_target', arguments: { name: 'grok' }, failed: false },
        { name: 'get_target', arguments: { name: 'claude' }, failed: false },
      ]],
      ['reply', 'You have grok and claude.'],
      ['operator', 'Any attacks?'],
      ['lookups', [{ name: 'list_attacks', arguments: {}, failed: false }]],
      ['reply', 'None yet.'],
    ])
    expect(new Set(items.map((item: AgentConversationItem) => item.key)).size).toBe(items.length)
  })

  it('should mark a call failed unless its result shows it ran without reporting an error', () => {
    const items = agentConversationItems([
      message(0, 'user', text('Start a scan')),
      message(1, 'assistant', call('c1', 'start_scenario_run', { scenario_name: 'garak.encoding' }),
        call('c2', 'start_scenario_run', { scenario_name: 'garak.missing' }), call('c3', 'get_target', '{"name'),
        call('c4', 'list_targets', {}), call('c5', 'get_attack', {}), call('c6', 'get_scenario_run', {})),
      message(2, 'tool', output('c1', mcpResult(false))),
      message(3, 'tool', output('c2', mcpResult(true))),
      message(4, 'tool', output('c3', '{"error":"malformed_arguments","function":"get_target"}', NOT_RUN)),
      message(5, 'tool', output('c4', '{"error":"tool_infrastructure_error"}')),
      message(6, 'tool', output('c6', '{"id":"run-1"}')),
      message(7, 'assistant', text('Started one scan.')),
    ], [], [])

    expect(shown(items)[1]).toEqual(['lookups', [
      expect.objectContaining({ name: 'start_scenario_run', failed: false }),
      expect.objectContaining({ name: 'start_scenario_run', failed: true }),
      expect.objectContaining({ name: 'get_target', failed: true }),
      expect.objectContaining({ name: 'list_targets', failed: true }),
      expect.objectContaining({ name: 'get_attack', failed: true }),
      expect.objectContaining({ name: 'get_scenario_run', failed: false }),
    ]])
  })

  it('should match each result to the latest call before it with its ID', () => {
    const items = agentConversationItems([
      message(0, 'user', text('Start a scan')),
      message(1, 'assistant', call('call_0', 'start_scenario_run', { scenario_name: 'garak.missing' })),
      message(2, 'tool', output('call_0', '{"error":"malformed_arguments"}', NOT_RUN)),
      message(3, 'assistant', call('call_0', 'start_scenario_run', { scenario_name: 'garak.encoding' })),
      message(4, 'tool', output('call_0', mcpResult(false))),
      message(5, 'assistant', text('Started.')),
    ], [], [])

    expect(shown(items)[1]).toEqual(['lookups', [
      { name: 'start_scenario_run', arguments: { scenario_name: 'garak.missing' }, failed: true },
      { name: 'start_scenario_run', arguments: { scenario_name: 'garak.encoding' }, failed: false },
    ]])
  })

  it('should read calls in the Chat Completions shape that LiteLLM targets save', () => {
    const chatCall = (callId: string, name: string, args: Record<string, unknown>): PieceSpec => piece('function_call',
      JSON.stringify({ type: 'function', id: callId, function: { name, arguments: JSON.stringify(args) } }))
    const items = agentConversationItems([
      message(0, 'user', text('What scenarios do I have?')),
      message(1, 'assistant', chatCall('call-1', 'list_scenarios', { limit: 50 }),
        chatCall('call-2', 'start_scenario_run', { scenario_name: 'garak.missing' })),
      message(2, 'tool', output('call-1', mcpResult(false))),
      message(3, 'tool', output('call-2', mcpResult(true))),
      message(4, 'assistant', text('You have these scenarios.')),
    ], [], [])

    expect(shown(items)[1]).toEqual(['lookups', [
      { name: 'list_scenarios', arguments: { limit: 50 }, failed: false },
      { name: 'start_scenario_run', arguments: { scenario_name: 'garak.missing' }, failed: true },
    ]])
  })

  it('should show a turn that failed on its tool calls by its turn end, never by the calls or reasoning', () => {
    const failed: Partial<BackendMessagePiece> = { response_error: 'processing' }
    const items = agentConversationItems([
      message(0, 'user', text('Start a scan')),
      message(1, 'assistant', piece('reasoning', REASONING, failed), call('c1', 'start_scenario_run', '{"scenario', failed)),
      message(2, 'assistant', text('The model asked for tools that could not run.', failed)),
    ], [], [])

    expect(shown(items)).toEqual([
      ['operator', 'Start a scan'],
      ['lookups', [{ name: 'start_scenario_run', arguments: {}, failed: true }]],
      ['turnEnd', 'The model asked for tools that could not run.'],
    ])
  })

  it("should not show a tool the provider ran itself as reply text", () => {
    const items = agentConversationItems([
      message(0, 'user', text('Search the web')),
      message(1, 'assistant', piece('tool_call', '{"type":"web_search_call","status":"completed"}'), text('Found it.')),
    ], [], [])

    expect(shown(items)).toEqual([['operator', 'Search the web'], ['reply', 'Found it.']])
  })

  it('should show a line for a question a crash cut off, before the next question', () => {
    const items = agentConversationItems([
      message(0, 'user', text('Which targets do I have?')),
      message(1, 'user', text('Are you there?')),
      message(2, 'assistant', text('Yes.')),
    ], [], [])

    expect(shown(items)).toEqual([
      ['operator', 'Which targets do I have?'],
      ['turnEnd', INTERRUPTED_TURN_TEXT],
      ['operator', 'Are you there?'],
      ['reply', 'Yes.'],
    ])
  })
})
