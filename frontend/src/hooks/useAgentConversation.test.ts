import { act, renderHook, waitFor } from '@testing-library/react'

import { agentApi } from '@/services/api'
import { deferred } from '@/test-utils/deferred'
import type {
  ActiveAgentTurn, AgentConversationResponse, AgentTurnStarted, BackendMessage, BackendMessagePiece,
} from '@/types'

import { useAgentConversation } from './useAgentConversation'

jest.mock('@/services/api', () => ({
  agentApi: { startConversation: jest.fn(), startTurn: jest.fn(), getConversation: jest.fn(), stopTurn: jest.fn() },
}))

const api = jest.mocked(agentApi)
const TIMESTAMP = '2026-11-19T00:00:00Z'
const TURN: ActiveAgentTurn = { id: 't1', target_registry_name: 'agent' }

const message = (sequence: number, role: string, text: string): BackendMessage => ({
  turn_number: sequence, role, created_at: TIMESTAMP, message_pieces: [{
    id: `piece-${sequence}`, sequence, role, timestamp: TIMESTAMP, original_value_data_type: 'text',
    original_value: text, converted_value_data_type: 'text', converted_value: text, scores: [], response_error: 'none',
  }],
})

const read = (
  messages: BackendMessage[], activeTurn: ActiveAgentTurn | null = null, interrupted = false, id = 'c1',
): AgentConversationResponse => ({
  conversation: { id, title: 'Hello', operator: 'alice', created_at: TIMESTAMP, updated_at: TIMESTAMP },
  messages, active_turn: activeTurn, interrupted, can_continue: true,
})

const roleAndText = (messages: BackendMessage[]): Array<[string, string]> =>
  messages.map((item: BackendMessage): [string, string] => [
    item.role, item.message_pieces.map((piece: BackendMessagePiece) => piece.converted_value).join('\n'),
  ])

const notFound = { isAxiosError: true, response: { status: 404, data: { detail: 'Turn t1 is not active' } } }

describe('useAgentConversation', () => {
  beforeEach(() => {
    jest.resetAllMocks()
    api.startConversation.mockResolvedValue({ conversation_id: 'c1', turn_id: 't1' })
  })

  afterEach(() => {
    jest.useRealTimers()
  })

  it('should start a conversation, read it until the reply ends, and continue it after the last message', async () => {
    api.getConversation
      .mockResolvedValueOnce(read([message(0, 'user', 'Hello')], TURN))
      .mockResolvedValueOnce(read([message(1, 'assistant', 'Hi there')]))
    const { result } = renderHook(useAgentConversation, { initialProps: 'alice' })

    let accepted = false
    await act(async () => { accepted = await result.current.send('Hello', 'agent') })
    await waitFor(() => expect(result.current.activeTurn).toBeNull())

    expect(accepted).toBe(true)
    expect(api.startConversation).toHaveBeenCalledWith(
      { message: 'Hello', agent_target_registry_name: 'agent', operator: 'alice' },
    )
    // The first read after each Send answers at once; later reads wait for the turn to end.
    expect(api.getConversation.mock.calls.map((call) => [call[0], call[1], call[3]])).toEqual([
      ['c1', null, 0], ['c1', 0, undefined],
    ])
    expect(result.current.conversation?.title).toBe('Hello')
    expect(roleAndText(result.current.messages)).toEqual([['user', 'Hello'], ['assistant', 'Hi there']])

    api.startTurn.mockResolvedValue({ conversation_id: 'c1', turn_id: 't2' })
    api.getConversation.mockResolvedValueOnce(read([message(2, 'user', 'More'), message(3, 'assistant', 'Sure')]))
    await act(async () => { await result.current.send('More', 'other-agent') })
    await waitFor(() => expect(result.current.messages).toHaveLength(4))

    expect(api.startTurn).toHaveBeenCalledWith(
      'c1', { message: 'More', agent_target_registry_name: 'other-agent', operator: 'alice' },
    )
    expect(api.getConversation.mock.calls[2]?.slice(0, 2)).toEqual(['c1', 1])
    expect(api.getConversation.mock.calls[2]?.[3]).toBe(0)
    expect(result.current.activeTurn).toBeNull()
  })

  const saveFailed = {
    isAxiosError: true,
    response: { status: 500, data: { detail: "The reply stopped, but its record couldn't be saved." } },
  }

  it.each([
    ['the turn stops', undefined, null],
    ['the turn had already ended', notFound, null],
    ['its record could not be saved', saveFailed, "The reply stopped, but its record couldn't be saved."],
  ])('should stop the running turn and keep reading until it ends when %s', async (
    _case: string, failure: unknown, expectedError: string | null,
  ) => {
    const ended = deferred<AgentConversationResponse>()
    api.getConversation
      .mockResolvedValueOnce(read([message(0, 'user', 'Write a story')], TURN))
      .mockReturnValueOnce(ended.promise)
    if (failure) api.stopTurn.mockRejectedValue(failure)
    else api.stopTurn.mockResolvedValue(undefined)
    const { result } = renderHook(useAgentConversation, { initialProps: 'alice' })
    await act(async () => { await result.current.send('Write a story', 'agent') })
    await waitFor(() => expect(api.getConversation).toHaveBeenCalledTimes(2))

    await act(async () => { await result.current.stop() })
    await act(async () => { ended.resolve(read([message(1, 'assistant', 'You stopped the reply.')])) })

    expect(api.stopTurn).toHaveBeenCalledWith('c1', 't1')
    expect(result.current.error).toBe(expectedError)
    expect(result.current.activeTurn).toBeNull()
    expect(roleAndText(result.current.messages)[1]).toEqual(['assistant', 'You stopped the reply.'])
  })

  it('should start one turn when Send is pressed again before the backend answers', async () => {
    const acceptance = deferred<AgentTurnStarted>()
    api.startConversation.mockReturnValue(acceptance.promise)
    api.getConversation.mockResolvedValue(read([message(0, 'user', 'Hello')]))
    const { result } = renderHook(useAgentConversation, { initialProps: 'alice' })

    let again = true
    await act(async () => {
      const first = result.current.send('Hello', 'agent')
      again = await result.current.send('Hello', 'agent')
      acceptance.resolve({ conversation_id: 'c1', turn_id: 't1' })
      await first
    })

    expect(again).toBe(false)
    expect(api.startConversation).toHaveBeenCalledTimes(1)
  })

  it('should report a refused turn without reading', async () => {
    api.startConversation.mockRejectedValue({
      isAxiosError: true, response: { status: 400, data: { detail: "Target 'printer' can't act as the agent." } },
    })
    const { result } = renderHook(useAgentConversation, { initialProps: null as string | null })

    let accepted = true
    await act(async () => { accepted = await result.current.send('Hello', 'printer') })

    expect(accepted).toBe(false)
    expect(result.current.error).toBe("Target 'printer' can't act as the agent.")
    expect(result.current.starting).toBe(false)
    expect(result.current.activeTurn).toBeNull()
    expect(api.getConversation).not.toHaveBeenCalled()
  })

  it.each([
    ['a proxy answers 502', { isAxiosError: true, response: { status: 502, data: '' } }, true],
    ['no response arrives', { isAxiosError: true, message: 'Network Error' }, true],
    ['the backend fails the read', { isAxiosError: true, response: { status: 500, data: { detail: 'Database is down' } } }, false],
  ])('should say why a read failed and keep reading when %s, as across a restart', async (
    _case: string, failure: unknown, unreachable: boolean,
  ) => {
    jest.useFakeTimers()
    api.getConversation
      .mockRejectedValueOnce(failure)
      .mockResolvedValueOnce(read([message(0, 'user', 'Hello')], null, true))
    const { result } = renderHook(useAgentConversation, { initialProps: 'alice' })

    await act(async () => { await result.current.send('Hello', 'agent') })
    await waitFor(() => {
      expect(result.current.error).toBe(unreachable ? "Can't reach the backend. Retrying…" : 'Database is down')
    })
    expect(result.current.unreachable).toBe(unreachable)
    await act(async () => { await jest.runOnlyPendingTimersAsync() })

    await waitFor(() => expect(result.current.activeTurn).toBeNull())
    expect(result.current.error).toBeNull()
    expect(result.current.unreachable).toBe(false)
    expect(result.current.interrupted).toBe(true)
    expect(api.getConversation).toHaveBeenCalledTimes(2)
  })

  it('should stop reading when unmounted', async () => {
    api.getConversation.mockReturnValue(deferred<AgentConversationResponse>().promise)
    const { result, unmount } = renderHook(useAgentConversation, { initialProps: 'alice' })
    await act(async () => { await result.current.send('Hello', 'agent') })
    await waitFor(() => expect(api.getConversation).toHaveBeenCalledTimes(1))

    unmount()

    expect(api.getConversation.mock.calls[0]?.[2]?.aborted).toBe(true)
  })

  it('should drop a read of the conversation left that finishes after another is opened', async () => {
    const late = deferred<AgentConversationResponse>()
    api.getConversation.mockImplementation(async (conversationId: string) => (
      conversationId === 'c1' ? late.promise : read([message(0, 'user', 'Other question')], null, false, 'c2')
    ))
    const { result } = renderHook(useAgentConversation, { initialProps: 'alice' })

    act(() => { result.current.open('c1') })
    act(() => { result.current.open('c2') })
    await waitFor(() => expect(result.current.conversation?.id).toBe('c2'))
    await act(async () => { late.resolve(read([message(0, 'user', 'Hello')], TURN)) })

    expect(api.getConversation.mock.calls[0]?.[2]?.aborted).toBe(true)
    expect(result.current.conversationId).toBe('c2')
    expect(roleAndText(result.current.messages)).toEqual([['user', 'Other question']])
    expect(result.current.activeTurn).toBeNull()
  })

  it('should keep the conversation opened while a Send for the one left was being accepted', async () => {
    const acceptance = deferred<AgentTurnStarted>()
    api.startConversation.mockReturnValue(acceptance.promise)
    api.getConversation.mockResolvedValue(read([message(0, 'user', 'Other question')], null, false, 'c2'))
    const { result } = renderHook(useAgentConversation, { initialProps: 'alice' })

    let accepted = false
    await act(async () => {
      const sending = result.current.send('Hello', 'agent')
      result.current.open('c2')
      acceptance.resolve({ conversation_id: 'c1', turn_id: 't1' })
      accepted = await sending
    })
    await waitFor(() => expect(result.current.conversation?.id).toBe('c2'))

    // The turn was accepted, so the pane clears the draft it sent.
    expect(accepted).toBe(true)
    expect(result.current.conversationId).toBe('c2')
    expect(result.current.activeTurn).toBeNull()
    expect(result.current.starting).toBe(false)
    expect(api.getConversation.mock.calls.map((call) => call[0])).toEqual(['c2'])
  })
})
