import { createElement } from 'react'
import type { ReactNode } from 'react'

import { act, renderHook, waitFor } from '@testing-library/react'

import { agentApi } from '@/services/api'
import { message, read } from '@/test-utils/agentFixtures'
import { deferred } from '@/test-utils/deferred'
import type {
  ActiveAgentTurn, AgentConversationResponse, AgentTurnStarted, BackendMessage, BackendMessagePiece,
} from '@/types'
import { AGENT_PANE_DEFAULT_WIDTH_PX } from '@/utils/agentPaneWidth'
import { DEFAULT_USER_PREFERENCES, readUserPreferences, writeUserPreferences } from '@/utils/userPreferences'

import { useAgentConversation } from './useAgentConversation'
import { AgentPaneProvider } from './useAgentPane'
import { UserPreferencesProvider } from './useUserPreferences'

jest.mock('@/services/api', () => ({
  agentApi: { startConversation: jest.fn(), startTurn: jest.fn(), getConversation: jest.fn(), stopTurn: jest.fn() },
}))

const api = jest.mocked(agentApi)
const TURN: ActiveAgentTurn = { id: 't1', target_registry_name: 'agent' }

function wrapper({ children }: { children: ReactNode }) {
  return createElement(UserPreferencesProvider, {
    accountKey: 'local', children: createElement(AgentPaneProvider, { children }),
  })
}

const renderConversation = (operator: string | null = 'alice') =>
  renderHook(useAgentConversation, { initialProps: operator, wrapper })

/** Leaves a conversation open, as the pane does before a refresh. */
function saveOpenConversation(conversationId: string): void {
  writeUserPreferences('local', {
    ...DEFAULT_USER_PREFERENCES,
    agentPane: { open: false, width: AGENT_PANE_DEFAULT_WIDTH_PX, target: null, conversationId },
  })
}

const savedConversationId = (): string | null | undefined => readUserPreferences('local').agentPane?.conversationId

const roleAndText = (messages: BackendMessage[]): Array<[string, string]> =>
  messages.map((item: BackendMessage): [string, string] => [
    item.role, item.message_pieces.map((piece: BackendMessagePiece) => piece.converted_value).join('\n'),
  ])

const notFound = { isAxiosError: true, response: { status: 404, data: { detail: 'Turn t1 is not active' } } }
const conversationGone = { isAxiosError: true, response: { status: 404, data: { detail: 'Agent conversation gone not found' } } }

describe('useAgentConversation', () => {
  beforeEach(() => {
    window.localStorage.clear()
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
    const { result } = renderConversation()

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
    const { result } = renderConversation()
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
    const { result } = renderConversation()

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
    const { result } = renderConversation(null)

    let accepted = true
    await act(async () => { accepted = await result.current.send('Hello', 'printer') })

    expect(accepted).toBe(false)
    expect(result.current.error).toBe("Target 'printer' can't act as the agent.")
    expect(result.current.starting).toBe(false)
    expect(result.current.activeTurn).toBeNull()
    expect(api.getConversation).not.toHaveBeenCalled()
  })

  it('should say which field the backend refused when it rejects a message', async () => {
    api.startConversation.mockRejectedValue({
      isAxiosError: true,
      response: {
        status: 422,
        data: {
          detail: 'Request validation failed',
          errors: [{ field: 'body.message', message: 'String should have at most 8000 characters' }],
        },
      },
    })
    const { result } = renderConversation()

    await act(async () => { await result.current.send('x'.repeat(8001), 'agent') })

    expect(result.current.error).toBe('Request validation failed: message: String should have at most 8000 characters')
  })

  it('should stop reading a conversation the backend refuses to read, and leave it so Send starts a new one', async () => {
    jest.useFakeTimers()
    saveOpenConversation('c1')
    api.getConversation.mockRejectedValue({
      isAxiosError: true, response: { status: 400, data: { detail: 'A saved message is invalid.' } },
    })
    const { result } = renderConversation()

    await waitFor(() => expect(result.current.error).toBe('A saved message is invalid.'))
    await act(async () => { await jest.runOnlyPendingTimersAsync() })

    expect(api.getConversation).toHaveBeenCalledTimes(1)
    expect(result.current.conversationId).toBeNull()
    expect(savedConversationId()).toBeNull()
  })

  it.each([
    ['another tab is replying', 409, 'Agent conversation c1 already has an active turn.'],
    ['another operator owns it', 403, 'Only the operator who started this agent conversation can continue or stop it.'],
  ])('should read the conversation again when Send is refused because %s', async (
    _case: string, status: number, detail: string,
  ) => {
    saveOpenConversation('c1')
    api.getConversation.mockResolvedValueOnce(read([message(0, 'user', 'Hello'), message(1, 'assistant', 'Hi')]))
    const { result } = renderConversation()
    await waitFor(() => expect(result.current.messages).toHaveLength(2))
    api.startTurn.mockRejectedValue({ isAxiosError: true, response: { status, data: { detail } } })
    api.getConversation.mockResolvedValueOnce(read([message(2, 'user', 'From the other tab')]))

    await act(async () => { await result.current.send('Mine', 'agent') })

    await waitFor(() => expect(result.current.messages).toHaveLength(3))
    expect(result.current.error).toBe(detail)
  })

  it('should not start reading when a Send is accepted after it unmounts', async () => {
    const acceptance = deferred<AgentTurnStarted>()
    api.startConversation.mockReturnValue(acceptance.promise)
    const { result, unmount } = renderConversation()
    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.send('Hello', 'agent') })

    unmount()
    await act(async () => {
      acceptance.resolve({ conversation_id: 'c1', turn_id: 't1' })
      await sent
    })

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
    const { result } = renderConversation()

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
    const { result, unmount } = renderConversation()
    await act(async () => { await result.current.send('Hello', 'agent') })
    await waitFor(() => expect(api.getConversation).toHaveBeenCalledTimes(1))

    unmount()

    expect(api.getConversation.mock.calls[0]?.[2]?.aborted).toBe(true)
  })

  it('should drop a read of the conversation left that finishes after another is opened', async () => {
    const late = deferred<AgentConversationResponse>()
    api.getConversation.mockImplementation(async (conversationId: string) => (
      conversationId === 'c1' ? late.promise : read([message(0, 'user', 'Other question')], null, false, { id: 'c2' })
    ))
    const { result } = renderConversation()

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
    api.getConversation.mockResolvedValue(read([message(0, 'user', 'Other question')], null, false, { id: 'c2' }))
    const { result } = renderConversation()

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

  it('should save the open conversation when the first Send creates it, when one is opened, and clear it for a new one', async () => {
    api.getConversation.mockImplementation(async (conversationId: string) => (
      read([message(0, 'user', 'Hello')], null, false, conversationId)
    ))
    const { result } = renderConversation()

    await act(async () => { await result.current.send('Hello', 'agent') })
    expect(savedConversationId()).toBe('c1')

    act(() => { result.current.open('c2') })
    expect(savedConversationId()).toBe('c2')

    act(() => { result.current.startNew() })
    expect(savedConversationId()).toBeNull()
  })

  it.each([
    ['its reply had ended', [read([message(0, 'user', 'Hello'), message(1, 'assistant', 'Hi there')])], [['c1', null, 0]]],
    [
      'its reply was still running',
      [read([message(0, 'user', 'Hello')], TURN), read([message(1, 'assistant', 'Hi there')])],
      [['c1', null, 0], ['c1', 0, undefined]],
    ],
  ])('should reopen the saved conversation after a refresh when %s, sending nothing', async (
    _case: string, reads: AgentConversationResponse[], expectedReads: unknown[],
  ) => {
    saveOpenConversation('c1')
    for (const response of reads) api.getConversation.mockResolvedValueOnce(response)

    const { result } = renderConversation()
    await waitFor(() => expect(result.current.messages).toHaveLength(2))

    expect(result.current.conversationId).toBe('c1')
    expect(result.current.activeTurn).toBeNull()
    expect(roleAndText(result.current.messages)).toEqual([['user', 'Hello'], ['assistant', 'Hi there']])
    expect(api.getConversation.mock.calls.map((call) => [call[0], call[1], call[3]])).toEqual(expectedReads)
    expect(api.startConversation).not.toHaveBeenCalled()
    expect(api.startTurn).not.toHaveBeenCalled()
    expect(api.stopTurn).not.toHaveBeenCalled()
    expect(savedConversationId()).toBe('c1')
  })

  it.each([
    ['reopened after a refresh', true],
    ['opened from History', false],
  ])('should forget a conversation that no longer exists when %s, and stop reading it', async (
    _case: string, restored: boolean,
  ) => {
    jest.useFakeTimers()
    api.getConversation.mockRejectedValue(conversationGone)
    if (restored) saveOpenConversation('gone')
    const { result } = renderConversation()
    if (!restored) act(() => { result.current.open('gone') })

    await waitFor(() => expect(result.current.conversationId).toBeNull())
    await act(async () => { await jest.runOnlyPendingTimersAsync() })

    expect(api.getConversation).toHaveBeenCalledTimes(1)
    expect(result.current.conversation).toBeNull()
    expect(result.current.messages).toEqual([])
    expect(result.current.error).toBeNull()
    expect(result.current.canContinue).toBe(true)
    expect(savedConversationId()).toBeNull()
  })

  it('should keep the saved conversation and keep reading it when a read after a refresh fails otherwise', async () => {
    jest.useFakeTimers()
    saveOpenConversation('c1')
    api.getConversation
      .mockRejectedValueOnce({ isAxiosError: true, response: { status: 500, data: { detail: 'Database is down' } } })
      .mockResolvedValueOnce(read([message(0, 'user', 'Hello')]))

    const { result } = renderConversation()
    await waitFor(() => expect(result.current.error).toBe('Database is down'))
    expect(savedConversationId()).toBe('c1')
    await act(async () => { await jest.runOnlyPendingTimersAsync() })

    await waitFor(() => expect(result.current.messages).toHaveLength(1))
    expect(result.current.error).toBeNull()
    expect(result.current.conversationId).toBe('c1')
    expect(savedConversationId()).toBe('c1')
  })

  it('should keep the conversation opened while the one reopened after a refresh was still being read', async () => {
    saveOpenConversation('gone')
    const late = deferred<AgentConversationResponse>()
    api.getConversation.mockImplementation(async (conversationId: string) => (
      conversationId === 'gone' ? late.promise : read([message(0, 'user', 'Other question')], null, false, { id: 'c2' })
    ))
    const { result } = renderConversation()

    act(() => { result.current.open('c2') })
    await waitFor(() => expect(result.current.conversation?.id).toBe('c2'))
    await act(async () => { late.reject(conversationGone) })

    expect(api.getConversation.mock.calls.map((call) => call[0])).toEqual(['gone', 'c2'])
    expect(result.current.conversationId).toBe('c2')
    expect(roleAndText(result.current.messages)).toEqual([['user', 'Other question']])
    expect(savedConversationId()).toBe('c2')
  })
})
