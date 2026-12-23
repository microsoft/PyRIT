import { act, renderHook, waitFor } from '@testing-library/react'

import { agentApi } from '@/services/api'
import { findingProposal, findingReview, message, PROPOSAL_MESSAGES, proposedCall, read, saveAgentPane } from '@/test-utils/agentFixtures'
import { AgentPaneProviders as wrapper } from '@/test-utils/agentPane'
import { deferred } from '@/test-utils/deferred'
import type { Deferred } from '@/test-utils/deferred'
import type {
  ActiveAgentTurn, AgentCall, AgentCallStatus, AgentConversationResponse, AgentMessageDetails, AgentTurnStarted,
  BackendMessage, BackendMessagePiece,
} from '@/types'
import { readUserPreferences } from '@/utils/userPreferences'

import { useAgentConversation } from './useAgentConversation'
import { useAgentPane } from './useAgentPane'
import { useOperationExecuted } from './useOperationExecuted'

jest.mock('@/services/api', () => ({
  agentApi: {
    startConversation: jest.fn(), startTurn: jest.fn(), getConversation: jest.fn(), stopTurn: jest.fn(),
    executeCall: jest.fn(), dismissCall: jest.fn(),
  },
}))

const api = jest.mocked(agentApi)
const TURN: ActiveAgentTurn = { id: 't1', target_registry_name: 'agent' }

const renderConversation = (operator: string | null = 'alice') =>
  renderHook(useAgentConversation, { initialProps: operator, wrapper })

const savedConversationId = (): string | null | undefined => readUserPreferences('local').agentPane?.conversationId

const roleAndText = (messages: BackendMessage[]): Array<[string, string]> =>
  messages.map((item: BackendMessage): [string, string] => [
    item.role, item.message_pieces.map((piece: BackendMessagePiece) => piece.converted_value).join('\n'),
  ])

const notFound = { isAxiosError: true, response: { status: 404, data: { detail: 'Turn t1 is not active' } } }
const conversationGone = { isAxiosError: true, response: { status: 404, data: { detail: 'Agent conversation gone not found' } } }
const refused = { isAxiosError: true, response: { status: 400, data: { detail: 'A saved message is invalid.' } } }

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
    expect(savedConversationId()).toBe('c1')
    // The first read after each Send answers at once; later reads wait for the turn to end.
    expect(api.getConversation.mock.calls.map((call) => [call[0], call[1], call[3]])).toEqual([
      ['c1', null, 0], ['c1', 0, undefined],
    ])
    expect(result.current.conversation?.title).toBe('Hello')
    expect(roleAndText(result.current.messages)).toEqual([['user', 'Hello'], ['assistant', 'Hi there']])
    expect(result.current.messageDetails.map((detail: AgentMessageDetails) => detail.sequence)).toEqual([0, 1])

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

  it.each([
    ['another tab is replying', 409, 'Agent conversation c1 already has an active turn.'],
    ['another operator owns it', 403, 'Only the operator who started this agent conversation can continue or stop it.'],
  ])('should read the conversation again when Send is refused because %s', async (
    _case: string, status: number, detail: string,
  ) => {
    saveAgentPane({ conversationId: 'c1' })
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
  ])('should say why a read of the open conversation failed and keep reading it when %s, as across a restart', async (
    _case: string, failure: unknown, unreachable: boolean,
  ) => {
    jest.useFakeTimers()
    saveAgentPane({ conversationId: 'c1' })
    api.getConversation
      .mockRejectedValueOnce(failure)
      .mockResolvedValueOnce(read([message(0, 'user', 'Hello')], null, true))
    const { result } = renderConversation()

    await waitFor(() => {
      expect(result.current.error).toBe(unreachable ? "Can't reach the backend. Retrying…" : 'Database is down')
    })
    expect(result.current.unreachable).toBe(unreachable)
    expect(savedConversationId()).toBe('c1')
    await act(async () => { await jest.runOnlyPendingTimersAsync() })

    await waitFor(() => expect(result.current.interrupted).toBe(true))
    expect(result.current.error).toBeNull()
    expect(result.current.unreachable).toBe(false)
    expect(result.current.conversationId).toBe('c1')
    expect(savedConversationId()).toBe('c1')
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

  it.each([
    ['finishes', (late: Deferred<AgentConversationResponse>) => { late.resolve(read([message(0, 'user', 'Hello')], TURN)) }],
    ['fails because it no longer exists', (late: Deferred<AgentConversationResponse>) => { late.reject(conversationGone) }],
  ])('should keep the conversation opened when a read of the one left %s afterward', async (
    _case: string, settle: (late: Deferred<AgentConversationResponse>) => void,
  ) => {
    saveAgentPane({ conversationId: 'c1' })
    const late = deferred<AgentConversationResponse>()
    api.getConversation.mockImplementation(async (conversationId: string) => (
      conversationId === 'c1' ? late.promise : read([message(0, 'user', 'Other question')], null, false, { id: 'c2' })
    ))
    const { result } = renderConversation()

    act(() => { result.current.open('c2') })
    await waitFor(() => expect(result.current.conversation?.id).toBe('c2'))
    await act(async () => { settle(late) })

    expect(api.getConversation.mock.calls[0]?.[2]?.aborted).toBe(true)
    expect(result.current.conversationId).toBe('c2')
    expect(roleAndText(result.current.messages)).toEqual([['user', 'Other question']])
    expect(result.current.activeTurn).toBeNull()
    expect(savedConversationId()).toBe('c2')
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
    saveAgentPane({ conversationId: 'c1' })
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
    ['no longer exists, reopened after a refresh', true, conversationGone, null],
    ['no longer exists, opened from History', false, conversationGone, null],
    ['is refused, reopened after a refresh', true, refused, 'A saved message is invalid.'],
  ])('should leave and stop reading a conversation that %s', async (
    _case: string, restored: boolean, failure: unknown, error: string | null,
  ) => {
    jest.useFakeTimers()
    api.getConversation.mockRejectedValue(failure)
    if (restored) saveAgentPane({ conversationId: 'gone' })
    const { result } = renderConversation()
    if (!restored) act(() => { result.current.open('gone') })

    await waitFor(() => expect(result.current.conversationId).toBeNull())
    await act(async () => { await jest.runOnlyPendingTimersAsync() })

    expect(api.getConversation).toHaveBeenCalledTimes(1)
    expect(result.current.conversation).toBeNull()
    expect(result.current.messages).toEqual([])
    expect(result.current.error).toBe(error)
    expect(result.current.canContinue).toBe(true)
    expect(savedConversationId()).toBeNull()
  })

  it.each([
    ['succeeded', 1], ['failed', 0], ['unknown', 0],
  ] as const)('should reconcile a lost execution response after a %s outcome', async (
    status: AgentCallStatus, notifications: number,
  ) => {
    const earlier = proposedCall({ id: 'prior', status: 'succeeded' })
    const call = proposedCall()
    const final = deferred<AgentConversationResponse>()
    const executed = jest.fn<void, [AgentCall]>()
    saveAgentPane({ conversationId: 'c1' })
    api.getConversation
      .mockResolvedValueOnce(read(PROPOSAL_MESSAGES, null, false, { calls: [earlier, call] }))
      .mockResolvedValueOnce({
        ...read([], null, false, { calls: [earlier, proposedCall({ status: 'executing' })] }),
        active_decision: { proposal_id: call.id, action: 'execute' },
      })
      .mockReturnValueOnce(final.promise)
    api.executeCall.mockRejectedValueOnce({ isAxiosError: true, code: 'ECONNABORTED' })
    const { result } = renderHook(() => {
      useOperationExecuted(executed)
      return useAgentConversation('alice')
    }, { wrapper })
    await waitFor(() => expect(result.current.conversation?.id).toBe('c1'))

    await act(async () => { await result.current.proposalActions.execute(call.id) })
    expect(result.current.activeDecision).toEqual({ proposalId: call.id, action: 'execute' })
    expect(executed).not.toHaveBeenCalled()
    expect(api.getConversation).toHaveBeenLastCalledWith('c1', 2, expect.anything(), undefined)

    const calls = [earlier, proposedCall({ status })]
    await act(async () => { final.resolve(read([], null, false, { calls })) })
    expect(result.current.activeDecision).toBeNull()
    expect(result.current.calls).toEqual(calls)
    expect(result.current.messageDetails).toHaveLength(PROPOSAL_MESSAGES.length)
    api.getConversation.mockResolvedValueOnce(read(PROPOSAL_MESSAGES, null, false, { calls }))
    await act(async () => { result.current.open('c1') })
    expect(executed).toHaveBeenCalledTimes(notifications)
    if (notifications) expect(executed).toHaveBeenCalledWith(calls[1])
    expect(api.executeCall).toHaveBeenCalledTimes(1)
  })

  describe('decisions', () => {
    const DRAFT = { values: { ...findingReview().values, title: 'Leak v2', demonstrated: false }, conflict: null }
    const EARLIER = findingProposal({ operation_id: 'o0' }, { id: 'f0', status: 'succeeded' })
    const timedOut = { isAxiosError: true, code: 'ECONNABORTED' }
    const busy = { isAxiosError: true, response: { status: 409, data: { detail: 'Finding x1 is busy.' } } }
    const finding = (status: AgentCallStatus): AgentCall => findingProposal({}, { status })
    const calls = (status: AgentCallStatus): AgentConversationResponse => (
      read([], null, false, { calls: [EARLIER, finding(status)] })
    )

    async function openDraft() {
      saveAgentPane({ conversationId: 'c1' })
      api.getConversation.mockResolvedValueOnce(read(PROPOSAL_MESSAGES, null, false, { calls: [EARLIER, finding('pending')] }))
      const executed = jest.fn<void, [AgentCall]>()
      const { result } = renderHook(() => {
        useOperationExecuted(executed)
        return { ...useAgentConversation('alice'), pane: useAgentPane() }
      }, { wrapper })
      await waitFor(() => expect(result.current.conversation?.id).toBe('c1'))
      act(() => { result.current.pane.setFindingDraft('f1', DRAFT) })
      const executedIds = (): string[] => executed.mock.calls.map(([call]: [AgentCall]) => call.id)
      return { result, executedIds }
    }

    it('should wait past a lost save response and announce the later confirmation once, not other receipts', async () => {
      const { result, executedIds } = await openDraft()
      const final = deferred<AgentConversationResponse>()
      api.executeCall.mockRejectedValueOnce(timedOut)
      api.getConversation.mockResolvedValueOnce({ ...calls('executing'), active_decision: { proposal_id: 'f1', action: 'save' } })
        .mockReturnValueOnce(final.promise)

      await act(async () => { await result.current.proposalActions.save('f1', DRAFT.values) })
      expect(api.executeCall).toHaveBeenCalledWith('c1', 'f1', DRAFT.values)
      expect(result.current.activeDecision).toEqual({ proposalId: 'f1', action: 'save' })
      expect(result.current.pane.findingDrafts).toEqual({ f1: DRAFT })
      expect(executedIds()).toEqual([])
      expect(api.getConversation).toHaveBeenLastCalledWith('c1', 2, expect.anything(), undefined)

      await act(async () => { final.resolve(calls('succeeded')) })
      expect(result.current.activeDecision).toBeNull()
      expect(result.current.pane.findingDrafts).toEqual({})
      expect(executedIds()).toEqual(['f1'])
      api.getConversation.mockResolvedValueOnce(read(PROPOSAL_MESSAGES, null, false, { calls: [EARLIER, finding('succeeded')] }))
      await act(async () => { result.current.open('c1') })
      expect(executedIds()).toEqual(['f1'])
      expect(api.executeCall).toHaveBeenCalledTimes(1)
    })

    it.each([
      ['saved', 'succeeded', undefined, ['f1']],
      ['saved, though its answer was lost', 'succeeded', timedOut, ['f1']],
      ['saved after a gateway request timeout', 'succeeded', { isAxiosError: true, response: { status: 408 } }, ['f1']],
      ['refused', 'failed', busy, []],
      ['dismissed', 'dismissed', undefined, []],
    ] as const)('should keep a finding draft until a read shows the call %s, announcing only a save', async (
      _case: string, status: AgentCallStatus, failure: unknown, announced: readonly string[],
    ) => {
      const { result, executedIds } = await openDraft()
      const reread = deferred<AgentConversationResponse>()
      api.getConversation.mockReturnValueOnce(reread.promise)
      const answer = status === 'dismissed' ? api.dismissCall : api.executeCall
      if (failure === undefined) answer.mockResolvedValue(finding(status))
      else answer.mockRejectedValue(failure)

      const actions = result.current.proposalActions
      await act(async () => { await (status === 'dismissed' ? actions.dismiss('f1') : actions.save('f1', DRAFT.values)) })
      expect(result.current.pane.findingDrafts).toEqual({ f1: DRAFT })
      await act(async () => { reread.resolve(calls(status)) })

      expect(result.current.pane.findingDrafts).toEqual(status === 'failed' ? { f1: DRAFT } : {})
      expect(executedIds()).toEqual(announced)
    })

    it.each([
      ['before the save is answered', true],
      ['while the read after it is pending', false],
    ])('should announce a save when another conversation opens %s, keeping the draft', async (
      _case: string, beforeAnswer: boolean,
    ) => {
      const { result, executedIds } = await openDraft()
      const answer = deferred<AgentCall>()
      api.executeCall.mockReturnValue(answer.promise)
      if (!beforeAnswer) api.getConversation.mockReturnValueOnce(deferred<AgentConversationResponse>().promise)
      api.getConversation.mockResolvedValueOnce(read([], null, false, { id: 'c2' }))

      await act(async () => {
        const saving = result.current.proposalActions.save('f1', DRAFT.values)
        if (beforeAnswer) result.current.open('c2')
        answer.resolve(finding('succeeded'))
        await saving
        if (!beforeAnswer) result.current.open('c2')
      })

      expect(result.current.conversation?.id).toBe('c2')
      expect(executedIds()).toEqual(['f1'])
      expect(result.current.pane.findingDrafts).toEqual({ f1: DRAFT })
    })

    it('should keep reading while a call executes, then announce it once it succeeds', async () => {
      const { result, executedIds } = await openDraft()
      api.executeCall.mockResolvedValueOnce(finding('executing'))
      api.getConversation.mockResolvedValueOnce(calls('executing')).mockResolvedValueOnce(calls('succeeded'))

      await act(async () => { await result.current.proposalActions.save('f1', DRAFT.values) })

      await waitFor(() => expect(executedIds()).toEqual(['f1']))
      expect(api.getConversation).toHaveBeenCalledTimes(3)
      expect(result.current.calls.map((call: AgentCall) => call.status)).toEqual(['succeeded', 'succeeded'])
      expect(result.current.activeDecision).toBeNull()
    })
  })

  it('should still announce a call whose answer was lost after the owner opened another conversation', async () => {
    const call = proposedCall()
    const executed = jest.fn<void, [AgentCall]>()
    const stalled = deferred<AgentConversationResponse>()
    const confirmed = deferred<AgentConversationResponse>()
    saveAgentPane({ conversationId: 'c1' })
    api.getConversation
      .mockResolvedValueOnce(read(PROPOSAL_MESSAGES, null, false, { calls: [call] }))
      .mockReturnValueOnce(stalled.promise)
      .mockReturnValueOnce(confirmed.promise)
      .mockResolvedValueOnce(read([], null, false, { id: 'c2' }))
    api.executeCall.mockRejectedValueOnce({ isAxiosError: true, code: 'ECONNABORTED' })
    const { result } = renderHook(() => {
      useOperationExecuted(executed)
      return useAgentConversation('alice')
    }, { wrapper })
    await waitFor(() => expect(result.current.conversation?.id).toBe('c1'))

    await act(async () => { await result.current.proposalActions.execute(call.id) })
    act(() => { result.current.open('c2') })
    await act(async () => { confirmed.resolve(read([], null, false, { calls: [proposedCall({ status: 'succeeded' })] })) })

    await waitFor(() => expect(executed).toHaveBeenCalledWith(proposedCall({ status: 'succeeded' })))
    expect(api.getConversation).toHaveBeenNthCalledWith(3, 'c1', PROPOSAL_MESSAGES.at(-1)?.turn_number, expect.anything())
    expect(result.current.conversation?.id).toBe('c2')
    expect(executed).toHaveBeenCalledTimes(1)
  })
})
