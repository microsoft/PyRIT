import { useCallback, useEffect, useRef, useState } from 'react'

import { APPROVAL_VIEWS } from '@/components/Agent/approvalViews'
import { agentApi } from '@/services/api'
import { apiErrorMessage, toApiError } from '@/services/errors'
import type {
  ActiveAgentTurn,
  AgentActiveDecision,
  AgentCall,
  AgentConversationResponse,
  AgentConversationSummary,
  AgentFindingValues,
  AgentMessageDetails,
  AgentPageReference,
  AgentProposalAction,
  AgentProposalActionFailure,
  AgentProposalActions,
  AgentTurnRequest,
  AgentTurnStarted,
  BackendMessage,
} from '@/types'
import { refusedAsStale } from '@/utils/agentFindingProposal'
import { mergeBackendMessages } from '@/utils/messageMapper'

import { useAgentPane } from './useAgentPane'
import { useNotifyOperationExecuted } from './useOperationExecuted'

const READ_RETRY_DELAY_MS = 2_000
// Read failures that mean the backend itself is down or restarting, as opposed to refusing the read.
const UNREACHABLE_STATUSES: ReadonlySet<number> = new Set([502, 503, 504])
const UNREACHABLE_TEXT = "Can't reach the backend. Retrying…"

interface ReadFailure {
  readonly detail: string
  readonly unreachable: boolean
}

const BLOCKED_DECISION: AgentProposalActionFailure = {
  detail: 'Wait for the last decision to finish.', uncertain: false, conflict: false,
}
const REFUSED_TEXT = 'The request was refused.'

/** A call this tab ran whose outcome it hasn't read, with the conversation to read it from. */
interface UnconfirmedCall {
  readonly conversationId: string
  /** The last message the tab had read, so a confirming read asks only for the approval cards. */
  readonly after: number | null
}

export interface AgentConversationRead {
  /** The open conversation; null for a new one until its first Send is accepted. */
  readonly conversationId: string | null
  /** Null until the first read of a new conversation returns. */
  readonly conversation: AgentConversationSummary | null
  readonly messages: BackendMessage[]
  readonly messageDetails: AgentMessageDetails[]
  /** Every call the agent proposed, as the last read had them. */
  readonly calls: AgentCall[]
  readonly activeTurn: ActiveAgentTurn | null
  readonly interrupted: boolean
  /** From Send until the backend accepts or refuses the turn. */
  readonly starting: boolean
  readonly error: string | null
  /** The last read couldn't reach the backend; reads keep retrying, and Stop can't be sent meanwhile. */
  readonly unreachable: boolean
  /** Whether the caller owns the open conversation, so can send and stop; false while an opened one is first read. */
  readonly canContinue: boolean
  /** Resolves whether the backend accepted the turn. */
  readonly send: (
    text: string, targetRegistryName: string, pageReference?: AgentPageReference | null,
    revisesProposalId?: string | null,
  ) => Promise<boolean>
  readonly stop: () => Promise<void>
  /** Blocks other decisions until a fresh read shows the outcome. */
  readonly activeDecision: AgentActiveDecision | null
  readonly proposalActions: Omit<AgentProposalActions, 'askForChanges'>
  /** Shows a saved conversation, reading it until any running turn ends. */
  readonly open: (conversationId: string) => void
  readonly startNew: () => void
}

type AgentConversationView = Pick<
  AgentConversationRead,
  'conversationId' | 'conversation' | 'messages' | 'messageDetails' | 'calls' | 'activeTurn' | 'interrupted' | 'canContinue'
>

const EMPTY_VIEW: AgentConversationView = {
  conversationId: null, conversation: null, messages: [], messageDetails: [], calls: [], activeTurn: null,
  interrupted: false, canContinue: true,
}

function openingView(conversationId: string): AgentConversationView {
  return { ...EMPTY_VIEW, conversationId, canContinue: false }
}

function mergeDetails(
  previous: readonly AgentMessageDetails[], incoming: readonly AgentMessageDetails[],
): AgentMessageDetails[] {
  const bySequence = new Map(previous.map((detail: AgentMessageDetails) => [detail.sequence, detail]))
  for (const detail of incoming) bySequence.set(detail.sequence, detail)
  return [...bySequence.values()].sort((a: AgentMessageDetails, b: AgentMessageDetails) => a.sequence - b.sequence)
}

function waitAsync(milliseconds: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve: () => void) => {
    const timer = setTimeout(resolve, milliseconds)
    signal.addEventListener('abort', () => {
      clearTimeout(timer)
      resolve()
    }, { once: true })
  })
}

/**
 * The Agent pane's open conversation. Send starts a turn, then the conversation is read until the
 * turn ends, as manual message sends are, retrying failed reads so a reply cut off by a backend
 * restart still shows how it ended. Opening another conversation drops whatever the previous one's
 * reads, Send, or Stop return later. After a refresh, the saved one is read the same way.
 */
export function useAgentConversation(operator: string | null): AgentConversationRead {
  const notifyOperationExecuted = useNotifyOperationExecuted()
  const { conversationId: savedConversationId, setPreferences, setFindingDraft, carryFindingDrafts } = useAgentPane()
  // Kept from the first render, so another tab opening a conversation doesn't switch this one's.
  const [restoredId] = useState(savedConversationId)
  const [view, setView] = useState<AgentConversationView>(
    () => restoredId === null ? EMPTY_VIEW : openingView(restoredId),
  )
  const [starting, setStarting] = useState(false)
  // A read clears only its own failures, so a refused Send or a failed Stop stays visible.
  const [readError, setReadError] = useState<ReadFailure | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const [decision, setDecision] = useState<AgentActiveDecision | null>(null)
  const reading = useRef<AbortController | null>(null)
  // Counts conversations opened or started; a Send or Stop answered after the count moved is for one the operator left.
  const visit = useRef(0)
  // The visit whose Send awaits the backend, set before the first await so a second Send in the same tick can't start
  // another turn.
  const sending = useRef<number | null>(null)
  // The visit whose decision awaits the backend, set the same way so a second press can't send another.
  const deciding = useRef<number | null>(null)
  // Calls this tab ran whose outcome it hasn't read yet, as after a lost answer, in any conversation, by call ID.
  const unconfirmedCalls = useRef(new Map<string, UnconfirmedCall>())
  // Conversations the owner left that are read until their unconfirmed calls' outcomes show.
  const confirming = useRef(new Set<string>())
  const lifetime = useRef<AbortController | null>(null)

  const confirmCalls = useCallback((response: AgentConversationResponse): void => {
    for (const call of response.calls) {
      // Edits are kept until the record is saved or dismissed, wherever that was decided; a failed, stale, or
      // replaced record keeps them.
      if (call.status === 'succeeded' || call.status === 'dismissed') setFindingDraft(call.id, null)
      if (call.status === 'executing') continue
      if (unconfirmedCalls.current.delete(call.id) && call.status === 'succeeded') notifyOperationExecuted(call)
    }
    carryFindingDrafts(response.calls)
  }, [carryFindingDrafts, notifyOperationExecuted, setFindingDraft])

  // The open conversation's reads confirm its calls. One the owner left is read on its own, since pages that refresh
  // after a confirmed call, such as an Operation's, don't poll.
  const confirmLeftConversation = useCallback((conversationId: string, after: number | null): void => {
    const signal = lifetime.current?.signal
    if (signal === undefined || confirming.current.has(conversationId)) return
    confirming.current.add(conversationId)
    const unconfirmed = (): boolean => [...unconfirmedCalls.current.values()].some(
      (call: UnconfirmedCall) => call.conversationId === conversationId,
    )
    void (async () => {
      try {
        while (!signal.aborted && unconfirmed()) {
          try {
            confirmCalls(await agentApi.getConversation(conversationId, after, signal))
          } catch (cause: unknown) {
            // The conversation is gone, so its outcomes can't be read.
            if (toApiError(cause).status === 404) {
              for (const [id, call] of unconfirmedCalls.current) {
                if (call.conversationId === conversationId) unconfirmedCalls.current.delete(id)
              }
            }
          }
          if (unconfirmed()) await waitAsync(READ_RETRY_DELAY_MS, signal)
        }
      } finally {
        confirming.current.delete(conversationId)
      }
    })()
  }, [confirmCalls])

  const leave = useCallback((next: AgentConversationView): void => {
    visit.current += 1
    for (const { conversationId, after } of unconfirmedCalls.current.values()) {
      if (conversationId !== next.conversationId) confirmLeftConversation(conversationId, after)
    }
    reading.current?.abort()
    reading.current = null
    setView(next)
    setStarting(false)
    setReadError(null)
    setActionError(null)
    setDecision(null)
    setPreferences({ conversationId: next.conversationId })
  }, [confirmLeftConversation, setPreferences])

  const readUntilEndAsync = useCallback(async (
    conversationId: string, known: BackendMessage[], knownDetails: AgentMessageDetails[], signal: AbortSignal,
  ): Promise<void> => {
    let messages = known
    let messageDetails = knownDetails
    let firstRead = true
    const isAborted = (): boolean => signal.aborted
    while (!isAborted()) {
      let response: AgentConversationResponse
      try {
        const after = messages[messages.length - 1]?.turn_number ?? null
        response = await agentApi.getConversation(conversationId, after, signal, firstRead ? 0 : undefined)
        messages = mergeBackendMessages(messages, response.messages)
        messageDetails = mergeDetails(messageDetails, response.message_details)
      } catch (cause: unknown) {
        if (isAborted()) return
        const failure = toApiError(cause)
        // It no longer exists, as after a database reset, so retrying can't help; a new conversation takes its place.
        if (failure.status === 404) {
          leave(EMPTY_VIEW)
          return
        }
        const unreachable = failure.isNetworkError || UNREACHABLE_STATUSES.has(failure.status ?? 0)
        // A backend that refused the read refuses it again, so the conversation is left and Send starts a new one.
        if (!unreachable && failure.status != null && failure.status < 500) {
          leave(EMPTY_VIEW)
          setReadError({ detail: failure.detail, unreachable: false })
          return
        }
        setReadError({ detail: unreachable ? UNREACHABLE_TEXT : failure.detail, unreachable })
        await waitAsync(READ_RETRY_DELAY_MS, signal)
        continue
      }
      if (isAborted()) return
      setReadError(null)
      const executing = response.calls.find((call: AgentCall) => call.status === 'executing')
      if (deciding.current !== visit.current) {
        setDecision(executing ? {
          proposalId: executing.id, action: APPROVAL_VIEWS[executing.operation]?.action ?? 'start',
        } : null)
      }
      confirmCalls(response)
      firstRead = false
      setView({
        conversationId,
        conversation: response.conversation,
        messages,
        messageDetails,
        calls: response.calls,
        activeTurn: response.active_turn,
        interrupted: response.interrupted,
        canContinue: response.can_continue,
      })
      if (response.active_turn === null && executing === undefined) return
    }
  }, [confirmCalls, leave])

  const startReading = useCallback((
    conversationId: string, known: BackendMessage[], knownDetails: AgentMessageDetails[],
  ): void => {
    reading.current?.abort()
    const controller = new AbortController()
    reading.current = controller
    void readUntilEndAsync(conversationId, known, knownDetails, controller.signal)
  }, [readUntilEndAsync])

  useEffect(() => {
    const controller = new AbortController()
    lifetime.current = controller
    return () => { controller.abort() }
  }, [])

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the read sets state only once the backend answers
    if (restoredId !== null) startReading(restoredId, [], [])
    return () => {
      // A Send answered after unmount is for a conversation the operator left, so it starts no read.
      visit.current += 1
      reading.current?.abort()
    }
  }, [restoredId, startReading])

  const send = useCallback(async (
    text: string, targetRegistryName: string, pageReference: AgentPageReference | null = null,
    revisesProposalId: string | null = null,
  ): Promise<boolean> => {
    const request: AgentTurnRequest = {
      message: text,
      agent_target_registry_name: targetRegistryName,
      operator,
      ...(pageReference === null ? {} : { page_reference: pageReference }),
      ...(revisesProposalId === null ? {} : { revises_proposal_id: revisesProposalId }),
    }
    const sentDuring = visit.current
    if (sending.current === sentDuring) return false
    sending.current = sentDuring
    setStarting(true)
    let started: AgentTurnStarted
    try {
      started = view.conversationId === null
        ? await agentApi.startConversation(request)
        : await agentApi.startTurn(view.conversationId, request)
    } catch (cause: unknown) {
      if (visit.current !== sentDuring) return false
      const failure = toApiError(cause)
      setActionError(apiErrorMessage(failure))
      // Another tab's turn is running, or another operator owns the conversation; reading it again shows which.
      if (view.conversationId !== null && (failure.status === 409 || failure.status === 403)) {
        startReading(view.conversationId, view.messages, view.messageDetails)
      }
      return false
    } finally {
      if (sending.current === sentDuring) sending.current = null
      if (visit.current === sentDuring) setStarting(false)
    }
    // The turn runs on in the conversation the operator left, and shows when they open it again.
    if (visit.current !== sentDuring) return true
    setActionError(null)
    if (started.conversation_id !== view.conversationId) setPreferences({ conversationId: started.conversation_id })
    setView((current: AgentConversationView) => ({
      ...current,
      conversationId: started.conversation_id,
      activeTurn: { id: started.turn_id, target_registry_name: targetRegistryName },
      interrupted: false,
    }))
    startReading(started.conversation_id, view.messages, view.messageDetails)
    return true
  }, [operator, setPreferences, startReading, view.conversationId, view.messages, view.messageDetails])

  const stop = useCallback(async (): Promise<void> => {
    if (view.conversationId === null || view.activeTurn === null) return
    const stoppedDuring = visit.current
    setActionError(null)
    try {
      await agentApi.stopTurn(view.conversationId, view.activeTurn.id)
    } catch (cause: unknown) {
      const failure = toApiError(cause)
      // The reply ended before Stop arrived; the read in progress shows how it ended.
      if (failure.status !== 404 && visit.current === stoppedDuring) setActionError(failure.detail)
    }
  }, [view.activeTurn, view.conversationId])

  const decide = async (
    callId: string, action: AgentProposalAction, values: AgentFindingValues | null = null,
  ): Promise<AgentProposalActionFailure | null> => {
    const conversationId = view.conversationId
    const decidedDuring = visit.current
    if (conversationId === null || decision !== null || deciding.current === decidedDuring) return BLOCKED_DECISION
    deciding.current = decidedDuring
    setDecision({ proposalId: callId, action })
    const unconfirmed: UnconfirmedCall = {
      conversationId, after: view.messages[view.messages.length - 1]?.turn_number ?? null,
    }
    let failure: AgentProposalActionFailure | null = null
    try {
      if (action === 'dismiss') {
        await agentApi.dismissCall(conversationId, callId)
      } else {
        // Announced even if the owner switched conversations meanwhile.
        const call = await agentApi.executeCall(conversationId, callId, values)
        if (call.status === 'succeeded') notifyOperationExecuted(call)
        else if (call.status === 'failed' || call.status === 'unknown') {
          failure = {
            detail: call.detail ?? REFUSED_TEXT, uncertain: call.status === 'unknown', conflict: refusedAsStale(call),
          }
        }
      }
    } catch (cause: unknown) {
      const error = toApiError(cause)
      failure = {
        detail: apiErrorMessage(error),
        uncertain: error.status === null || error.status === 408 || error.status >= 500,
        conflict: false,
      }
      if (action !== 'dismiss' && failure.uncertain) unconfirmedCalls.current.set(callId, unconfirmed)
    } finally {
      if (deciding.current === decidedDuring) deciding.current = null
    }
    // The decision's outcome arrives with the next read, as from another tab.
    if (visit.current === decidedDuring) {
      startReading(conversationId, view.messages, view.messageDetails)
    } else if (unconfirmedCalls.current.has(callId)) {
      confirmLeftConversation(conversationId, unconfirmed.after)
    }
    return failure
  }

  const open = useCallback((conversationId: string): void => {
    leave(openingView(conversationId))
    startReading(conversationId, [], [])
  }, [leave, startReading])

  const startNew = useCallback((): void => { leave(EMPTY_VIEW) }, [leave])

  return {
    ...view,
    starting,
    error: actionError ?? readError?.detail ?? null,
    unreachable: readError?.unreachable ?? false,
    send,
    stop,
    activeDecision: decision,
    proposalActions: {
      start: (id: string) => decide(id, 'start'),
      dismiss: (id: string) => decide(id, 'dismiss'),
      save: (id: string, values: AgentFindingValues | null) => decide(id, 'save', values),
    },
    open,
    startNew,
  }
}
