import { useCallback, useEffect, useRef, useState } from 'react'

import { agentApi } from '@/services/api'
import { apiErrorMessage, toApiError } from '@/services/errors'
import type {
  ActiveAgentTurn,
  AgentConversationResponse,
  AgentConversationSummary,
  AgentMessageDetails,
  AgentPageReference,
  AgentProposalStartFailure,
  AgentTurnRequest,
  AgentTurnStarted,
  BackendMessage,
} from '@/types'
import { mergeBackendMessages } from '@/utils/messageMapper'

import { useAgentPane } from './useAgentPane'

const READ_RETRY_DELAY_MS = 2_000
// Read failures that mean the backend itself is down or restarting, as opposed to refusing the read.
const UNREACHABLE_STATUSES: ReadonlySet<number> = new Set([502, 503, 504])
const UNREACHABLE_TEXT = "Can't reach the backend. Retrying…"

interface ReadFailure {
  readonly detail: string
  readonly unreachable: boolean
}

export interface AgentConversationRead {
  /** The open conversation; null for a new one until its first Send is accepted. */
  readonly conversationId: string | null
  /** Null until the first read of a new conversation returns. */
  readonly conversation: AgentConversationSummary | null
  /** The saved messages, oldest first. */
  readonly messages: BackendMessage[]
  /** The backend's details of the saved messages, by sequence. */
  readonly messageDetails: AgentMessageDetails[]
  readonly activeTurn: ActiveAgentTurn | null
  readonly interrupted: boolean
  /** From Send until the backend accepts or refuses the turn. */
  readonly starting: boolean
  readonly error: string | null
  /** The last read couldn't reach the backend; reads keep retrying, and Stop can't be sent meanwhile. */
  readonly unreachable: boolean
  /** Whether the caller owns the open conversation, so can send and stop; false while an opened one is first read. */
  readonly canContinue: boolean
  /** Starts a turn, sharing the page reference when one is given; resolves whether the backend accepted it. */
  readonly send: (text: string, targetRegistryName: string, pageReference?: AgentPageReference | null) => Promise<boolean>
  readonly stop: () => Promise<void>
  /** Starts a scan the agent proposed, as the caller; resolves to why it failed, or null once it started. */
  readonly startProposal: (proposalId: string) => Promise<AgentProposalStartFailure | null>
  /** Shows a saved conversation, reading it until any running turn ends. */
  readonly open: (conversationId: string) => void
  /** Leaves the open conversation, so the next Send starts a new one. */
  readonly startNew: () => void
}

type AgentConversationView = Pick<
  AgentConversationRead,
  'conversationId' | 'conversation' | 'messages' | 'messageDetails' | 'activeTurn' | 'interrupted' | 'canContinue'
>

const EMPTY_VIEW: AgentConversationView = {
  conversationId: null, conversation: null, messages: [], messageDetails: [], activeTurn: null, interrupted: false,
  canContinue: true,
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
  const { conversationId: savedConversationId, setConversationId: saveConversationId } = useAgentPane()
  // Kept from the first render, so another tab opening a conversation doesn't switch this one's.
  const [restoredId] = useState(savedConversationId)
  const [view, setView] = useState<AgentConversationView>(
    () => restoredId === null ? EMPTY_VIEW : openingView(restoredId),
  )
  const [starting, setStarting] = useState(false)
  // A read clears only its own failures, so a refused Send or a failed Stop stays visible.
  const [readError, setReadError] = useState<ReadFailure | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const reading = useRef<AbortController | null>(null)
  // Counts conversations opened or started; a Send or Stop answered after the count moved is for one the operator left.
  const visit = useRef(0)
  // The visit whose Send awaits the backend, set before the first await so a second Send in the same tick can't start
  // another turn.
  const sending = useRef<number | null>(null)

  const leave = useCallback((next: AgentConversationView): void => {
    visit.current += 1
    reading.current?.abort()
    reading.current = null
    setView(next)
    setStarting(false)
    setReadError(null)
    setActionError(null)
    saveConversationId(next.conversationId)
  }, [saveConversationId])

  const readUntilEndAsync = useCallback(async (
    conversationId: string, known: BackendMessage[], knownDetails: AgentMessageDetails[], signal: AbortSignal,
  ): Promise<void> => {
    let messages = known
    let messageDetails = knownDetails
    let firstRead = true
    while (!signal.aborted) {
      let response: AgentConversationResponse
      try {
        const after = messages[messages.length - 1]?.turn_number ?? null
        response = await agentApi.getConversation(conversationId, after, signal, firstRead ? 0 : undefined)
        messages = mergeBackendMessages(messages, response.messages)
        messageDetails = mergeDetails(messageDetails, response.message_details)
      } catch (cause: unknown) {
        if (signal.aborted) return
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
      if (signal.aborted) return
      firstRead = false
      setReadError(null)
      setView({
        conversationId,
        conversation: response.conversation,
        messages,
        messageDetails,
        activeTurn: response.active_turn,
        interrupted: response.interrupted,
        canContinue: response.can_continue,
      })
      if (response.active_turn === null) return
    }
  }, [leave])

  const startReading = useCallback((
    conversationId: string, known: BackendMessage[], knownDetails: AgentMessageDetails[],
  ): void => {
    reading.current?.abort()
    const controller = new AbortController()
    reading.current = controller
    void readUntilEndAsync(conversationId, known, knownDetails, controller.signal)
  }, [readUntilEndAsync])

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
  ): Promise<boolean> => {
    const request: AgentTurnRequest = {
      message: text,
      agent_target_registry_name: targetRegistryName,
      operator,
      ...(pageReference === null ? {} : { page_reference: pageReference }),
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
    if (started.conversation_id !== view.conversationId) saveConversationId(started.conversation_id)
    setView((current: AgentConversationView) => ({
      ...current,
      conversationId: started.conversation_id,
      activeTurn: { id: started.turn_id, target_registry_name: targetRegistryName },
      interrupted: false,
    }))
    startReading(started.conversation_id, view.messages, view.messageDetails)
    return true
  }, [operator, saveConversationId, startReading, view.conversationId, view.messages, view.messageDetails])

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

  const startProposal = useCallback(async (proposalId: string): Promise<AgentProposalStartFailure | null> => {
    const conversationId = view.conversationId
    if (conversationId === null) return null
    const startedDuring = visit.current
    let failure: AgentProposalStartFailure | null = null
    try {
      await agentApi.startProposal(conversationId, proposalId)
    } catch (cause: unknown) {
      const error = toApiError(cause)
      // A 500 means a scan may have started without a record, so the proposal can't be started again.
      failure = { detail: apiErrorMessage(error), final: error.status === 500 }
    }
    // The start's records arrive with the next read, which shows how the start went, as from another tab.
    if (visit.current === startedDuring) startReading(conversationId, view.messages, view.messageDetails)
    return failure
  }, [startReading, view.conversationId, view.messages, view.messageDetails])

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
    startProposal,
    open,
    startNew,
  }
}
