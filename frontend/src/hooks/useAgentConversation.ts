import { useCallback, useEffect, useRef, useState } from 'react'

import { agentApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type {
  ActiveAgentTurn,
  AgentConversationResponse,
  AgentConversationSummary,
  AgentPageReference,
  AgentTurnRequest,
  AgentTurnStarted,
  BackendMessage,
} from '@/types'
import { mergeBackendMessages } from '@/utils/messageMapper'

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
  readonly activeTurn: ActiveAgentTurn | null
  /** Whether the last turn ended without a reply or a saved turn end, as after a crash. */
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
  /** Shows a saved conversation, reading it until any running turn ends. */
  readonly open: (conversationId: string) => void
  /** Leaves the open conversation, so the next Send starts a new one. */
  readonly startNew: () => void
}

interface AgentConversationView {
  readonly conversationId: string | null
  readonly conversation: AgentConversationSummary | null
  readonly messages: BackendMessage[]
  readonly activeTurn: ActiveAgentTurn | null
  readonly interrupted: boolean
  readonly canContinue: boolean
}

const EMPTY_VIEW: AgentConversationView = {
  conversationId: null, conversation: null, messages: [], activeTurn: null, interrupted: false, canContinue: true,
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
 * turn ends, as manual message sends are: the first read answers at once, since the operator's
 * message is already saved, and later reads wait briefly for the turn to end. A failed read is
 * retried while the turn runs, so a reply cut off by a backend restart still shows how it ended.
 * Opening a saved conversation reads it the same way. Opening another or starting a new one drops
 * whatever the previous conversation's reads, Send, or Stop return later.
 */
export function useAgentConversation(operator: string | null): AgentConversationRead {
  const [view, setView] = useState<AgentConversationView>(EMPTY_VIEW)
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

  useEffect(() => () => { reading.current?.abort() }, [])

  const readUntilEndAsync = useCallback(async (
    conversationId: string, known: BackendMessage[], signal: AbortSignal,
  ): Promise<void> => {
    let messages = known
    let firstRead = true
    while (!signal.aborted) {
      let response: AgentConversationResponse
      try {
        const after = messages[messages.length - 1]?.turn_number ?? null
        response = await agentApi.getConversation(conversationId, after, signal, firstRead ? 0 : undefined)
        messages = mergeBackendMessages(messages, response.messages)
      } catch (cause: unknown) {
        if (signal.aborted) return
        const failure = toApiError(cause)
        const unreachable = failure.isNetworkError || UNREACHABLE_STATUSES.has(failure.status ?? 0)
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
        activeTurn: response.active_turn,
        interrupted: response.interrupted,
        canContinue: response.can_continue,
      })
      if (response.active_turn === null) return
    }
  }, [])

  const startReading = useCallback((conversationId: string, known: BackendMessage[]): void => {
    reading.current?.abort()
    const controller = new AbortController()
    reading.current = controller
    void readUntilEndAsync(conversationId, known, controller.signal)
  }, [readUntilEndAsync])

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
      if (visit.current === sentDuring) setActionError(toApiError(cause).detail)
      return false
    } finally {
      if (sending.current === sentDuring) sending.current = null
      if (visit.current === sentDuring) setStarting(false)
    }
    // The turn runs on in the conversation the operator left, and shows when they open it again.
    if (visit.current !== sentDuring) return true
    setActionError(null)
    setView((current: AgentConversationView) => ({
      ...current,
      conversationId: started.conversation_id,
      activeTurn: { id: started.turn_id, target_registry_name: targetRegistryName },
      interrupted: false,
    }))
    startReading(started.conversation_id, view.messages)
    return true
  }, [operator, startReading, view.conversationId, view.messages])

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

  const leave = useCallback((next: AgentConversationView): void => {
    visit.current += 1
    reading.current?.abort()
    reading.current = null
    setView(next)
    setStarting(false)
    setReadError(null)
    setActionError(null)
  }, [])

  const open = useCallback((conversationId: string): void => {
    // Whether the caller owns it is unknown until the first read.
    leave({ ...EMPTY_VIEW, conversationId, canContinue: false })
    startReading(conversationId, [])
  }, [leave, startReading])

  const startNew = useCallback((): void => { leave(EMPTY_VIEW) }, [leave])

  return {
    conversationId: view.conversationId,
    conversation: view.conversation,
    messages: view.messages,
    activeTurn: view.activeTurn,
    interrupted: view.interrupted,
    starting,
    error: actionError ?? readError?.detail ?? null,
    unreachable: readError?.unreachable ?? false,
    canContinue: view.canContinue,
    send,
    stop,
    open,
    startNew,
  }
}
