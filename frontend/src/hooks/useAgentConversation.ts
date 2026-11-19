import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { agentApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type {
  ActiveAgentTurn,
  AgentConversationResponse,
  AgentConversationSummary,
  AgentMessage,
  AgentTurnRequest,
  AgentTurnStarted,
  BackendMessage,
} from '@/types'
import { backendMessagesToFrontend, mergeBackendMessages } from '@/utils/messageMapper'

const READ_RETRY_DELAY_MS = 2_000
// Read failures that mean the backend itself is down or restarting, as opposed to refusing the read.
const UNREACHABLE_STATUSES: ReadonlySet<number> = new Set([502, 503, 504])
const UNREACHABLE_TEXT = "Can't reach the backend. Retrying…"
// Saved on each agent message by the backend.
const AGENT_TARGET_METADATA_KEY = 'agent_target_registry_name'

interface ReadFailure {
  readonly detail: string
  readonly unreachable: boolean
}

export interface AgentConversationRead {
  /** Null until the first read of a new conversation returns. */
  readonly conversation: AgentConversationSummary | null
  readonly messages: AgentMessage[]
  readonly activeTurn: ActiveAgentTurn | null
  /** Whether the last turn ended without a reply or a saved turn end, as after a crash. */
  readonly interrupted: boolean
  /** From Send until the backend accepts or refuses the turn. */
  readonly starting: boolean
  readonly error: string | null
  /** The last read couldn't reach the backend; reads keep retrying, and Stop can't be sent meanwhile. */
  readonly unreachable: boolean
  /** Starts a turn; resolves whether the backend accepted it. */
  readonly send: (text: string, targetRegistryName: string) => Promise<boolean>
  readonly stop: () => Promise<void>
}

interface AgentConversationView {
  readonly conversationId: string | null
  readonly conversation: AgentConversationSummary | null
  readonly messages: BackendMessage[]
  readonly activeTurn: ActiveAgentTurn | null
  readonly interrupted: boolean
}

const EMPTY_VIEW: AgentConversationView = {
  conversationId: null, conversation: null, messages: [], activeTurn: null, interrupted: false,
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

function agentTargetNameOf(message: BackendMessage): string | undefined {
  const name = message.message_pieces[0]?.prompt_metadata?.[AGENT_TARGET_METADATA_KEY]
  return typeof name === 'string' ? name : undefined
}

/**
 * The Agent pane's open conversation. Send starts a turn, then the conversation is read until the
 * turn ends, as manual message sends are: the first read answers at once, since the operator's
 * message is already saved, and later reads wait briefly for the turn to end. A failed read is
 * retried while the turn runs, so a reply cut off by a backend restart still shows how it ended.
 */
export function useAgentConversation(operator: string | null): AgentConversationRead {
  const [view, setView] = useState<AgentConversationView>(EMPTY_VIEW)
  const [starting, setStarting] = useState(false)
  // A read clears only its own failures, so a refused Send or a failed Stop stays visible.
  const [readError, setReadError] = useState<ReadFailure | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const reading = useRef<AbortController | null>(null)
  // Set before the first await, so a second Send in the same tick can't start another turn.
  const sending = useRef(false)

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
      })
      if (response.active_turn === null) return
    }
  }, [])

  const send = useCallback(async (text: string, targetRegistryName: string): Promise<boolean> => {
    const request: AgentTurnRequest = { message: text, agent_target_registry_name: targetRegistryName, operator }
    if (sending.current) return false
    sending.current = true
    setStarting(true)
    let started: AgentTurnStarted
    try {
      started = view.conversationId === null
        ? await agentApi.startConversation(request)
        : await agentApi.startTurn(view.conversationId, request)
    } catch (cause: unknown) {
      setActionError(toApiError(cause).detail)
      return false
    } finally {
      sending.current = false
      setStarting(false)
    }
    setActionError(null)
    setView((current: AgentConversationView) => ({
      ...current,
      conversationId: started.conversation_id,
      activeTurn: { id: started.turn_id, target_registry_name: targetRegistryName },
      interrupted: false,
    }))
    reading.current?.abort()
    const controller = new AbortController()
    reading.current = controller
    void readUntilEndAsync(started.conversation_id, view.messages, controller.signal)
    return true
  }, [operator, readUntilEndAsync, view.conversationId, view.messages])

  const stop = useCallback(async (): Promise<void> => {
    if (view.conversationId === null || view.activeTurn === null) return
    setActionError(null)
    try {
      await agentApi.stopTurn(view.conversationId, view.activeTurn.id)
    } catch (cause: unknown) {
      const failure = toApiError(cause)
      // The reply ended before Stop arrived; the read in progress shows how it ended.
      if (failure.status !== 404) setActionError(failure.detail)
    }
  }, [view.activeTurn, view.conversationId])

  // An empty partial list makes the mapper keep each message's saved sequence, a stable key.
  const messages = useMemo(() => {
    const targetNames = view.messages.map(agentTargetNameOf)
    return backendMessagesToFrontend(view.messages, []).map((message, index: number): AgentMessage => ({
      ...message, agentTargetName: targetNames[index],
    }))
  }, [view.messages])

  return {
    conversation: view.conversation,
    messages,
    activeTurn: view.activeTurn,
    interrupted: view.interrupted,
    starting,
    error: actionError ?? readError?.detail ?? null,
    unreachable: readError?.unreachable ?? false,
    send,
    stop,
  }
}
