import type {
  AgentCall, AgentConversationItem, AgentLookup, AgentMessageDetails, BackendMessage, BackendMessagePiece, TargetInstance,
} from '@/types'
import { backendMessageToFrontend } from '@/utils/messageMapper'

// A provider's own tool, such as a web search, is saved as a `tool_call` piece; it isn't reply text.
const HIDDEN_DATA_TYPES: ReadonlySet<string> = new Set(['reasoning', 'tool_call', 'function_call', 'function_call_output'])

/** Shown when a question or lookup round has no final reply or saved turn end. */
export const INTERRUPTED_TURN_TEXT = 'The backend stopped before the reply finished.'

export function proposalCompleted(call: AgentCall): boolean {
  return call.status === 'succeeded' || call.status === 'dismissed' || call.status === 'superseded'
}

/** Whether the owner can decide on it: it never ran, or failed. A call that may have run is never offered again. */
export function proposalPending(call: AgentCall): boolean {
  return call.status === 'pending' || call.status === 'failed'
}

function describeSwitch(targetName: string, targets: readonly TargetInstance[]): string {
  const identifier = targets.find((item: TargetInstance) => item.target_registry_name === targetName)?.identifier
  // A deployment name can be anything, so prefer the underlying model, as the agent's system prompt does.
  const model = identifier?.underlying_model_name || identifier?.model_name
  return model ? `Switched to ${targetName} · ${model}` : `Switched to ${targetName}`
}

function textItem(
  message: BackendMessage, key: string, details: AgentMessageDetails | undefined,
): AgentConversationItem | undefined {
  const pieces = message.message_pieces.filter(
    (piece: BackendMessagePiece) => !HIDDEN_DATA_TYPES.has(piece.converted_value_data_type),
  )
  if (pieces.length === 0) return undefined
  const shown = backendMessageToFrontend({ ...message, message_pieces: pieces })
  if (shown.error) {
    return { kind: 'turnEnd', key, text: shown.error.description ?? shown.content, outcome: details?.turn_end ?? null }
  }
  if (message.role === 'user') return { kind: 'operator', key, text: shown.content }
  return shown.content ? { kind: 'reply', key, text: shown.content, findingRevision: details?.finding_revision } : undefined
}

/**
 * Group lookups at the turn's first call and the calls the agent proposed after its reply, with their latest status.
 * While a turn is being saved, its saved lookups take precedence over its live ones.
 */
export function agentConversationItems(
  messages: readonly BackendMessage[],
  details: readonly AgentMessageDetails[],
  calls: readonly AgentCall[],
  targets: readonly TargetInstance[],
  activeLookups: readonly AgentLookup[],
): AgentConversationItem[] {
  const detailsBySequence = new Map(details.map((detail: AgentMessageDetails) => [detail.sequence, detail]))
  const items: AgentConversationItem[] = []
  let turnKey = 'start'
  let turnLookupsAt: number | undefined
  let turnProposals: AgentCall[] = []
  let previousTarget: string | undefined
  const endTurn = (): void => {
    if (turnProposals.length > 0) items.push({ kind: 'proposals', key: `proposals-${turnKey}`, proposals: turnProposals })
    turnProposals = []
  }
  for (const message of messages) {
    const key = String(message.turn_number)
    const detail = detailsBySequence.get(message.turn_number)
    if (message.role === 'user') endTurn()
    turnProposals.push(...calls.filter((call: AgentCall) => call.sequence === message.turn_number))
    if (detail?.follows_unanswered) {
      items.push({ kind: 'turnEnd', key: `interrupted-${turnKey}`, text: INTERRUPTED_TURN_TEXT, outcome: 'interrupted' })
    }
    if (message.role === 'user') {
      turnKey = key
      turnLookupsAt = undefined
      const target = detail?.target_registry_name ?? undefined
      if (target !== undefined) {
        if (previousTarget !== undefined && target !== previousTarget) {
          items.push({ kind: 'targetSwitch', key: `switch-${key}`, text: describeSwitch(target, targets) })
        }
        previousTarget = target
      }
    }
    const text = textItem(message, `message-${key}`, detail)
    if (text) items.push(text)
    const lookups = detail?.lookups ?? []
    if (lookups.length === 0) continue
    const existing = turnLookupsAt === undefined ? undefined : items[turnLookupsAt]
    if (turnLookupsAt !== undefined && existing?.kind === 'lookups') {
      items[turnLookupsAt] = { ...existing, lookups: [...existing.lookups, ...lookups] }
    } else {
      turnLookupsAt = items.length
      items.push({ kind: 'lookups', key: `lookups-${turnKey}`, lookups })
    }
  }
  endTurn()
  const lastRole = messages[messages.length - 1]?.role
  const runningTurnSaved = lastRole !== undefined && lastRole !== 'user'
  if (activeLookups.length > 0 && !runningTurnSaved) {
    // The saved item's key, so a summary the reader opened stays open once the turn is saved.
    items.push({ kind: 'lookups', key: `lookups-${turnKey}`, lookups: activeLookups })
  }
  return items
}
