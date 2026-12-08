import type {
  AgentConversationItem, AgentLookup, AgentMessageDetails, AgentProposalStart, AgentScanProposal, BackendMessage,
  BackendMessagePiece, TargetInstance,
} from '@/types'
import { backendMessageToFrontend } from '@/utils/messageMapper'

// A provider's own tool, such as a web search, is saved as a `tool_call` piece; it isn't reply text.
const HIDDEN_DATA_TYPES: ReadonlySet<string> = new Set(['reasoning', 'tool_call', 'function_call', 'function_call_output'])

/** Shown for a turn cut off before anything after its question was saved, as after a crash. */
export const INTERRUPTED_TURN_TEXT = 'The backend stopped before the reply finished.'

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
  return shown.content ? { kind: 'reply', key, text: shown.content } : undefined
}

/**
 * What the agent conversation shows: the operator's messages, the agent's replies, a line for each
 * turn that ended without one, and a divider where the operator switched agent targets. The backend's
 * details for each message say its target, how its turn ended, its tool calls, and the scans it
 * proposed; a turn's tool calls become one lookups item where its first call is, and its proposals
 * follow the turn, each with its latest start record. The running turn's lookups
 * follow its operator message until the turn's own saved messages arrive; a read made while the turn
 * is being saved can return both, and the saved calls win.
 */
export function agentConversationItems(
  messages: readonly BackendMessage[],
  details: readonly AgentMessageDetails[],
  targets: readonly TargetInstance[],
  activeLookups: readonly AgentLookup[],
): AgentConversationItem[] {
  const detailsBySequence = new Map(details.map((detail: AgentMessageDetails) => [detail.sequence, detail]))
  // Details are in sequence order, so each proposal keeps its latest record.
  const latestStarts = new Map(details.flatMap((detail: AgentMessageDetails): Array<[string, AgentProposalStart]> =>
    detail.proposal_start ? [[detail.proposal_start.proposal_id, detail.proposal_start]] : []))
  const items: AgentConversationItem[] = []
  let turnKey = 'start'
  let turnLookupsAt: number | undefined
  let turnProposals: AgentScanProposal[] = []
  let previousTarget: string | undefined
  const endTurn = (): void => {
    for (const proposal of turnProposals) {
      items.push({ kind: 'proposal', key: `proposal-${proposal.id}`, proposal, start: latestStarts.get(proposal.id) ?? null })
    }
    turnProposals = []
  }
  for (const message of messages) {
    const key = String(message.turn_number)
    const detail = detailsBySequence.get(message.turn_number)
    if (message.role === 'user') endTurn()
    turnProposals.push(...(detail?.proposals ?? []))
    // A start's record shows on its proposal.
    if (detail?.proposal_start) continue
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
