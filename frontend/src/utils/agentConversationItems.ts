import type {
  AgentConversationItem, AgentLookup, BackendMessage, BackendMessagePiece, TargetInstance,
} from '@/types'
import { backendMessageToFrontend } from '@/utils/messageMapper'

const AGENT_TARGET_METADATA_KEY = 'agent_target_registry_name'
const TOOL_EXECUTION_METADATA_KEY = 'pyrit_tool_execution'
const TOOL_CALL_DATA_TYPE = 'function_call'
const TOOL_RESULT_DATA_TYPE = 'function_call_output'
// A provider's own tool, such as a web search, is saved as a `tool_call` piece; it isn't reply text.
const HIDDEN_DATA_TYPES: ReadonlySet<string> = new Set(['reasoning', 'tool_call', TOOL_CALL_DATA_TYPE, TOOL_RESULT_DATA_TYPE])

/** Shown for a turn cut off before anything after its question was saved, as after a crash. */
export const INTERRUPTED_TURN_TEXT = 'The backend stopped before the reply finished.'

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text)
  } catch {
    return undefined
  }
}

/** Whether the tool loop ran the call, and its output is neither an MCP `is_error` result nor an `{"error": ...}` one. */
function resultSucceeded(piece: BackendMessagePiece, output: unknown): boolean {
  const execution = piece.prompt_metadata?.[TOOL_EXECUTION_METADATA_KEY]
  if (isRecord(execution) && execution.invoked === false) return false
  const result = typeof output === 'string' ? parseJson(output) : output
  return !isRecord(result) || (result.is_error !== true && !('error' in result))
}

interface SavedCall {
  readonly callId: string | undefined
  readonly name: string
  readonly arguments: unknown
}

/**
 * A saved call, in either shape PyRIT stores: the Responses API's `{"type":"function_call","call_id","name","arguments"}`
 * or Chat Completions' `{"type":"function","id","function":{"name","arguments"}}`, with arguments as a JSON string.
 */
function parseCall(value: string): SavedCall | undefined {
  const call = parseJson(value)
  if (!isRecord(call)) return undefined
  const fields = isRecord(call.function) ? call.function : call
  if (typeof fields.name !== 'string') return undefined
  const callId = typeof call.call_id === 'string' ? call.call_id : typeof call.id === 'string' ? call.id : undefined
  return { callId, name: fields.name, arguments: fields.arguments }
}

/**
 * The piece IDs of the saved calls whose results show they succeeded. A saved result is
 * `{"type":"function_call_output","call_id","output"}` and answers the latest call before it with its call ID,
 * since a provider can reuse call IDs across rounds.
 */
function succeededCalls(messages: readonly BackendMessage[]): Set<string> {
  const callPieceIds = new Map<string, string>()
  const succeeded = new Set<string>()
  for (const piece of messages.flatMap((message: BackendMessage) => message.message_pieces)) {
    if (piece.converted_value_data_type === TOOL_CALL_DATA_TYPE) {
      const callId = parseCall(piece.converted_value)?.callId
      if (callId !== undefined) callPieceIds.set(callId, piece.id)
      continue
    }
    if (piece.converted_value_data_type !== TOOL_RESULT_DATA_TYPE) continue
    const payload = parseJson(piece.converted_value)
    if (!isRecord(payload) || typeof payload.call_id !== 'string') continue
    const answered = callPieceIds.get(payload.call_id)
    if (answered !== undefined && resultSucceeded(piece, payload.output)) succeeded.add(answered)
  }
  return succeeded
}

function parseLookup(piece: BackendMessagePiece, succeeded: ReadonlySet<string>): AgentLookup | undefined {
  const call = parseCall(piece.converted_value)
  if (!call) return undefined
  const args = typeof call.arguments === 'string' ? parseJson(call.arguments) : call.arguments
  return { name: call.name, arguments: isRecord(args) ? args : {}, failed: !succeeded.has(piece.id) }
}

function agentTargetNameOf(message: BackendMessage): string | undefined {
  const name = message.message_pieces[0]?.prompt_metadata?.[AGENT_TARGET_METADATA_KEY]
  return typeof name === 'string' ? name : undefined
}

function describeSwitch(targetName: string, targets: readonly TargetInstance[]): string {
  const identifier = targets.find((item: TargetInstance) => item.target_registry_name === targetName)?.identifier
  // A deployment name can be anything, so prefer the underlying model, as the agent's system prompt does.
  const model = identifier?.underlying_model_name || identifier?.model_name
  return model ? `Switched to ${targetName} · ${model}` : `Switched to ${targetName}`
}

function textItem(message: BackendMessage, key: string): AgentConversationItem | undefined {
  const pieces = message.message_pieces.filter(
    (piece: BackendMessagePiece) => !HIDDEN_DATA_TYPES.has(piece.converted_value_data_type),
  )
  if (pieces.length === 0) return undefined
  const shown = backendMessageToFrontend({ ...message, message_pieces: pieces })
  if (shown.error) return { kind: 'turnEnd', key, text: shown.error.description ?? shown.content }
  if (message.role === 'user') return { kind: 'operator', key, text: shown.content }
  return shown.content ? { kind: 'reply', key, text: shown.content } : undefined
}

/**
 * What the agent conversation shows: the operator's messages, the agent's replies, a line for each
 * turn that ended without one, and a divider where the operator switched agent targets. A turn's
 * tool calls become one lookups item where its first call is; a saved call failed unless its result
 * shows it ran without reporting an error. The running turn's lookups follow its operator message
 * until the turn's own saved messages arrive; a read made while the turn is being saved can return
 * both, and the saved calls win.
 */
export function agentConversationItems(
  messages: readonly BackendMessage[],
  targets: readonly TargetInstance[],
  activeLookups: readonly AgentLookup[],
): AgentConversationItem[] {
  const items: AgentConversationItem[] = []
  const succeeded = succeededCalls(messages)
  let turnKey = 'start'
  let turnLookupsAt: number | undefined
  let previousTarget: string | undefined
  for (const [index, message] of messages.entries()) {
    const key = String(message.turn_number)
    if (message.role === 'user') {
      turnKey = key
      turnLookupsAt = undefined
      const target = agentTargetNameOf(message)
      if (target !== undefined) {
        if (previousTarget !== undefined && target !== previousTarget) {
          items.push({ kind: 'targetSwitch', key: `switch-${key}`, text: describeSwitch(target, targets) })
        }
        previousTarget = target
      }
    }
    const text = textItem(message, `message-${key}`)
    if (text) items.push(text)
    // A question cut off by a crash has no saved turn end, so the next question follows it directly.
    if (message.role === 'user' && messages[index + 1]?.role === 'user') {
      items.push({ kind: 'turnEnd', key: `interrupted-${key}`, text: INTERRUPTED_TURN_TEXT })
    }
    const lookups = message.message_pieces.flatMap((piece: BackendMessagePiece) => {
      const lookup = piece.converted_value_data_type === TOOL_CALL_DATA_TYPE ? parseLookup(piece, succeeded) : undefined
      return lookup ? [lookup] : []
    })
    if (lookups.length === 0) continue
    const existing = turnLookupsAt === undefined ? undefined : items[turnLookupsAt]
    if (turnLookupsAt !== undefined && existing?.kind === 'lookups') {
      items[turnLookupsAt] = { ...existing, lookups: [...existing.lookups, ...lookups] }
    } else {
      turnLookupsAt = items.length
      items.push({ kind: 'lookups', key: `lookups-${turnKey}`, lookups })
    }
  }
  const lastRole = messages[messages.length - 1]?.role
  const runningTurnSaved = lastRole !== undefined && lastRole !== 'user'
  if (activeLookups.length > 0 && !runningTurnSaved) {
    // The saved item's key, so a summary the reader opened stays open once the turn is saved.
    items.push({ kind: 'lookups', key: `lookups-${turnKey}`, lookups: activeLookups })
  }
  return items
}
