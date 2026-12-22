import type { AttackOutcome, BackendScore, TargetInfo } from '../types'

/**
 * A score as an export may carry it: who scored, what they decided, and why.
 * Deliberately a projection, not the wire score — a scorer identifier holds
 * constructor params and child targets (endpoints included), and a transcript
 * handed to someone else is no place for any of that.
 */
export interface ConversationExportScore {
  scorer: string
  scoreType: string
  value?: string
  rationale?: string
  categories?: string[]
  timestamp: string
}

/** The tested target as an export may carry it: identity, never credentials. */
export interface ConversationExportTarget {
  registryName?: string
  className: string
  model?: string
  /** Host (and port) only; the endpoint's path, query, and userinfo stay out. */
  endpointHost?: string
}

/**
 * What was tested, for the header of a conversation export. Every field is
 * optional because the GUI honestly does not always know: a recorded scan
 * conversation has no saved attack, a freshly created attack may not have its
 * labels back yet, and an unbound attack has no target. Absent means unknown,
 * and renderers omit it rather than inventing a placeholder.
 */
export interface ConversationExportMetadata {
  attackId?: string
  target?: ConversationExportTarget
  objective?: string
  outcome?: AttackOutcome
  automatedScore?: ConversationExportScore
  humanScore?: ConversationExportScore
  operator?: string
  operationId?: string
  operationName?: string
  labels?: Record<string, string>
}

export interface ConversationExportMetadataInput {
  attackId: string | null
  /** The persisted target the attack was started with, not the selected one. */
  target?: TargetInfo | null | undefined
  objective?: string | undefined
  outcome?: AttackOutcome | undefined
  automatedScore?: BackendScore | null | undefined
  humanScore?: BackendScore | null | undefined
  operator?: string | null | undefined
  operationId?: string | null | undefined
  operationName?: string | null | undefined
  /** The attack's own labels, not the defaults new attacks would get. */
  labels?: Record<string, string> | null | undefined
}

/**
 * Project the loaded attack into export metadata, or `undefined` when there is
 * no saved attack to describe. Without an attack the GUI only knows which
 * target is selected now, which is not evidence about who produced the
 * messages on screen, so an unsaved transcript exports bare.
 */
export function buildConversationExportMetadata(
  input: ConversationExportMetadataInput,
): ConversationExportMetadata | undefined {
  if (!input.attackId) {
    return undefined
  }
  const labels = sortedLabels(input.labels)
  return {
    attackId: input.attackId,
    ...(input.target ? { target: exportTarget(input.target) } : {}),
    ...present('objective', input.objective),
    ...(input.outcome ? { outcome: input.outcome } : {}),
    ...(input.automatedScore ? { automatedScore: exportScore(input.automatedScore) } : {}),
    ...(input.humanScore ? { humanScore: exportScore(input.humanScore) } : {}),
    ...present('operator', input.operator),
    ...present('operationId', input.operationId),
    ...present('operationName', input.operationName),
    ...(labels ? { labels } : {}),
  }
}

function present<Key extends string>(key: Key, value: string | null | undefined): Record<Key, string> | object {
  return value && value.trim() !== '' ? { [key]: value } : {}
}

function sortedLabels(labels: Record<string, string> | null | undefined): Record<string, string> | undefined {
  const entries = Object.entries(labels ?? {}).sort(([a], [b]) => a.localeCompare(b))
  return entries.length > 0 ? Object.fromEntries(entries) : undefined
}

function exportTarget(target: TargetInfo): ConversationExportTarget {
  const endpointHost = target.endpoint ? hostOfEndpoint(target.endpoint) : undefined
  return {
    ...present('registryName', target.target_registry_name),
    className: target.target_type,
    ...present('model', target.model_name),
    ...(endpointHost ? { endpointHost } : {}),
  }
}

function exportScore(score: BackendScore): ConversationExportScore {
  return {
    scorer: score.scorer_type,
    scoreType: score.score_type,
    ...present('value', score.score_value),
    ...present('rationale', score.score_rationale),
    ...(score.score_category && score.score_category.length > 0
      ? { categories: [...score.score_category] }
      : {}),
    timestamp: score.timestamp,
  }
}

/**
 * The host an endpoint points at, or `undefined` when it does not read as one.
 *
 * Endpoints can carry credentials in userinfo, keys in the query, and signed
 * paths, so only `URL.host` — hostname and port — ever leaves this function.
 * A value that does not parse as a URL, or as a bare host with an optional
 * port and path, is dropped rather than written out raw: an unparseable
 * endpoint is exactly the one nobody can vouch for.
 */
export function hostOfEndpoint(endpoint: string): string | undefined {
  const trimmed = endpoint.trim()
  const parsed = parseUrl(trimmed)
    ?? (/^[A-Za-z0-9.-]+(?::\d+)?(?:[/?#]|$)/.test(trimmed) ? parseUrl(`https://${trimmed}`) : null)
  return parsed && parsed.host !== '' ? parsed.host : undefined
}

/** Schemes a target endpoint can use; realtime targets connect over WebSocket. */
const ENDPOINT_PROTOCOLS = new Set(['http:', 'https:', 'ws:', 'wss:'])

function parseUrl(value: string): URL | null {
  try {
    const url = new URL(value)
    return ENDPOINT_PROTOCOLS.has(url.protocol) ? url : null
  } catch {
    return null
  }
}
