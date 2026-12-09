import type {
  RegistryEntryOrigin,
  TargetCapabilities,
  TargetHealth,
  TargetIdentifier,
  TargetInstance,
} from '../types'

/** A target that answered a request. */
export const HEALTHY: TargetHealth = {
  status: 'healthy',
  reason: 'The target answered a request.',
  source: 'request',
  observed_at: '2026-01-01T00:00:00Z',
}

/** A target whose provider rejected its credentials. */
export const CREDENTIALS_REJECTED: TargetHealth = {
  status: 'unhealthy',
  problem: 'credentials_rejected',
  reason: "The provider rejected the target's credentials (HTTP 401).",
  status_code: 401,
  source: 'request',
  observed_at: '2026-01-01T00:00:00Z',
}

/** A target whose provider has no such model or deployment. */
export const NOT_FOUND: TargetHealth = {
  status: 'unhealthy',
  problem: 'not_found',
  reason: "The provider has no such model or deployment at the target's endpoint (HTTP 404).",
  status_code: 404,
  source: 'probe',
  observed_at: '2026-01-01T00:00:00Z',
}

/** A target whose endpoint couldn't be reached. */
export const UNREACHABLE: TargetHealth = {
  status: 'unhealthy',
  problem: 'unreachable',
  reason: "The target's endpoint couldn't be reached: ConnectError: All connection attempts failed.",
  source: 'probe',
  observed_at: '2026-01-01T00:00:00Z',
}

/**
 * Flat description of a target for tests, mirroring the old pre-slimming
 * `TargetInstance` shape. `makeTarget` folds the identity scalars into the
 * embedded `identifier` so tests can stay readable while exercising the
 * current nested wire model.
 */
export interface FlatTargetInput {
  target_registry_name: string
  target_type?: string
  endpoint?: string | null
  model_name?: string | null
  underlying_model_name?: string | null
  temperature?: number | null
  generation_ranges?: TargetInstance['generation_ranges']
  top_p?: number | null
  max_requests_per_minute?: number | null
  identifier_hash?: string | null
  identifier?: Partial<TargetIdentifier>
  capabilities?: TargetCapabilities | null
  supports_history_replay?: boolean
  target_specific_params?: Record<string, unknown> | null
  inner_targets?: FlatTargetInput[] | null
  origin?: RegistryEntryOrigin | null
  private?: boolean
  allow_credential_updates?: boolean
  health?: TargetHealth | null
}

export function makeTarget(flat: FlatTargetInput): TargetInstance {
  const identifier: TargetIdentifier = {
    class_name: flat.target_type ?? 'OpenAIChatTarget',
    hash: flat.identifier_hash ?? `${flat.target_registry_name}-hash`,
    endpoint: flat.endpoint ?? null,
    model_name: flat.model_name ?? null,
    underlying_model_name: flat.underlying_model_name ?? null,
    temperature: flat.temperature ?? null,
    top_p: flat.top_p ?? null,
    max_requests_per_minute: flat.max_requests_per_minute ?? null,
    ...flat.identifier,
  }
  return {
    target_registry_name: flat.target_registry_name,
    ...(flat.origin !== undefined ? { origin: flat.origin } : {}),
    identifier,
    capabilities: flat.capabilities ?? null,
    generation_ranges: flat.generation_ranges ?? {},
    ...(flat.supports_history_replay !== undefined ? { supports_history_replay: flat.supports_history_replay } : {}),
    target_specific_params: flat.target_specific_params ?? null,
    inner_targets: flat.inner_targets ? flat.inner_targets.map(makeTarget) : null,
    ...(flat.private !== undefined ? { private: flat.private } : {}),
    ...(flat.allow_credential_updates !== undefined
      ? { allow_credential_updates: flat.allow_credential_updates }
      : {}),
    ...(flat.health !== undefined ? { health: flat.health } : {}),
  }
}
