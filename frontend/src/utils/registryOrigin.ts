import type { RegistryEntryOrigin } from '@/types'

/** What each registry entry origin is called in the GUI. */
export const ORIGIN_LABELS: Record<RegistryEntryOrigin, string> = {
  saved: 'Saved',
  configuration: 'From configuration',
  temporary: 'Temporary',
}

/** The kinds of Registry entry whose tables show where each entry comes from. */
export type RegistryEntryKind = 'target' | 'converter' | 'scorer' | 'technique'

/**
 * The line over an entry's identity JSON that says where it comes from, such as `saved_target` or
 * `from_configuration`.
 */
export function originHeading(origin: RegistryEntryOrigin | null | undefined, kind: RegistryEntryKind): string | undefined {
  if (!origin) return undefined
  return origin === 'configuration' ? 'from_configuration' : `${origin}_${kind}`
}
