import { useState } from 'react'

import type { SaveabilityResponse } from '@/types'

import { useSaveability } from './useSaveability'

interface SaveRefusal {
  readonly formKey: string
  readonly reason: string
}

interface LastAnswer {
  readonly scope: string
  readonly reason: string | null
}

export interface SaveOrTemporary {
  /** Why the current values can't be saved, so they're created as Temporary; null if they can be, or until checked. */
  readonly temporaryReason: string | null
  /** The reason to show: the current one, or the last answer's while edited values are checked again. */
  readonly warningReason: string | null
  /** True while the backend hasn't answered for the current values. */
  readonly checking: boolean
  /** Whether creating the current values saves them, or null while they're checked, since that isn't known yet. */
  readonly persist: boolean | null
  /** Keep the backend's refusal of a save, for the values it was refused for, so an edit lets the user try again. */
  readonly recordRefusal: (reason: string) => void
  /** Forget the last answer and any refused save, as when the dialog opens again. */
  readonly reset: () => void
}

interface SaveOrTemporaryOptions<Request> {
  /** The values to check, or null when there's nothing to check yet. */
  readonly request: Request | null
  readonly check: (request: Request, signal: AbortSignal) => Promise<SaveabilityResponse>
  /** Identifies the values a refused save applies to. It's a function, since a key can hold a file's data. */
  readonly formKey: () => string
  /** What the last answer belongs to, such as the chosen type, so another type's reason isn't shown as pending. */
  readonly scope: string
  /** A reason the dialog knows without asking, such as a type that can't be saved at all. */
  readonly knownReason?: string | null
}

/**
 * Decide whether a create dialog saves its values or creates them as Temporary, from the backend's saveability check.
 *
 * Every create dialog uses this, so a change to how a pending check or a refused save is handled reaches them all. A
 * pending check doesn't decide: `persist` is null until the backend answers, so the dialog says it's checking and
 * doesn't create anything, and the last answer only stays in the warning, as a pending check. A failed check counts as
 * saveable, so saving reports its own refusal.
 */
export function useSaveOrTemporary<Request>({
  request, check, formKey, scope, knownReason = null,
}: SaveOrTemporaryOptions<Request>): SaveOrTemporary {
  const checkedReason = useSaveability(request, check)
  const [last, setLast] = useState<LastAnswer>({ scope, reason: null })
  if (checkedReason !== undefined && (last.scope !== scope || last.reason !== checkedReason)) {
    setLast({ scope, reason: checkedReason })
  }
  const [refusal, setRefusal] = useState<SaveRefusal | null>(null)
  const refusedReason = refusal !== null && refusal.formKey === formKey() ? refusal.reason : null
  const checking = knownReason === null && request !== null && checkedReason === undefined
  const temporaryReason = knownReason ?? checkedReason ?? refusedReason
  const lastReason = last.scope === scope ? last.reason : null
  return {
    temporaryReason,
    warningReason: temporaryReason ?? (checking ? lastReason : null),
    checking,
    persist: checking ? null : temporaryReason === null,
    recordRefusal: (reason) => setRefusal({ formKey: formKey(), reason }),
    reset: () => {
      setLast({ scope, reason: null })
      setRefusal(null)
    },
  }
}
