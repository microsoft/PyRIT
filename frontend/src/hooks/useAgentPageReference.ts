import { useMemo, useState } from 'react'

import { pageReferenceFromPath } from '@/components/Agent/pageReference'
import type { ViewName } from '@/components/Sidebar/Navigation'
import type { AgentPageReference } from '@/types'

export interface AgentPageReferenceRead {
  /** What the operator is viewing; null on a path no page matches. */
  readonly reference: AgentPageReference | null
  readonly shared: boolean
  readonly setShared: (shared: boolean) => void
}

/**
 * The page reference the Agent pane shares with each message. Removing it lasts while the operator
 * stays on what it refers to, such as switching conversations within one attack; navigating to
 * anything else shares that page.
 */
export function useAgentPageReference(pathname: string, view: ViewName | null): AgentPageReferenceRead {
  const reference = useMemo(() => pageReferenceFromPath(pathname, view), [pathname, view])
  const key = reference === null ? null : JSON.stringify(reference)
  const [removedKey, setRemovedKey] = useState<string | null>(null)
  if (removedKey !== null && removedKey !== key) setRemovedKey(null)

  return {
    reference,
    shared: reference !== null && removedKey !== key,
    setShared: (shared: boolean): void => { setRemovedKey(shared ? null : key) },
  }
}
