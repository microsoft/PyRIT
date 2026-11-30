import { matchPath } from 'react-router'

import type { ViewName } from '@/components/Sidebar/Navigation'
import { NAVIGATION_ITEMS, viewFromPath } from '@/components/Sidebar/navigationViews'
import type { NavigationItem } from '@/components/Sidebar/navigationViews'
import type { AgentPageReference } from '@/types'
import { UUID_PATTERN } from '@/utils/routeParams'

interface RecordRoute {
  readonly path: string
  readonly kind: 'attack' | 'scan'
  /** The page shared instead when the ID isn't a UUID. */
  readonly page: ViewName
}

// A scan's attack is shared as the attack, the more specific record.
const RECORD_ROUTES: readonly RecordRoute[] = [
  { path: '/attack/chat/:id', kind: 'attack', page: 'chat' },
  { path: '/attack/chat/:id/conversations/:conversationId', kind: 'attack', page: 'chat' },
  { path: '/scanner/history/:scenarioResultId/:id', kind: 'attack', page: 'scenarios' },
  { path: '/scanner/history/:id', kind: 'scan', page: 'scenarios' },
]

const RECORD_VIEWS: Readonly<Record<RecordRoute['kind'], ViewName>> = { attack: 'chat', scan: 'scenarios' }

/**
 * What the operator is viewing at `pathname`: an attack or scan by its ID, any other page by its
 * navigation label, or null when no page matches.
 */
export function pageReferenceFromPath(pathname: string): AgentPageReference | null {
  let view = viewFromPath(pathname)
  for (const route of RECORD_ROUTES) {
    const id = matchPath(route.path, pathname)?.params.id
    if (id === undefined) continue
    if (UUID_PATTERN.test(id)) return { kind: route.kind, id }
    view = route.page
    break
  }
  const label = NAVIGATION_ITEMS.find((item: NavigationItem) => item.view === view)?.label
  return label === undefined ? null : { kind: 'page', name: label }
}

/** The navigation item whose icon stands for the reference: Attacks for an attack, Scanner for a scan. */
export function pageReferenceNavigationItem(reference: AgentPageReference): NavigationItem | undefined {
  return NAVIGATION_ITEMS.find((item: NavigationItem) => (
    reference.kind === 'page' ? item.label === reference.name : item.view === RECORD_VIEWS[reference.kind]
  ))
}
