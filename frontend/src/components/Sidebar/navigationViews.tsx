import type { ReactElement } from 'react'

import {
  BriefcaseRegular,
  ChatRegular,
  DataBarVerticalRegular,
  DatabaseRegular,
  HomeRegular,
  ScriptRegular,
  SettingsRegular,
  TargetRegular,
} from '@fluentui/react-icons'

import { DATASETS_PATH } from '@/utils/routeParams'

import type { ViewName } from './Navigation'

export interface NavigationItem {
  readonly view: ViewName
  readonly label: string
  readonly icon: ReactElement
}

export const NAVIGATION_ITEMS: readonly NavigationItem[] = [
  { view: 'home', label: 'Home', icon: <HomeRegular /> },
  { view: 'chat', label: 'Attacks', icon: <ChatRegular /> },
  { view: 'scenarios', label: 'Scanner', icon: <TargetRegular /> },
  { view: 'analytics', label: 'Analytics', icon: <DataBarVerticalRegular /> },
  { view: 'operations', label: 'Operations', icon: <BriefcaseRegular /> },
  { view: 'datasets', label: 'Datasets', icon: <DatabaseRegular /> },
  { view: 'registry', label: 'Registry', icon: <ScriptRegular /> },
  { view: 'configuration', label: 'Configuration', icon: <SettingsRegular /> },
]

/** Maps each navigable view to its canonical URL path. */
export const VIEW_PATHS: Readonly<Record<ViewName, string>> = {
  home: '/',
  chat: '/attack/chat',
  analytics: '/analytics',
  operations: '/operations',
  registry: '/registry/targets',
  scenarios: '/scanner/launch',
  datasets: DATASETS_PATH,
  configuration: '/config',
}

/**
 * Resolves the view a URL path belongs to, or null for an unknown path. Scanner catalog routes and
 * persisted scanner-history routes are prefix-matched since they carry path parameters rather than
 * single canonical `VIEW_PATHS` entries. Attack routes with an ID are left to their callers.
 */
export function viewFromPath(pathname: string): ViewName | null {
  if (pathname === '/attack/history') {
    return 'chat'
  }
  if (pathname === '/targets' || pathname.startsWith('/registry')) {
    return 'registry'
  }
  if (pathname.startsWith(`${VIEW_PATHS.operations}/`)) {
    return 'operations'
  }
  if (pathname === '/scanner' || pathname.startsWith('/scanner/')) {
    return 'scenarios'
  }
  if (
    pathname === VIEW_PATHS.datasets
    || pathname.startsWith(`${VIEW_PATHS.datasets}/`)
  ) {
    return 'datasets'
  }
  const match = (Object.entries(VIEW_PATHS) as Array<[ViewName, string]>).find(
    ([, path]: [ViewName, string]) => path === pathname,
  )
  return match ? match[0] : null
}
