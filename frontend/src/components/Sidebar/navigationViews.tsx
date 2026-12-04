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

