import type { ReactNode } from 'react'

import { mergeClasses, Tab, TabList } from '@fluentui/react-components'
import { AddRegular, ArrowShuffleRegular, TaskListLtrRegular } from '@fluentui/react-icons'

import type { SeedGroupTab } from './scenarioLaunchForm'
import { useSeedGroupTabsStyles } from './SeedGroupTabs.styles'

const TABS = {
  random: { label: 'Random from datasets', icon: <ArrowShuffleRegular /> },
  exact: { label: 'Exact list', icon: <TaskListLtrRegular /> },
  generate: { label: 'Generate', icon: <AddRegular /> },
}

interface SeedGroupTabsProps {
  readonly tabs: readonly SeedGroupTab[]
  readonly selected: SeedGroupTab
  readonly disabled: boolean
  readonly onSelect: (tab: SeedGroupTab) => void
  /** Everything the chosen tab shows, its own buttons first. */
  readonly children: ReactNode
}

/** Where a scan's seed groups come from. The chosen tab opens into a tray; with only one way, there are no tabs. */
export default function SeedGroupTabs({ tabs, selected, disabled, onSelect, children }: SeedGroupTabsProps) {
  const styles = useSeedGroupTabsStyles()
  if (tabs.length < 2) return <>{children}</>
  return (
    <div className={styles.root}>
      <TabList aria-label="Seed groups" className={styles.tabs} selectedValue={selected} disabled={disabled}
        onTabSelect={(_event, data) => { onSelect(data.value as SeedGroupTab) }}>
        {tabs.map((tab) => <Tab key={tab} value={tab} icon={TABS[tab].icon}
          className={mergeClasses(styles.tab, tab === selected && styles.selectedTab)}>{TABS[tab].label}</Tab>)}
      </TabList>
      <div role="tabpanel" aria-label={TABS[selected].label}
        className={mergeClasses(styles.tray, selected === tabs[0] && styles.trayUnderFirstTab)}>
        {children}
      </div>
    </div>
  )
}
