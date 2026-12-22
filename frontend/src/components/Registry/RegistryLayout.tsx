import { Suspense } from 'react'
import { Tab, TabList, Tooltip } from '@fluentui/react-components'
import { Outlet, useLocation, useNavigate } from 'react-router'

import { ErrorBoundary } from '@/components/ErrorBoundary'
import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import { ScreenLoading } from '@/components/ScreenLoading'

import { useRegistryLayoutStyles } from './Registry.styles'

const REGISTRY_TABS = [
  'targets',
  'converters',
  'scorers',
  'techniques',
  'scenario-presets',
] as const

function matchesSection(pathname: string, section: string): boolean {
  return pathname === `/registry/${section}` || pathname.startsWith(`/registry/${section}/`)
}

/**
 * Keeps a tab selected while its section owns nested create and edit routes.
 */
function selectedTabFromPath(pathname: string): string {
  return REGISTRY_TABS.find((tab) => matchesSection(pathname, tab)) ?? 'targets'
}

export default function RegistryLayout() {
  const styles = useRegistryLayoutStyles()
  const location = useLocation()
  const navigate = useNavigate()
  const selectedTab = selectedTabFromPath(location.pathname)

  return (
    <div className={styles.root}>
      <TabList
        className={styles.tabs}
        data-tour="registry-tabs"
        selectedValue={selectedTab}
        onTabSelect={(_, data) => { void navigate(`/registry/${String(data.value)}`) }}
        aria-label="Registry sections"
      >
        <Tooltip relationship="description" content="Model or endpoint connections that send prompts and return responses.">
          <Tab value="targets">Targets</Tab>
        </Tooltip>
        <Tooltip relationship="description" content="Reusable transformations for prompts or responses, such as text encoding or translation.">
          <Tab value="converters">Converters</Tab>
        </Tooltip>
        <Tooltip relationship="description" content="Components that evaluate evidence and return a score or verdict.">
          <Tab value="scorers">Scorers</Tab>
        </Tooltip>
        <Tooltip relationship="description" content={HELP_DEFINITIONS.technique}>
          <Tab value="techniques">Techniques</Tab>
        </Tooltip>
        <Tooltip relationship="description" content="Saved sets of scenarios that the Scanner launches together.">
          <Tab value="scenario-presets">Scenario presets</Tab>
        </Tooltip>
      </TabList>
      <div className={styles.content}>
        {/* Tabs load on first visit; keep the tab list in place while one does, or if one fails. */}
        <ErrorBoundary variant="section" resetKeys={[selectedTab]}>
          <Suspense key={selectedTab} fallback={<ScreenLoading />}>
            <Outlet />
          </Suspense>
        </ErrorBoundary>
      </div>
    </div>
  )
}
