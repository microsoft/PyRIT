import { useMemo, useState } from 'react'

import {
  Button,
  Input,
  MessageBar,
  MessageBarActions,
  MessageBarBody,
  Spinner,
  Text,
} from '@fluentui/react-components'
import { AddRegular, DismissRegular, SearchRegular, SettingsRegular } from '@fluentui/react-icons'
import { useNavigate } from 'react-router'

import { NEW_PRESET_ROUTE, PRESETS_ROUTE } from '@/components/ScenarioPresets/presetRoutes'
import LaunchSuiteDialog from '@/components/ScenarioSuites/LaunchSuiteDialog'
import SuiteCard from '@/components/ScenarioSuites/SuiteCard'
import {
  memberScenarioName,
  suiteMembers,
  suiteNeedsAttention,
  type SuiteMember,
} from '@/components/ScenarioSuites/suiteMembers'
import { useScenarioSuiteLibrary } from '@/hooks/useScenarioSuiteLibrary'
import type { ScenarioSuiteResponse, TargetInstance } from '@/types'

import { useScannerPresetsPageStyles } from './ScannerPresetsPage.styles'

const DEFAULTS_LOADING_REASON = 'Launch is available once default labels and the Operation finish loading.'
const NO_SCENARIOS_REASON = 'Add a scenario to this preset in the Registry before launching it.'

interface ScannerPresetsPageProps {
  targets: TargetInstance[]
  defaultObjectiveTarget: TargetInstance | null
  defaultAdversarialTarget: TargetInstance | null
  labels: Record<string, string>
  /** The saved Operation that every scenario run joins, or null for none. */
  operationId: string | null
  /** False while server defaults or the global Operation selection are unresolved. */
  defaultsReady: boolean
  /** Why launches are blocked when it is not just loading, such as an Operation that is not registered. */
  operationBlockedReason?: string | null | undefined
}

interface Launching {
  readonly item: ScenarioSuiteResponse
  readonly members: SuiteMember[]
}

function launchBlockedReason(
  item: ScenarioSuiteResponse,
  defaultsReady: boolean,
  operationBlockedReason: string | null,
): string | null {
  if (item.suite.entries.length === 0) {
    return NO_SCENARIOS_REASON
  }
  return defaultsReady ? null : operationBlockedReason ?? DEFAULTS_LOADING_REASON
}

function hiddenMessage(count: number): string {
  return count === 1
    ? '1 preset needs attention and is hidden here.'
    : `${count} presets need attention and are hidden here.`
}

/** The Scanner's Presets tab: saved sets of scenarios that launch together. */
export default function ScannerPresetsPage({
  targets,
  defaultObjectiveTarget,
  defaultAdversarialTarget,
  labels,
  operationId,
  defaultsReady,
  operationBlockedReason = null,
}: ScannerPresetsPageProps) {
  const styles = useScannerPresetsPageStyles()
  const navigate = useNavigate()
  const library = useScenarioSuiteLibrary()
  const [query, setQuery] = useState('')
  const [launching, setLaunching] = useState<Launching | null>(null)
  const [changedNotice, setChangedNotice] = useState<string | null>(null)

  // Presets that need attention cannot launch here; the Registry lists and fixes them.
  const launchable = useMemo(
    () => library.suites
      .filter((item) => !suiteNeedsAttention(item))
      .map((item) => ({ item, members: suiteMembers(item, library.presets, library.scenarios) }))
      .sort((left, right) => left.item.suite.name.localeCompare(right.item.suite.name)),
    [library.suites, library.presets, library.scenarios],
  )
  const normalizedQuery = query.trim().toLowerCase()
  const visible = launchable.filter(({ item, members }) => normalizedQuery === '' || [
    item.suite.name,
    item.suite.description ?? '',
    ...members.map(memberScenarioName),
  ].join(' ').toLowerCase().includes(normalizedQuery))

  const handleSuiteChanged = (name: string): void => {
    setLaunching(null)
    library.reload()
    setChangedNotice(`'${name}' or one of its scenarios changed while you were launching it. Review it and launch again.`)
  }

  const hasPresets = launchable.length > 0
  const hiddenCount = library.suites.length - launchable.length
  const showHidden = hasPresets && hiddenCount > 0

  return (
    <section className={styles.root} data-testid="scanner-presets" aria-labelledby="scanner-presets-title">
      <div className={styles.header}>
        <div className={styles.headerText}>
          <Text id="scanner-presets-title" as="h2" size={600} weight="semibold">Presets</Text>
          <Text size={300} className={styles.subtitle}>
            Saved sets of scenarios you can launch together.
          </Text>
        </div>
        {hasPresets && (
          <div className={styles.headerActions}>
            <Input
              className={styles.search}
              contentBefore={<SearchRegular />}
              placeholder="Search presets..."
              value={query}
              onChange={(_, data) => setQuery(data.value)}
              aria-label="Search presets"
            />
            <Button
              className={styles.touchTarget}
              appearance="subtle"
              icon={<SettingsRegular />}
              onClick={() => { void navigate(PRESETS_ROUTE) }}
            >
              Manage in Registry
            </Button>
          </div>
        )}
      </div>

      {(changedNotice || library.estimateError || showHidden) && (
        <div className={styles.messages}>
          {changedNotice && (
            <MessageBar intent="warning" data-testid="suite-changed-notice">
              <MessageBarBody>{changedNotice}</MessageBarBody>
              <MessageBarActions>
                <Button
                  appearance="subtle"
                  className={styles.touchTarget}
                  icon={<DismissRegular />}
                  aria-label="Dismiss notification"
                  onClick={() => setChangedNotice(null)}
                />
              </MessageBarActions>
            </MessageBar>
          )}
          {library.estimateError && (
            <MessageBar intent="warning">
              <MessageBarBody>{library.estimateError}</MessageBarBody>
            </MessageBar>
          )}
          {showHidden && (
            <MessageBar intent="info" layout="multiline" data-testid="presets-hidden-notice">
              <MessageBarBody>{hiddenMessage(hiddenCount)}</MessageBarBody>
              <MessageBarActions>
                <Button className={styles.touchTarget} onClick={() => void navigate(PRESETS_ROUTE)}>
                  Fix in Registry
                </Button>
              </MessageBarActions>
            </MessageBar>
          )}
        </div>
      )}

      {library.error && (
        <MessageBar intent="error">
          <MessageBarBody>Couldn&apos;t load presets. {library.error}</MessageBarBody>
          <MessageBarActions>
            <Button className={styles.touchTarget} onClick={library.reload}>Retry</Button>
          </MessageBarActions>
        </MessageBar>
      )}
      {library.loading ? (
        <div className={styles.centeredState}>
          <Spinner label="Loading presets..." />
        </div>
      ) : library.error && !hasPresets ? null
      : !hasPresets && library.suites.length > 0 ? (
        <div className={styles.centeredState} data-testid="presets-attention-state">
          <Text as="h3" size={400} weight="semibold">No presets are ready to launch</Text>
          <Text size={300}>Every saved preset needs attention. Fix them in the Registry to launch them here.</Text>
          <Button className={styles.touchTarget} appearance="primary" onClick={() => { void navigate(PRESETS_ROUTE) }}>
            Open Scenario presets in the Registry
          </Button>
        </div>
      ) : !hasPresets ? (
        <div className={styles.centeredState} data-testid="presets-empty-state">
          <Text as="h3" size={400} weight="semibold">No presets yet</Text>
          <Text size={300}>
            A preset saves scenarios with their techniques, datasets, and limits so you can launch them again in one
            click.
          </Text>
          <Button
            className={styles.touchTarget}
            appearance="primary"
            icon={<AddRegular />}
            onClick={() => { void navigate(NEW_PRESET_ROUTE) }}
          >
            Create a preset
          </Button>
          <Text size={200} className={styles.emptyHint}>Presets are managed in the Registry.</Text>
        </div>
      ) : visible.length === 0 ? (
        <div className={styles.centeredState} data-testid="no-results-state">
          <Text size={400}>No presets match &quot;{query}&quot;</Text>
          <Text size={200}>Try a different search term.</Text>
        </div>
      ) : (
        <div className={styles.cards}>
          {visible.map(({ item, members }) => (
            <SuiteCard
              key={item.suite.name}
              item={item}
              members={members}
              estimatesLoading={library.estimatesLoading}
              launchBlockedReason={launchBlockedReason(item, defaultsReady, operationBlockedReason)}
              onLaunch={() => setLaunching({ item, members })}
            />
          ))}
        </div>
      )}

      {launching && (
        <LaunchSuiteDialog
          suite={launching.item}
          members={launching.members}
          targets={targets}
          defaultObjectiveTarget={defaultObjectiveTarget}
          defaultAdversarialTarget={defaultAdversarialTarget}
          labels={labels}
          operationId={operationId}
          defaultsReady={defaultsReady}
          onDismiss={() => setLaunching(null)}
          onSuiteChanged={() => handleSuiteChanged(launching.item.suite.name)}
        />
      )}
    </section>
  )
}
