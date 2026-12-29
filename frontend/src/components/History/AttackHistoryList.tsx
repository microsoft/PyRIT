import type { ReactNode } from 'react'

import { MessageBar, MessageBarBody, Spinner } from '@fluentui/react-components'

import type { ScenarioRunNavigationState } from '@/components/Scenarios/scenarioRunNavigation'
import { useHistoryPages } from '@/hooks/useHistoryPages'
import { attacksApi } from '@/services/api'
import type { AttackSummary, TargetInstance } from '@/types'

import { useAttackHistoryStyles } from './AttackHistory.styles'
import AttackTable from './AttackTable'
import type { HistoryFilters } from './historyFilters'
import HistoryPagination from './HistoryPagination'

type ListParams = NonNullable<Parameters<typeof attacksApi.listAttacks>[0]>

function buildListParams(filters: HistoryFilters, limit: number, pageCursor: string | undefined): ListParams {
  const labelParams = [...filters.otherLabels]

  const params: ListParams = { limit }
  if (pageCursor) params.cursor = pageCursor
  if (filters.outcome) params.outcome = filters.outcome
  if (filters.operator.length > 0) params.operator = filters.operator
  if (filters.operationId.length > 0) params.operation_id = filters.operationId
  params.include_scenario_attacks = filters.includeScenarioAttacks
  if (labelParams.length > 0) params.label = labelParams
  return params
}

function formatDate(dateStr: string): string {
  const date = new Date(dateStr)
  return date.toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

interface AttackHistoryListProps {
  readonly filters: HistoryFilters
  readonly targets?: TargetInstance[] | undefined
  readonly targetsError?: string | null | undefined
  readonly onOpenAttack: (attackResultId: string) => void
  /** Shown when no attack matches the filters. */
  readonly emptyState: ReactNode
  /** Turn off where every attack belongs to the same operation. */
  readonly showOperation?: boolean
  /** Router state for the scan links, so a scan's page can link back here. */
  readonly scanLinkState?: ScenarioRunNavigationState | undefined
  /** Show every attack at once instead of pages. */
  readonly showAll?: boolean
  /** Called when the list refreshes itself, so its owner can refresh what surrounds it. */
  readonly onAutoRefresh?: () => void
}

/**
 * The attacks that match `filters`, one page at a time or all at once, kept up to date while visible.
 *
 * With `showAll`, pass stable props, so the table only draws its rows again when they change.
 */
export default function AttackHistoryList({
  filters, targets = [], targetsError, onOpenAttack, emptyState, showOperation = true, scanLinkState, showAll = false,
  onAutoRefresh,
}: AttackHistoryListProps) {
  const styles = useAttackHistoryStyles()
  const history = useHistoryPages<AttackSummary>({
    filterKey: JSON.stringify([
      filters.outcome, filters.includeScenarioAttacks, filters.operator, filters.operationId, filters.otherLabels,
    ]),
    readPage: (limit: number, cursor: string | undefined) => attacksApi.listAttacks(buildListParams(filters, limit, cursor)),
    getKey: (attack: AttackSummary) => attack.attack_result_id,
    showAll,
    // The server lists attacks by their last update.
    changesFirst: true,
    onAutoRefresh,
  })
  const attacks = history.rows

  return (
    <>
      {targetsError && <MessageBar intent="error"><MessageBarBody>Target registry: {targetsError}</MessageBarBody></MessageBar>}
      {history.error && (
        <MessageBar intent="error"><MessageBarBody>
          {history.incomplete && `Could not load every attack. Showing the newest ${attacks.length}: `}{history.error}
        </MessageBarBody></MessageBar>
      )}
      <div className={styles.content} data-testid="attack-history-scroll-region">
        {history.loading ? (
          <div className={styles.emptyState}>
            <Spinner size="medium" label="Loading attacks..." />
          </div>
        ) : history.error && attacks.length === 0 ? null
        : attacks.length === 0 ? (
          <div className={styles.emptyState} data-testid="empty-state">{emptyState}</div>
        ) : (
          <AttackTable attacks={attacks} targets={targets} onOpenAttack={onOpenAttack} formatDate={formatDate}
            showOperation={showOperation} scanLinkState={scanLinkState} />
        )}
      </div>

      {history.incomplete && !history.error && (
        <Spinner size="tiny" label={`Loading more than ${attacks.length} attacks…`} />
      )}
      {!showAll && !history.loading && attacks.length > 0 && (
        <HistoryPagination page={history.page} isLastPage={history.isLastPage}
          onPrevPage={history.showFirstPage} onNextPage={history.showNextPage} />
      )}
    </>
  )
}
