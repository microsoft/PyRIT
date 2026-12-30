import { useId } from 'react'

import { Text } from '@fluentui/react-components'
import { Link } from 'react-router'

import { formatAttackOutcome } from '@/components/AttackResults/attackAttemptFormatting'
import BreakdownChart from '@/components/BreakdownChart'
import { DEFAULT_SCENARIO_HISTORY_FILTERS, scenarioHistoryFiltersToSearchParams } from '@/components/History/scenarioHistoryFilters'
import { BADGE_FILL } from '@/styles/badgeFill'
import { OUTCOME_PALETTE } from '@/styles/outcomePalette'
import type { AttackOutcome, FindingFields, OperationDetail, OperationScenario } from '@/types'
import { ANALYTICS_OUTCOMES } from '@/utils/attackAnalytics'
import { severityCountBadges, type SeverityCountBadge } from '@/utils/findingFields'

import { useOperationsStyles } from './Operations.styles'

interface OperationOverviewProps {
  readonly operation: OperationDetail
  /** The active finding fields, which name and color the severities, or null until they have loaded. */
  readonly fields: FindingFields | null
  readonly fieldsFailed: boolean
}

/**
 * The operation's findings by severity, its attacks by outcome, and which scenarios it covers. Attacks include
 * those that scenario runs made.
 */
export default function OperationOverview({ operation, fields, fieldsFailed }: OperationOverviewProps) {
  const styles = useOperationsStyles()
  const { usage } = operation
  return (
    <div className={styles.overview}>
      <BreakdownChart title="Findings" total={usage.findings}
        emptyText={usage.findings === 0 ? 'None yet' : fieldsFailed ? 'Severities unavailable' : 'Loading severities…'}
        parts={fields === null ? [] : severityCountBadges(fields, operation.finding_counts).map(
          (badge: SeverityCountBadge) => ({
            // The Other badge's key can match an option key, so option badges and it use separate key spaces.
            key: badge.tooltip === null ? `option-${badge.key}` : 'unmatched',
            label: badge.tooltip === null ? badge.label : `${badge.label} (${badge.tooltip})`,
            count: badge.count,
            color: BADGE_FILL[badge.color],
          }),
        )} />
      <BreakdownChart title="Attacks" total={usage.attacks} emptyText="None yet"
        parts={ANALYTICS_OUTCOMES.map((outcome: AttackOutcome) => ({
          key: outcome,
          label: formatAttackOutcome(outcome),
          count: operation.attack_outcome_counts[outcome] ?? 0,
          color: OUTCOME_PALETTE[outcome].color,
        }))} />
      <ScenariosRun operationId={operation.id} scenarios={operation.scenarios} />
    </div>
  )
}

interface ScenariosRunProps {
  readonly operationId: string
  readonly scenarios: readonly OperationScenario[]
}

/** Each scenario once, linked to its runs in this operation. */
function ScenariosRun({ operationId, scenarios }: ScenariosRunProps) {
  const styles = useOperationsStyles()
  const titleId = useId()
  return (
    <div role="group" aria-labelledby={titleId} className={styles.scenarios}>
      <Text id={titleId} size={400} weight="semibold">Scenarios run</Text>
      {scenarios.length === 0 ? <Text className={styles.muted}>None yet</Text> : (
        <ul className={styles.scenarioList}>
          {scenarios.map((scenario: OperationScenario) => (
            <li key={scenario.name} className={styles.scenario}>
              <Link className={styles.scenarioLink} to={`/scanner/history?${scenarioHistoryFiltersToSearchParams({
                ...DEFAULT_SCENARIO_HISTORY_FILTERS, scenarioNames: [scenario.name], operationId: [operationId],
              })}`}>{scenario.registry_names.join(', ') || scenario.name}</Link>
              <Text size={200} className={styles.muted}>{formatRuns(scenario)}</Text>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function formatRuns({ runs, completed_runs: completed }: OperationScenario): string {
  if (completed < runs) return `${completed} of ${runs} completed`
  return runs === 1 ? '1 run' : `${runs} runs`
}
