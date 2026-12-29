import { useEffect, useState, type MouseEvent } from 'react'

import {
  Badge,
  Button,
  mergeClasses,
  Table,
  TableBody,
  TableCell,
  TableHeader,
  TableHeaderCell,
  TableRow,
  Text,
  Tooltip,
} from '@fluentui/react-components'
import { PlayRegular } from '@fluentui/react-icons'

import type { ScenarioQueueSnapshot, ScenarioRunListItem, ScorerInstance } from '@/types'
import { scenarioRunRoutePath } from '@/utils/routeParams'
import { isTerminalRunState } from '@/utils/scenarioRunProgress'

import { useScenarioHistoryStyles } from './ScenarioHistory.styles'
import { formatState } from './scenarioHistoryFilters'

interface ScenarioHistoryTableProps {
  readonly runs: ScenarioRunListItem[]
  readonly queueSnapshot: ScenarioQueueSnapshot | null
  readonly onOpenRun: (scenarioResultId: string) => void
  readonly onResume: (scenarioResultId: string) => void
  readonly resumingRunId: string | null
  readonly scorers: ScorerInstance[] | undefined
  readonly scorersLoading: boolean
  readonly scorersError: string | null
  /** Turn off where every run belongs to the same operation. */
  readonly showOperation: boolean
}

export default function ScenarioHistoryTable({
  runs, queueSnapshot, onOpenRun, onResume, resumingRunId, scorers, scorersLoading, scorersError, showOperation,
}: ScenarioHistoryTableProps) {
  const styles = useScenarioHistoryStyles()
  return (
    <Table className={styles.table} aria-label="Scanner history" data-testid="scenario-history-table">
      <TableHeader>
        <TableRow>
          <TableHeaderCell>Scenario</TableHeaderCell>
          <TableHeaderCell>State</TableHeaderCell>
          <TableHeaderCell>Operator</TableHeaderCell>
          {showOperation && <TableHeaderCell>Operation</TableHeaderCell>}
          <TableHeaderCell>Target</TableHeaderCell>
          <TableHeaderCell>Scorer</TableHeaderCell>
          <TableHeaderCell>Timing</TableHeaderCell>
          <TableHeaderCell>Attack Success</TableHeaderCell>
          <TableHeaderCell>Errors / retries</TableHeaderCell>
          <TableHeaderCell>Labels</TableHeaderCell>
          <TableHeaderCell>Actions</TableHeaderCell>
        </TableRow>
      </TableHeader>
      <TableBody>
        {runs.map((run) => {
          const attackProgress = formatAttackProgress(run, queueSnapshot)
          return (
            <TableRow
              key={run.scenario_result_id}
              className={styles.clickableRow}
              data-testid={`scenario-history-row-${run.scenario_result_id}`}
              onClick={() => onOpenRun(run.scenario_result_id)}
            >
            <TableCell>
              <a
                href={scenarioRunRoutePath(run.scenario_result_id)}
                className={styles.rowLink}
                aria-label={`Open ${run.scenario_registry_name ?? run.scenario_name} scenario run`}
                onClick={(event) => {
                  if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
                    event.stopPropagation()
                    return
                  }
                  event.preventDefault()
                  event.stopPropagation()
                  onOpenRun(run.scenario_result_id)
                }}
              >
                <span className={styles.identity}>
                  <Text weight="semibold">{run.scenario_registry_name ?? run.scenario_name}</Text>
                  <Text size={200} className={styles.secondary}>
                    {run.scenario_registry_name && run.scenario_registry_name !== run.scenario_name
                      ? `${run.scenario_name} · v${run.scenario_version}`
                      : `v${run.scenario_version}`}
                  </Text>
                </span>
              </a>
            </TableCell>
            <TableCell>
              <div className={styles.stackedCell}>
                <Badge appearance="outline">{formatHistoryState(run, queueSnapshot)}</Badge>
                {attackProgress && (
                  <Text size={200} className={styles.secondary}>{attackProgress}</Text>
                )}
              </div>
            </TableCell>
            <TableCell>{run.labels.operator ?? 'Unavailable'}</TableCell>
            {showOperation && <TableCell>{run.operation_name ?? 'Unavailable'}</TableCell>}
            <TableCell>
              {run.target ? (
                <Tooltip content={run.target.endpoint ?? run.target.target_type} relationship="label">
                  <div className={styles.target}>
                    <Text>{run.target.model_name ?? run.target.target_type}</Text>
                    <Text size={200} className={mergeClasses(styles.secondary, styles.truncate)}>
                      {run.target.target_type}
                    </Text>
                  </div>
                </Tooltip>
              ) : 'Unavailable'}
            </TableCell>
            <TableCell data-testid={`scenario-history-scorer-${run.scenario_result_id}`}>
              <ScorerCell run={run} scorers={scorers} scorersLoading={scorersLoading} scorersError={scorersError} />
            </TableCell>
            <TableCell>
              <div className={mergeClasses(styles.stackedCell, styles.nowrap)}>
                <Text>{formatTimestamp(run.created_at)}</Text>
                <Text size={200} className={styles.secondary}><Runtime run={run} /></Text>
              </div>
            </TableCell>
            <TableCell className={styles.nowrap}>
              {formatSuccess(run)}
            </TableCell>
            <TableCell className={styles.nowrap}>{run.error_attacks} / {run.total_retries}</TableCell>
            <TableCell>
              <div className={styles.badges}>
                {Object.entries(run.labels)
                  .filter(([key]) => key !== 'operator' && key !== 'operation')
                  .map(([key, value]) => (
                    <Badge key={key} appearance="tint" size="small">{key}: {value}</Badge>
                  ))}
              </div>
            </TableCell>
            <TableCell>
              {/* A run that stopped before its datasets were ready has no plan to resume from. */}
              {run.status === 'FAILED' && !run.dataset_preparation_pending && (
                <Button
                  className={styles.touchTarget}
                  icon={<PlayRegular />}
                  disabled={resumingRunId !== null}
                  aria-label={`Resume ${run.scenario_registry_name ?? run.scenario_name} run ${run.scenario_result_id}`}
                  onClick={(event: MouseEvent<HTMLButtonElement>) => {
                    event.stopPropagation()
                    onResume(run.scenario_result_id)
                  }}
                  data-testid={`scenario-history-resume-${run.scenario_result_id}`}
                >
                  {resumingRunId === run.scenario_result_id ? 'Resuming...' : 'Resume'}
                </Button>
              )}
            </TableCell>
            </TableRow>
          )
        })}
      </TableBody>
    </Table>
  )
}

/** How long a run took, or has taken so far. Only an active run keeps time, so the rest of the table stays still. */
function Runtime({ run }: { readonly run: ScenarioRunListItem }) {
  const active = !isTerminalRunState(run.status)
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    const interval = window.setInterval(() => { setNow(Date.now()) }, 1_000)
    return () => { window.clearInterval(interval) }
  }, [active])
  return <>{formatRuntime(run, now)}</>
}

interface ScorerCellProps {
  readonly run: ScenarioRunListItem
  readonly scorers: ScorerInstance[] | undefined
  readonly scorersLoading: boolean
  readonly scorersError: string | null
}

/**
 * Name a run's scorer by the registration whose identity hash matches the
 * recorded one. Registrations sharing a class are told apart by hash, never by
 * class name, and a vanished registration falls back to the recorded identity.
 * Only a completed lookup can say a registration is gone; a loading or failed
 * one keeps the recorded identity without that claim.
 */
function ScorerCell({ run, scorers, scorersLoading, scorersError }: ScorerCellProps) {
  const styles = useScenarioHistoryStyles()
  if (run.scorer_error) {
    return (
      <Tooltip content={run.scorer_error} relationship="description">
        <Text>Invalid scorer record</Text>
      </Tooltip>
    )
  }
  const scorer = run.scorer
  if (!scorer) return <>Unavailable</>
  const names = [...new Set((scorers ?? [])
    .filter((candidate) => candidate.identifier.hash === scorer.identifier_hash)
    .map((candidate) => candidate.scorer_registry_name))]
  const registrationKnown = scorers !== undefined && !scorersLoading && !scorersError
  const shortHash = scorer.identifier_hash.slice(0, 12)
  const primary = names.length > 0 ? names.join(', ') : scorer.display_type
  const secondary = names.length > 0
    ? scorer.display_type
    : registrationKnown ? `Not registered · ${shortHash}` : shortHash
  return (
    <Tooltip content={`${scorer.display_type} · ${scorer.identifier_hash}`} relationship="description">
      <div className={styles.scorer}>
        <Text className={styles.truncate}>{primary}</Text>
        <Text size={200} className={mergeClasses(styles.secondary, styles.truncate)}>{secondary}</Text>
      </div>
    </Tooltip>
  )
}

function formatHistoryState(run: ScenarioRunListItem, queueSnapshot: ScenarioQueueSnapshot | null): string {
  if (isTerminalRunState(run.status)) {
    return formatState(run.status)
  }
  if (isRunInProgress(run, queueSnapshot)) {
    return run.dataset_preparation_pending ? 'Preparing datasets' : 'In progress'
  }
  const position = queueSnapshot?.queued.find(
    (entry) => entry.scenario_result_id === run.scenario_result_id,
  )?.position
  if (typeof position === 'number' && Number.isInteger(position) && position > 0) {
    return `Queued ${formatOrdinal(position)}`
  }
  return formatState(run.status)
}

function formatOrdinal(value: number): string {
  const lastTwoDigits = value % 100
  if (lastTwoDigits >= 11 && lastTwoDigits <= 13) {
    return `${value}th`
  }
  const suffix = value % 10 === 1 ? 'st' : value % 10 === 2 ? 'nd' : value % 10 === 3 ? 'rd' : 'th'
  return `${value}${suffix}`
}

function formatTimestamp(value: string): string {
  return new Date(value).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

function formatRuntime(run: ScenarioRunListItem, now: number): string {
  if (!run.started_at) {
    return run.status === 'CREATED' || run.status === 'QUEUED'
      ? 'Not started'
      : 'Execution time unavailable'
  }
  const start = Date.parse(run.started_at)
  const terminal = isTerminalRunState(run.status)
  const end = terminal
    ? Date.parse(run.completed_at ?? run.updated_at)
    : now
  if (!Number.isFinite(start) || !Number.isFinite(end)) {
    return 'Execution time unavailable'
  }
  const seconds = Math.max(0, Math.floor((end - start) / 1000))
  const duration = seconds < 60
    ? `${seconds}s`
    : seconds < 3600
      ? `${Math.floor(seconds / 60)}m`
      : `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`
  return duration
}

function isRunInProgress(run: ScenarioRunListItem, queueSnapshot: ScenarioQueueSnapshot | null): boolean {
  return run.status === 'IN_PROGRESS'
    || queueSnapshot?.active?.scenario_result_id === run.scenario_result_id
}

function formatAttackProgress(
  run: ScenarioRunListItem,
  queueSnapshot: ScenarioQueueSnapshot | null,
): string | null {
  if (run.dataset_preparation_pending) {
    // The attack plan exists only after dataset preparation finishes.
    return isTerminalRunState(run.status) ? 'Stopped before execution' : null
  }
  if (isTerminalRunState(run.status)) {
    return run.planned_total_available
      && run.total_attacks !== null
      && run.completed_attacks !== run.total_attacks
      ? `${run.completed_attacks}/${run.total_attacks} attacks complete`
      : null
  }
  const inProgress = isRunInProgress(run, queueSnapshot)
  if (!run.planned_total_available || run.total_attacks === null) {
    return inProgress
      ? `${run.completed_attacks} complete / total unknown`
      : 'Attack total unknown'
  }
  if (inProgress) {
    return `${run.completed_attacks}/${run.total_attacks} attacks complete`
  }
  const attackLabel = run.total_attacks === 1 ? 'attack' : 'attacks'
  return `${run.total_attacks} ${attackLabel} planned`
}

function formatSuccess(run: ScenarioRunListItem): string {
  const successful = run.successful_attacks
  if (!run.planned_total_available) {
    return `${successful}/${run.completed_attacks} known results`
  }
  if (run.completed_attacks === 0) {
    return '0/0'
  }
  return `${successful}/${run.completed_attacks} (${run.objective_achieved_rate}%)`
}
