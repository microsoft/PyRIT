import { useId, useMemo, useRef, useState, type CSSProperties } from 'react'

import {
  Button,
  Link as FluentLink,
  MessageBar,
  MessageBarActions,
  MessageBarBody,
  Table,
  TableBody,
  TableCell,
  TableHeader,
  TableHeaderCell,
  TableRow,
  Text,
  mergeClasses,
} from '@fluentui/react-components'
import { ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'
import { Link, useLocation } from 'react-router'

import {
  formatDecidedSuccess,
  formatDuration,
  formatRetries,
  formatTimestamp,
  objectivePreview,
} from '@/components/AttackResults/attackAttemptFormatting'
import OutcomeBadge from '@/components/OutcomeBadge'
import { useOverflowing } from '@/hooks/useOverflowing'
import type { HierarchyChildrenState, UseScenarioResultHierarchyResult } from '@/hooks/useScenarioResultHierarchy'
import type { ScenarioHierarchyNode, ScenarioObjectiveSummary, ScenarioObjectiveTrial, ScenarioProgressResult } from '@/types'
import { analyticsSuccessCountsLabel } from '@/utils/attackAnalytics'
import { attackConversationRoutePath } from '@/utils/routeParams'
import { scoreSummaryFromProgressScore } from '@/utils/scoreSummary'

import { useAttackExecutionTableStyles } from './AttackExecutionTable.styles'
import { childSlots, hasChildReferences } from './scenarioHierarchy'

type AttackExecution = ScenarioProgressResult | ScenarioHierarchyNode

/**
 * How a table shows its Errors column: each row's latest error message under its count, the counts
 * alone for a view that must stay short, or no column at all.
 */
type ErrorsColumn = 'messages' | 'counts' | 'none'

interface AttackExecutionTableProps {
  readonly scenarioResultId: string
  readonly label: string
  /** Loaded progress results, newest first. */
  readonly attempts: ScenarioProgressResult[]
  readonly roots: ScenarioHierarchyNode[]
  readonly hierarchy: UseScenarioResultHierarchyResult
  readonly seedObjectives: ReadonlyMap<string, string>
  readonly onOpenDetails: (result: AttackExecution, trigger: HTMLElement) => void
  /** Technique shorthand per atomic group, shown under each objective instead of the attack class. */
  readonly techniqueNames?: ReadonlyMap<string, string>
  /** Library-computed objectives, one row each, ahead of any loaded result they don't cover. */
  readonly objectives?: readonly ScenarioObjectiveSummary[]
  /** Shows each objective's trial success rate, for runs that repeat objectives. */
  readonly showTrialSuccess?: boolean
  /** Opens every objective that has several trials. */
  readonly initiallyExpanded?: boolean
  readonly errorsColumn?: ErrorsColumn
  readonly showTimestamp?: boolean
  readonly showConversationLink?: boolean
  readonly booleanOutcome?: boolean
}

/** How every row in one table renders, shared by objective, trial, result, and child rows. */
interface RowOptions {
  readonly scenarioResultId: string
  readonly hierarchy: UseScenarioResultHierarchyResult
  readonly onOpenDetails: AttackExecutionTableProps['onOpenDetails']
  readonly techniqueNames?: ReadonlyMap<string, string> | undefined
  readonly showTrialSuccess: boolean
  readonly errorsColumn: ErrorsColumn
  /** Whether the Errors column exists at all, which errorsColumn then fills with counts or messages. */
  readonly showErrors: boolean
  readonly showTimestamp: boolean
  readonly showConversationLink: boolean
  readonly booleanOutcome: boolean
  readonly columnCount: number
  readonly isExpanded: (key: string, initially: boolean) => boolean
  readonly toggleRow: (key: string) => void
}

/** Rows one list renders, so runs with many objectives or executions stay responsive. */
const MAX_VISIBLE_ROWS = 100

/**
 * Attack executions as compact rows that open their details. With objectives, each objective is a
 * row; it expands to its trials, each shown as its latest execution, and a compound result to its saved children.
 */
export default function AttackExecutionTable({
  scenarioResultId,
  label,
  attempts,
  roots,
  hierarchy,
  seedObjectives,
  onOpenDetails,
  techniqueNames,
  objectives = [],
  showTrialSuccess = false,
  initiallyExpanded = false,
  errorsColumn = 'messages',
  showTimestamp = true,
  showConversationLink = false,
  booleanOutcome = false,
}: AttackExecutionTableProps) {
  const styles = useAttackExecutionTableStyles()
  const [toggledRows, setToggledRows] = useState<ReadonlySet<string>>(new Set())
  const showErrors = errorsColumn !== 'none'
  const options: RowOptions = {
    scenarioResultId, hierarchy, onOpenDetails, techniqueNames, errorsColumn, showErrors, showTimestamp,
    showConversationLink, booleanOutcome,
    showTrialSuccess: showTrialSuccess && objectives.length > 0,
    columnCount: 4 + Number(showTrialSuccess && objectives.length > 0) + Number(showErrors) + Number(showTimestamp)
      + Number(showConversationLink),
    isExpanded: (key, initially) => toggledRows.has(key) !== initially,
    toggleRow: (key) => {
      setToggledRows((current) => {
        const next = new Set(current)
        if (!next.delete(key)) next.add(key)
        return next
      })
    },
  }
  const savedRelationships = hierarchy.roots.status === 'ready'
  const loaded = loadedExecutions(savedRelationships ? roots : [], attempts)
  const covered = new Set(objectives.flatMap((objective) =>
    objective.trials.map((trial) => unitKey(trial.atomic_group_id, objective.seed_group_id))))
  // A trial row stands for its whole unit: earlier executions and compound steps count in its errors, and
  // only its latest result shows. Results of units no objective covers, such as runs without a plan, stay as rows.
  const uncovered = (savedRelationships ? roots : attempts).filter((result) =>
    !covered.has(unitKey(result.atomic_group_id, result.seed_group_id)))
  const results: readonly AttackExecution[] = savedRelationships ? uncovered : uncovered.slice(0, MAX_VISIBLE_ROWS)
  // Every objective stays reachable from Datasets & objectives and its dialog.
  const visibleObjectives = objectives.slice(0, MAX_VISIBLE_ROWS)

  if (objectives.length === 0 && results.length === 0) {
    return (
      <Text>
        {savedRelationships
          ? 'No top-level results are loaded for this group. Expand a parent or load more results.'
          : 'No execution details are available for this display group.'}
      </Text>
    )
  }

  return (
    <div className={styles.tableScroll}>
      {objectives.length > visibleObjectives.length && (
        <Text block size={200} className={mergeClasses(styles.hint, styles.note)}>
          Showing the first {visibleObjectives.length} of {objectives.length} objectives in this group. Datasets &amp;
          objectives lists them all.
        </Text>
      )}
      {!savedRelationships && uncovered.length > results.length && (
        <Text block size={200} className={mergeClasses(styles.hint, styles.note)}>
          Showing the latest {results.length} of {uncovered.length} executions in this group.
        </Text>
      )}
      <Table size="small" className={styles.table} aria-label={label}>
        <TableHeader className={styles.semanticHeader}>
          <TableRow>
            <TableHeaderCell scope="col">Objective</TableHeaderCell>
            <TableHeaderCell scope="col">Outcome</TableHeaderCell>
            {options.showTrialSuccess && <TableHeaderCell scope="col">Trial ASR</TableHeaderCell>}
            <TableHeaderCell scope="col">Duration</TableHeaderCell>
            {showErrors && <TableHeaderCell scope="col">Errors</TableHeaderCell>}
            <TableHeaderCell scope="col">Retries</TableHeaderCell>
            {showTimestamp && <TableHeaderCell scope="col">Timestamp</TableHeaderCell>}
            {showConversationLink && <TableHeaderCell scope="col">Conversation</TableHeaderCell>}
          </TableRow>
        </TableHeader>
        <TableBody>
          {visibleObjectives.map((objective) => (
            <ObjectiveRows
              key={objectiveKey(objective)}
              summary={objective}
              objective={seedObjectives.get(objective.seed_group_id) ?? ''}
              loaded={loaded}
              initiallyExpanded={initiallyExpanded}
              options={options}
            />
          ))}
          {results.map((result) => {
            const key = `${result.atomic_group_id}:${result.attack_result_id}`
            return (
              <ResultRows
                key={key}
                nodeKey={key}
                result={result}
                objective={'objective' in result
                  ? result.objective
                  : seedObjectives.get(result.seed_group_id) ?? ''}
                position={null}
                depth={0}
                ancestors={NO_ANCESTORS}
                options={options}
              />
            )
          })}
        </TableBody>
      </Table>
    </div>
  )
}

interface ObjectiveRowsProps {
  readonly summary: ScenarioObjectiveSummary
  readonly objective: string
  /** Loaded results by ID, where each trial finds the latest result the library selected. */
  readonly loaded: ReadonlyMap<string, AttackExecution>
  readonly initiallyExpanded: boolean
  readonly options: RowOptions
}

/** One objective: its single trial directly, or its verdict expanding to every planned trial. */
function ObjectiveRows({ summary, objective, loaded, initiallyExpanded, options }: ObjectiveRowsProps) {
  const styles = useAttackExecutionTableStyles()
  const trialProps = { summary, objective, loaded, options }
  const [onlyTrial] = summary.trials
  if (summary.trials.length === 1 && onlyTrial !== undefined) {
    return <TrialRows {...trialProps} trial={onlyTrial} trialLabel={null} depth={0} />
  }

  const key = objectiveKey(summary)
  const expanded = options.isExpanded(key, initiallyExpanded)
  const preview = objectivePreview(objective || null, summary.seed_group_id)
  const label = `${summary.technique_name}: ${preview}`
  return (
    <>
      <TableRow>
        <TableCell>
          <div className={styles.resultCell}>
            <ExpandButton expanded={expanded} label={`trials for ${label}`} onToggle={() => options.toggleRow(key)} />
            <div className={styles.identity}>
              <Text weight="semibold" title={objective}>{preview}</Text>
              <Text size={200} className={styles.hint}>{summary.technique_name}</Text>
            </div>
          </div>
        </TableCell>
        <TableCell aria-label="Objective verdict">
          {summary.outcome === null ? <Text>Pending</Text> : (
            <OutcomeBadge
              className={styles.nowrap}
              appearance="tint"
              outcome={summary.outcome}
              labelStyle={options.booleanOutcome ? 'success' : 'outcome'}
            />
          )}
        </TableCell>
        {options.showTrialSuccess && (
          <TableCell>
            <div className={styles.identity} role="group" aria-label="Trial ASR">
              <Text size={200} className={mergeClasses(styles.hint, styles.nowrap)}>Trial ASR</Text>
              <Text weight="semibold" className={styles.nowrap} title={analyticsSuccessCountsLabel(summary.outcomes)}>
                {formatDecidedSuccess(summary.outcomes)}
              </Text>
            </div>
          </TableCell>
        )}
        <TableCell aria-label="Duration" />
        {/* The count alone: a trial can error without a retry or a verdict of its own, and each trial names its error. */}
        {options.showErrors && <ErrorsCell count={summary.errors} message={null} label={label} />}
        <TableCell aria-label="Retries" className={styles.nowrap}>
          <Text className={styles.nowrap}>{formatRetries(summary.retries)}</Text>
        </TableCell>
        {options.showTimestamp && <TableCell aria-label="Timestamp" />}
        {options.showConversationLink && <TableCell />}
      </TableRow>
      {expanded && summary.trials.map((trial, index) => (
        <TrialRows key={trial.atomic_group_id} {...trialProps} trial={trial} trialLabel={`Trial ${index + 1}`} depth={1} />
      ))}
    </>
  )
}

interface TrialRowsProps {
  readonly summary: ScenarioObjectiveSummary
  readonly trial: ScenarioObjectiveTrial
  /** "Trial 2" when the objective has several trials; null shows the objective itself. */
  readonly trialLabel: string | null
  readonly objective: string
  readonly loaded: ReadonlyMap<string, AttackExecution>
  readonly depth: number
  readonly options: RowOptions
}

/** What one trial's rows show: the objective they belong to and how the trial's row reads. */
interface TrialIdentity extends RowDisplay {
  readonly objective: string
}

interface TrialIdentityInput {
  readonly summary: ScenarioObjectiveSummary
  readonly trialId: string
  readonly latest: AttackExecution | undefined
  readonly seedObjective: string
  readonly techniqueNames: ReadonlyMap<string, string> | undefined
}

/** A lone trial reads as its saved result did before trials existed, objective and attack name included. */
function loneTrialIdentity({ summary, trialId, latest, seedObjective, techniqueNames }: TrialIdentityInput): TrialIdentity {
  const objective = latest && 'objective' in latest && latest.objective ? latest.objective : seedObjective
  const preview = objectivePreview(objective || null, summary.seed_group_id)
  const hint = techniqueNames?.get(trialId) ?? latest?.atomic_attack_name ?? summary.technique_name
  return {
    objective,
    title: preview,
    tooltip: objective,
    hint,
    label: latest ? resultLabel(latest, preview, null) : `${hint}: ${preview}`,
  }
}

/** A numbered trial sits under its objective's row, which already names the objective and technique. */
function numberedTrialIdentity(trialLabel: string, { summary, trialId, latest, seedObjective, techniqueNames }: TrialIdentityInput): TrialIdentity {
  return {
    objective: seedObjective,
    title: trialLabel,
    tooltip: latest?.atomic_attack_name ?? techniqueNames?.get(trialId) ?? summary.technique_name,
    hint: null,
    label: `${trialLabel}: ${objectivePreview(seedObjective || null, summary.seed_group_id)}`,
  }
}

/** A planned trial as its latest execution, which the library selected, with the trial's retry and error totals. */
function TrialRows({ summary, trial, trialLabel, objective: seedObjective, loaded, depth, options }: TrialRowsProps) {
  const styles = useAttackExecutionTableStyles()
  const latestId = trial.latest_result_id
  const latest = latestId === null ? undefined : loaded.get(latestId)
  const input = { summary, trialId: trial.atomic_group_id, latest, seedObjective, techniqueNames: options.techniqueNames }
  const { objective, ...display } = trialLabel ? numberedTrialIdentity(trialLabel, input) : loneTrialIdentity(input)
  const errors = { count: trial.errors, message: options.errorsColumn === 'messages' ? trial.latest_error_message : null }

  if (latest) {
    return (
      <ResultRows
        nodeKey={`${latest.atomic_group_id}:${latest.attack_result_id}`}
        result={latest}
        objective={objective}
        position={null}
        depth={depth}
        ancestors={NO_ANCESTORS}
        options={options}
        display={display}
        retries={trial.retries}
        errors={errors}
      />
    )
  }
  return (
    <TableRow>
      <TableCell>
        <div className={styles.resultCell} style={indent(depth)}>
          <span className={styles.expandSlot} />
          <div className={styles.identity}>
            <Text weight="semibold" title={display.tooltip}>{display.title}</Text>
            {display.hint && <Text size={200} className={styles.hint}>{display.hint}</Text>}
          </div>
        </div>
      </TableCell>
      <TableCell aria-label="Attack outcome">
        {latestId === null ? <Text>Pending</Text> : <Text className={styles.hint}>Latest result not loaded.</Text>}
      </TableCell>
      {options.showTrialSuccess && <TableCell />}
      <TableCell aria-label="Duration" />
      {options.showErrors && <ErrorsCell count={errors.count} message={errors.message} label={display.label} />}
      <TableCell aria-label="Retries" className={styles.nowrap}>
        {(latestId !== null || trial.retries > 0) && <Text className={styles.nowrap}>{formatRetries(trial.retries)}</Text>}
      </TableCell>
      {options.showTimestamp && <TableCell aria-label="Timestamp" />}
      {options.showConversationLink && <TableCell />}
    </TableRow>
  )
}

/** What a row shows in place of its result's objective and attack name. */
interface RowDisplay {
  readonly title: string
  readonly tooltip: string
  /** A second line under the title; null when the rows around it already say it. */
  readonly hint: string | null
  /** The row's accessible name, which every action on the row is described by. */
  readonly label: string
}

/** A trial's errored executions as the library counts them, with the most recent one's message. */
interface TrialErrors {
  readonly count: number
  readonly message: string | null
}

interface ResultRowsProps {
  readonly nodeKey: string
  readonly result: AttackExecution
  readonly objective: string
  readonly position: number | null
  readonly depth: number
  readonly ancestors: ReadonlySet<string>
  readonly options: RowOptions
  readonly display?: RowDisplay
  /** The trial's retry total, shown instead of this execution's own retries. */
  readonly retries?: number | undefined
  /** The trial's errored executions, shown instead of this execution's own error. */
  readonly errors?: TrialErrors | undefined
}

function ResultRows({
  nodeKey, result, objective, position, depth, ancestors, options, display, retries, errors,
}: ResultRowsProps) {
  const styles = useAttackExecutionTableStyles()
  const location = useLocation()
  const { hierarchy, onOpenDetails } = options
  const node = 'objective' in result ? result : null
  const hasChildren = node !== null && hasChildReferences(node)
  const isExpanded = hierarchy.expanded.has(nodeKey)
  const preview = objectivePreview(objective || null, result.seed_group_id)
  const shown = display ?? {
    title: preview,
    tooltip: objective,
    hint: options.techniqueNames?.get(result.atomic_group_id) ?? result.atomic_attack_name,
    label: resultLabel(result, preview, position),
  }
  const label = shown.label
  const conversationPath = result.conversation_id && !result.has_decomposition
    ? attackConversationRoutePath(result.attack_result_id, result.conversation_id, options.scenarioResultId)
    : null
  const error = result.outcome === 'error' ? result.error_message ?? result.error_type ?? 'Error' : null

  return (
    <>
      <TableRow
        className={styles.resultRow}
        tabIndex={0}
        aria-label={`View attack details for ${label}`}
        onClick={(event) => {
          if (!(event.target instanceof Node) || !event.currentTarget.contains(event.target)) return
          if (event.target instanceof Element && event.target.closest('a, button')) return
          if (endsSelectionInside(event.currentTarget)) return
          onOpenDetails(result, event.currentTarget)
        }}
        onKeyDown={(event) => {
          if (event.target !== event.currentTarget) return
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault()
            onOpenDetails(result, event.currentTarget)
          }
        }}
      >
        <TableCell>
          <div className={styles.resultCell} style={indent(depth)}>
            {hasChildren ? (
              <ExpandButton expanded={isExpanded} label={`children of ${label}`} onToggle={() => hierarchy.toggleNode(nodeKey, node)} />
            ) : (
              <span className={styles.expandSlot} />
            )}
            {position !== null && <Text className={styles.position}>#{position + 1}</Text>}
            <div className={styles.identity}>
              <Text weight="semibold" title={shown.tooltip}>{shown.title}</Text>
              {shown.hint && <Text size={200} className={styles.hint}>{shown.hint}</Text>}
            </div>
          </div>
        </TableCell>
        <TableCell aria-label="Attack outcome">
          <OutcomeBadge
            className={styles.nowrap}
            appearance="tint"
            outcome={result.outcome}
            labelStyle={options.booleanOutcome ? 'success' : 'outcome'}
            score={result.score ? scoreSummaryFromProgressScore(result.score) : null}
            scoreFallback={error ?? 'No score was saved for this result.'}
            scoreButtonLabel={`View score for ${label}`}
          />
        </TableCell>
        {options.showTrialSuccess && <TableCell />}
        <TableCell aria-label="Duration" className={styles.nowrap}>{formatDuration(result.execution_time_ms)}</TableCell>
        {options.showErrors && (
          <ErrorsCell
            count={errors?.count ?? Number(error !== null)}
            message={options.errorsColumn === 'messages' ? errors?.message ?? error : null}
            label={label}
          />
        )}
        <TableCell aria-label="Retries" className={styles.nowrap}>
          <Text className={styles.nowrap}>{formatRetries(retries ?? result.total_retries)}</Text>
        </TableCell>
        {options.showTimestamp && (
          <TableCell aria-label="Timestamp" className={styles.nowrap}>{formatTimestamp(result.timestamp)}</TableCell>
        )}
        {options.showConversationLink && (
          <TableCell className={styles.actions}>
            {conversationPath && <Link to={conversationPath} state={location.state as unknown}>Conversation</Link>}
          </TableCell>
        )}
      </TableRow>
      {node && hasChildren && isExpanded && (
        <ChildRows
          parentKey={nodeKey}
          parent={node}
          depth={depth + 1}
          ancestors={new Set([...ancestors, node.attack_result_id])}
          state={hierarchy.children.get(nodeKey)}
          options={options}
        />
      )}
    </>
  )
}

interface ExpandButtonProps {
  readonly expanded: boolean
  /** What the button shows, such as "children of sequential: objective". */
  readonly label: string
  readonly onToggle: () => void
}

function ExpandButton({ expanded, label, onToggle }: ExpandButtonProps) {
  const styles = useAttackExecutionTableStyles()
  return (
    <Button
      appearance="subtle"
      size="small"
      className={styles.expandSlot}
      icon={expanded ? <ChevronDownRegular /> : <ChevronRightRegular />}
      aria-expanded={expanded}
      aria-label={`${expanded ? 'Collapse' : 'Expand'} ${label}`}
      onClick={onToggle}
    />
  )
}

interface ErrorsCellProps {
  readonly count: number
  /** The most recent error's message: one line under the count until it is shown in full. */
  readonly message: string | null
  /** The row's accessible name, which names what Show more expands. */
  readonly label: string
}

function ErrorsCell({ count, message, label }: ErrorsCellProps) {
  const styles = useAttackExecutionTableStyles()
  const messageId = useId()
  const [expanded, setExpanded] = useState(false)
  const messageRef = useRef<HTMLDivElement>(null)
  const clampRefs = useMemo(() => [messageRef], [])
  // A message that fits on its line gets no toggle.
  const overflowing = useOverflowing(clampRefs, !expanded, message ?? '')
  return (
    <TableCell aria-label="Errors">
      {count > 0 && <Text block className={styles.nowrap}>{count} {count === 1 ? 'error' : 'errors'}</Text>}
      {count > 0 && message && (
        <>
          <div id={messageId} ref={messageRef} className={mergeClasses(styles.errorMessage, !expanded && styles.errorClamp)}>
            <Text size={200} className={styles.hint}>{message}</Text>
          </div>
          {(overflowing || expanded) && (
            <FluentLink
              as="button"
              className={styles.toggle}
              aria-label={`${expanded ? 'Show less' : 'Show more'} of the error for ${label}`}
              aria-expanded={expanded}
              aria-controls={messageId}
              onClick={() => { setExpanded(!expanded) }}
            >
              {expanded ? 'Show less' : 'Show more'}
            </FluentLink>
          )}
        </>
      )}
    </TableCell>
  )
}

interface ChildRowsProps {
  readonly parentKey: string
  readonly parent: ScenarioHierarchyNode
  readonly depth: number
  readonly ancestors: ReadonlySet<string>
  readonly state: HierarchyChildrenState | undefined
  readonly options: RowOptions
}

function ChildRows({ parentKey, parent, depth, ancestors, state, options }: ChildRowsProps) {
  const styles = useAttackExecutionTableStyles()
  const { hierarchy, columnCount } = options
  const pages = state?.pages ?? []
  const slots = pages.flatMap(childSlots)
  return (
    <>
      {slots.map((slot) => {
        const cycle = slot.kind === 'child' && ancestors.has(slot.node.attack_result_id)
        if (slot.kind === 'child' && !cycle) {
          return (
            <ResultRows
              key={`${slot.position}:${slot.node.attack_result_id}`}
              nodeKey={`${parentKey}/${slot.position}:${slot.node.attack_result_id}`}
              result={slot.node}
              objective={slot.node.objective}
              position={slot.position}
              depth={depth}
              ancestors={ancestors}
              options={options}
            />
          )
        }
        const id = slot.kind === 'child' ? slot.node.attack_result_id : slot.attackResultId
        return (
          <TableRow key={`${slot.position}:${id}`}>
            <TableCell colSpan={columnCount}>
              <div className={styles.resultCell} style={indent(depth)}>
                <span className={styles.expandSlot} />
                <Text className={styles.position}>#{slot.position + 1}</Text>
                <Text className={styles.unresolved}>
                  Unresolved reference: {id}
                  {cycle && ' (it points back to a result above it)'}
                </Text>
              </div>
            </TableCell>
          </TableRow>
        )
      })}
      <TableRow>
        <TableCell colSpan={columnCount}>
          <div className={styles.footer} style={indent(depth)}>
            {state?.loading && <Text role="status" className={styles.hint}>Loading children...</Text>}
            {!state?.loading && pages.length > 0 && (
              <Text size={200} className={styles.hint}>
                {state?.childrenCount != null
                  ? `Showing ${slots.length} of ${state.childrenCount} saved child positions`
                  : `Showing ${slots.length} saved child positions`}
              </Text>
            )}
            {state?.staleCursor ? (
              <MessageBar intent="warning">
                <MessageBarBody>This result's saved children changed since they were loaded.</MessageBarBody>
                <MessageBarActions>
                  <Button className={styles.touchTarget} onClick={() => hierarchy.restartChildren(parentKey, parent)}>
                    Reload children
                  </Button>
                </MessageBarActions>
              </MessageBar>
            ) : state?.error ? (
              <MessageBar intent="error">
                <MessageBarBody>Could not load children: {state.error}</MessageBarBody>
                <MessageBarActions>
                  <Button
                    className={styles.touchTarget}
                    onClick={() => pages.length > 0
                      ? hierarchy.loadMoreChildren(parentKey, parent)
                      : hierarchy.restartChildren(parentKey, parent)}
                  >
                    Retry
                  </Button>
                </MessageBarActions>
              </MessageBar>
            ) : null}
            {state?.nextCursor && !state.loading && !state.staleCursor && !state.error && (
              <Button className={styles.touchTarget} onClick={() => hierarchy.loadMoreChildren(parentKey, parent)}>
                Load more children
              </Button>
            )}
          </div>
        </TableCell>
      </TableRow>
    </>
  )
}

const NO_ANCESTORS: ReadonlySet<string> = new Set()
const LABEL_OBJECTIVE_LENGTH = 60
const INDENT_STEP = '1.5rem'

function indent(depth: number): CSSProperties {
  return { paddingInlineStart: `calc(${depth} * ${INDENT_STEP})` }
}

/**
 * Whether this click released a text selection the user made in the row, such as dragging across an
 * error message. Opening the details would replace the page and discard the selection before it
 * could be copied. A plain click collapses any earlier selection on mouse down, so it still opens.
 */
function endsSelectionInside(row: HTMLElement): boolean {
  const selection = window.getSelection()
  if (selection === null || selection.isCollapsed) return false
  return selection.focusNode !== null && row.contains(selection.focusNode)
}

function resultLabel(result: ScenarioProgressResult | ScenarioHierarchyNode, objective: string, position: number | null): string {
  const text = objective.length > LABEL_OBJECTIVE_LENGTH
    ? `${objective.slice(0, LABEL_OBJECTIVE_LENGTH)}...`
    : objective
  return `${position === null ? '' : `#${position + 1} `}${result.atomic_attack_name}: ${text}`
}

function unitKey(atomicGroupId: string, seedGroupId: string): string {
  return JSON.stringify([atomicGroupId, seedGroupId])
}

function objectiveKey(summary: ScenarioObjectiveSummary): string {
  return JSON.stringify([summary.seed_group_id, summary.technique_eval_hash, summary.trials.map((trial) => trial.atomic_group_id)])
}

/**
 * Index the loaded results by ID, preferring saved hierarchy nodes so compound results keep
 * their children, then adding live progress results the saved snapshot lacks.
 */
function loadedExecutions(
  roots: readonly ScenarioHierarchyNode[],
  attempts: readonly ScenarioProgressResult[],
): ReadonlyMap<string, AttackExecution> {
  const byId = new Map<string, AttackExecution>()
  for (const execution of [...roots, ...attempts]) {
    if (!byId.has(execution.attack_result_id)) byId.set(execution.attack_result_id, execution)
  }
  return byId
}
