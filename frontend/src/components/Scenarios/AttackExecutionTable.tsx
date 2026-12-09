import { useState, type CSSProperties, type ReactNode } from 'react'

import {
  Button,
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
import type { HierarchyChildrenState, UseScenarioResultHierarchyResult } from '@/hooks/useScenarioResultHierarchy'
import type { ScenarioHierarchyNode, ScenarioObjectiveSummary, ScenarioProgressResult } from '@/types'
import { analyticsSuccessCountsLabel } from '@/utils/attackAnalytics'
import { attackConversationRoutePath } from '@/utils/routeParams'
import { compareAttempts } from '@/utils/scenarioRunProgress'
import { scoreSummaryFromProgressScore } from '@/utils/scoreSummary'

import { useAttackExecutionTableStyles } from './AttackExecutionTable.styles'
import { childSlots, hasChildReferences } from './scenarioHierarchy'

type AttackExecution = ScenarioProgressResult | ScenarioHierarchyNode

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
  readonly showTimestamp?: boolean
  readonly showConversationLink?: boolean
  readonly booleanOutcome?: boolean
}

/** How every row in one table renders, shared by objective, trial, execution, and child rows. */
interface RowOptions {
  readonly scenarioResultId: string
  readonly hierarchy: UseScenarioResultHierarchyResult
  readonly onOpenDetails: AttackExecutionTableProps['onOpenDetails']
  readonly techniqueNames?: ReadonlyMap<string, string> | undefined
  readonly showTrialSuccess: boolean
  readonly showTimestamp: boolean
  readonly showConversationLink: boolean
  readonly booleanOutcome: boolean
  readonly columnCount: number
  readonly isExpanded: (key: string, initially: boolean) => boolean
  readonly toggleRow: (key: string) => void
}

/** The top-level executions a table has loaded, saved relationships first, then live progress. */
interface LoadedExecutions {
  readonly byId: ReadonlyMap<string, AttackExecution>
  /** Newest first for each planned trial of an objective. */
  readonly byUnit: ReadonlyMap<string, AttackExecution[]>
}

/** Rows one list renders, so runs with many objectives or executions stay responsive. */
const MAX_VISIBLE_ROWS = 100

/**
 * Attack executions as compact rows that open their details. With objectives, each objective is a
 * row; it expands to its trials, a trial to its executions, and a compound result to its saved children.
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
  showTimestamp = true,
  showConversationLink = false,
  booleanOutcome = false,
}: AttackExecutionTableProps) {
  const styles = useAttackExecutionTableStyles()
  const [toggledRows, setToggledRows] = useState<ReadonlySet<string>>(new Set())
  const options: RowOptions = {
    scenarioResultId, hierarchy, onOpenDetails, techniqueNames, showTimestamp, showConversationLink, booleanOutcome,
    showTrialSuccess: showTrialSuccess && objectives.length > 0,
    columnCount: 5 + Number(showTrialSuccess && objectives.length > 0) + Number(showTimestamp) + Number(showConversationLink),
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
    objective.atomic_group_ids.map((id) => unitKey(id, objective.seed_group_id))))
  // Results an objective row doesn't show, such as a child whose parent lost its reference, stay as rows.
  const uncovered = (savedRelationships ? roots : attempts).filter((result) =>
    !isTrialExecution(result) || !covered.has(unitKey(result.atomic_group_id, result.seed_group_id)))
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
        <Text block size={200} className={styles.hint}>
          Showing the first {visibleObjectives.length} of {objectives.length} objectives in this group.
        </Text>
      )}
      {!savedRelationships && uncovered.length > results.length && (
        <Text block size={200} className={styles.hint}>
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
            <TableHeaderCell scope="col">Errors</TableHeaderCell>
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
  readonly loaded: LoadedExecutions
  readonly initiallyExpanded: boolean
  readonly options: RowOptions
}

/** One objective: its single trial directly, or its verdict expanding to every planned trial. */
function ObjectiveRows({ summary, objective, loaded, initiallyExpanded, options }: ObjectiveRowsProps) {
  const styles = useAttackExecutionTableStyles()
  const trialProps = { summary, objective, loaded, options }
  const [onlyTrial] = summary.atomic_group_ids
  if (summary.atomic_group_ids.length === 1 && onlyTrial !== undefined) {
    return <TrialRows {...trialProps} trialId={onlyTrial} trialLabel={null} depth={0} />
  }

  const key = objectiveKey(summary)
  const expanded = options.isExpanded(key, initiallyExpanded)
  const preview = objectivePreview(objective || null, summary.seed_group_id)
  const label = `${summary.technique_name}: ${preview}`
  const errors = summary.outcomes.errors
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
        <TableCell aria-label="Errors">
          {errors > 0 && <Text block>{errors} {errors === 1 ? 'error' : 'errors'}</Text>}
        </TableCell>
        <TableCell aria-label="Retries" className={styles.nowrap}>
          <Text className={styles.nowrap}>{formatRetries(summary.retries)}</Text>
        </TableCell>
        {options.showTimestamp && <TableCell aria-label="Timestamp" />}
        {options.showConversationLink && <TableCell />}
      </TableRow>
      {expanded && summary.atomic_group_ids.map((trialId, index) => (
        <TrialRows key={trialId} {...trialProps} trialId={trialId} trialLabel={`Trial ${index + 1}`} depth={1} />
      ))}
    </>
  )
}

interface TrialRowsProps {
  readonly summary: ScenarioObjectiveSummary
  readonly trialId: string
  /** "Trial 2" when the objective has several trials; null shows the objective itself. */
  readonly trialLabel: string | null
  readonly objective: string
  readonly loaded: LoadedExecutions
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

/**
 * A planned trial as its latest execution, which the library selected, with the trial's retry total.
 * Earlier executions of the trial show under it, each with its own retries.
 */
function TrialRows({ summary, trialId, trialLabel, objective: seedObjective, loaded, depth, options }: TrialRowsProps) {
  const styles = useAttackExecutionTableStyles()
  const executions = loaded.byUnit.get(unitKey(trialId, summary.seed_group_id)) ?? []
  const latestId = summary.latest_result_ids[trialId]
  const latest = latestId === undefined ? undefined : loaded.byId.get(latestId)
  const input = { summary, trialId, latest, seedObjective, techniqueNames: options.techniqueNames }
  const { objective, ...display } = trialLabel ? numberedTrialIdentity(trialLabel, input) : loneTrialIdentity(input)
  const retries = summary.trial_retries?.[trialId]
  const executionsKey = `executions:${unitKey(trialId, summary.seed_group_id)}`
  const expansion: RowExpansion | undefined = executions.some((execution) => execution !== latest) ? {
    expanded: options.isExpanded(executionsKey, false),
    noun: 'executions',
    onToggle: () => options.toggleRow(executionsKey),
    content: executions.map((execution) => {
      const nodeKey = `${execution.atomic_group_id}:${execution.attack_result_id}`
      const timestamp = formatTimestamp(execution.timestamp)
      return (
        <ResultRows
          key={nodeKey}
          nodeKey={nodeKey}
          result={execution}
          objective={objective}
          position={null}
          depth={depth + 1}
          ancestors={NO_ANCESTORS}
          options={options}
          display={{ ...display, hint: timestamp, label: `${display.label} (${timestamp})` }}
        />
      )
    }),
  } : undefined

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
        retries={retries}
        expansion={expansion}
      />
    )
  }
  return (
    <>
      <TableRow>
        <TableCell>
          <div className={styles.resultCell} style={indent(depth)}>
            {expansion ? (
              <ExpandButton expanded={expansion.expanded} label={`${expansion.noun} of ${display.label}`} onToggle={expansion.onToggle} />
            ) : (
              <span className={styles.expandSlot} />
            )}
            <div className={styles.identity}>
              <Text weight="semibold" title={display.tooltip}>{display.title}</Text>
              {display.hint && <Text size={200} className={styles.hint}>{display.hint}</Text>}
            </div>
          </div>
        </TableCell>
        <TableCell aria-label="Attack outcome">
          {latestId === undefined ? <Text>Pending</Text> : <Text className={styles.hint}>Latest result not loaded.</Text>}
        </TableCell>
        {options.showTrialSuccess && <TableCell />}
        <TableCell aria-label="Duration" />
        <TableCell aria-label="Errors" />
        <TableCell aria-label="Retries" className={styles.nowrap}>
          {latestId !== undefined && retries !== undefined && <Text className={styles.nowrap}>{formatRetries(retries)}</Text>}
        </TableCell>
        {options.showTimestamp && <TableCell aria-label="Timestamp" />}
        {options.showConversationLink && <TableCell />}
      </TableRow>
      {expansion?.expanded && expansion.content}
    </>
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

/** Rows a row reveals other than its saved children, such as a trial's executions. */
interface RowExpansion {
  readonly expanded: boolean
  readonly noun: string
  readonly onToggle: () => void
  readonly content: ReactNode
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
  /** Replaces expanding to saved children; the revealed rows show their own children. */
  readonly expansion?: RowExpansion | undefined
}

function ResultRows({
  nodeKey, result, objective, position, depth, ancestors, options, display, retries, expansion,
}: ResultRowsProps) {
  const styles = useAttackExecutionTableStyles()
  const location = useLocation()
  const { hierarchy, onOpenDetails } = options
  const node = 'objective' in result ? result : null
  const hasChildren = expansion === undefined && node !== null && hasChildReferences(node)
  const isExpanded = expansion ? expansion.expanded : hierarchy.expanded.has(nodeKey)
  const preview = objectivePreview(objective || null, result.seed_group_id)
  const shown = display ?? {
    title: preview,
    tooltip: objective,
    hint: options.techniqueNames?.get(result.atomic_group_id) ?? result.atomic_attack_name,
    label: resultLabel(result, preview, position),
  }
  const label = shown.label
  const conversationPath = result.conversation_id
    ? attackConversationRoutePath(result.attack_result_id, result.conversation_id, options.scenarioResultId)
    : null
  const error = result.outcome === 'error' ? result.error_message ?? result.error_type ?? 'Error' : null
  const errorCount = Number(result.outcome === 'error')

  return (
    <>
      <TableRow
        className={styles.resultRow}
        tabIndex={0}
        aria-label={`View attack details for ${label}`}
        onClick={(event) => {
          if (!(event.target instanceof Node) || !event.currentTarget.contains(event.target)) return
          if (event.target instanceof Element && event.target.closest('a, button')) return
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
            {expansion ? (
              <ExpandButton expanded={expansion.expanded} label={`${expansion.noun} of ${label}`} onToggle={expansion.onToggle} />
            ) : hasChildren && node ? (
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
        <TableCell aria-label="Errors">
          {errorCount > 0 && <Text block>{errorCount} {errorCount === 1 ? 'error' : 'errors'}</Text>}
          {error && <Text block size={200} className={styles.hint}>{error}</Text>}
        </TableCell>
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
      {expansion?.expanded && expansion.content}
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
  return JSON.stringify([summary.seed_group_id, summary.technique_eval_hash, summary.atomic_group_ids])
}

/** Whether a result executed a trial, as the library counts it, rather than being a step of a compound attack. */
function isTrialExecution(result: AttackExecution): boolean {
  return result.attempt_index == null
}

/**
 * Index the loaded trial executions by result and by trial, preferring saved hierarchy nodes so
 * compound results keep their children, then adding live progress results the saved snapshot lacks.
 */
function loadedExecutions(roots: readonly ScenarioHierarchyNode[], attempts: readonly ScenarioProgressResult[]): LoadedExecutions {
  const byId = new Map<string, AttackExecution>()
  for (const execution of [...roots, ...attempts]) {
    if (isTrialExecution(execution) && !byId.has(execution.attack_result_id)) byId.set(execution.attack_result_id, execution)
  }
  const byUnit = new Map<string, AttackExecution[]>()
  for (const execution of byId.values()) {
    const key = unitKey(execution.atomic_group_id, execution.seed_group_id)
    const executions = byUnit.get(key)
    if (executions) executions.push(execution)
    else byUnit.set(key, [execution])
  }
  for (const executions of byUnit.values()) {
    executions.sort((left, right) => compareAttempts(right, left))
  }
  return { byId, byUnit }
}
