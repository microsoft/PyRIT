import { useMemo, useState, type Ref } from 'react'

import { Button, Text } from '@fluentui/react-components'
import { ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'

import type { UseScenarioResultHierarchyResult } from '@/hooks/useScenarioResultHierarchy'
import type {
  OutcomeStatistics, ScenarioDisplayGroupProgress, ScenarioHierarchyNode, ScenarioProgressResult, ScenarioProgressSummary, ScenarioRunState,
} from '@/types'
import { formatAnalyticsPercent } from '@/utils/attackAnalytics'
import { fluentRef } from '@/utils/fluentRef'

import AttackExecutionTable from './AttackExecutionTable'
import ObjectiveTrialGroup from './ObjectiveTrialGroup'
import { useScenarioRunPageStyles } from './ScenarioRunPage.styles'
import ScenarioResultHierarchy from './ScenarioResultHierarchy'
import { hierarchyDisplayGroups, runExecutionCount } from './scenarioHierarchy'

const MAX_VISIBLE_ATTEMPTS_PER_GROUP = 100
const AUTO_EXPAND_GROUP_LIMIT = 20

interface AtomicAttackGroupsSectionProps {
  readonly scenarioResultId: string
  readonly runStatus: ScenarioRunState
  readonly summary: ScenarioProgressSummary
  readonly results: readonly ScenarioProgressResult[]
  readonly hierarchy: UseScenarioResultHierarchyResult
  readonly seedObjectives: ReadonlyMap<string, string>
  readonly techniqueNames: ReadonlyMap<string, string>
  readonly onOpenDetails: (attempt: ScenarioProgressResult | ScenarioHierarchyNode, trigger: HTMLElement) => void
  /** The section toggle, which receives focus when an opened attack is no longer on the page. */
  readonly toggleRef: Ref<HTMLButtonElement>
}

/** Display groups expand to computed objective verdicts, then independently saved trial executions. */
export default function AtomicAttackGroupsSection({
  scenarioResultId, runStatus, summary, results, hierarchy, seedObjectives, techniqueNames, onOpenDetails, toggleRef,
}: AtomicAttackGroupsSectionProps) {
  const styles = useScenarioRunPageStyles()
  const [sectionExpandedChoice, setSectionExpandedChoice] = useState<boolean | null>(null)
  const [expandedGroupChoices, setExpandedGroupChoices] = useState<Map<string, boolean>>(new Map())
  const [expandedHistoryGroups, setExpandedHistoryGroups] = useState<Set<string>>(new Set())
  // Attempts are grouped by atomic group id, then truncated per group, so expanding an
  // older group still shows its own executions rather than an empty table.
  const attemptsByGroupId = useMemo(() => {
    const groupedAttempts = new Map<string, ScenarioProgressResult[]>()
    for (let index = results.length - 1; index >= 0; index -= 1) {
      const attempt = results[index]
      if (!attempt) continue
      const existing = groupedAttempts.get(attempt.atomic_group_id)
      if (existing) {
        existing.push(attempt)
      } else {
        groupedAttempts.set(attempt.atomic_group_id, [attempt])
      }
    }
    return groupedAttempts
  }, [results])
  const objectiveLabels = useMemo(
    () => new Map(summary.seed_groups.map((seed) => [seed.id, seed.objective ?? seedObjectives.get(seed.id) ?? ''])),
    [summary.seed_groups, seedObjectives],
  )

  const displayGroups = hierarchyDisplayGroups(summary.display_groups ?? summary.techniques, hierarchy.roots.groups)
  const executions = runExecutionCount(summary, results.length)
  const defaultExpanded = displayGroups.length <= AUTO_EXPAND_GROUP_LIMIT
  const sectionExpanded = sectionExpandedChoice ?? defaultExpanded

  const toggleDisplayGroup = (groupId: string): void => {
    setExpandedGroupChoices((current) => new Map(current).set(groupId, !(current.get(groupId) ?? defaultExpanded)))
  }

  return (
    <section className={styles.section} aria-labelledby="atomic-groups-heading">
      <div className={styles.sectionHeading}>
        <div className={styles.objectivesHeading}>
          <Text as="h2" id="atomic-groups-heading" size={500} weight="semibold">
            Atomic attack groups
          </Text>
          <Button
            appearance="subtle"
            className={styles.touchTarget}
            icon={sectionExpanded ? <ChevronDownRegular /> : <ChevronRightRegular />}
            aria-expanded={sectionExpanded}
            aria-controls="atomic-groups-panel"
            aria-label={`${sectionExpanded ? 'Collapse' : 'Expand'} atomic attack groups`}
            data-testid="toggle-atomic-groups-btn"
            ref={fluentRef(toggleRef)}
            onClick={() => setSectionExpandedChoice(!sectionExpanded)}
          >
          </Button>
        </div>
        <Text className={styles.sectionHint}>
          {`${displayGroups.length.toLocaleString()} group${displayGroups.length === 1 ? '' : 's'}, ${executions.count.toLocaleString()} ${executions.exact ? '' : 'loaded '}execution${executions.count === 1 ? '' : 's'}`}
        </Text>
      </div>
      <div id="atomic-groups-panel" hidden={!sectionExpanded}>
        {sectionExpanded && (
          <ScenarioResultHierarchy hierarchy={hierarchy} runStatus={runStatus}>
            {displayGroups.length === 0 ? (
              <Text className={styles.sectionHint}>No atomic attack groups have been persisted yet.</Text>
            ) : (
              <div className={styles.displayGroupList}>
                {displayGroups.map((group) => {
                  const attempts = (group.atomic_group_ids ?? [])
                    .flatMap((atomicGroupId) => attemptsByGroupId.get(atomicGroupId) ?? [])
                    .sort((left, right) => Date.parse(right.timestamp) - Date.parse(left.timestamp))
                  const expanded = expandedGroupChoices.get(group.id) ?? defaultExpanded
                  const panelId = `atomic-group-${group.id.replace(/[^a-zA-Z0-9_-]/g, '-')}`
                  const historyExpanded = expandedHistoryGroups.has(group.id)
                  const techniques = groupTechniques(group, techniqueNames)
                  const groupIds = new Set(group.atomic_group_ids)
                  const objectives = summary.seed_groups.flatMap((seed) => seed.objective_summaries ?? [])
                    .filter((objective) => objective.planned > 1
                      && objective.atomic_group_ids.every((id) => groupIds.has(id)))
                  const hasMultipleTrials = objectives.length > 0
                  const summarizedUnits = new Set(objectives.flatMap((objective) =>
                    objective.atomic_group_ids.map((id) => JSON.stringify([id, objective.seed_group_id]))))
                  const unsummarized = (atomicGroupId: string, seedGroupId: string): boolean =>
                    !summarizedUnits.has(JSON.stringify([atomicGroupId, seedGroupId]))
                  const roots = hierarchy.roots.groups
                    .filter((savedGroup) => groupIds.has(savedGroup.atomic_group_id))
                    .flatMap((savedGroup) => savedGroup.roots)
                  const remainingAttempts = attempts.filter((attempt) => unsummarized(attempt.atomic_group_id, attempt.seed_group_id))
                  const remainingRoots = roots.filter((root) => unsummarized(root.atomic_group_id, root.seed_group_id))
                  return (
                    <article key={group.id} className={styles.displayGroup}>
                      <div className={styles.displayGroupSummary}>
                        <Button
                          appearance="subtle"
                          className={styles.expandButton}
                          icon={expanded ? <ChevronDownRegular /> : <ChevronRightRegular />}
                          aria-expanded={expanded}
                          aria-controls={panelId}
                          aria-label={`${expanded ? 'Collapse' : 'Expand'} attacks in ${group.display_group}`}
                          onClick={() => toggleDisplayGroup(group.id)}
                        />
                        <span className={styles.displayGroupIdentity}>
                          <Text size={400} weight="semibold">{group.display_group}</Text>
                          {techniques && techniques.toLowerCase() !== group.display_group.toLowerCase() && (
                            <Text size={200} className={styles.sectionHint}>{techniques}</Text>
                          )}
                        </span>
                        <span className={styles.displayGroupMetrics}>
                          {hasMultipleTrials ? (
                            <>
                              <DisplayGroupRate label="Objective ASR" outcomes={group.objective_outcomes} population="objectives" primary />
                              <DisplayGroupRate label="Trial ASR" outcomes={group.outcomes} population="trials" primary />
                              <DisplayGroupMetric label="Trials completed" value={formatCompletion(group.completed, group.planned)} primary />
                              <DisplayGroupMetric label="Errors" value={group.outcomes ? String(group.outcomes.errors) : 'Unavailable'} primary />
                            </>
                          ) : (
                            <>
                              <DisplayGroupMetric label="Completed" value={formatCompletion(group.completed, group.planned)} />
                              <DisplayGroupMetric label="Attack success" value={formatSuccess(group.succeeded, group.completed, group.success_percentage)} />
                              <DisplayGroupMetric label="Errors" value={String(group.errors)} />
                              <DisplayGroupMetric label="Retries" value={String(group.retries)} />
                            </>
                          )}
                        </span>
                      </div>
                      {expanded && (
                        <div id={panelId} className={styles.displayGroupPanel} aria-label={`${group.display_group} attack executions`}>
                          {hasMultipleTrials && (
                            <div className={styles.executionHistory}>
                              <Button
                                appearance="subtle"
                                className={styles.touchTarget}
                                icon={historyExpanded ? <ChevronDownRegular /> : <ChevronRightRegular />}
                                aria-expanded={historyExpanded}
                                aria-controls={`${panelId}-history`}
                                onClick={() => setExpandedHistoryGroups((current) => {
                                  const next = new Set(current)
                                  if (next.has(group.id)) next.delete(group.id)
                                  else next.add(group.id)
                                  return next
                                })}
                              >
                                Execution history
                              </Button>
                              {historyExpanded && (
                                <div id={`${panelId}-history`} className={styles.executionHistoryMetrics}
                                  role="group" aria-label={`${group.display_group} execution history`}>
                                  <DisplayGroupMetric label="Current trial errors" value={group.outcomes ? String(group.outcomes.errors) : 'Unavailable'} />
                                  <DisplayGroupMetric label="Historical execution errors" value={String(group.errors)} />
                                  <DisplayGroupMetric label="Retries" value={String(group.retries)} />
                                </div>
                              )}
                            </div>
                          )}
                          <div className={styles.displayGroupList}>
                            {objectives.map((objective) => (
                              <ObjectiveTrialGroup
                                key={JSON.stringify([objective.seed_group_id, objective.atomic_group_ids])}
                                summary={objective}
                                scenarioResultId={scenarioResultId}
                                attempts={attempts}
                                roots={roots}
                                hierarchy={hierarchy}
                                seedObjectives={objectiveLabels}
                                onOpenDetails={onOpenDetails}
                              />
                            ))}
                          </div>
                          {(objectives.length === 0 || remainingAttempts.length > 0 || remainingRoots.length > 0) && (
                            <AttackExecutionTable
                              scenarioResultId={scenarioResultId}
                              label={`${group.display_group} attack results`}
                              attempts={remainingAttempts.slice(0, MAX_VISIBLE_ATTEMPTS_PER_GROUP)}
                              totalAttempts={remainingAttempts.length}
                              roots={remainingRoots}
                              hierarchy={hierarchy}
                              seedObjectives={seedObjectives}
                              techniqueNames={techniqueNames}
                              onOpenDetails={onOpenDetails}
                              showTimestamp={false}
                              showConversationLink
                              booleanOutcome
                            />
                          )}
                        </div>
                      )}
                    </article>
                  )
                })}
              </div>
            )}
          </ScenarioResultHierarchy>
        )}
      </div>
    </section>
  )
}

interface DisplayGroupMetricProps {
  readonly label: string
  readonly value: string
  readonly primary?: boolean
  readonly detail?: string | undefined
}

function DisplayGroupMetric({ label, value, primary = false, detail }: DisplayGroupMetricProps) {
  const styles = useScenarioRunPageStyles()
  return (
    <div className={styles.displayGroupMetric} role="group" aria-label={label}>
      <Text size={200}>{label}</Text>
      <Text size={primary ? 500 : 300} weight="semibold">{value}</Text>
      {detail && <Text size={200} className={styles.sectionHint}>{detail}</Text>}
    </div>
  )
}

interface DisplayGroupRateProps {
  readonly label: string
  readonly outcomes: OutcomeStatistics | null | undefined
  readonly population: string
  readonly primary?: boolean
}

function DisplayGroupRate({ label, outcomes, population, primary = false }: DisplayGroupRateProps) {
  return (
    <DisplayGroupMetric
      label={label}
      value={!outcomes ? 'Unavailable' : outcomes.success_rate_decided === null
        ? 'Undetermined' : formatAnalyticsPercent(outcomes.success_rate_decided)}
      primary={primary}
      detail={outcomes ? `${outcomes.successes}/${outcomes.total_decided} decided ${population}` : undefined}
    />
  )
}

/** A group's distinct techniques, or its atomic attack names when the saved plan doesn't name every member. */
function groupTechniques(group: ScenarioDisplayGroupProgress, techniqueNames: ReadonlyMap<string, string>): string {
  const names = group.atomic_group_ids.map((atomicGroupId) => techniqueNames.get(atomicGroupId))
  const known = names.filter((name): name is string => name !== undefined)
  return [...new Set(known.length > 0 && known.length === names.length ? known : group.atomic_attack_names)].join(', ')
}

function formatCompletion(completed: number, planned: number | null): string {
  return planned === null ? `${completed}/total unavailable` : `${completed}/${planned}`
}

function formatSuccess(succeeded: number, completed: number, percentage: number | null): string {
  if (percentage === null) return completed === 0 ? 'Unavailable' : `${succeeded}/${completed}`
  return `${percentage}%`
}
