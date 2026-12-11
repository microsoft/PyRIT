import { useMemo, useState, type Ref } from 'react'

import { Button, Text } from '@fluentui/react-components'
import { ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'

import {
  formatDecidedSuccess,
  formatProgressSuccess,
  progressSuccessCounts,
} from '@/components/AttackResults/attackAttemptFormatting'
import type { UseScenarioResultHierarchyResult } from '@/hooks/useScenarioResultHierarchy'
import type {
  ScenarioDisplayGroupProgress, ScenarioHierarchyNode, ScenarioProgressResult, ScenarioProgressSummary, ScenarioRunState,
} from '@/types'
import { analyticsSuccessCountsLabel } from '@/utils/attackAnalytics'
import { fluentRef } from '@/utils/fluentRef'

import AttackExecutionTable from './AttackExecutionTable'
import { useScenarioRunPageStyles } from './ScenarioRunPage.styles'
import ScenarioResultHierarchy from './ScenarioResultHierarchy'
import { hierarchyDisplayGroups, runExecutionCount } from './scenarioHierarchy'
import { repeatsObjectives } from './scenarioRunLayout'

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

/** Display groups expand to one row per objective, which opens its trials, each shown as its latest execution. */
export default function AtomicAttackGroupsSection({
  scenarioResultId, runStatus, summary, results, hierarchy, seedObjectives, techniqueNames, onOpenDetails, toggleRef,
}: AtomicAttackGroupsSectionProps) {
  const styles = useScenarioRunPageStyles()
  const [sectionExpandedChoice, setSectionExpandedChoice] = useState<boolean | null>(null)
  const [expandedGroupChoices, setExpandedGroupChoices] = useState<Map<string, boolean>>(new Map())
  // Attempts are grouped by atomic group id, newest first, so each group's table finds its own executions.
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
    () => new Map([
      ...seedObjectives,
      ...summary.seed_groups.flatMap((seed) => seed.objective ? [[seed.id, seed.objective] as const] : []),
    ]),
    [summary.seed_groups, seedObjectives],
  )
  const objectiveSummaries = useMemo(
    () => summary.seed_groups.flatMap((seed) => seed.objective_summaries ?? []),
    [summary.seed_groups],
  )

  const displayGroups = hierarchyDisplayGroups(summary.display_groups ?? summary.techniques, hierarchy.roots.groups)
  const executions = runExecutionCount(summary, results.length)
  const defaultExpanded = displayGroups.length <= AUTO_EXPAND_GROUP_LIMIT
  const sectionExpanded = sectionExpandedChoice ?? defaultExpanded
  const hasTrials = repeatsObjectives(summary)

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
                  const techniques = groupTechniques(group, techniqueNames)
                  const groupIds = new Set(group.atomic_group_ids)
                  const objectives = group.objectives_planned == null ? []
                    : objectiveSummaries.filter((objective) => objective.display_group === group.display_group)
                  const roots = hierarchy.roots.groups
                    .filter((savedGroup) => groupIds.has(savedGroup.atomic_group_id))
                    .flatMap((savedGroup) => savedGroup.roots)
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
                          {hasTrials && group.objectives_planned != null ? (
                            <>
                              <DisplayGroupMetric label="Completed"
                                value={formatCompletion(group.objectives_completed ?? 0, group.objectives_planned)} />
                              <DisplayGroupMetric label="Objective ASR"
                                value={group.objective_outcomes ? formatDecidedSuccess(group.objective_outcomes) : 'Unavailable'}
                                valueTitle={group.objective_outcomes ? analyticsSuccessCountsLabel(group.objective_outcomes) : undefined} />
                              <DisplayGroupMetric label="Trial ASR" value={formatProgressSuccess(group)}
                                valueTitle={progressSuccessCounts(group)} />
                            </>
                          ) : (
                            <>
                              <DisplayGroupMetric label="Completed" value={formatCompletion(group.completed, group.planned)} />
                              <DisplayGroupMetric label="Attack success" value={formatProgressSuccess(group)}
                                valueTitle={progressSuccessCounts(group)} />
                            </>
                          )}
                          <DisplayGroupMetric label="Errors" value={String(group.errors)} />
                          <DisplayGroupMetric label="Retries" value={String(group.retries)} />
                        </span>
                      </div>
                      {expanded && (
                        <div id={panelId} className={styles.displayGroupPanel} aria-label={`${group.display_group} attack executions`}>
                          <AttackExecutionTable
                            scenarioResultId={scenarioResultId}
                            label={`${group.display_group} attack results`}
                            attempts={attempts}
                            roots={roots}
                            objectives={objectives}
                            hierarchy={hierarchy}
                            seedObjectives={objectiveLabels}
                            techniqueNames={techniqueNames}
                            onOpenDetails={onOpenDetails}
                            showTrialSuccess={hasTrials}
                            showTimestamp={false}
                            showConversationLink
                            booleanOutcome
                          />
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
  readonly valueTitle?: string | undefined
}

function DisplayGroupMetric({ label, value, valueTitle }: DisplayGroupMetricProps) {
  const styles = useScenarioRunPageStyles()
  return (
    <div className={styles.displayGroupMetric} role="group" aria-label={label}>
      <Text size={200}>{label}</Text>
      <Text size={300} weight="semibold" title={valueTitle}>{value}</Text>
    </div>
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
