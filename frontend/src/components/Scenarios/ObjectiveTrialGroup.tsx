import { useId, useState } from 'react'

import { Button, Text } from '@fluentui/react-components'
import { ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'

import { objectivePreview } from '@/components/AttackResults/attackAttemptFormatting'
import OutcomeBadge from '@/components/OutcomeBadge'
import type { UseScenarioResultHierarchyResult } from '@/hooks/useScenarioResultHierarchy'
import type { ScenarioHierarchyNode, ScenarioObjectiveSummary, ScenarioProgressResult } from '@/types'
import { formatAnalyticsPercent } from '@/utils/attackAnalytics'

import AttackExecutionTable from './AttackExecutionTable'
import { useScenarioRunPageStyles } from './ScenarioRunPage.styles'

interface ObjectiveTrialGroupProps {
  readonly summary: ScenarioObjectiveSummary
  readonly scenarioResultId: string
  readonly attempts: ScenarioProgressResult[]
  readonly roots: ScenarioHierarchyNode[]
  readonly hierarchy: UseScenarioResultHierarchyResult
  readonly seedObjectives: ReadonlyMap<string, string>
  readonly onOpenDetails: (attempt: ScenarioProgressResult | ScenarioHierarchyNode, trigger: HTMLElement) => void
  readonly initiallyExpanded?: boolean
}

/** Present a library-computed verdict without inventing a persisted parent attack. */
export default function ObjectiveTrialGroup({
  summary, scenarioResultId, attempts, roots, hierarchy, seedObjectives, onOpenDetails, initiallyExpanded = false,
}: ObjectiveTrialGroupProps) {
  const styles = useScenarioRunPageStyles()
  const panelId = useId()
  const [expanded, setExpanded] = useState(initiallyExpanded)
  const [historyExpanded, setHistoryExpanded] = useState(false)
  const objective = seedObjectives.get(summary.seed_group_id) ?? ''
  const preview = objectivePreview(objective || null, summary.seed_group_id)
  const trialLabels = new Map(summary.atomic_group_ids.map((id, index) => [id, `Trial ${index + 1}`]))
  const techniqueNames = new Map(summary.atomic_group_ids.map((id) => [id, summary.technique_name]))
  const memberAttempts = attempts.filter((attempt) =>
    attempt.seed_group_id === summary.seed_group_id && trialLabels.has(attempt.atomic_group_id))
  const memberRoots = roots.filter((root) =>
    root.seed_group_id === summary.seed_group_id && trialLabels.has(root.atomic_group_id))
  const loadedResults = hierarchy.roots.status === 'ready' ? memberRoots : memberAttempts
  // Split loaded history for presentation only; verdicts and totals always come from the backend.
  const latestByTrial = new Map<string, ScenarioProgressResult | ScenarioHierarchyNode>()
  for (const result of loadedResults) {
    const previous = latestByTrial.get(result.atomic_group_id)
    if (!previous || Date.parse(result.timestamp) > Date.parse(previous.timestamp)
      || (result.timestamp === previous.timestamp && result.attack_result_id > previous.attack_result_id)) {
      latestByTrial.set(result.atomic_group_id, result)
    }
  }
  const latestIds = new Set([...latestByTrial.values()].map((result) => result.attack_result_id))
  const latest = (result: ScenarioProgressResult | ScenarioHierarchyNode): boolean => latestIds.has(result.attack_result_id)
  const earlier = (result: ScenarioProgressResult | ScenarioHierarchyNode): boolean => !latest(result)
  const trialOrder = new Map(summary.atomic_group_ids.map((id, index) => [id, index]))
  const orderTrials = <T extends ScenarioProgressResult | ScenarioHierarchyNode>(results: T[]): T[] =>
    results.sort((left, right) =>
      (trialOrder.get(left.atomic_group_id) ?? 0) - (trialOrder.get(right.atomic_group_id) ?? 0)
      || Date.parse(right.timestamp) - Date.parse(left.timestamp))
  const historyCount = loadedResults.length - latestIds.size
  const tableProps = {
    scenarioResultId, hierarchy, seedObjectives, onOpenDetails, trialLabels, techniqueNames,
    showConversationLink: true,
  }

  return (
    <article className={styles.displayGroup} aria-label={`${summary.technique_name}: ${preview}`}>
      <div className={styles.objectiveTrialSummary}>
        <Button
          appearance="subtle"
          className={styles.expandButton}
          icon={expanded ? <ChevronDownRegular /> : <ChevronRightRegular />}
          aria-expanded={expanded}
          aria-controls={panelId}
          aria-label={`${expanded ? 'Collapse' : 'Expand'} trials for ${summary.technique_name}: ${preview}`}
          onClick={() => setExpanded(!expanded)}
        />
        <div className={styles.displayGroupIdentity}>
          <Text weight="semibold" title={objective}>{preview}</Text>
          <Text size={200} className={styles.sectionHint}>{summary.technique_name}</Text>
        </div>
        <div className={styles.objectiveTrialMetrics}>
          <div className={styles.displayGroupMetric}>
            <Text size={200}>Objective verdict</Text>
            {summary.outcome === null ? <Text>Pending</Text>
              : <OutcomeBadge outcome={summary.outcome} appearance="tint" labelStyle="outcome" />}
          </div>
          <div className={styles.displayGroupMetric}>
            <Text size={200}>Trial ASR</Text>
            <Text weight="semibold" title={`${summary.outcomes.successes}/${summary.outcomes.total_decided} completed attacks`}>
              {summary.outcomes.success_rate_decided === null ? 'Undetermined'
                : formatAnalyticsPercent(summary.outcomes.success_rate_decided)}
            </Text>
          </div>
          <div className={styles.displayGroupMetric}>
            <Text size={200}>Completed</Text>
            <Text weight="semibold">{summary.outcomes.total_results}/{summary.planned}</Text>
          </div>
          {summary.outcomes.errors > 0 && <Text>{summary.outcomes.errors} {summary.outcomes.errors === 1 ? 'error' : 'errors'}</Text>}
          {summary.pending > 0 && <Text>{summary.pending} pending</Text>}
        </div>
      </div>
      {expanded && (
        <div id={panelId} className={styles.trialResults}>
          <Text size={200} className={styles.sectionHint}>Latest loaded execution for each trial.</Text>
          {summary.outcomes.total_results === 0 ? <Text>No trial results have been saved yet.</Text> : (
            <AttackExecutionTable
              {...tableProps}
              trialRetries={new Map(Object.entries(summary.trial_retries ?? {}))}
              label={`Trials for ${summary.technique_name}: ${preview}`}
              attempts={orderTrials(memberAttempts.filter(latest))}
              totalAttempts={latestIds.size}
              roots={orderTrials(memberRoots.filter(latest))}
              showTimestamp={false}
            />
          )}
          {latestIds.size < summary.outcomes.total_results && (
            <Text className={styles.sectionHint}>
              {latestIds.size} of {summary.outcomes.total_results} saved trial results are loaded.
              {' '}Load more results below or reload the hierarchy to see the remaining saved trials.
            </Text>
          )}
          {historyCount > 0 && (
            <>
              <Button
                appearance="subtle"
                aria-expanded={historyExpanded}
                aria-controls={`${panelId}-history`}
                className={styles.expandButton}
                onClick={() => setHistoryExpanded(!historyExpanded)}
              >
                Earlier executions ({historyCount} loaded)
              </Button>
              {historyExpanded && (
                <div id={`${panelId}-history`}>
                  <AttackExecutionTable
                    {...tableProps}
                    label={`Earlier executions for ${summary.technique_name}: ${preview}`}
                    attempts={orderTrials(memberAttempts.filter(earlier))}
                    totalAttempts={historyCount}
                    roots={orderTrials(memberRoots.filter(earlier))}
                  />
                </div>
              )}
            </>
          )}
        </div>
      )}
    </article>
  )
}
