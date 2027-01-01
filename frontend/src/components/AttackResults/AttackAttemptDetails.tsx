import type { ReactNode } from 'react'

import { Button, MessageBar, MessageBarActions, MessageBarBody, Text, mergeClasses } from '@fluentui/react-components'
import { Link } from 'react-router'

import AttachToFindingsButton from '@/components/Chat/AttachToFindingsButton'
import DetailFacts, { DetailFact } from '@/components/DetailFacts'
import FindingSeverityBadge from '@/components/Operations/FindingSeverityBadge'
import OutcomeBadge from '@/components/OutcomeBadge'
import IdentityDisclosure from '@/components/Registry/IdentityDisclosure'
import ScorerEvaluationDetails from '@/components/Scorers/ScorerEvaluationDetails'
import { useAttackFindings } from '@/hooks/useAttackFindings'
import { useFindingFields } from '@/hooks/useFindingFields'
import type {
  AttackDisplayOutcome,
  ScenarioActiveConversation,
  ScenarioAttackTechniqueDetails,
  ScenarioHierarchyNode,
  ScenarioObjectiveScorer,
  ScenarioProgressResult,
  ScenarioRunPlanAtomicGroup,
} from '@/types'
import { scoreSummaryFromProgressScore } from '@/utils/scoreSummary'

import { formatAttemptTiming, formatScoreRationale, plannedTechniqueLabel } from './attackAttemptFormatting'
import { useAttackAttemptDetailsStyles } from './AttackAttemptDetails.styles'

interface AttackAttemptDetailsProps {
  /** A saved result or hierarchy node, a running attack, or null before the attack starts. */
  readonly attempt: ScenarioProgressResult | ScenarioActiveConversation | ScenarioHierarchyNode | null
  /** The attack has not started yet but will; otherwise a missing attempt is unavailable. */
  readonly preparing?: boolean
  readonly objective?: string | null
  readonly atomicGroup?: ScenarioRunPlanAtomicGroup | null | undefined
  readonly techniqueDetails?: ScenarioAttackTechniqueDetails | null
  readonly objectiveScorer?: ScenarioObjectiveScorer | null | undefined
  /** Route to the attempt's conversation. Supplied by the host so this stays route-agnostic. */
  readonly conversationPath: string | null
  readonly conversationState?: unknown
  /** Evidence for results whose conversations belong to individual steps. */
  readonly stepDetails?: ReactNode
  /** Offered first when attaching this attack to a finding. */
  readonly findingOperationId?: string | null | undefined
  /** Frame the details as a standalone card when they are shown inline on a page. */
  readonly framed?: boolean
}

/** One attack's objective and outcome, the components it ran with, its findings, and its conversation. */
export default function AttackAttemptDetails({
  attempt,
  preparing = false,
  objective,
  atomicGroup,
  techniqueDetails,
  objectiveScorer,
  conversationPath,
  conversationState,
  stepDetails,
  findingOperationId,
  framed = false,
}: AttackAttemptDetailsProps) {
  const styles = useAttackAttemptDetailsStyles()
  const completed = attempt && 'outcome' in attempt ? attempt : null
  const { findings, loading: findingsLoading, error: findingsError, refresh: refreshFindings } = useAttackFindings(completed?.attack_result_id)
  const { fields: findingFields, error: findingFieldsError, retry: retryFindingFields } = useFindingFields(
    undefined, findings.length > 0,
  )
  const techniqueName = (atomicGroup ? plannedTechniqueLabel(atomicGroup) : null) ?? atomicGroup?.display_group
    ?? attempt?.atomic_attack_name ?? 'Not recorded'
  const seeds = attempt && 'seed_identifiers' in attempt ? attempt.seed_identifiers ?? [] : []
  const datasetNames = [...new Set(seeds.flatMap((seed) =>
    typeof seed.parameters.dataset_name === 'string' ? [seed.parameters.dataset_name] : []))]
  const outcome: AttackDisplayOutcome = completed ? completed.outcome
    : attempt ? 'in_progress' : preparing ? 'preparing' : 'undetermined'
  const explainedBySteps = stepDetails && (outcome === 'error' || outcome === 'undetermined')
  const errorDetail = completed?.error_message ?? (stepDetails ? null : 'No error detail was persisted.')
  const rationale = completed
    ? completed.outcome === 'error' ? 'This attack did not produce a scored outcome.' : formatScoreRationale(completed.score?.score_rationale)
    : attempt || preparing ? 'The outcome will appear after scoring.' : 'Attack details are not available.'

  return (
    <div className={mergeClasses(styles.content, framed && styles.framed)}>
      <DetailFacts label="Attack outcome">
        <DetailFact label="Objective:" tone="primary" valueClassName={styles.objective}>
          {objective ?? 'Objective text is not available.'}
        </DetailFact>
        <DetailFact label="Outcome:" tone="primary">
          <OutcomeBadge appearance="tint" outcome={outcome} labelStyle="success"
            label={!attempt && !preparing ? 'Not available' : undefined}
            score={completed?.score ? scoreSummaryFromProgressScore(completed.score) : null}
            scoreButtonLabel="View attack score" />
          {!explainedBySteps && <Text className={styles.rationale}>{rationale}</Text>}
          {completed && <Text size={200} className={styles.meta} aria-label="Attack timing">
            {formatAttemptTiming(completed)}
          </Text>}
          {completed?.outcome === 'error' && (errorDetail || completed.error_type) && <MessageBar intent="error" className={styles.error}>
            <MessageBarBody>
              {completed.error_type}{completed.error_type && errorDetail ? ': ' : ''}{errorDetail}
            </MessageBarBody>
          </MessageBar>}
        </DetailFact>
      </DetailFacts>
      {stepDetails}
      <DetailFacts label="Attack components" className={mergeClasses(styles.divided, styles.components)}>
        <DetailFact label="Technique"><IdentityDisclosure name={techniqueName} identity={techniqueDetails} /></DetailFact>
        <DetailFact label="Objective scorer">
          <IdentityDisclosure name={objectiveScorer?.component_name ?? 'Not recorded'} identity={objectiveScorer} />
          <ScorerEvaluationDetails name={objectiveScorer?.component_name ?? 'Not recorded'}
            metrics={objectiveScorer?.metrics ? { ...objectiveScorer.metrics } : null}
            scoreType={typeof objectiveScorer?.parameters.scorer_type === 'string' ? objectiveScorer.parameters.scorer_type : undefined} />
        </DetailFact>
        <DetailFact label="Dataset">
          <IdentityDisclosure name={datasetNames.join(', ') || 'Not recorded'} identity={seeds.length > 0 ? seeds : null} />
        </DetailFact>
        {(findings.length > 0 || findingsLoading || findingsError) && <DetailFact label="Findings">
          {findingsLoading && <Text role="status">Loading attached findings...</Text>}
          {findingsError && <MessageBar intent="error" className={styles.error}>
            <MessageBarBody>Could not load attached findings: {findingsError}</MessageBarBody>
            <MessageBarActions><Button className={styles.retry} disabled={findingsLoading} onClick={refreshFindings}>
              Retry findings
            </Button></MessageBarActions>
          </MessageBar>}
          {findings.length > 0 && findingFieldsError && <MessageBar intent="error" className={styles.error}>
            <MessageBarBody>Could not load finding fields: {findingFieldsError}</MessageBarBody>
            <MessageBarActions><Button className={styles.retry} onClick={retryFindingFields}>
              Retry finding fields
            </Button></MessageBarActions>
          </MessageBar>}
          {findings.length > 0 && <ul className={styles.findings} aria-label="Attached findings">
            {findings.map((finding) => <li key={finding.evidence_id} className={styles.finding}>
              {findingFields !== null && <FindingSeverityBadge fields={findingFields} severity={finding.severity} />}
              <Text>{finding.title}</Text>
            </li>)}
          </ul>}
        </DetailFact>}
      </DetailFacts>
      <div className={mergeClasses(styles.actions, styles.divided)}>
        {conversationPath ? (
          <Link className={styles.conversationLink} to={conversationPath} state={conversationState}>
            {completed ? 'Open conversation' : 'Watch live conversation'}
          </Link>
        ) : !attempt && preparing ? (
          <Button disabled>Watch live conversation</Button>
        ) : !stepDetails ? (
          <Text className={styles.meta}>No conversation was saved for this result.</Text>
        ) : null}
        {attempt && <AttachToFindingsButton attackResultId={attempt.attack_result_id} defaultOperationId={findingOperationId}
          disabled={!completed} onAttached={refreshFindings} />}
      </div>
    </div>
  )
}
