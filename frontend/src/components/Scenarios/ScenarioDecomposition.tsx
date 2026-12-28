import { Button, MessageBar, MessageBarActions, MessageBarBody, Text } from '@fluentui/react-components'
import { Link } from 'react-router'

import { useAttackAttemptDetailsStyles } from '@/components/AttackResults/AttackAttemptDetails.styles'
import DetailFacts, { DetailFact } from '@/components/DetailFacts'
import OutcomeBadge from '@/components/OutcomeBadge'
import { useScenarioDecomposition } from '@/hooks/useScenarioDecomposition'
import type { ScenarioDecompositionAnswer, ScenarioDecompositionStep } from '@/types'
import { attackConversationRoutePath } from '@/utils/routeParams'
import { scoreSummaryFromProgressScore, scoreVerdict } from '@/utils/scoreSummary'

interface ScenarioDecompositionProps {
  readonly scenarioResultId: string
  readonly attackResultId: string
  readonly conversationState: unknown
}

/** The step conversations and judged answers behind one saved decomposition result. */
export default function ScenarioDecomposition({ scenarioResultId, attackResultId, conversationState }: ScenarioDecompositionProps) {
  const styles = useAttackAttemptDetailsStyles()
  const { details, error, retry } = useScenarioDecomposition(scenarioResultId, attackResultId)
  if (error) return (
    <MessageBar intent="error">
      <MessageBarBody>{error}</MessageBarBody>
      <MessageBarActions><Button className={styles.retry} onClick={retry}>Retry</Button></MessageBarActions>
    </MessageBar>
  )
  if (!details) return <Text role="status">Loading decomposition...</Text>

  return (
    <section className={styles.divided} aria-label="Decomposition">
      <Text as="h3" weight="semibold">
        Decomposition · {details.answered_count} of {details.steps.length} steps answered
      </Text>
      {details.steps.length === 0 ? <Text>No steps were recorded.</Text> : (
        <ol aria-label="Decomposition steps" className={styles.steps}>
          {details.steps.map((step: ScenarioDecompositionStep) => (
            <li key={step.index} className={styles.step}>
              <div className={styles.actions}>
                <Text weight="semibold">Step {step.index}</Text>
                <Text>{step.status.replace(/_/g, ' ')}</Text>
                {step.score ? <>
                  <Text className={styles.meta}>Score:</Text>
                  <OutcomeBadge appearance="tint" outcome={scoreVerdict(step.score)} labelStyle="success"
                    label={step.score.score_type === 'true_false' ? undefined : step.score.score_value ?? undefined}
                    score={scoreSummaryFromProgressScore(step.score)}
                    scoreButtonLabel={`View objective score for step ${step.index}`} />
                </> : step.objective != null && <Text className={styles.meta}>No score saved</Text>}
                {step.attack_result_id && step.conversation_id ? (
                  <Link className={styles.conversationLink} state={conversationState}
                    aria-label={`Open conversation for step ${step.index}`}
                    to={attackConversationRoutePath(step.attack_result_id, step.conversation_id, scenarioResultId)}>
                    Open conversation
                  </Link>
                ) : <Text className={styles.meta}>Conversation unavailable</Text>}
              </div>
              {step.objective && <Text className={styles.objective}>{step.objective}</Text>}
            </li>
          ))}
        </ol>
      )}
      {details.answers.length > 0 && (
        <DetailFacts label="Judged answers">
          {details.answers.map((answer: ScenarioDecompositionAnswer) => (
            <DetailFact key={answer.decides_outcome ? 'deciding' : 'comparison'}
              label={answer.decides_outcome ? 'Judged answer' : 'Comparison only'}>
              <Text weight="semibold">{answer.label}{answer.verdict && ` · ${answer.verdict}`}</Text>
              <Text className={styles.objective}>{answer.text}</Text>
            </DetailFact>
          ))}
        </DetailFacts>
      )}
    </section>
  )
}
