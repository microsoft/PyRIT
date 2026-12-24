import { Button, MessageBar, MessageBarActions, MessageBarBody, Text } from '@fluentui/react-components'

import { type ReadinessFailure, readinessErrorMessage, readinessRetryable } from '@/hooks/useReadinessCheck'

import { useReadinessMessagesStyles } from './ReadinessMessages.styles'

interface ReadinessMessagesProps {
  /** What is checked, as the messages name it, such as "this scan". */
  subject: string
  /** Whether readiness is checking the current request. */
  checking: boolean
  /** Why it can't launch, from the answer the surface shows. */
  issues: readonly string[]
  /** The failed check of the current request, or null. */
  failure: ReadinessFailure | null
  /** Accessible names of the issue list and the failed check, which each surface keeps. */
  issuesLabel: string
  errorLabel: string
  /** Read before the issues, such as a heading the surface keeps. */
  issuesTitle?: string
  onRetry: () => void
  /** Each message bar's class, such as a dialog's. */
  className?: string
}

/**
 * Readiness's verdict as every surface shows it: a line while it checks, the issues that keep the run from launching,
 * and a check that couldn't run, with Retry. A request the server rejects is one more issue, since another try fails
 * the same way.
 */
export default function ReadinessMessages({
  subject, checking, issues, failure, issuesLabel, errorLabel, issuesTitle, onRetry, className,
}: ReadinessMessagesProps) {
  const styles = useReadinessMessagesStyles()
  const retryable = failure !== null && readinessRetryable(failure)
  const rejection = failure !== null && !retryable ? readinessErrorMessage(failure, subject) : null
  const listed = rejection === null || issues.includes(rejection) ? issues : [...issues, rejection]
  return (
    <>
      {checking && <Text role="status">Checking whether {subject} can launch...</Text>}
      {listed.length > 0 && (
        <MessageBar intent="warning" aria-label={issuesLabel} className={className}>
          <MessageBarBody>
            {issuesTitle}
            <ul className={styles.issueList}>
              {listed.map((issue) => <li key={issue}>{issue}</li>)}
            </ul>
          </MessageBarBody>
        </MessageBar>
      )}
      {retryable && (
        <MessageBar intent="error" aria-label={errorLabel} className={className}>
          <MessageBarBody>{readinessErrorMessage(failure, subject)}</MessageBarBody>
          <MessageBarActions>
            <Button className={styles.touchTarget} onClick={onRetry}>Retry</Button>
          </MessageBarActions>
        </MessageBar>
      )}
    </>
  )
}
