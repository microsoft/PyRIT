import { Button, MessageBar, MessageBarActions, MessageBarBody, MessageBarTitle } from '@fluentui/react-components'

import { useAgentUnavailableStyles } from './AgentUnavailable.styles'

interface AgentUnavailableProps {
  readonly reason: string
  /** True while the status is being read again. */
  readonly checking: boolean
  /** Reads the status again; it never sends the draft. */
  readonly onRetry: () => void
}

/** Explains why agent conversations can't run, and offers to check again. */
export default function AgentUnavailable({ reason, checking, onRetry }: AgentUnavailableProps) {
  const styles = useAgentUnavailableStyles()

  return (
    <MessageBar intent="info" layout="multiline" className={styles.root}>
      <MessageBarBody>
        <MessageBarTitle>Agent unavailable</MessageBarTitle>
        {reason}
      </MessageBarBody>
      <MessageBarActions>
        <Button className={styles.retry} disabled={checking} onClick={onRetry}>Retry</Button>
      </MessageBarActions>
    </MessageBar>
  )
}
