import { Button, Tooltip } from '@fluentui/react-components'
import { PanelRightContractRegular, SparkleRegular } from '@fluentui/react-icons'

import { useAgentPane } from '@/hooks/useAgentPane'
import type { AgentStatusRead } from '@/hooks/useAgentStatus'
import type { ExcludedAgentTarget, TargetInstance } from '@/types'
import { resolveTargetReference, targetReference } from '@/utils/targetIdentity'

import AgentComposer from './AgentComposer'
import AgentTargetPicker from './AgentTargetPicker'
import AgentUnavailable from './AgentUnavailable'
import { useAgentPaneStyles } from './AgentPane.styles'

interface AgentPaneProps {
  /** Registered targets Co-PyRIT lists. */
  readonly targets: TargetInstance[]
  readonly targetsLoading: boolean
  readonly targetsError: string | null
  readonly onRetryTargets: () => void
  readonly onOpenTargetSetup: () => void
  /** The agent status, read outside the pane so it survives the pane collapsing or switching to an overlay. */
  readonly agent: AgentStatusRead
}

/** The Agent pane's contents: its header with the agent target, the conversation area, and the message box. */
export default function AgentPane({
  targets, targetsLoading, targetsError, onRetryTargets, onOpenTargetSetup, agent,
}: AgentPaneProps) {
  const styles = useAgentPaneStyles()
  const { setOpen, target, setTarget } = useAgentPane()
  const { status } = agent

  const agentTargets = status
    ? targets.filter((item: TargetInstance) => status.eligible_target_names.includes(item.target_registry_name))
    : []
  const chosenTarget = resolveTargetReference(target, agentTargets)
  const pickerLoading = targetsLoading || (!status && !agent.error)
  const pickerError = targetsError ?? (status ? null : agent.error)
  const nothingRegistered = targets.length === 0
  const noAgentTargets = !pickerLoading && !pickerError && agentTargets.length === 0
  const listedNames = new Set(targets.map((item: TargetInstance) => item.target_registry_name))
  const excludedCount = status?.excluded_targets.filter((item: ExcludedAgentTarget) => listedNames.has(item.name)).length ?? 0
  const unavailableReason = status ? (status.available ? null : status.unavailable_reason ?? '') : agent.error
  const sendBlockedReason = !status && !agent.error ? 'Checking whether the agent is available...'
    : unavailableReason !== null ? 'The agent is unavailable. Your draft is kept.'
    : !chosenTarget ? 'Choose an agent target to send.'
    : null

  return (
    <div className={styles.root}>
      <div className={styles.header}>
        <SparkleRegular className={styles.mark} aria-hidden="true" />
        <h2 className={styles.title}>Agent</h2>
        <div className={styles.chip}>
          <AgentTargetPicker chip targets={agentTargets} target={chosenTarget} loading={pickerLoading}
            error={pickerError} nothingRegistered={nothingRegistered}
            onSelect={(next: TargetInstance | null) => { setTarget(next ? targetReference(next) : null) }} />
        </div>
        <Tooltip content="Collapse" relationship="description">
          <Button
            appearance="subtle"
            size="small"
            icon={<PanelRightContractRegular />}
            aria-label="Collapse agent pane"
            className={styles.collapse}
            onClick={() => { setOpen(false) }}
          />
        </Tooltip>
      </div>
      {unavailableReason !== null && (
        <AgentUnavailable reason={unavailableReason} checking={agent.loading} onRetry={agent.retry} />
      )}
      {(targetsError || noAgentTargets) && (
        <div className={styles.targetBlock}>
          {targetsError ? (
            <Button className={styles.targetAction} onClick={onRetryTargets}>Retry targets</Button>
          ) : (
            <>
              {excludedCount > 0 && (
                <p className={styles.excluded}>
                  {excludedCount} {excludedCount === 1 ? "target can't" : "targets can't"} act as the agent.
                </p>
              )}
              <Button className={styles.targetAction} onClick={onOpenTargetSetup}>Register a target</Button>
            </>
          )}
        </div>
      )}
      <div className={styles.conversation} />
      <AgentComposer sendBlockedReason={sendBlockedReason} />
    </div>
  )
}
