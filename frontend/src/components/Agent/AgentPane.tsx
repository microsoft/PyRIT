import { useEffect, useRef } from 'react'

import { Button, Tooltip } from '@fluentui/react-components'
import { PanelRightContractRegular, SparkleRegular } from '@fluentui/react-icons'

import { useAgentPane } from '@/hooks/useAgentPane'
import { useAgentStatus } from '@/hooks/useAgentStatus'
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
}

/** The Agent pane's contents: its header, the agent target, the conversation area, and the message box. */
export default function AgentPane({
  targets, targetsLoading, targetsError, onRetryTargets, onOpenTargetSetup,
}: AgentPaneProps) {
  const styles = useAgentPaneStyles()
  const { setOpen, target, setTarget } = useAgentPane()
  const agent = useAgentStatus(targets)
  const { status } = agent

  const agentTargets = status
    ? targets.filter((item: TargetInstance) => status.eligible_target_names.includes(item.target_registry_name))
    : []
  const chosenTarget = resolveTargetReference(target, agentTargets)
  const pickerLoading = targetsLoading || (!status && !agent.error)
  const pickerError = targetsError ?? (status ? null : agent.error)
  const nothingRegistered = targets.length === 0
  const listedNames = new Set(targets.map((item: TargetInstance) => item.target_registry_name))
  const excludedCount = status?.excluded_targets.filter((item: ExcludedAgentTarget) => listedNames.has(item.name)).length ?? 0
  const unavailableReason = status ? (status.available ? null : status.unavailable_reason ?? '') : agent.error
  const sendBlockedReason = !status && !agent.error ? 'Checking whether the agent is available...'
    : unavailableReason !== null ? 'The agent is unavailable. Your draft is kept.'
    : !chosenTarget ? 'Choose an agent target to send.'
    : null

  // Choosing moves the picker between the body and the header chip; keep keyboard focus on it.
  const chipRef = useRef<HTMLDivElement>(null)
  const targetBlockRef = useRef<HTMLDivElement>(null)
  const pickerMoved = useRef(false)
  useEffect(() => {
    if (!pickerMoved.current) return
    pickerMoved.current = false
    const container = chosenTarget ? chipRef.current : targetBlockRef.current
    container?.querySelector('select')?.focus()
  }, [chosenTarget])
  const choose = (next: TargetInstance | null): void => {
    pickerMoved.current = Boolean(next) !== Boolean(chosenTarget)
    setTarget(next ? targetReference(next) : null)
  }

  return (
    <div className={styles.root}>
      <div className={styles.header}>
        <SparkleRegular className={styles.mark} aria-hidden="true" />
        <h2 className={styles.title}>Agent</h2>
        {chosenTarget && (
          <div ref={chipRef} className={styles.chip}>
            <AgentTargetPicker chip targets={agentTargets} target={chosenTarget} loading={pickerLoading}
              error={pickerError} nothingRegistered={nothingRegistered} onSelect={choose} />
          </div>
        )}
        <Tooltip content="Collapse" relationship="description">
          <Button
            appearance="subtle"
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
      {!chosenTarget && (
        <div ref={targetBlockRef} className={styles.targetBlock}>
          <AgentTargetPicker targets={agentTargets} target={null} loading={pickerLoading}
            error={pickerError} nothingRegistered={nothingRegistered} onSelect={choose} />
          {targetsError ? (
            <Button className={styles.targetAction} onClick={onRetryTargets}>Retry targets</Button>
          ) : !pickerLoading && !pickerError && agentTargets.length === 0 && (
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
