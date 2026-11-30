import { useCallback } from 'react'

import { Button, MessageBar, MessageBarBody, Tooltip } from '@fluentui/react-components'
import { PanelRightContractRegular, SparkleRegular } from '@fluentui/react-icons'

import type { AgentConversationRead } from '@/hooks/useAgentConversation'
import type { AgentPageReferenceRead } from '@/hooks/useAgentPageReference'
import { useAgentPane } from '@/hooks/useAgentPane'
import type { AgentStatusRead } from '@/hooks/useAgentStatus'
import { useFollowLatest } from '@/hooks/useFollowLatest'
import { useMediaQuery } from '@/hooks/useMediaQuery'
import type { AgentLookup, ExcludedAgentTarget, TargetInstance } from '@/types'
import { AGENT_PANE_OVERLAY_QUERY } from '@/utils/agentPaneWidth'
import { resolveTargetReference, targetReference } from '@/utils/targetIdentity'

import AgentComposer from './AgentComposer'
import AgentConversation from './AgentConversation'
import AgentTargetPicker from './AgentTargetPicker'
import AgentUnavailable from './AgentUnavailable'
import { useAgentPaneStyles } from './AgentPane.styles'

const NO_LOOKUPS: readonly AgentLookup[] = []

interface AgentPaneProps {
  /** Registered targets Co-PyRIT lists. */
  readonly targets: TargetInstance[]
  readonly targetsLoading: boolean
  readonly targetsError: string | null
  readonly onRetryTargets: () => void
  readonly onOpenTargetSetup: () => void
  /** The agent status, read outside the pane so it survives the pane collapsing or switching to an overlay. */
  readonly agent: AgentStatusRead
  /** The open conversation, read outside the pane for the same reason. */
  readonly conversation: AgentConversationRead
  /** The page the operator is viewing, read outside the pane so a removed reference stays removed. */
  readonly page: AgentPageReferenceRead
}

/** The Agent pane's contents: its header with the agent target, the conversation area, and the message box. */
export default function AgentPane({
  targets, targetsLoading, targetsError, onRetryTargets, onOpenTargetSetup, agent, conversation, page,
}: AgentPaneProps) {
  const styles = useAgentPaneStyles()
  const { setOpen, target, setTarget, draft, setDraft } = useAgentPane()
  const { status } = agent
  const responding = conversation.starting || conversation.activeTurn !== null
  const activeLookups = conversation.activeTurn?.lookups ?? NO_LOOKUPS
  const follow = useFollowLatest<HTMLDivElement>({
    content: `${conversation.messages.length}:${activeLookups.length}:${responding}:${conversation.interrupted}`,
  })
  const overlay = useMediaQuery(AGENT_PANE_OVERLAY_QUERY)
  const followAppLink = useCallback((): void => {
    if (overlay) setOpen(false)
  }, [overlay, setOpen])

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

  const send = (): void => {
    if (!chosenTarget) return
    const text = draft
    const pageReference = page.shared ? page.reference : null
    void conversation.send(text, chosenTarget.target_registry_name, pageReference).then((accepted: boolean) => {
      if (!accepted) return
      // Text typed while the turn was being accepted stays.
      setDraft((current: string) => (current === text ? '' : current))
      // The operator's own message always comes into view, even after reading earlier ones.
      follow.jumpToLatest()
    })
  }

  return (
    <div className={styles.root}>
      <div className={styles.header}>
        <SparkleRegular className={styles.mark} aria-hidden="true" />
        <h2 className={styles.title}>Agent</h2>
        <div className={styles.chip}>
          <AgentTargetPicker chip targets={agentTargets} target={chosenTarget} loading={pickerLoading}
            error={pickerError} nothingRegistered={nothingRegistered} disabled={responding}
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
      <AgentConversation messages={conversation.messages} activeLookups={activeLookups} responding={responding}
        interrupted={conversation.interrupted} follow={follow} targets={targets} onFollowAppLink={followAppLink} />
      {conversation.error && (
        <MessageBar intent="error" layout="multiline" className={styles.error}>
          <MessageBarBody>{conversation.error}</MessageBarBody>
        </MessageBar>
      )}
      {/* A backend that can't be reached can't stop anything; Stop returns once a read succeeds. */}
      <AgentComposer sendBlockedReason={sendBlockedReason} onSend={send} responding={responding} page={page}
        onStop={conversation.activeTurn && !conversation.unreachable ? () => { void conversation.stop() } : undefined} />
    </div>
  )
}
