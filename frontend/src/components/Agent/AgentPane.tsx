import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { Button, MessageBar, MessageBarBody, mergeClasses, ToggleButton, Tooltip } from '@fluentui/react-components'
import { HistoryRegular, InfoRegular, PanelRightContractRegular, SparkleRegular } from '@fluentui/react-icons'

import StatusBanner from '@/components/StatusBanner'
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
import AgentConversationList from './AgentConversationList'
import AgentTargetPicker from './AgentTargetPicker'
import AgentUnavailable from './AgentUnavailable'
import { useAgentPaneStyles } from './AgentPane.styles'
import { AGENT_MESSAGE_BOX_ID } from './agentPaneIds'
import { fluentRef } from '@/utils/fluentRef'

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
  /** The labels bar's operator, which History lists by default. */
  readonly operator: string | null
}

/**
 * The Agent pane's contents: its header with the agent target and History, then the conversation
 * area and the message box, or History's list of past conversations in their place.
 */
export default function AgentPane({
  targets, targetsLoading, targetsError, onRetryTargets, onOpenTargetSetup, agent, conversation, page, operator,
}: AgentPaneProps) {
  const styles = useAgentPaneStyles()
  const { setOpen, target, setTarget, draft, setDraft } = useAgentPane()
  const { status } = agent
  const [showHistory, setShowHistory] = useState(false)
  const [operatorFilter, setOperatorFilter] = useState<string[] | null>(null)
  const historyOperators = useMemo(() => operatorFilter ?? (operator ? [operator] : []), [operatorFilter, operator])
  const historyButtonRef = useRef<HTMLButtonElement>(null)
  // The chosen entry closes with History, so focus moves once the conversation shows.
  const focusAfterHistory = useRef<'messageBox' | 'history' | null>(null)
  const responding = conversation.starting || conversation.activeTurn !== null
  const activeLookups = conversation.activeTurn?.lookups ?? NO_LOOKUPS
  const follow = useFollowLatest<HTMLDivElement>({
    // History replaces the conversation, which returns showing its newest content.
    content: `${showHistory}:${conversation.messages.length}:${activeLookups.length}:${responding}:${conversation.interrupted}`,
  })
  const overlay = useMediaQuery(AGENT_PANE_OVERLAY_QUERY)
  const followAppLink = useCallback((): void => {
    if (overlay) setOpen(false)
  }, [overlay, setOpen])

  useEffect(() => {
    if (showHistory || focusAfterHistory.current === null) return
    const next = focusAfterHistory.current === 'messageBox'
      ? document.getElementById(AGENT_MESSAGE_BOX_ID) : historyButtonRef.current
    focusAfterHistory.current = null
    next?.focus()
  }, [showHistory])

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
  const opening = conversation.conversationId !== null && conversation.conversation === null
  const owner = conversation.conversation?.operator
  const readOnly = conversation.conversation !== null && !conversation.canContinue
  const sendBlockedReason = !status && !agent.error ? 'Checking whether the agent is available...'
    : unavailableReason !== null ? 'The agent is unavailable. Your draft is kept.'
    : opening ? 'Loading the conversation...'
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

  const openConversation = (conversationId: string): void => {
    if (conversationId !== conversation.conversationId) conversation.open(conversationId)
    focusAfterHistory.current = 'history'
    setShowHistory(false)
  }

  const startNewConversation = (): void => {
    conversation.startNew()
    focusAfterHistory.current = 'messageBox'
    setShowHistory(false)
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
        <Tooltip content="History" relationship="label">
          <ToggleButton
            ref={fluentRef(historyButtonRef)}
            appearance="subtle"
            size="small"
            icon={<HistoryRegular />}
            checked={showHistory}
            className={mergeClasses(styles.headerButton, styles.history)}
            onClick={() => { setShowHistory((shown: boolean) => !shown) }}
          />
        </Tooltip>
        <Tooltip content="Collapse" relationship="description">
          <Button
            appearance="subtle"
            size="small"
            icon={<PanelRightContractRegular />}
            aria-label="Collapse agent pane"
            className={styles.headerButton}
            onClick={() => { setOpen(false) }}
          />
        </Tooltip>
      </div>
      {showHistory ? (
        <AgentConversationList operators={historyOperators} onOperatorsChange={setOperatorFilter}
          currentOperator={operator} openConversationId={conversation.conversationId}
          onOpen={openConversation} onNew={startNewConversation} />
      ) : (
        <>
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
          {readOnly ? (
            <div className={styles.readOnly}>
              <StatusBanner className={styles.statusBanner} textClassName={styles.statusBannerText}
                icon={<InfoRegular fontSize={18} />} testId="agent-read-only-banner"
                text={owner ? `This conversation belongs to operator: ${owner}.` : 'This conversation belongs to another operator.'} />
            </div>
          ) : (
            <AgentComposer sendBlockedReason={sendBlockedReason} onSend={send} responding={responding} page={page}
              onStop={conversation.activeTurn && !conversation.unreachable ? () => { void conversation.stop() } : undefined} />
          )}
        </>
      )}
    </div>
  )
}
