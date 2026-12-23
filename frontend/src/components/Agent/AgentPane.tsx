import { useMemo, useRef, useState } from 'react'
import { flushSync } from 'react-dom'

import {
  Button, MessageBar, MessageBarActions, MessageBarBody, MessageBarTitle, mergeClasses, Text, ToggleButton, Tooltip,
} from '@fluentui/react-components'
import { AddRegular, HistoryRegular, PanelRightContractRegular, SparkleRegular } from '@fluentui/react-icons'

import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import ChatTargetPicker from '@/components/Chat/ChatTargetPicker'
import type { AgentConversationRead } from '@/hooks/useAgentConversation'
import type { AgentPageReferenceRead } from '@/hooks/useAgentPageReference'
import { useAgentPane } from '@/hooks/useAgentPane'
import type { AgentStatusRead } from '@/hooks/useAgentStatus'
import { useFollowLatest } from '@/hooks/useFollowLatest'
import type { useTargetRegistry } from '@/hooks/useTargetRegistry'
import type {
  AgentCall, AgentLookup, AgentProposalActions, AgentProposalRevision, ExcludedAgentTarget, TargetInstance,
} from '@/types'
import { proposalPending } from '@/utils/agentConversationItems'
import { resolveTargetReference, targetReference } from '@/utils/targetIdentity'

import AgentComposer from './AgentComposer'
import AgentConversation from './AgentConversation'
import AgentConversationList from './AgentConversationList'
import { useAgentPaneStyles } from './AgentPane.styles'
import { focusAgentMessageBox } from './agentPaneIds'
import { fluentRef } from '@/utils/fluentRef'

const NO_LOOKUPS: readonly AgentLookup[] = []

function pendingRevision(
  revision: AgentProposalRevision | null, conversation: AgentConversationRead,
): AgentProposalRevision | null {
  if (revision === null || revision.conversationId !== conversation.conversationId) return null
  const proposal = conversation.calls.find((call: AgentCall) => call.id === revision.proposalId)
  return proposal && proposalPending(proposal) ? revision : null
}

interface AgentPaneProps {
  readonly registry: Pick<ReturnType<typeof useTargetRegistry>, 'targets' | 'loading' | 'error' | 'refresh'>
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

/** The Agent pane's contents: its header, then the conversation and message box, or History in their place. */
export default function AgentPane({ registry, onOpenTargetSetup, agent, conversation, page, operator }: AgentPaneProps) {
  const styles = useAgentPaneStyles()
  const { targets, loading: targetsLoading, error: targetsError } = registry
  const { setOpen, target, setPreferences, draft, setDraft, revision: savedRevision, setRevision } = useAgentPane()
  const { status } = agent
  const [showHistory, setShowHistory] = useState(false)
  const [operatorFilter, setOperatorFilter] = useState<string[] | null>(null)
  const historyOperators = useMemo(() => operatorFilter ?? (operator ? [operator] : []), [operatorFilter, operator])
  const historyButtonRef = useRef<HTMLButtonElement>(null)
  const responding = conversation.starting || conversation.activeTurn !== null
  const activeLookups = conversation.activeTurn?.lookups ?? NO_LOOKUPS
  const follow = useFollowLatest<HTMLDivElement>({
    // History replaces the conversation, which returns showing its newest content.
    content: `${showHistory}:${conversation.messages.length}:${activeLookups.length}:${responding}:${conversation.interrupted}`,
  })

  const eligibleNames = new Set(status?.eligible_target_names)
  const excludedReasons = new Map(status?.excluded_targets.map(
    (item: ExcludedAgentTarget): [string, string] => [item.name, item.reason],
  ))
  // A target registered after the status was read is left out until the status is read again.
  const agentTargets = targets.filter((item: TargetInstance) => eligibleNames.has(item.target_registry_name))
  const excludedTargets = targets.filter((item: TargetInstance) => excludedReasons.has(item.target_registry_name))
  const pickerTargets = [...agentTargets, ...excludedTargets]
  const excludedCount = excludedTargets.length
  const chosenTarget = resolveTargetReference(target, agentTargets)
  const pickerLoading = targetsLoading || (!status && !agent.error)
  const pickerError = targetsError ?? agent.error
  const nothingRegistered = targets.length === 0
  const noAgentTargets = !pickerLoading && !pickerError && agentTargets.length === 0
  const opening = conversation.conversationId !== null && conversation.conversation === null
  const owner = conversation.conversation?.operator
  const readOnly = conversation.conversation !== null && !conversation.canContinue
  // The operator label is only a label; a conversation started under another sign-in can carry yours.
  const readOnlyText = owner && owner === operator ? 'This conversation was started under another sign-in.'
    : owner ? `This conversation belongs to operator: ${owner}.` : 'This conversation belongs to another operator.'
  const sendBlockedReason = !status && !agent.error ? 'Checking whether the agent is available...'
    : agent.error !== null ? 'The agent is unavailable. Your draft is kept.'
    : opening ? 'Loading the conversation...'
    : conversation.activeDecision ? 'Waiting for the proposal decision…'
    : !chosenTarget ? 'Choose an agent target to send.'
    : null
  // The target block or a notice already says what's wrong when the agent can't be used.
  const emptyText = opening || pickerLoading || pickerError || noAgentTargets || agent.error !== null ? null
    : chosenTarget ? 'Ask about your targets, attacks, and scans. The agent can propose a scan or draft a finding for review.'
    : 'Choose an agent target, then ask about your targets, attacks, and scans.'

  const revision = pendingRevision(savedRevision, conversation)
  const proposalActions: AgentProposalActions | undefined = conversation.canContinue ? {
    ...conversation.proposalActions,
    askForChanges: (proposalId: string, label: string): void => {
      if (conversation.conversationId === null) return
      setRevision({ conversationId: conversation.conversationId, proposalId, label })
      focusAgentMessageBox()
    },
  } : undefined

  const send = (): void => {
    if (!chosenTarget) return
    const text = draft
    const pageReference = page.shared ? page.reference : null
    const revisesProposalId = revision?.proposalId ?? null
    void conversation.send(text, chosenTarget.target_registry_name, pageReference, revisesProposalId)
      .then((accepted: boolean) => {
        if (!accepted) return
        // Text typed while the turn was being accepted stays.
        setDraft((current: string) => (current === text ? '' : current))
        setRevision((current: AgentProposalRevision | null) => (
          current !== null && current.proposalId === revisesProposalId ? null : current
        ))
        // The operator's own message always comes into view, even after reading earlier ones.
        follow.jumpToLatest()
      })
  }

  const openConversation = (conversationId: string): void => {
    // An idle conversation may have new messages from another tab. A running turn already polls.
    if (conversationId !== conversation.conversationId || !responding) conversation.open(conversationId)
    // The chosen entry closes with History, so focus moves once the conversation shows.
    flushSync(() => { setShowHistory(false) })
    historyButtonRef.current?.focus()
  }

  const startNewConversation = (): void => {
    conversation.startNew()
    // From the header with History closed, focus stays on the button.
    if (!showHistory) return
    flushSync(() => { setShowHistory(false) })
    focusAgentMessageBox()
  }

  return (
    <div className={styles.root}>
      <div className={styles.header}>
        <SparkleRegular className={styles.mark} aria-hidden="true" />
        <h2 className={styles.title}>Agent</h2>
        <div className={styles.chip}>
          <ChatTargetPicker target={chosenTarget} targets={pickerTargets} loading={pickerLoading} error={pickerError}
            disabled={responding} label="Agent target" help={HELP_DEFINITIONS.agentTarget}
            emptyLabel={nothingRegistered ? 'No targets registered' : 'No agent targets'} compact
            tourAnchor={null}
            disabledReason={(item: TargetInstance) => excludedReasons.get(item.target_registry_name)}
            onSelect={(next: TargetInstance | null) => { setPreferences({ target: next ? targetReference(next) : null }) }} />
        </div>
        <Tooltip content="New conversation" relationship="label">
          <Button
            appearance="subtle"
            size="small"
            icon={<AddRegular />}
            className={mergeClasses(styles.headerButton, styles.newConversation)}
            onClick={startNewConversation}
          />
        </Tooltip>
        <Tooltip content="History" relationship="label">
          <ToggleButton
            ref={fluentRef(historyButtonRef)}
            appearance="subtle"
            size="small"
            icon={<HistoryRegular />}
            checked={showHistory}
            className={styles.headerButton}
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
          {agent.error !== null && (
            <MessageBar intent="error" layout="multiline" className={styles.unavailable}>
              <MessageBarBody>
                <MessageBarTitle>Agent unavailable</MessageBarTitle>
                {agent.error}
              </MessageBarBody>
              <MessageBarActions>
                <Button className={styles.targetAction} disabled={agent.loading} onClick={agent.retry}>Retry</Button>
              </MessageBarActions>
            </MessageBar>
          )}
          {(targetsError || noAgentTargets) && (
            <div className={styles.targetBlock}>
              {targetsError ? (
                <Button className={styles.targetAction} onClick={registry.refresh}>Retry targets</Button>
              ) : (
                <>
                  {excludedCount > 0 && (
                    <Text as="p" size={200} className={styles.excluded}>
                      {excludedCount} {excludedCount === 1 ? "target can't" : "targets can't"} act as the agent.
                    </Text>
                  )}
                  <Button className={styles.targetAction} onClick={onOpenTargetSetup}>Register a target</Button>
                </>
              )}
            </div>
          )}
          <AgentConversation messages={conversation.messages} messageDetails={conversation.messageDetails}
            calls={conversation.calls} activeLookups={activeLookups} responding={responding}
            interrupted={conversation.interrupted} follow={follow}
            targets={targets} emptyText={emptyText} proposalActions={proposalActions}
            activeDecision={conversation.activeDecision} />
          {conversation.error && (
            <MessageBar intent="error" layout="multiline" className={styles.notice}>
              <MessageBarBody>{conversation.error}</MessageBarBody>
            </MessageBar>
          )}
          {readOnly ? (
            <MessageBar intent="info" layout="multiline" className={styles.notice}>
              <MessageBarBody>{readOnlyText}</MessageBarBody>
            </MessageBar>
          ) : (
            <AgentComposer sendBlockedReason={sendBlockedReason} onSend={send} responding={responding} page={page}
              revisionLabel={revision?.label}
              onStop={conversation.activeTurn && !conversation.unreachable ? () => { void conversation.stop() } : undefined} />
          )}
        </>
      )}
    </div>
  )
}
