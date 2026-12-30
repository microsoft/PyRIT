import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type FocusEvent, type ReactNode } from 'react'
import {
  Text,
  Avatar,
  tokens,
  MessageBar,
  MessageBarBody,
  Button,
  Badge,
  Menu,
  MenuItem,
  MenuList,
  MenuPopover,
  MenuTrigger,
  Popover,
  PopoverSurface,
  PopoverTrigger,
  Tab,
  TabList,
  Tooltip,
  Spinner,
  mergeClasses,
} from '@fluentui/react-components'
import {
  ArrowDownloadRegular,
  BranchForkRegular,
  ChevronDownRegular,
  ChevronUpRegular,
  InfoRegular,
  MoreHorizontalRegular,
  OpenRegular,
} from '@fluentui/react-icons'
import MarkdownContent from '@/components/Markdown/MarkdownContent'
import MediaPreview from '@/components/Media/MediaPreview'
import { useFollowLatest } from '@/hooks/useFollowLatest'
import { useOverflow } from '@/hooks/useOverflow'
import { mediaApi } from '@/services/api'

import type { DisplayScore, Message, MessageAttachment } from '@/types'
import { scoreSummaryFromBackendScore, scoreSummaryValue } from '@/utils/scoreSummary'

import { useMessageListStyles } from './MessageList.styles'
import { formatStructuredMessage, getRenderMessagePieces } from './messageViewModel'
import ScoreDetails from './ScoreDetails'
import { fluentRef } from '@/utils/fluentRef'

interface MessageListProps {
  onEditConversation?: (() => void) | undefined
  /** Stable identity for the conversation; isolates transient download errors across switches. */
  conversationId?: string | null
  messages: Message[]
  /** Copy this message to the input box of the current conversation */
  onCopyToInput?: (messageIndex: number) => void
  copyToInputDisabledReason?: string | undefined
  onCopyToNewConversation?: (messageIndex: number) => void
  onCopyToNewAttack?: ((messageIndex: number) => void) | undefined
  onUseInTechnique?: ((messageIndex: number) => void) | undefined
  copyConversationDisabled?: boolean
  copyConversationDisabledReason?: string | undefined
  newConversationDisabledReason?: string | undefined
  getBranchConversationDisabledReason?: (messageIndex: number) => string | undefined
  getBranchConversationDescription?: (messageIndex: number) => string | undefined
  /** True while loading a historical attack's messages */
  isLoading?: boolean
  /** Saved evidence uses one scroll surface with its controls on narrow screens. */
  savedEvidence?: boolean
  /** Announce new live/manual messages, not an initial page of historical evidence. */
  announceUpdates?: boolean
  /** Only show temperature evidence when the viewed target supports runtime temperature. */
  showGenerationInfo?: boolean
  /** Endpoint of the active target, displayed in target error bubbles. */
  targetEndpoint?: string | null | undefined
  /** Conversation-wide default: render message text as Markdown. */
  globalMarkdown?: boolean
  /** Reloads the conversation so a failed media preview gets a freshly signed URL. */
  onReloadMedia?: (() => Promise<void>) | undefined
}

function scoreDisplayValue(score: DisplayScore): string {
  return scoreSummaryValue(scoreSummaryFromBackendScore(score))
}

function scoreDisplayLabel(score: DisplayScore): string {
  return `${score.is_objective_score ? 'Final score' : 'Score'}: ${scoreDisplayValue(score)}`
}

function MessageScore({ score, groupId, scoreIndex }: { score: DisplayScore; groupId: string | number; scoreIndex: number }) {
  const styles = useMessageListStyles()
  const displayValue = scoreDisplayValue(score)
  const displayLabel = scoreDisplayLabel(score)

  return (
    <Popover withArrow>
      <Tooltip content={displayLabel} relationship="description" withArrow>
        <PopoverTrigger disableButtonEnhancement>
          <Button
            appearance="subtle"
            size="small"
            className={styles.scoreChip}
            aria-label={`Score ${displayValue} from ${score.scorer_type}${score.is_objective_score ? ', objective score' : ''}${score.sourceLabel ? `, ${score.sourceLabel}` : ''}`}
            data-testid={`message-score-${groupId}-${scoreIndex}`}
          >
            <Badge appearance="tint" color="brand" size="medium" className={styles.scoreChipValue}>
              {displayLabel}
            </Badge>
          </Button>
        </PopoverTrigger>
      </Tooltip>
      <PopoverSurface>
        <ScoreDetails score={scoreSummaryFromBackendScore(score)} testId={`message-score-details-${groupId}-${scoreIndex}`} />
      </PopoverSurface>
    </Popover>
  )
}

interface ScoreOverflowMenuItemProps {
  score: DisplayScore
  label: string
  onSelect: (scoreId: string) => void
}

function ScoreOverflowMenuItem({ score, label, onSelect }: ScoreOverflowMenuItemProps) {
  const styles = useMessageListStyles()

  return (
    <MenuItem
      className={styles.scoreMenuItem}
      aria-label={label}
      onClick={() => onSelect(score.id)}
    >
      {label}
    </MenuItem>
  )
}

interface ScoreOverflowMenuProps {
  scores: DisplayScore[]
  orderedScores: DisplayScore[]
  onSelect: (scoreId: string) => void
}

// Keep these measurements synchronized with scoreTab, scoreTabs.columnGap,
// and scoreOverflowButton in MessageList.styles.ts.
const SCORE_TAB_WIDTH_PX = 152
const SCORE_TAB_GAP_PX = 4
const SCORE_OVERFLOW_BUTTON_WIDTH_PX = 112

function scoreTabLabel({
  score,
  orderedScores,
}: {
  score: DisplayScore
  orderedScores: DisplayScore[]
}): string {
  if (score.is_objective_score) return 'Final Score'
  return `Score ${orderedScores.indexOf(score) + 1}`
}

function getScoreOverflowLabels(
  scores: DisplayScore[],
  orderedScores: DisplayScore[],
): string[] {
  const baseLabels = scores.map((score) => {
    const categories = score.score_category?.filter(Boolean) ?? []
    return [
      scoreTabLabel({ score, orderedScores }),
      score.scorer_type,
      scoreDisplayValue(score),
      categories.length > 0 ? `Categories: ${categories.join(', ')}` : '',
    ].filter(Boolean).join(' · ')
  })
  const labelCounts = new Map<string, number>()
  baseLabels.forEach((label) => labelCounts.set(label, (labelCounts.get(label) ?? 0) + 1))

  const labelOrdinals = new Map<string, number>()
  return baseLabels.map((label) => {
    const count = labelCounts.get(label) ?? 1
    if (count === 1) return label
    const ordinal = (labelOrdinals.get(label) ?? 0) + 1
    labelOrdinals.set(label, ordinal)
    return `${label} · ${ordinal} of ${count}`
  })
}

function ScoreOverflowMenu({ scores, orderedScores, onSelect }: ScoreOverflowMenuProps) {
  const styles = useMessageListStyles()
  const labels = getScoreOverflowLabels(scores, orderedScores)

  return (
    <Menu>
      <MenuTrigger disableButtonEnhancement>
        <Button
          appearance="subtle"
          size="small"
          icon={<MoreHorizontalRegular />}
          className={styles.scoreOverflowButton}
          aria-label={`More scores, ${scores.length} hidden`}
          onPointerDown={(event) => event.stopPropagation()}
          onClick={(event) => event.stopPropagation()}
        >
          More scores
        </Button>
      </MenuTrigger>
      <MenuPopover>
        <MenuList>
          {scores.map((score, index) => (
            <ScoreOverflowMenuItem
              key={score.id}
              score={score}
              label={labels[index] ?? ''}
              onSelect={onSelect}
            />
          ))}
        </MenuList>
      </MenuPopover>
    </Menu>
  )
}

function getVisibleScores(
  orderedScores: DisplayScore[],
  selectedScoreId: string,
  visibleCount: number
): DisplayScore[] {
  const initialVisibleScores = orderedScores.slice(0, visibleCount)
  if (
    initialVisibleScores.some((score) => score.id === selectedScoreId)
    || initialVisibleScores.length === orderedScores.length
  ) {
    return initialVisibleScores
  }

  const selectedScore = orderedScores.find((score) => score.id === selectedScoreId)
  return selectedScore
    ? [...initialVisibleScores.slice(0, -1), selectedScore]
    : initialVisibleScores
}

function getDisplayedScore(scores: DisplayScore[]): DisplayScore {
  const objectiveScores = scores.filter((score) => score.is_objective_score)
  const displayCandidates = objectiveScores.length > 0 ? objectiveScores : scores

  return displayCandidates.reduce((latestScore, score) => (
    new Date(score.timestamp).getTime() > new Date(latestScore.timestamp).getTime()
      ? score
      : latestScore
  ))
}

/**
 * Renders a single score chip or, for multiple scores, a stacked trigger whose
 * popover uses tabs to switch the visible score details.
 */
function MessageScores({ scores, groupId }: { scores: DisplayScore[]; groupId: string | number }) {
  const styles = useMessageListStyles()
  const displayedScore = getDisplayedScore(scores)
  const [pickedScore, setPickedScore] = useState<{ displayedId: string; scoreId: string } | null>(null)
  // A tab pick lasts only while the same score is displayed; drop it when another takes over (a human score, say).
  if (pickedScore && pickedScore.displayedId !== displayedScore.id) {
    setPickedScore(null)
  }
  const selectedScoreId = pickedScore?.scoreId ?? displayedScore.id
  const setSelectedScoreId = (scoreId: string) => setPickedScore({ displayedId: displayedScore.id, scoreId })
  const [visibleCount, setVisibleCount] = useState(Infinity)
  const [isScorePopoverOpen, setIsScorePopoverOpen] = useState(false)
  const tabBarRef = useRef<HTMLDivElement>(null)
  const selectedTabRef = useRef<HTMLButtonElement>(null)
  const selectedScore = scores.find((score) => score.id === selectedScoreId) ?? displayedScore
  const selectedIndex = scores.indexOf(selectedScore)
  const orderedScores = useMemo(
    () => [
      ...scores.filter((score) => score.is_objective_score),
      ...scores.filter((score) => !score.is_objective_score),
    ],
    [scores]
  )
  const visibleScores = getVisibleScores(orderedScores, selectedScore.id, visibleCount)
  const overflowScores = orderedScores.filter(
    (score) => !visibleScores.some((visibleScore) => visibleScore.id === score.id)
  )

  useEffect(() => {
    if (isScorePopoverOpen) {
      selectedTabRef.current?.focus()
    }
  }, [isScorePopoverOpen, selectedScore.id])

  useLayoutEffect(() => {
    const tabBar = tabBarRef.current
    if (!tabBar) return

    const measure = () => {
      if (tabBar.clientWidth === 0) {
        setVisibleCount(Infinity)
        return
      }

      const totalTabWidth = (
        orderedScores.length * SCORE_TAB_WIDTH_PX
        + Math.max(orderedScores.length - 1, 0) * SCORE_TAB_GAP_PX
      )
      if (totalTabWidth <= tabBar.clientWidth) {
        setVisibleCount(orderedScores.length)
        return
      }

      const availableWidth = (
        tabBar.clientWidth
        - SCORE_OVERFLOW_BUTTON_WIDTH_PX
        - SCORE_TAB_GAP_PX
      )
      const fittingCount = Math.max(
        Math.min(2, orderedScores.length),
        Math.floor(
          (availableWidth + SCORE_TAB_GAP_PX)
          / (SCORE_TAB_WIDTH_PX + SCORE_TAB_GAP_PX)
        )
      )
      setVisibleCount(fittingCount)
    }

    const observer = new ResizeObserver(measure)
    observer.observe(tabBar)
    measure()
    return () => observer.disconnect()
  }, [isScorePopoverOpen, orderedScores, selectedScore.id])

  if (scores.length === 1) {
    return (
      <div className={styles.scoreList}>
        <MessageScore score={selectedScore} groupId={groupId} scoreIndex={selectedIndex} />
      </div>
    )
  }

  return (
    <div className={styles.scoreList}>
      <Popover
        withArrow
        open={isScorePopoverOpen}
        unstable_disableAutoFocus
        onOpenChange={(_event: unknown, data: { open: boolean }) => setIsScorePopoverOpen(data.open)}
      >
        <Tooltip content={scoreDisplayLabel(displayedScore)} relationship="description" withArrow>
          <PopoverTrigger disableButtonEnhancement>
            <Button
              appearance="subtle"
              size="small"
              className={styles.stackedScoreButton}
              aria-label={`View ${scores.length} scores, displayed score ${scoreDisplayValue(displayedScore)} from ${displayedScore.scorer_type}${displayedScore.is_objective_score ? ', objective score' : ''}${displayedScore.sourceLabel ? `, ${displayedScore.sourceLabel}` : ''}`}
              data-testid={`message-score-stack-${groupId}`}
            >
              <span className={styles.scoreStack} aria-hidden="true">
                <span className={styles.scoreStackOvalBack} />
                <span className={styles.scoreStackOvalMiddle} />
                <span className={styles.scoreStackOvalFront}>
                  {scoreDisplayLabel(displayedScore)}
                </span>
              </span>
            </Button>
          </PopoverTrigger>
        </Tooltip>
        <PopoverSurface className={styles.multiScorePopover}>
          <div ref={tabBarRef} className={styles.scoreTabBar} data-score-tab-bar>
            <TabList
              selectedValue={selectedScore.id}
              onTabSelect={(_event: unknown, data: { value: unknown }) => setSelectedScoreId(String(data.value))}
              selectTabOnFocus={false}
              size="small"
              className={styles.scoreTabs}
              aria-label="Scores"
            >
              {visibleScores.map((score) => {
                const scoreIndex = scores.indexOf(score)
                const scoreContext = `${
                  score.is_objective_score ? 'Final score from' : 'Score from'
                } ${score.scorer_type}: ${scoreDisplayValue(score)}`
                return (
                  <Tooltip
                    key={score.id}
                    content={scoreContext}
                    relationship="description"
                    withArrow
                  >
                    <Tab
                      ref={fluentRef(score.id === selectedScore.id ? selectedTabRef : undefined)}
                      value={score.id}
                      id={`message-score-tab-${groupId}-${scoreIndex}`}
                      aria-label={scoreContext}
                      aria-controls={`message-score-panel-${groupId}`}
                      className={styles.scoreTab}
                      data-testid={`message-score-tab-${groupId}-${scoreIndex}`}
                    >
                      <span className={styles.scoreTabValue}>
                        {scoreTabLabel({ score, orderedScores })}
                      </span>
                    </Tab>
                  </Tooltip>
                )
              })}
            </TabList>
            {overflowScores.length > 0 && (
              <ScoreOverflowMenu
                scores={overflowScores}
                orderedScores={orderedScores}
                onSelect={setSelectedScoreId}
              />
            )}
          </div>
          <div
            role="tabpanel"
            id={`message-score-panel-${groupId}`}
            aria-labelledby={`message-score-tab-${groupId}-${selectedIndex}`}
          >
            <ScoreDetails score={scoreSummaryFromBackendScore(selectedScore)} testId={`message-score-details-${groupId}-${selectedIndex}`} />
          </div>
        </PopoverSurface>
      </Popover>
    </div>
  )
}

function splitErrorDescription(description?: string): { summary: string; traceback: string } {
  if (!description) return { summary: '', traceback: '' }
  const lines = description.split(/\r?\n/)
  const firstNonEmptyIndex = lines.findIndex((line: string) => line.trim().length > 0)
  if (firstNonEmptyIndex === -1) return { summary: '', traceback: '' }
  return {
    summary: lines[firstNonEmptyIndex]?.trim() ?? '',
    traceback: lines.slice(firstNonEmptyIndex + 1).join('\n').trim(),
  }
}

interface ErrorTracebackProps {
  traceback: string
  label: string
  testId: string
}

function ErrorTraceback({ traceback, label, testId }: ErrorTracebackProps) {
  const styles = useMessageListStyles()
  const tracebackId = useId()
  const [expanded, setExpanded] = useState(false)

  return (
    <div className={styles.errorTracebackContainer}>
      <Button
        appearance="transparent"
        size="small"
        className={styles.errorTracebackToggle}
        icon={expanded ? <ChevronUpRegular /> : <ChevronDownRegular />}
        iconPosition="after"
        aria-expanded={expanded}
        aria-controls={tracebackId}
        aria-label={`${expanded ? 'Hide' : 'Show'} traceback for ${label}`}
        data-testid={testId}
        onClick={() => setExpanded((current: boolean) => !current)}
      >
        {expanded ? 'Hide traceback' : 'Show traceback'}
      </Button>
      {expanded && (
        <pre
          id={tracebackId}
          className={styles.errorTracebackBlock}
          data-testid={`${testId}-content`}
        >
          {traceback}
        </pre>
      )}
    </div>
  )
}

interface CollapsibleMessageContentProps {
  children: ReactNode
  label: string
  testId: string
  /** Called when the reader opens or closes the message, so the transcript keeps their place. */
  onReaderResize: () => void
}

function CollapsibleMessageContent({ children, label, testId, onReaderResize }: CollapsibleMessageContentProps) {
  const styles = useMessageListStyles()
  const contentId = useId()
  const contentRef = useRef<HTMLDivElement>(null)
  const focusTargetRef = useRef<HTMLElement>(null)
  const [expanded, setExpanded] = useState(false)
  const { containerRef: previewRef, overflowing } = useOverflow({
    axis: 'vertical',
    contentRef,
    enabled: !expanded,
  })

  useLayoutEffect(() => {
    if (!expanded) return
    focusTargetRef.current?.scrollIntoView({ block: 'nearest' })
    focusTargetRef.current = null
  }, [expanded])

  return (
    <>
      <div
        id={contentId}
        ref={previewRef}
        data-testid="message-preview"
        className={!expanded
          ? mergeClasses(styles.messagePreview, overflowing && styles.messagePreviewFade)
          : undefined}
        onFocusCapture={(event: FocusEvent<HTMLDivElement>) => {
          // Pointer focus must not move the control before its click completes.
          if (!expanded && overflowing && event.target.matches(':focus-visible')) {
            focusTargetRef.current = event.target
            onReaderResize()
            setExpanded(true)
          }
        }}
      >
        <div ref={contentRef}>{children}</div>
      </div>
      {(overflowing || expanded) && (
        <Button
          appearance="transparent"
          size="small"
          className={styles.messageExpandButton}
          icon={expanded ? <ChevronUpRegular /> : <ChevronDownRegular />}
          iconPosition="after"
          aria-expanded={expanded}
          aria-controls={contentId}
          aria-label={`${expanded ? 'Show less' : 'Show more'} of ${label}`}
          data-testid={testId}
          onClick={() => {
            onReaderResize()
            setExpanded((current: boolean) => !current)
          }}
        >
          {expanded ? 'Show less' : 'Show more'}
        </Button>
      )}
    </>
  )
}

export default function MessageList({
  conversationId, messages, onCopyToInput, onCopyToNewConversation, onCopyToNewAttack, onUseInTechnique, copyConversationDisabled = false,
  copyConversationDisabledReason,
  newConversationDisabledReason, getBranchConversationDisabledReason, getBranchConversationDescription, copyToInputDisabledReason,
  isLoading, savedEvidence = false, announceUpdates = !savedEvidence, showGenerationInfo = false, targetEndpoint, globalMarkdown = false, onEditConversation,
  onReloadMedia,
}: MessageListProps) {
  const styles = useMessageListStyles()
  // Historical pages keep their reading position; live/manual transcripts follow near the end.
  // The list only mounts once loading ends, so that change must count as new content too.
  const { ref: listRef, onScroll: handleListScroll, stopFollowing } = useFollowLatest<HTMLDivElement>({
    content: isLoading ? null : messages, enabled: !savedEvidence,
  })
  const copyMenuId = useId()
  const isCopyConversationDisabled = copyConversationDisabled || Boolean(copyConversationDisabledReason)
  const [downloadErrors, setDownloadErrors] = useState<Record<string, string>>({})
  const activeDownloads = useRef(new Set<string>())
  const [pendingDownloads, setPendingDownloads] = useState<Set<string>>(new Set())

  const handleDownload = async (att: MessageAttachment, downloadKey: string) => {
    if (activeDownloads.current.has(downloadKey)) return
    activeDownloads.current.add(downloadKey)
    setPendingDownloads(new Set(activeDownloads.current))
    setDownloadErrors((current) =>
      Object.fromEntries(Object.entries(current).filter(([key]) => key !== downloadKey)),
    )

    try {
      // Convert the URL (data URI or same-origin) to a Blob, then create
      // an object URL so the browser reliably triggers a file download.
      const resp = await mediaApi.fetchFile(att.url)
      if (!resp.ok) {
        throw new Error(`Media download failed with HTTP ${resp.status}`)
      }
      const blob = await resp.blob()
      const objectUrl = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = objectUrl
      link.download = att.name
      document.body.appendChild(link)
      link.click()
      document.body.removeChild(link)
      URL.revokeObjectURL(objectUrl)
    } catch {
      // Keep the download action available so the user can retry.
      setDownloadErrors((current) => ({ ...current, [downloadKey]: 'Download failed. Please try again.' }))
    } finally {
      activeDownloads.current.delete(downloadKey)
      setPendingDownloads(new Set(activeDownloads.current))
    }
  }

  if (isLoading) {
    return (
      <div className={mergeClasses(styles.emptyState, savedEvidence && styles.savedEvidenceBody)} data-testid="loading-state">
        <Spinner size="medium" label="Loading conversation..." />
      </div>
    )
  }

  if (messages.length === 0) {
    return (
      <div className={mergeClasses(styles.emptyState, savedEvidence && styles.savedEvidenceBody)} data-testid="message-list" onDoubleClick={onEditConversation}>
        <Text size={300} style={{ color: tokens.colorNeutralForeground3 }}>
          There are no messages in this conversation yet.
        </Text>
      </div>
    )
  }

  return (
    <div ref={listRef} className={mergeClasses(styles.root, savedEvidence && styles.savedEvidenceBody)} data-testid="message-list"
      role={announceUpdates ? 'log' : undefined} aria-live={announceUpdates ? 'polite' : undefined}
      aria-relevant={announceUpdates ? 'additions text' : undefined} aria-atomic={announceUpdates ? false : undefined}
      onScroll={handleListScroll} onDoubleClick={(event) => {
      if (event.target instanceof Element && event.target.closest('button, a, input, textarea, select, audio, video, [role="button"]')) return
      onEditConversation?.()
    }}>
      {messages.map((message, index) => {
        const branchDisabledReason = copyConversationDisabledReason ?? newConversationDisabledReason ?? getBranchConversationDisabledReason?.(index)
        const isUser = message.role === 'user'
        const isSimulated = message.role === 'simulated_assistant' || message.role === 'simulated_tool'
        const timestamp = new Date(message.timestamp).toLocaleTimeString()
        const temperatureLabel = showGenerationInfo ? message.generationDescription : undefined
        const temperatureDetails = showGenerationInfo ? message.generationDetails : undefined
        const avatarName = message.role === 'simulated_tool' ? 'Simulated Tool'
          : isUser ? 'User' : isSimulated ? 'Simulated'
          : message.role === 'system' ? 'System' : message.role === 'tool' ? 'Tool'
            : message.role === 'developer' ? 'Developer' : 'Assistant'
        const messageLabel = `${avatarName.toLowerCase()} message ${index + 1}`
        const renderPieces = getRenderMessagePieces(message, index)
        const errorDetails = message.error ? splitErrorDescription(message.error.description) : null

        return (
          <div
            key={message.sequence == null ? `index:${index}` : `sequence:${message.sequence}`}
            className={mergeClasses(styles.message, isUser && styles.userMessage)}
          >
            <Avatar
              name={avatarName}
              color={isUser ? 'colorful' : isSimulated ? 'steel' : 'brand'}
            />
            <div
              className={mergeClasses(
                styles.messageContent,
                isUser && styles.userMessageContent,
                Boolean(message.error) && styles.errorMessageContent,
              )}
              data-testid={`message-bubble-${index}`}
            >
              {/* Error rendering */}
              {message.error && errorDetails && (
                <div className={styles.errorContainer}>
                  <MessageBar intent="error">
                    <MessageBarBody>
                      <div className={styles.errorSummaryRow}>
                        <Text weight="semibold">{message.error.type}</Text>
                        {errorDetails.summary && (
                          <Text className={styles.errorDetails}>: {errorDetails.summary}</Text>
                        )}
                      </div>
                      {targetEndpoint && (
                        <Text
                          size={200}
                          className={styles.errorEndpoint}
                          block
                          data-testid={`message-${index}-error-endpoint`}
                        >
                          Target endpoint: {targetEndpoint}
                        </Text>
                      )}
                      {errorDetails.traceback && (
                        <ErrorTraceback
                          key={`${conversationId ?? ''}:${index}`}
                          traceback={errorDetails.traceback}
                          label={messageLabel}
                          testId={`toggle-message-${index}-traceback-btn`}
                        />
                      )}
                    </MessageBarBody>
                  </MessageBar>
                </div>
              )}

              {/* Reasoning summaries (model thinking) */}
              {message.reasoningSummaries && message.reasoningSummaries.length > 0 && (
                <div className={styles.reasoningContainer} data-testid="reasoning-summary">
                  <div className={styles.reasoningLabel}>Reasoning</div>
                  {message.reasoningSummaries.map((summary: string, i: number) => (
                    <CollapsibleMessageContent
                      key={`${conversationId ?? ''}:${i}`}
                      label={`${messageLabel}, reasoning summary ${i + 1}`}
                      testId={`toggle-message-${index}-reasoning-${i}-btn`}
                      onReaderResize={stopFollowing}
                    >
                      <Text className={styles.reasoningText} block>
                        {summary}
                      </Text>
                    </CollapsibleMessageContent>
                  ))}
                </div>
              )}

              {/* Original value – shown only when it differs from converted */}
              {(message.originalContent || message.originalAttachments) && (
                <div className={styles.originalSection} data-testid="original-section">
                  <div className={styles.sectionLabel}>Original</div>
                  {message.originalContent && (
                    <CollapsibleMessageContent
                      key={conversationId}
                      label={`${messageLabel}, original text`}
                      testId={`toggle-message-${index}-original-btn`}
                      onReaderResize={stopFollowing}
                    >
                      <Text className={styles.originalText}>{message.originalContent}</Text>
                    </CollapsibleMessageContent>
                  )}
                  {message.originalAttachments && message.originalAttachments.length > 0 && (
                    <div className={styles.attachmentsContainer}>
                      {message.originalAttachments.map((att, i) => (
                        <div key={i} className={styles.attachmentItem}>
                          {att.type === 'image' && <MediaPreview type="image" src={att.url} alt={att.name} className={styles.attachmentPreview} hiddenClassName={styles.attachmentPreviewHidden} containerClassName={styles.imageContainer} spinnerClassName={styles.imageSpinner} onReload={onReloadMedia} />}
                          {att.type === 'video' && <MediaPreview type="video" src={att.url} className={styles.videoPreview} onReload={onReloadMedia} />}
                          {att.type === 'audio' && <MediaPreview type="audio" src={att.url} className={styles.audioPreview} onReload={onReloadMedia} />}
                          {att.type === 'file' && <div className={styles.attachmentFile}><Text size={200}>📄 {att.name}</Text></div>}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* Divider + Converted label – only shown when there is an original section */}
              {(message.originalContent || message.originalAttachments) && (
                <>
                  <div className={styles.sectionDivider} />
                  <Tooltip content="Only the converted value was sent to the target" relationship="description">
                    <div className={styles.convertedLabel} data-testid="converted-label">Converted</div>
                  </Tooltip>
                </>
              )}

              {/* Converted pieces in backend order, each with only its own scores. */}
              {renderPieces.length > 0 && (
                <div className={styles.displayPiecesContainer}>
                  {renderPieces.map(({ piece, groupId, markdownTestId }) => {
                    if (piece.type === 'text') {
                      const formatted = !message.isLoading && !globalMarkdown && !isUser
                        ? formatStructuredMessage(piece.content)
                        : null
                      return (
                        <div
                          key={piece.pieceId}
                          className={styles.pieceRow}
                          data-testid={`message-piece-${index}-${piece.pieceIndex}`}
                        >
                          <CollapsibleMessageContent
                            key={conversationId}
                            label={`${messageLabel}, text piece ${piece.pieceIndex + 1}`}
                            testId={`toggle-message-${index}-piece-${piece.pieceIndex}-btn`}
                            onReaderResize={stopFollowing}
                          >
                            {message.isLoading ? (
                              <Text className={styles.loadingEllipsis}>{piece.content}</Text>
                            ) : globalMarkdown ? (
                              <MarkdownContent content={piece.content} testId={markdownTestId} />
                            ) : formatted !== null ? (
                              <pre
                                className={styles.messageJsonBlock}
                                data-testid={message.displayPieces
                                  ? `message-json-${index}-${piece.pieceIndex}`
                                  : `message-json-${index}`}
                              >
                                {formatted}
                              </pre>
                            ) : (
                              <Text className={styles.messageText}>{piece.content}</Text>
                            )}
                          </CollapsibleMessageContent>
                          <div className={styles.scoreControls}>
                            {piece.scores && piece.scores.length > 0 && (
                              <MessageScores scores={piece.scores} groupId={groupId} />
                            )}
                          </div>
                        </div>
                      )
                    }

                    const att = piece.attachment
                    return (
                      <div
                        key={piece.pieceId}
                        className={styles.attachmentItem}
                        data-testid={`message-piece-${index}-${piece.pieceIndex}`}
                      >
                        {att?.type === 'image' && att.url && (
                          <MediaPreview
                            type="image"
                            src={att.url}
                            alt={att.name}
                            className={styles.attachmentPreview}
                            hiddenClassName={styles.attachmentPreviewHidden}
                            containerClassName={styles.imageContainer}
                            spinnerClassName={styles.imageSpinner}
                            onReload={onReloadMedia}
                          />
                        )}
                        {att?.type === 'video' && att.url && (
                          <MediaPreview type="video" src={att.url} className={styles.videoPreview} onReload={onReloadMedia} />
                        )}
                        {att?.type === 'audio' && att.url && (
                          <MediaPreview type="audio" src={att.url} className={styles.audioPreview} onReload={onReloadMedia} />
                        )}
                        {att?.type === 'file' && (
                          <div className={styles.attachmentFile}>
                            <Text size={200} className={styles.attachmentFileName}>📄 {att.name}</Text>
                            {att.url && (
                              <Tooltip content="Open in new tab" relationship="label">
                                <a
                                  href={att.url}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className={styles.attachmentOpenLink}
                                  data-testid={`attachment-open-${index}-${piece.pieceIndex}`}
                                >
                                  <OpenRegular fontSize={14} />
                                  <span>Open</span>
                                </a>
                              </Tooltip>
                            )}
                          </div>
                        )}
                        <div className={styles.scoreControls}>
                          {piece.scores && piece.scores.length > 0 && (
                            <MessageScores scores={piece.scores} groupId={groupId} />
                          )}
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}
              {!message.isLoading && !message.error && (
                <div className={styles.messageActions} data-testid={`message-actions-${index}`}>
                  {onCopyToInput && (
                    <Menu>
                      <MenuTrigger disableButtonEnhancement>
                        <Button
                          appearance="subtle"
                          size="small"
                          icon={<BranchForkRegular />}
                          data-testid={`copy-to-input-btn-${index}`}
                          className={styles.messageActionButton}
                          aria-label="Copy or Branch"
                        >Copy or Branch</Button>
                      </MenuTrigger>
                      <MenuPopover><MenuList>
                        <MenuItem className={styles.copyMenuItem} disabled={Boolean(copyToInputDisabledReason)}
                          onClick={() => { if (!copyToInputDisabledReason) onCopyToInput(index) }}
                          aria-label="Copy to next message" aria-describedby={`${copyMenuId}-${index}-prompt`}
                          subText={{ id: `${copyMenuId}-${index}-prompt`,
                            children: copyToInputDisabledReason ?? 'Copy only this message to the prompt box.' }}>
                          Copy to next message
                        </MenuItem>
                        <MenuItem className={styles.copyMenuItem} disabled={!onCopyToNewConversation || isCopyConversationDisabled || Boolean(branchDisabledReason)}
                          aria-label="Branch conversation" aria-describedby={`${copyMenuId}-${index}-conversation`}
                          subText={{ id: `${copyMenuId}-${index}-conversation`,
                            children: `${getBranchConversationDescription?.(index) ?? 'Copy history including this turn into the same attack.'}${branchDisabledReason ? ` ${branchDisabledReason}` : ''}` }}
                          onClick={() => onCopyToNewConversation?.(index)}>Branch conversation</MenuItem>
                        <MenuItem className={styles.copyMenuItem} disabled={!onCopyToNewAttack || isCopyConversationDisabled}
                          aria-label="Branch attack" aria-describedby={`${copyMenuId}-${index}-attack`}
                          subText={{ id: `${copyMenuId}-${index}-attack`, children: copyConversationDisabledReason
                            ?? 'Copy history including this turn into a new attack (i.e., separate group of conversations).' }}
                          onClick={() => onCopyToNewAttack?.(index)}>Branch attack</MenuItem>
                        {onUseInTechnique && <MenuItem className={styles.copyMenuItem} disabled={isCopyConversationDisabled}
                          aria-label="Use in scan" aria-describedby={`${copyMenuId}-${index}-scan`}
                          subText={{ id: `${copyMenuId}-${index}-scan`, children: copyConversationDisabledReason
                            ?? 'Apply a PyRIT attack technique after prepending history including this turn.' }}
                          onClick={() => onUseInTechnique(index)}>Use in scan</MenuItem>}
                      </MenuList></MenuPopover>
                    </Menu>
                  )}

                  {/* Download: non-text media only */}
                  {!isUser && message.attachments && message.attachments.filter(a => a.type !== 'file' && a.url).map((att, ai) => {
                    // Key download state to the message and attachment, not their array positions.
                    // MessageList can remain mounted while the user switches conversations.
                    const downloadKey = JSON.stringify([
                      conversationId ?? null,
                      message.timestamp,
                      message.role,
                      message.content,
                      att.url,
                      att.name,
                    ])
                    return (
                      <div key={downloadKey}>
                        <Tooltip content={`Download ${att.name}`} relationship="label">
                          <Button
                            appearance="subtle"
                            size="small"
                            icon={<ArrowDownloadRegular />}
                            disabled={pendingDownloads.has(downloadKey)}
                            aria-busy={pendingDownloads.has(downloadKey)}
                            onClick={() => { void handleDownload(att, downloadKey) }}
                            data-testid={`download-btn-${index}-${ai}`}
                            className={styles.messageActionButton}
                          >
                            {downloadErrors[downloadKey] && 'Retry download'}
                          </Button>
                        </Tooltip>
                        {downloadErrors[downloadKey] && <div role="alert">{downloadErrors[downloadKey]}</div>}
                      </div>
                    )
                  })}

                </div>
              )}

              <div className={styles.messageFooter}>
                <Text className={styles.timestamp}>{timestamp}</Text>
                <div className={styles.footerDetails}>
                  {message.isPartial && (
                    <Tooltip content="More message pieces for this turn are not loaded." relationship="description">
                      <Badge appearance="tint" color="warning">Incomplete turn</Badge>
                    </Tooltip>
                  )}
                  <Text className={styles.role}>{message.role}</Text>
                  {(temperatureDetails || message.tokenUsageDetails) ? (
                    <Popover positioning="above-end">
                      <PopoverTrigger disableButtonEnhancement>
                        <Button appearance="transparent" size="small" icon={<InfoRegular />}
                          className={styles.messageActionButton} aria-label="Generation details" />
                      </PopoverTrigger>
                      <PopoverSurface className={styles.generationDetails} role="dialog" aria-label="Saved generation details">
                        {temperatureDetails && <Text block>{temperatureDetails}</Text>}
                        {message.tokenUsageDetails && <Text block>{message.tokenUsageDetails}</Text>}
                      </PopoverSurface>
                    </Popover>
                  ) : temperatureLabel && <Text size={100}>{temperatureLabel}</Text>}
                </div>
              </div>
            </div>
          </div>
        )
      })}
    </div>
  )
}
