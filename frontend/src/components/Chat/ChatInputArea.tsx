import { useState, useCallback, useEffect, useLayoutEffect, useRef, forwardRef, useImperativeHandle, type KeyboardEvent } from 'react'

import { Button, Caption1, MessageBar, MessageBarBody, MessageBarActions, Popover, PopoverSurface, PopoverTrigger, Tooltip, Text } from '@fluentui/react-components'
import { SendRegular, DismissRegular, InfoRegular, CopyRegular, WarningRegular, SettingsRegular, ArrowSyncRegular, ErrorCircleRegular } from '@fluentui/react-icons'

import type { AttackTargetResolutionStatus, ChatSendOutcome, ConvertedFileChip, MessageAttachment, MultiSendOptions, PieceConversion, RequestGenerationDraft, TargetInstance, UndoLastSendAction } from '@/types'
import { acceptsFileType, describeFileTypes, fileMimeType } from '@/utils/fileTypes'
import { isTargetResolutionBlocking } from '@/utils/targetIdentity'
import { useAttachmentUploads } from '@/hooks/useAttachmentUploads'

import { usePromptEditorStyles } from './PromptEditor.styles'
import PromptEditor from './PromptEditor'
import SystemPromptSetup from './SystemPromptSetup'
import MultiSendSettings from './MultiSendSettings'
import GenerationSettings from './GenerationSettings'
import { attachmentsFromFiles, PIECE_TYPE_TO_DATA_TYPE, withDraftIdentity } from './converterTypes'

const DISABLED_WARNING_HOVER_DELAY_MS = 700

interface StatusBannerProps {
  icon: React.ReactElement
  text: string
  buttonText?: string
  buttonIcon?: React.ReactElement
  onButtonClick?: (() => void) | undefined
  testId: string
  className: string
  textClassName: string
  buttonTestId?: string
  buttonClassName?: string
}

function StatusBanner({ icon, text, buttonText, buttonIcon, onButtonClick, testId, className, textClassName, buttonTestId, buttonClassName }: StatusBannerProps) {
  return (
    <div className={className} data-testid={testId}>
      {icon}
      <Text className={textClassName} size={300}>{text}</Text>
      {onButtonClick && buttonText && (
        <Button className={buttonClassName} appearance="primary"
          {...(buttonIcon ? { icon: buttonIcon } : {})}
          onClick={onButtonClick} data-testid={buttonTestId}>{buttonText}</Button>
      )}
    </div>
  )
}

interface TargetResolutionBannerProps {
  status: AttackTargetResolutionStatus
  activeTarget?: TargetInstance | null | undefined
  onRetry?: (() => void) | undefined
  onConfigureTarget?: (() => void) | undefined
  onUseAsTemplate?: (() => void) | undefined
  styles: ReturnType<typeof usePromptEditorStyles>
}

function TargetResolutionBanner({ status, activeTarget, onRetry, onConfigureTarget, onUseAsTemplate, styles }: TargetResolutionBannerProps) {
  if (status === 'loading') {
    return <StatusBanner className={styles.statusBanner} textClassName={styles.statusBannerText}
      icon={<ArrowSyncRegular fontSize={18} />} text="Verifying this attack's target before sending messages..."
      testId="target-resolution-loading-banner" />
  }
  if (status === 'error' || status === 'unavailable' || status === 'ambiguous') {
    const text = status === 'error'
      ? 'Target verification failed. Sending is disabled; human scores can still be changed by the same operator.'
      : status === 'unavailable'
        ? 'The target used by this attack is unavailable in the GUI. Sending is disabled; human scores can still be changed by the same operator.'
        : "Multiple registered targets have this attack's identity. Remove duplicate registrations, then retry."
    return <StatusBanner className={styles.statusBanner} textClassName={styles.statusBannerText}
      icon={<WarningRegular fontSize={18} />} text={text} buttonText="Retry" buttonIcon={<ArrowSyncRegular />}
      onButtonClick={onRetry} testId={`target-resolution-${status}-banner`}
      buttonTestId="retry-target-resolution-btn" buttonClassName={styles.touchTarget} />
  }
  if (status === 'legacy') {
    const canUseAsTemplate = Boolean(activeTarget)
    return <StatusBanner className={styles.statusBanner} textClassName={styles.statusBannerText}
      icon={<WarningRegular fontSize={18} />}
      text="This attack does not contain a complete target identity. Sending is disabled; human scores can still be changed by the same operator."
      buttonText={canUseAsTemplate ? 'Continue with your target' : 'Configure Target'}
      buttonIcon={canUseAsTemplate ? <CopyRegular /> : <SettingsRegular />}
      onButtonClick={canUseAsTemplate ? onUseAsTemplate : onConfigureTarget}
      testId="target-resolution-legacy-banner"
      buttonTestId={canUseAsTemplate ? 'use-as-template-btn' : 'configure-target-input-btn'}
      buttonClassName={styles.touchTarget} />
  }
  return null
}

function getUnsupportedAttachmentTypes(attachments: MessageAttachment[], activeTarget: TargetInstance | null | undefined): string[] {
  if (!activeTarget?.capabilities?.supported_input_modalities) return []
  const supported = new Set(activeTarget.capabilities.supported_input_modalities)
  return [...new Set(attachments.filter((attachment: MessageAttachment) => {
    const type = PIECE_TYPE_TO_DATA_TYPE[attachment.type]
    return type && !supported.has(type)
  }).map((attachment: MessageAttachment) => attachment.type))]
}

/** Explain which attached files the target's file types exclude; like PyRIT, the file extension decides the type. */
function getRefusedFileReason(attachments: MessageAttachment[], activeTarget: TargetInstance | null | undefined): string | null {
  const capabilities = activeTarget?.capabilities
  // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- capability payloads from mocks and older saved targets may omit the field
  if (!capabilities?.supported_input_modalities?.includes('binary_path')) return null
  const refused = attachments.filter((attachment: MessageAttachment) => attachment.type === 'file'
    && !acceptsFileType(capabilities.input_file_types, fileMimeType({ name: attachment.name, type: attachment.mimeType })))
  if (refused.length === 0) return null
  const accepts = capabilities.input_file_types?.length
    ? `accepts only these file types: ${describeFileTypes(capabilities.input_file_types)}` : 'accepts no files'
  return `This target ${accepts}. Remove ${refused.map((attachment: MessageAttachment) => attachment.name).join(', ')} to send.`
}

function getUnsupportedConverterOutputTypes(converterOutputDataTypes: string[], activeTarget: TargetInstance | null | undefined): string[] {
  if (!activeTarget?.capabilities?.supported_input_modalities) return []
  const supported = new Set(activeTarget.capabilities.supported_input_modalities)
  return [...new Set(converterOutputDataTypes.filter((type: string) => !supported.has(type)))]
}

export interface ChatInputAreaHandle {
  addAttachment: (attachment: MessageAttachment) => void
  addFiles: (files: File[]) => void
  setText: (text: string) => void
  restoreDraft: (text: string, attachments: MessageAttachment[], textMetadata?: Record<string, unknown>) => void
  /** Clear after transferring attachment ownership to a preserved draft. */
  detachDraft: () => void
  focus: () => void
  getDraftRevision: () => number
  getTextMetadata: () => Record<string, unknown> | undefined
}

interface ChatInputAreaProps {
  generationDraft?: RequestGenerationDraft
  onGenerationDraftChange?: (value: RequestGenerationDraft) => void
  undoLastSend?: UndoLastSendAction | undefined
  repeatDisabledReason?: string | undefined
  onSend: (
    originalValue: string,
    convertedValue: string | undefined,
    attachments: MessageAttachment[],
    options?: MultiSendOptions,
  ) => Promise<ChatSendOutcome>
  conversionRevisionKey?: string
  disabled?: boolean
  fileDropEnabled?: boolean
  disabledReasons?: string[]
  targetErrorReason?: string | undefined
  sendDisabled?: boolean
  sendDisabledReasons?: string[]
  activeTarget?: TargetInstance | null
  operatorLocked?: boolean
  crossTargetLocked?: boolean
  targetResolutionStatus?: AttackTargetResolutionStatus
  onRetryTargetResolution?: (() => void) | undefined
  onUseAsTemplate?: () => void
  attackOperator?: string | undefined
  onConfigureTarget?: () => void
  onBrowseSeedPrompts?: () => void
  onToggleConverterPanel: () => void
  isConverterPanelOpen: boolean
  onInputChange: (value: string) => void
  onAttachmentsChange: (attachments: MessageAttachment[]) => void
  convertedValue?: string | null
  originalValue?: string | null
  onClearConversion: () => void
  onClearAllConversions?: () => void
  onConvertedValueChange: (value: string) => void
  hasUnappliedPipeline?: boolean
  converterOutputDataTypes?: string[]
  mediaConversions?: Array<Pick<PieceConversion, 'pieceId' | 'convertedValue' | 'convertedDataType'>>
  onClearMediaConversion: (pieceId: string) => void
  convertedFileChip?: ConvertedFileChip | null
  onClearConvertedFileChip?: () => void
  showSystemPrompt?: boolean
  supportsSystemPrompt?: boolean
  systemPrompt?: string
  onSystemPromptChange?: (value: string) => void
  initialText?: string
  initialAttachments?: MessageAttachment[]
  initialTextMetadata?: Record<string, unknown>
}

const ChatInputArea = forwardRef<ChatInputAreaHandle, ChatInputAreaProps>(function ChatInputArea({
  onSend, conversionRevisionKey = '', disabled = false, fileDropEnabled = true, disabledReasons = [], targetErrorReason, sendDisabled = false, sendDisabledReasons = [], activeTarget,
  operatorLocked = false, crossTargetLocked = false,
  targetResolutionStatus = 'idle', onRetryTargetResolution, onUseAsTemplate, attackOperator, onConfigureTarget,
  onBrowseSeedPrompts,
  onToggleConverterPanel, isConverterPanelOpen, onInputChange, onAttachmentsChange,
  convertedValue, onClearConversion, onClearAllConversions, onConvertedValueChange,
  hasUnappliedPipeline = false, converterOutputDataTypes = [], mediaConversions = [], onClearMediaConversion, convertedFileChip,
  onClearConvertedFileChip, showSystemPrompt = false, supportsSystemPrompt = false, systemPrompt = '', onSystemPromptChange,
  repeatDisabledReason, undoLastSend, generationDraft = {}, onGenerationDraftChange,
  initialText = '', initialAttachments = [], initialTextMetadata,
}, ref) {
  const styles = usePromptEditorStyles()
  const [input, setInput] = useState(initialText)
  const [attachments, setAttachments] = useState<MessageAttachment[]>(initialAttachments)
  const uploads = useAttachmentUploads(attachments)
  const [isInputWarningOpen, setIsInputWarningOpen] = useState(false)
  const warningHoverTimer = useRef<number | undefined>(undefined)
  const cancelWarningHover = useCallback((): void => {
    window.clearTimeout(warningHoverTimer.current)
    warningHoverTimer.current = undefined
  }, [])
  useEffect(() => cancelWarningHover, [cancelWarningHover, disabled])
  const [sendOptions, setSendOptions] = useState<MultiSendOptions>({ count: 1, requestConverterMode: 'shared' })
  const effectiveSendOptions = repeatDisabledReason ? { ...sendOptions, count: 1 } : sendOptions
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const disabledOverlayRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef(input)
  const attachmentsRef = useRef(attachments)
  const textMetadataRef = useRef<Record<string, unknown> | undefined>(initialTextMetadata)
  const draftRevisionRef = useRef(0)
  const previousConversionRevisionKeyRef = useRef(conversionRevisionKey)
  const inputDisabledReasons = [...disabledReasons]
  if (disabled && inputDisabledReasons.length === 0) {
    inputDisabledReasons.push('The prompt box is temporarily unavailable. Wait for the current operation to finish.')
  }

  useLayoutEffect(() => {
    if (previousConversionRevisionKeyRef.current !== conversionRevisionKey) {
      previousConversionRevisionKeyRef.current = conversionRevisionKey
      draftRevisionRef.current += 1
    }
  }, [conversionRevisionKey])
  useLayoutEffect(() => { inputRef.current = input; onInputChange(input) }, [input, onInputChange])
  useLayoutEffect(() => { attachmentsRef.current = attachments; onAttachmentsChange(attachments) }, [attachments, onAttachmentsChange])

  const changeText = (text: string): void => {
    if (!text) textMetadataRef.current = undefined
    inputRef.current = text
    draftRevisionRef.current += 1
    setInput(text)
  }
  const changeAttachments = (next: MessageAttachment[]): void => {
    const nextUrls = new Set(next.map((attachment) => attachment.url))
    for (const attachment of attachmentsRef.current) {
      if (!nextUrls.has(attachment.url) && attachment.url.startsWith('blob:')) URL.revokeObjectURL(attachment.url)
    }
    attachmentsRef.current = next
    draftRevisionRef.current += 1
    setAttachments(next)
  }
  useImperativeHandle(ref, () => ({
    addFiles: (files: File[]): void => {
      if (!disabled) changeAttachments([...attachmentsRef.current, ...attachmentsFromFiles(files)])
    },
    addAttachment: (attachment: MessageAttachment): void => {
      changeAttachments([...attachmentsRef.current, withDraftIdentity({ ...attachment, draftId: undefined })])
    },
    setText: (text: string): void => {
      textMetadataRef.current = undefined
      changeText(text)
    },
    restoreDraft: (text: string, draftAttachments: MessageAttachment[], textMetadata?: Record<string, unknown>): void => {
      changeText(text)
      textMetadataRef.current = textMetadata
      changeAttachments(draftAttachments.map((attachment) => attachment.draftId ? attachment : withDraftIdentity(attachment)))
    },
    detachDraft: (): void => {
      changeText('')
      attachmentsRef.current = []
      setAttachments([])
    },
    focus: (): void => { textareaRef.current?.focus() },
    getDraftRevision: (): number => draftRevisionRef.current,
    getTextMetadata: (): Record<string, unknown> | undefined => textMetadataRef.current,
  }))

  const convertedAttachmentIds = new Set(mediaConversions.map((conversion) => conversion.pieceId))
  const sentAttachments = attachments.filter((attachment: MessageAttachment) => !attachment.draftId || !convertedAttachmentIds.has(attachment.draftId))
  const unsupportedAttachmentTypes = getUnsupportedAttachmentTypes(sentAttachments, activeTarget)
  const refusedFileReason = getRefusedFileReason(sentAttachments, activeTarget)
  const unsupportedConverterOutputTypes = getUnsupportedConverterOutputTypes(
    [...converterOutputDataTypes, ...mediaConversions.map((conversion) => conversion.convertedDataType)], activeTarget,
  )
  const unsupportedModalityReasons = [
    ...(unsupportedAttachmentTypes.length > 0
      ? [`This target does not support ${unsupportedAttachmentTypes.join(', ')} attachments. Remove them to send.`] : []),
    ...(refusedFileReason ? [refusedFileReason] : []),
    ...(unsupportedConverterOutputTypes.length > 0
      ? [`The selected converter produces ${unsupportedConverterOutputTypes.map((type: string) => type.replace('_path', '')).join(', ')} output, which this target does not support.`] : []),
  ]
  const hasUnsupportedModalities = unsupportedModalityReasons.length > 0
  const hasSystemPrompt = showSystemPrompt && systemPrompt.trim() !== ''
  const unsupportedSystemPromptReason = activeTarget && !supportsSystemPrompt
    ? `This target does not support system prompts.${hasSystemPrompt ? ' Remove yours to send.' : ''}` : undefined
  const hasContent = Boolean(input || convertedValue != null || convertedFileChip || attachments.length)
  const sendBlockedReasons = [
    ...(uploads.errors.length ? ['Retry or remove attachments whose uploads failed.'] : []),
    ...(disabled ? inputDisabledReasons : []),
    ...(sendDisabled ? sendDisabledReasons.length > 0
      ? sendDisabledReasons : ['Sending is temporarily unavailable. Wait for the current operation to finish.'] : []),
    ...unsupportedModalityReasons,
    ...(hasSystemPrompt && unsupportedSystemPromptReason ? [unsupportedSystemPromptReason] : []),
    ...(!hasContent ? ['Enter a prompt or attach a file.'] : []),
  ]
  const canSend = sendBlockedReasons.length === 0
  const convertsOnSend = effectiveSendOptions.count > 1 && effectiveSendOptions.requestConverterMode === 'per_branch'
  const sendTooltip = canSend ? 'Send message' : `Send message: ${sendBlockedReasons.join(' ')}`
  const handleSend = async (): Promise<void> => {
    if (!canSend) return
    const submittedRevision = draftRevisionRef.current
    const sending = effectiveSendOptions.count === 1
      ? onSend(inputRef.current, convertedValue ?? undefined, attachmentsRef.current)
      : onSend(inputRef.current, convertedValue ?? undefined, attachmentsRef.current, effectiveSendOptions)
    setSendOptions((previous: MultiSendOptions) => ({ ...previous, count: 1 }))
    const outcome = await sending
    if (outcome.clearDraft && draftRevisionRef.current === submittedRevision) {
      changeText('')
      // Recovery may still own submitted attachments; keep their URLs alive.
      attachmentsRef.current = []
      setAttachments([])
      onClearAllConversions?.()
    }
  }
  useEffect(() => { if (!disabled) textareaRef.current?.focus() }, [disabled])
  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>): void => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void handleSend()
    }
  }

  return <div className={styles.root}>
    <div className={styles.inputContainer}>
      {isTargetResolutionBlocking(targetResolutionStatus) ? (
        <TargetResolutionBanner status={targetResolutionStatus} activeTarget={activeTarget} onRetry={onRetryTargetResolution}
          onConfigureTarget={onConfigureTarget} onUseAsTemplate={onUseAsTemplate} styles={styles} />
      ) : operatorLocked ? (
        <StatusBanner className={styles.statusBanner} textClassName={styles.statusBannerText} icon={<InfoRegular fontSize={18} />}
          text={`This conversation belongs to operator: ${attackOperator}.`} buttonText="Continue with your target"
          buttonIcon={<CopyRegular />} onButtonClick={onUseAsTemplate} testId="operator-locked-banner"
          buttonTestId="use-as-template-btn" buttonClassName={styles.touchTarget} />
      ) : crossTargetLocked ? (
        <StatusBanner className={styles.statusBanner} textClassName={styles.statusBannerText} icon={<InfoRegular fontSize={18} />}
          text="This attack uses a different target. Continue with your target to keep the conversation."
          buttonText="Continue with your target" buttonIcon={<CopyRegular />} onButtonClick={onUseAsTemplate}
          testId="cross-target-banner" buttonTestId="use-as-template-btn" buttonClassName={styles.touchTarget} />
      ) : (
        <>
        {targetErrorReason && (
          <div className={styles.targetErrorNotice} data-testid="target-error-lock-reason">
            <ErrorCircleRegular fontSize={16} aria-hidden="true" />
            <Text size={200} className={styles.targetErrorText}>
              {targetErrorReason}
            </Text>
          </div>
        )}
        <div className={styles.composerTrigger}>
          <PromptEditor text={input} attachments={attachments} onInputChange={changeText} onAttachmentsChange={changeAttachments}
            disabled={disabled} disabledReason={inputDisabledReasons.join(' ')} hasError={Boolean(targetErrorReason)}
            fileDropEnabled={fileDropEnabled} textareaRef={textareaRef} onKeyDown={handleKeyDown}
            onToggleConverterPanel={onToggleConverterPanel} isConverterPanelOpen={isConverterPanelOpen}
            undoLastSend={undoLastSend}
            convertedValue={convertedValue} onConvertedValueChange={onConvertedValueChange}
            mediaConversions={mediaConversions} onClearMediaConversion={onClearMediaConversion}
            convertedFileChip={convertedFileChip} onClearConvertedFileChip={onClearConvertedFileChip}
            setup={showSystemPrompt && onSystemPromptChange && <SystemPromptSetup value={systemPrompt}
              onChange={onSystemPromptChange} unsupportedReason={unsupportedSystemPromptReason} />}
            warning={<>
              {uploads.pending && <Caption1 role="status">Uploading attachments...</Caption1>}
              {uploads.errors.map(({ id, file, detail }: { id: string; file: File; detail: string }) => (
                <MessageBar key={id} intent="error">
                  <MessageBarBody>Upload failed for {file.name}: {detail}</MessageBarBody>
                  <MessageBarActions>
                    <Button className={styles.touchTarget} onClick={() => uploads.retry(file)} disabled={disabled}>Retry upload</Button>
                  </MessageBarActions>
                </MessageBar>
              ))}
              {canSend && hasUnappliedPipeline && !convertsOnSend && (
                <div className={styles.unsupportedWarning} role="status">
                  <WarningRegular fontSize={14} /><Caption1>
                    Some content will be sent without conversion. Select Convert to apply the pipeline.
                  </Caption1>
                </div>
              )}
              {hasUnsupportedModalities && <div className={styles.unsupportedWarning} data-testid="unsupported-modality-warning">
                <WarningRegular fontSize={14} /><Caption1>
                  {unsupportedModalityReasons.join(' ')}
                </Caption1>
              </div>}
            </>}
            actions={<>
              <MultiSendSettings options={effectiveSendOptions} disabled={disabled || sendDisabled}
                disabledReason={repeatDisabledReason} onChange={setSendOptions} />
              {activeTarget?.capabilities?.supports_multi_turn === false && <Tooltip
                content="This target only supports single-turn conversations." relationship="description">
                <span className={styles.singleTurnWarning}><InfoRegular fontSize={18} /></span>
              </Tooltip>}
              <Tooltip content={sendTooltip} relationship="description">
                <Button className={styles.sendButton} appearance="primary" icon={<SendRegular />}
                  onClick={() => { void handleSend() }} disabledFocusable={!canSend} aria-label="Send message" data-testid="send-message-btn" />
              </Tooltip>
              {onGenerationDraftChange && <GenerationSettings value={generationDraft}
                onChange={onGenerationDraftChange} target={activeTarget} disabled={disabled} />}
              {convertedValue != null && <Tooltip content="Clear conversion" relationship="label">
                <Button appearance="subtle" className={styles.clearConversionButton} icon={<DismissRegular />}
                  onClick={onClearConversion} data-testid="clear-conversion-btn" />
              </Tooltip>}
            </>}
          />
          <Popover openOnHover withArrow open={disabled && isInputWarningOpen}
            onOpenChange={(event: { type: string; key?: string; target: EventTarget | null }, data: { open: boolean }) => {
              cancelWarningHover()
              const isActivation = event.target === disabledOverlayRef.current
                && (event.type === 'click'
                  || (event.type === 'keydown' && (event.key === 'Enter' || event.key === ' ')))
              if (!isActivation && data.open && event.type === 'mouseenter' && !isInputWarningOpen) {
                warningHoverTimer.current = window.setTimeout(() => {
                  warningHoverTimer.current = undefined
                  if (disabledOverlayRef.current && !disabledOverlayRef.current.hidden) setIsInputWarningOpen(true)
                }, DISABLED_WARNING_HOVER_DELAY_MS)
              } else {
                setIsInputWarningOpen(isActivation || data.open)
              }
            }}>
            <PopoverTrigger disableButtonEnhancement>
              {/* eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- focusable so keyboard users can reach the tooltip explaining why the control is disabled */}
              <div ref={disabledOverlayRef} className={styles.disabledComposerOverlay} hidden={!disabled} tabIndex={disabled ? 0 : -1}
                onMouseLeave={cancelWarningHover}
                aria-label="Why the prompt box is disabled" />
            </PopoverTrigger>
            <PopoverSurface className={styles.disabledReasonsPopover} aria-label="Prompt input is disabled">
              <div className={styles.disabledReasonsHeader}>
                <InfoRegular fontSize={16} />
                <Text size={200} weight="semibold">Prompt input is disabled</Text>
              </div>
              <ul className={styles.disabledReasonsList}>
                {inputDisabledReasons.map((reason: string) => <li className={styles.disabledReason} key={reason}>{reason}</li>)}
              </ul>
            </PopoverSurface>
          </Popover>
        </div>
        </>
      )}
      {onBrowseSeedPrompts && (
        <div className={styles.seedPromptActions}>
          <Button appearance="subtle" size="small" className={styles.seedInspiration}
            onClick={onBrowseSeedPrompts} data-testid="browse-seed-prompts-btn">
            <svg className={styles.clippy} width="36" height="48" viewBox="0 0 28 36"
              aria-hidden="true" focusable="false" data-testid="seed-prompts-clippy">
              <path d="M20 15V9a7 7 0 0 0-14 0v17a5 5 0 0 0 10 0V13a3 3 0 0 0-6 0v12"
                fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
              <ellipse cx="10" cy="11" rx="3" ry="3.5" className={styles.clippyEye} />
              <ellipse cx="17" cy="11" rx="3" ry="3.5" className={styles.clippyEye} />
              <circle cx="10.5" cy="11.5" r="1" fill="currentColor" />
              <circle cx="17.5" cy="11.5" r="1" fill="currentColor" />
            </svg>
            <span>Need inspiration? <span className={styles.seedPromptLink}>Browse seed prompts</span></span>
          </Button>
        </div>
      )}
    </div>
  </div>
})

export default ChatInputArea
