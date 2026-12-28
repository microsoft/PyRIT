import { useEffect, useId, useLayoutEffect, useRef, type KeyboardEvent, type ReactNode, type RefObject } from 'react'

import { Button, Caption1, Menu, MenuItem, MenuList, MenuPopover, MenuTrigger, Spinner, Tooltip, mergeClasses } from '@fluentui/react-components'
import { ArrowShuffleRegular, ArrowUndoRegular, AttachRegular, DismissRegular, OpenRegular } from '@fluentui/react-icons'

import type { ConvertedFileChip, MessageAttachment, PieceConversion, UndoLastSendAction } from '@/types'
import FileDropZone from '@/components/Media/FileDropZone'
import { formatFileSize } from '@/utils/formatFileSize'
import { FILE_MISSING_MESSAGE, isMissingDisplayUrl } from '@/utils/media'

import { attachmentsFromFiles } from './converterTypes'
import { usePromptEditorStyles } from './PromptEditor.styles'

interface PromptEditorProps {
  text: string
  attachments: MessageAttachment[]
  onInputChange: (value: string) => void
  onAttachmentsChange: (attachments: MessageAttachment[]) => void
  disabled?: boolean
  disabledReason?: string
  hasError?: boolean | undefined
  fileDropEnabled?: boolean
  header?: ReactNode
  setup?: ReactNode
  warning?: ReactNode
  actions?: ReactNode
  attachmentMenuItems?: ReactNode
  showTextInput?: boolean
  textareaRef?: RefObject<HTMLTextAreaElement | null>
  onKeyDown?: (event: KeyboardEvent<HTMLTextAreaElement>) => void
  onToggleConverterPanel: () => void
  isConverterPanelOpen: boolean
  undoLastSend?: UndoLastSendAction | undefined
  convertedValue?: string | null | undefined
  onConvertedValueChange: (value: string) => void
  mediaConversions?: Array<Pick<PieceConversion, 'pieceId' | 'convertedValue' | 'convertedDataType'>>
  onClearMediaConversion: (pieceId: string) => void
  convertedFileChip?: ConvertedFileChip | null | undefined
  onClearConvertedFileChip?: (() => void) | undefined
}

// The prompt editor (system prompt, prompt box and toolbar) takes at most this share of the window,
// so a long prompt scrolls inside the box instead of pushing the composer out of view. The editor
// root is clamped to the same share in CSS (inputWrapper maxHeight), so past it the editor scrolls.
const EDITOR_WINDOW_SHARE = 0.5
const MIN_PROMPT_HEIGHT_PX = 60

/** Height of everything in the editor except the prompt box (system prompt, attachments, toolbar). */
function editorChromeHeight(textarea: HTMLTextAreaElement, root: HTMLElement | null): number {
  // scrollHeight, not the bounding rect: when the editor is clamped to its CSS max-height the rect
  // reports the clamp, which would understate the chrome and leave the box too tall to fit.
  return root ? root.scrollHeight - textarea.getBoundingClientRect().height : 0
}

/** Grow the prompt box with its text, up to the space the editor may take; past that it scrolls. */
function fitPromptBox(textarea: HTMLTextAreaElement, root: HTMLElement | null): void {
  // Measure the chrome before collapsing the box: collapsed to its rows-height, the toolbar
  // column beside it tops its row and would be counted as chrome. From the current layout,
  // repeated fits (via the root's ResizeObserver) converge on the true cap.
  const maxHeight = Math.max(MIN_PROMPT_HEIGHT_PX, window.innerHeight * EDITOR_WINDOW_SHARE - editorChromeHeight(textarea, root))
  textarea.style.height = 'auto'
  textarea.style.height = `${Math.min(textarea.scrollHeight, maxHeight)}px`
}

function attachmentIcon(kind: MessageAttachment['type']): string {
  return { image: '🖼️', audio: '🎵', video: '🎥', file: '📄' }[kind]
}

export default function PromptEditor({
  text, attachments, onInputChange, onAttachmentsChange, disabled = false, disabledReason, hasError = false, fileDropEnabled = true,
  header, setup, warning, actions,
  attachmentMenuItems, showTextInput = true, textareaRef: externalTextareaRef, onKeyDown,
  onToggleConverterPanel, isConverterPanelOpen, undoLastSend, convertedValue, onConvertedValueChange,
  mediaConversions = [], onClearMediaConversion, convertedFileChip, onClearConvertedFileChip,
}: PromptEditorProps) {
  const styles = usePromptEditorStyles()
  const localTextareaRef = useRef<HTMLTextAreaElement>(null)
  const textareaRef = externalTextareaRef ?? localTextareaRef
  const convertedRef = useRef<HTMLTextAreaElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const convertedId = useId()
  // A display URL that is not a URL means the converted file is missing; never use it as a src or link.
  const convertedFileMissing = isMissingDisplayUrl(convertedFileChip?.url)
  const hasConversion = convertedValue != null || Boolean(convertedFileChip)

  const rootRef = useRef<HTMLDivElement>(null)

  useLayoutEffect(() => {
    if (textareaRef.current) fitPromptBox(textareaRef.current, rootRef.current)
  }, [text, textareaRef])
  useEffect(() => {
    const root = rootRef.current
    const fit = (): void => { if (textareaRef.current) fitPromptBox(textareaRef.current, rootRef.current) }
    window.addEventListener('resize', fit)
    // Opening the system prompt or adding attachments changes the space left for the prompt box.
    let chromeHeight: number | null = null
    const observer = root && typeof ResizeObserver !== 'undefined'
      ? new ResizeObserver(() => {
        const textarea = textareaRef.current
        if (!textarea) return
        const height = editorChromeHeight(textarea, root)
        if (height === chromeHeight) return
        chromeHeight = height
        fitPromptBox(textarea, root)
      })
      : null
    if (root) observer?.observe(root)
    return () => {
      window.removeEventListener('resize', fit)
      observer?.disconnect()
    }
  }, [textareaRef])
  useLayoutEffect(() => {
    if (convertedRef.current) {
      convertedRef.current.style.height = 'auto'
      convertedRef.current.style.height = `${convertedRef.current.scrollHeight}px`
    }
  }, [convertedValue])

  const addFiles = (files: File[]): void => {
    if (disabled) return
    onAttachmentsChange([...attachments, ...attachmentsFromFiles(files)])
  }
  const selectFiles = (event: React.ChangeEvent<HTMLInputElement>): void => {
    const files = event.target.files
    if (!files) return
    addFiles(Array.from(files))
    event.target.value = ''
  }

  return <FileDropZone ref={rootRef} className={mergeClasses(styles.inputWrapper, hasError && styles.inputWrapperError)}
    testId="prompt-editor" disabled={disabled} disabledReason={disabledReason}
    enabled={fileDropEnabled} onFiles={addFiles}>
    {header && <div className={styles.editHeader}>{header}</div>}
    {setup}
    <input ref={fileInputRef} type="file" data-testid="file-input" multiple
      className={styles.hiddenInput} disabled={disabled} onChange={selectFiles} />
    <div className={styles.inputColumns}>
      <div className={styles.columnLeft}>
        {attachmentMenuItems ? <Menu>
          <MenuTrigger disableButtonEnhancement>
            <Button className={styles.iconButton} appearance="subtle" icon={<AttachRegular />}
              disabled={disabled} aria-label="Add content" />
          </MenuTrigger>
          <MenuPopover><MenuList>
            <MenuItem icon={<AttachRegular />} onClick={() => fileInputRef.current?.click()}>Attach files</MenuItem>
            {attachmentMenuItems}
          </MenuList></MenuPopover>
        </Menu> : <Tooltip content="Attach files" relationship="label">
          <Button className={styles.iconButton} appearance="subtle" icon={<AttachRegular />}
            onClick={() => fileInputRef.current?.click()} disabled={disabled} aria-label="Attach files" />
        </Tooltip>}
        <Tooltip content="Toggle converter panel" relationship="label">
          <Button className={styles.iconButton} appearance={isConverterPanelOpen ? 'primary' : 'subtle'}
            icon={<ArrowShuffleRegular />} onClick={onToggleConverterPanel} disabled={disabled}
            data-testid="toggle-converter-panel-btn" data-tour="converter-toggle" aria-label="Toggle converter panel" />
        </Tooltip>
        {undoLastSend && (
          <Tooltip content={undoLastSend.disabledReason
            ?? 'Undo last send: restore the prompt and converter stages in a new branch. External target actions are not reversed.'}
            relationship="description">
            <Button className={mergeClasses(styles.iconButton, styles.undoAction)} appearance="subtle"
              icon={undoLastSend.isUndoing ? <Spinner size="tiny" /> : <ArrowUndoRegular />}
              disabled={Boolean(undoLastSend.disabledReason) || undoLastSend.isUndoing}
              disabledFocusable={Boolean(undoLastSend.disabledReason)}
              onClick={undoLastSend.onUndo} aria-label="Undo last send" data-testid="undo-last-send-btn" />
          </Tooltip>
        )}
      </div>
      <div className={styles.columnCenter}>
        {attachments.length > 0 && <div className={styles.attachmentsContainer}>
          {attachments.map((attachment: MessageAttachment, index: number) => {
            const conversion = mediaConversions.find(
              (item: Pick<PieceConversion, 'pieceId' | 'convertedValue' | 'convertedDataType'>) => item.pieceId === attachment.draftId,
            )
            return <div key={attachment.draftId} className={styles.attachmentGroup}>
              <div className={styles.attachmentRow}>
                <span className={styles.attachmentContent}>
                  {conversion && <span className={styles.originalBadge}>Original</span>}
                  <Caption1>{attachmentIcon(attachment.type)} {attachment.name}
                    {attachment.size != null ? ` (${formatFileSize(attachment.size)})` : ''}</Caption1>
                </span>
                <Button appearance="transparent" size="small" className={styles.dismissBtn}
                  icon={<DismissRegular />} disabled={disabled} aria-label={`Remove ${attachment.name}`}
                  onClick={() => onAttachmentsChange(attachments.filter((item: MessageAttachment) => item !== attachment))}
                  data-testid={`remove-attachment-${index}`} />
              </div>
              {conversion && <div className={styles.attachmentRow}>
                <span className={styles.attachmentContent}>
                  <span className={styles.convertedBadge}>Converted</span>
                  <Caption1 className={styles.convertedFilename}>{conversion.convertedValue.split('/').pop()}</Caption1>
                </span>
                <Button appearance="transparent" size="small" className={styles.dismissBtn} icon={<DismissRegular />}
                  disabled={disabled} aria-label={`Clear conversion for ${attachment.name}`}
                  onClick={() => onClearMediaConversion(conversion.pieceId)} data-testid={`clear-media-conversion-${attachment.type}`} />
              </div>}
            </div>
          })}
        </div>}
        {warning}
        {showTextInput && <div className={styles.textRow}>
          {hasConversion && <span className={styles.originalBadge} data-testid="original-banner">Original</span>}
          <textarea ref={textareaRef} className={mergeClasses(styles.textInput, convertedValue != null && styles.textInputShared)}
            placeholder="Type prompt here" value={text}
            onChange={(event: React.ChangeEvent<HTMLTextAreaElement>) => onInputChange(event.target.value)}
            onKeyDown={onKeyDown} disabled={disabled} rows={1} data-testid="chat-input" />
        </div>}
        {convertedValue != null && <div className={styles.convertedRow} data-testid="converted-indicator">
          <label htmlFor={convertedId} className={styles.convertedBadge}>Converted prompt</label>
          <textarea id={convertedId} ref={convertedRef} className={styles.convertedTextarea}
            value={convertedValue} disabled={disabled}
            onChange={(event: React.ChangeEvent<HTMLTextAreaElement>) => onConvertedValueChange(event.target.value)}
            rows={1} data-testid="converted-value-input" />
        </div>}
        {convertedValue == null && convertedFileChip && <div className={styles.convertedFileBlock} data-testid="converted-file-chip">
          <div className={styles.convertedRow}>
            <span className={styles.convertedBadge}>Converted</span>
            <span aria-hidden="true">{attachmentIcon(convertedFileChip.iconKind)}</span>
            <Caption1 className={styles.convertedFilename} title={convertedFileChip.name}>{convertedFileChip.name}</Caption1>
            {!convertedFileMissing && <Tooltip content="Open in new tab" relationship="label">
              <a href={convertedFileChip.url} target="_blank" rel="noopener noreferrer" className={styles.openLink}
                data-testid="converted-file-open"><OpenRegular fontSize={14} /><span>Open</span></a>
            </Tooltip>}
            <Button appearance="transparent" size="small" className={styles.dismissBtn} icon={<DismissRegular />}
              disabled={disabled} onClick={onClearConvertedFileChip} data-testid="clear-converted-file-chip"
              aria-label="Clear converted file" />
          </div>
          {convertedFileMissing && <Caption1 role="status">{FILE_MISSING_MESSAGE}</Caption1>}
          {!convertedFileMissing && convertedFileChip.iconKind === 'image' && <img src={convertedFileChip.url} alt={convertedFileChip.name}
            className={styles.convertedImagePreview} data-testid="converted-file-preview-image" />}
          {!convertedFileMissing && convertedFileChip.iconKind === 'audio' && <audio controls src={convertedFileChip.url}
            className={styles.convertedAudioPreview} data-testid="converted-file-preview-audio" />}
          {!convertedFileMissing && convertedFileChip.iconKind === 'video' && <video controls src={convertedFileChip.url}
            className={styles.convertedVideoPreview} data-testid="converted-file-preview-video" />}
        </div>}
      </div>
      {actions && <div className={styles.columnRight}>{actions}</div>}
    </div>
  </FileDropZone>
}
