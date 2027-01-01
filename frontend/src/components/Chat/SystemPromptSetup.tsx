import { useState } from 'react'
import { Button, Caption1, Textarea, Tooltip, mergeClasses } from '@fluentui/react-components'
import { ChevronDownRegular, ChevronRightRegular, WarningRegular } from '@fluentui/react-icons'
import { useSystemPromptSetupStyles } from './SystemPromptSetup.styles'

const SYSTEM_PROMPT_SOFT_LIMIT = 2000

interface SystemPromptSetupProps {
  value: string
  onChange: (value: string) => void
  /** Why the target can't take a system prompt. One that is already typed stays, so it can be read and removed. */
  unsupportedReason?: string | undefined
}

export default function SystemPromptSetup({ value, onChange, unsupportedReason }: SystemPromptSetupProps) {
  const styles = useSystemPromptSetupStyles()
  const [expanded, setExpanded] = useState(false)
  const overLimit = value.length > SYSTEM_PROMPT_SOFT_LIMIT

  return (
    <div className={styles.root} data-testid="system-prompt-setup">
      <div className={styles.headerRow}>
        <Tooltip relationship="description"
          content="Instructions sent at the start of this conversation to guide the target's behavior, separate from the user messages you send during the chat.">
        <Button
          appearance="transparent"
          size="small"
          icon={expanded ? <ChevronDownRegular /> : <ChevronRightRegular />}
          onClick={() => setExpanded(prev => !prev)}
          className={styles.header}
          data-testid="toggle-system-prompt-btn"
          aria-expanded={expanded}
          disabled={unsupportedReason !== undefined && !expanded && !value.trim()}
        >
          System Prompt
        </Button>
        </Tooltip>
        {unsupportedReason && (
          <span className={styles.reason} data-testid="system-prompt-reason">
            <WarningRegular fontSize={14} />
            <Caption1>{unsupportedReason}</Caption1>
          </span>
        )}
      </div>
      {expanded && (
        <div className={styles.body}>
          <Textarea
            value={value}
            onChange={(_, data) => onChange(data.value)}
            resize="vertical"
            placeholder="Sent as the first message of the conversation."
            aria-label="System prompt"
            className={styles.textareaRoot}
            textarea={{ className: styles.textareaInner }}
            data-testid="system-prompt-input"
          />
          <Caption1
            className={mergeClasses(styles.counter, overLimit && styles.counterOver)}
            data-testid="system-prompt-counter"
          >
            {value.length} characters
          </Caption1>
        </div>
      )}
    </div>
  )
}
