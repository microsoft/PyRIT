import { useState, type FocusEvent, type KeyboardEvent, type ReactNode } from 'react'

import {
  InfoLabel, Label, Tooltip, mergeClasses, type LabelProps,
} from '@fluentui/react-components'

import { useContextualHelpLabelStyles } from './ContextualHelpLabel.styles'

const EDITOR_HELP_CONTROLS = { 'data-conversation-editor-controls': true }

interface ContextualHelpLabelProps {
  readonly term: string
  readonly children: ReactNode
  readonly labelProps?: LabelProps
  /** Keeps the term for screen readers only; the help button stays visible. */
  readonly termHidden?: boolean
}

export default function ContextualHelpLabel({ term, children, labelProps, termHidden = false }: ContextualHelpLabelProps) {
  const styles = useContextualHelpLabelStyles()
  const [hoverVisible, setHoverVisible] = useState(false)
  const [infoOpen, setInfoOpen] = useState(false)

  return (
    <InfoLabel {...labelProps}
      className={mergeClasses(styles.root, labelProps?.className)}
      root={{ onBlurCapture: (event: FocusEvent<HTMLSpanElement>) => {
        if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) {
          setInfoOpen(false)
          setHoverVisible(false)
        }
      } }}
      info={{ ...EDITOR_HELP_CONTROLS, children, className: styles.content, onKeyDown: (event: KeyboardEvent<HTMLDivElement>) => {
        // Dismiss help without also dismissing an enclosing editor.
        if (event.key === 'Escape') event.stopPropagation()
      } }}
      infoButton={{
        className: styles.infoButton,
        popover: {
          onOpenChange: (_: unknown, data: { open: boolean }) => {
            setInfoOpen(data.open)
            setHoverVisible(false)
          },
        },
      }}
      label={{ children: (_: unknown, props: LabelProps) => (
        <Tooltip relationship="description" withArrow visible={hoverVisible && !infoOpen}
          content={{ ...EDITOR_HELP_CONTROLS, children, className: styles.content }}
          onVisibleChange={(_: unknown, data: { visible: boolean }) => {
            setHoverVisible(!infoOpen && data.visible)
          }}>
          <Label {...props} className={mergeClasses(styles.label, termHidden && styles.srOnly, props.className)}>{term}</Label>
        </Tooltip>
      ) }}>
      {term}
    </InfoLabel>
  )
}
