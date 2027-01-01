import { useCallback, useId, useState, type MouseEvent } from 'react'

import { Button, Text, mergeClasses } from '@fluentui/react-components'
import { ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'

import { useIdentityDisclosureStyles } from './IdentityDisclosure.styles'

interface IdentityDisclosureButtonProps {
  readonly name: string
  readonly expanded: boolean
  readonly controlsId: string
  readonly onToggle: () => void
  readonly chevronPosition?: 'before' | 'after'
  readonly className?: string
  /** What a screen reader calls the button and its details, when they show something other than an identity. */
  readonly label?: string | undefined
}

/** The component name that reveals its saved identity JSON. */
export function IdentityDisclosureButton({
  name, expanded, controlsId, onToggle, chevronPosition = 'before', className, label = `Identity for ${name}`,
}: IdentityDisclosureButtonProps) {
  const styles = useIdentityDisclosureStyles()
  return (
    <Button
      appearance="transparent"
      className={mergeClasses(styles.toggle, className)}
      icon={expanded ? <ChevronDownRegular /> : <ChevronRightRegular />}
      iconPosition={chevronPosition}
      aria-expanded={expanded}
      aria-controls={controlsId}
      aria-label={label}
      onClick={(event: MouseEvent<HTMLButtonElement>) => {
        // Disclosures sit inside clickable rows; toggling must not also open the row.
        event.stopPropagation()
        onToggle()
      }}
    >
      {name}
    </Button>
  )
}

interface IdentityJsonProps {
  readonly id: string
  readonly name: string
  readonly identity: object
  /** A line shown above the JSON, such as where the entry comes from. */
  readonly heading?: string | undefined
  readonly className?: string
  readonly label?: string | undefined
}

/** The saved identity JSON, scrolled into view when it is revealed. */
export function IdentityJson({
  id, name, identity, heading, className, label = `Identity for ${name}`,
}: IdentityJsonProps) {
  const styles = useIdentityDisclosureStyles()
  const reveal = useCallback((element: HTMLDivElement | null): void => {
    element?.scrollIntoView({ block: 'nearest', inline: 'start' })
  }, [])
  return (
    <div ref={reveal} id={id} role="region" aria-label={label} className={mergeClasses(styles.details, className)}>
      <pre className={styles.json}>
        {heading && <span className={styles.heading}>{heading}{'\n'}</span>}
        {JSON.stringify(identity, null, 2)}
      </pre>
    </div>
  )
}

interface IdentityDisclosureProps {
  readonly name: string
  readonly identity?: object | null | undefined
}

/** A component name with a trailing chevron that expands its identity JSON in place; plain text without one. */
export default function IdentityDisclosure({ name, identity }: IdentityDisclosureProps) {
  const styles = useIdentityDisclosureStyles()
  const detailsId = useId()
  const [expanded, setExpanded] = useState(false)
  if (!identity) return <Text>{name}</Text>
  return (
    <div className={styles.disclosure}>
      <IdentityDisclosureButton name={name} expanded={expanded} controlsId={detailsId} chevronPosition="after"
        className={styles.inlineToggle} onToggle={() => { setExpanded((current: boolean) => !current) }} />
      {expanded && <IdentityJson id={detailsId} name={name} identity={identity} className={styles.inlineDetails} />}
    </div>
  )
}
