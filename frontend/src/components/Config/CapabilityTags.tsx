import { useRef, useState, type FocusEvent } from 'react'

import {
  Badge, Button, Popover, PopoverSurface, PopoverTrigger, Text, Tooltip, mergeClasses,
} from '@fluentui/react-components'

import { useMediaQuery } from '@/hooks/useMediaQuery'
import { NARROW_SCREEN_QUERY } from '@/styles/touchTargets'
import type { TargetInstance } from '@/types'
import { fluentRef } from '@/utils/fluentRef'

import { useCapabilityTagsStyles } from './CapabilityTags.styles'
import { CAPABILITIES } from './targetFilters'

/** How many supported capabilities get their own tag. The rest are counted on the button. */
const TAG_COUNT = 4

interface CapabilityTagsProps {
  /** What the target supports, or null or undefined when that is unknown. */
  readonly capabilities: TargetInstance['capabilities']
}

/** Tags for the most important capabilities a target supports, and a list of every capability on hover or click. */
export default function CapabilityTags({ capabilities }: CapabilityTagsProps) {
  const styles = useCapabilityTagsStyles()
  const narrow = useMediaQuery(NARROW_SCREEN_QUERY)
  // On a touch screen, the mouse events that follow a tap would close a list that opens on hover, so only a tap opens it.
  const canHover = !useMediaQuery('(hover: none)')
  const [open, setOpen] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null)
  const surface = useRef<HTMLDivElement>(null)
  if (!capabilities) {
    return <Text size={200}>—</Text>
  }
  const supported = CAPABILITIES.filter(({ key }) => capabilities[key] === true)
  const unsupported = CAPABILITIES.filter(({ key }) => capabilities[key] !== true)
  const more = supported.slice(TAG_COUNT).map(({ label }) => label)
  const moreText = more.length > 0 ? `+${more.length} more` : 'Details'
  return (
    <div className={styles.tags}>
      {supported.slice(0, TAG_COUNT).map(({ key, label, tag, description }) => (
        <Tooltip key={key} content={`${label}: supports ${description}`} relationship="label">
          <Badge role="img" appearance="filled" color="informative" size="small" className={styles.tag}>{tag ?? label}</Badge>
        </Tooltip>
      ))}
      <Popover
        openOnHover={canHover}
        // Beside the button, so the list doesn't cover the row's Hide and Delete buttons, which needs more room than a phone has.
        positioning={{ autoSize: 'height', position: narrow ? 'above' : 'before' }}
        open={open}
        onOpenChange={(event, data) => {
          // Hovering already opened the list, so clicking the button keeps it open instead of closing it.
          const clicked = canHover && event.type === 'click' && event.target instanceof Node && trigger.current?.contains(event.target)
          setOpen(data.open || clicked === true)
        }}
      >
        <PopoverTrigger disableButtonEnhancement>
          <Button
            ref={fluentRef(trigger)}
            appearance="transparent"
            size="small"
            className={styles.more}
            aria-label={more.length > 0 ? `${moreText}: ${more.join(', ')}` : 'Capability details'}
            onBlur={(event: FocusEvent<HTMLButtonElement>) => {
              // Close when focus moves on, but not when it moves into the list.
              if (event.relatedTarget && !surface.current?.contains(event.relatedTarget)) setOpen(false)
            }}
          >
            {moreText}
          </Button>
        </PopoverTrigger>
        <PopoverSurface ref={fluentRef(surface)} className={styles.surface} aria-label="All capabilities">
          {[
            { heading: 'Supported', items: supported, className: undefined },
            { heading: 'Not supported', items: unsupported, className: styles.unsupportedGroup },
          ].filter(({ items }) => items.length > 0).map(({ heading, items, className }) => (
            <div key={heading} className={mergeClasses(styles.group, className)}>
              <Text size={200} weight="semibold">{heading}</Text>
              <ul className={styles.list}>
                {items.map(({ key, label, description }) => (
                  <li key={key}><Text size={200}><strong>{label}:</strong> {description}</Text></li>
                ))}
              </ul>
            </div>
          ))}
        </PopoverSurface>
      </Popover>
    </div>
  )
}
