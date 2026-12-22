import { useCallback, useId, useRef, type ReactNode, type RefObject } from 'react'

import { Button } from '@fluentui/react-components'
import { ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'

import { fluentRef } from '@/utils/fluentRef'

import { useProposalCardStyles } from './ProposalCard.styles'

interface ToggledRegionProps {
  readonly id?: string
  readonly className: string
  /** The button that shows the region. */
  readonly toggle: RefObject<HTMLElement | null>
  readonly children: ReactNode
}

/**
 * A region its toggle shows. A decision can remove it, or the button pressed for it, while it holds focus, so focus
 * then moves to the toggle, or to an enclosing region's when this toggle leaves too. Focus moved elsewhere stays.
 */
export function ToggledRegion({ id, className, toggle, children }: ToggledRegionProps) {
  const returnFocus = useCallback((region: HTMLDivElement) => () => {
    if (!region.contains(document.activeElement)) return
    // The cleanup runs before the region leaves the page, so focus moves once it has gone.
    queueMicrotask(() => {
      if (document.activeElement === document.body) toggle.current?.focus()
    })
  }, [toggle])
  return <div id={id} className={className} ref={returnFocus}>{children}</div>
}

interface ProposalCardProps {
  /** What the proposal does, such as "Proposed scan" or "New finding". */
  readonly kind: string
  readonly headline: string
  /** Shown beside the headline, collapsed or not. */
  readonly meta?: ReactNode
  /** How the proposal ended, or what it waits on, beside the headline. */
  readonly status?: ReactNode
  readonly expanded: boolean
  readonly onExpandedChange: (expanded: boolean) => void
  /** The decisions the reader can make, above the details. */
  readonly buttons?: ReactNode
  /** The details, rendered only while expanded. */
  readonly children: ReactNode
}

/** One proposal as a compact row that expands, from its own button only, to its details. */
export default function ProposalCard({
  kind, headline, meta, status, expanded, onExpandedChange, buttons, children,
}: ProposalCardProps) {
  const styles = useProposalCardStyles()
  const headlineId = useId()
  const bodyId = useId()
  const toggle = useRef<HTMLButtonElement>(null)

  return (
    <div role="group" aria-labelledby={headlineId} className={styles.card}>
      <div className={styles.summary}>
        <Button ref={fluentRef(toggle)} appearance="transparent" size="small" className={styles.toggle}
          icon={expanded ? <ChevronDownRegular /> : <ChevronRightRegular />}
          aria-expanded={expanded} aria-controls={bodyId}
          onClick={() => { onExpandedChange(!expanded) }}>
          <span id={headlineId} className={styles.headline}>
            <span className={styles.kind}>{kind}:</span> {headline}
          </span>
        </Button>
        {meta !== undefined && <span className={styles.meta}>{meta}</span>}
        {status !== undefined && <span className={styles.status}>{status}</span>}
      </div>
      {expanded && (
        <ToggledRegion id={bodyId} className={styles.body} toggle={toggle}>
          {buttons !== undefined && <ToggledRegion className={styles.actions} toggle={toggle}>{buttons}</ToggledRegion>}
          {children}
        </ToggledRegion>
      )}
    </div>
  )
}
