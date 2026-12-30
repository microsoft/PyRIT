import type { MouseEvent, ReactNode } from 'react'

interface RowLinkProps {
  readonly href: string
  readonly label: string
  /** Opens the row in this tab. */
  readonly onOpen: () => void
  readonly className?: string | undefined
  readonly testId?: string | undefined
  readonly children: ReactNode
}

/** The link in a clickable table row. The browser handles modified clicks, such as opening a new tab. */
export default function RowLink({ href, label, onOpen, className, testId, children }: RowLinkProps) {
  return (
    <a href={href} className={className} aria-label={label} data-testid={testId}
      onClick={(event: MouseEvent<HTMLAnchorElement>) => {
        event.stopPropagation()
        if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
        event.preventDefault()
        onOpen()
      }}>
      {children}
    </a>
  )
}
