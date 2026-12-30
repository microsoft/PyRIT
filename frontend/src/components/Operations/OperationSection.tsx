import { useId, type ReactNode } from 'react'

import { Text } from '@fluentui/react-components'

import { useOperationsStyles } from './Operations.styles'

interface OperationSectionProps {
  readonly title: string
  /** Shown at the end of the heading row. */
  readonly action?: ReactNode
  readonly children: ReactNode
}

/** One titled part of an operation's page. */
export default function OperationSection({ title, action, children }: OperationSectionProps) {
  const styles = useOperationsStyles()
  const headingId = useId()
  return (
    <section className={styles.section} aria-labelledby={headingId}>
      <div className={styles.header}>
        <Text as="h2" id={headingId} size={700} weight="semibold" className={styles.heading}>{title}</Text>
        {action}
      </div>
      {children}
    </section>
  )
}
