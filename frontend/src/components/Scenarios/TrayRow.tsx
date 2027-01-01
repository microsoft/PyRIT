import type { ReactNode } from 'react'

import { Text, mergeClasses } from '@fluentui/react-components'
import { useId } from '@fluentui/react-components'

import { useTrayRowStyles } from './TrayRow.styles'

interface TrayRowProps {
  /** The row's name, in the column left of its controls. Null leaves that column empty. */
  readonly label: string | null
  /** Marks the row's controls as required. */
  readonly required?: boolean
  readonly children: ReactNode
}

/** One row of a seed group tray: its name on the left, everything it holds on the right. */
export default function TrayRow({ label, required = false, children }: TrayRowProps) {
  const styles = useTrayRowStyles()
  const labelId = useId('tray-row-')
  return (
    <div className={styles.row}>
      {label !== null && (
        <Text as="span" id={labelId} className={styles.label}>
          {label}
          {required && <span aria-hidden className={styles.required}>*</span>}
        </Text>
      )}
      <div className={mergeClasses(styles.content, label === null && styles.contentWithoutLabel)}
        role="group" {...(label !== null ? { 'aria-labelledby': labelId } : {})}>
        {children}
      </div>
    </div>
  )
}
