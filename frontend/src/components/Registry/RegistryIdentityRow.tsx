import { useId, type ReactNode } from 'react'

import { TableCell, TableRow, Text, mergeClasses, type TableRowProps } from '@fluentui/react-components'

import { IdentityDisclosureButton, IdentityJson } from './IdentityDisclosure'
import { useRegistryIdentityRowStyles } from './RegistryIdentityRow.styles'

interface RegistryIdentityRowProps {
  readonly name: string
  readonly identity: object | null
  /** A line shown above the identity JSON, such as where the entry comes from. */
  readonly identityHeading?: string | undefined
  /** What a screen reader calls the row, when it shows something other than an identity. */
  readonly label?: string | undefined
  readonly columns: number
  readonly expanded: boolean
  readonly onToggle: () => void
  readonly children?: ReactNode
  readonly additionalRows?: ReactNode
  readonly leadingCell?: ReactNode
  readonly nameContent?: ReactNode
  readonly nameCellClassName?: string
  readonly rowClassName?: string
  readonly rowTestId?: string
  readonly rowProps?: TableRowProps
}

export default function RegistryIdentityRow({
  name, identity, identityHeading, label, columns, expanded, onToggle, children, additionalRows, leadingCell,
  nameContent, nameCellClassName, rowClassName, rowTestId, rowProps,
}: RegistryIdentityRowProps) {
  const styles = useRegistryIdentityRowStyles()
  const detailsId = useId()

  return (
    <>
      <TableRow {...rowProps} className={mergeClasses(styles.row, rowClassName)} data-testid={rowTestId}>
        {leadingCell}
        <TableCell className={mergeClasses(styles.nameCell, nameCellClassName)}>
          <div className={styles.nameLine}>
            {identity ? <IdentityDisclosureButton name={name} expanded={expanded} controlsId={detailsId}
              className={styles.name} label={label} onToggle={onToggle} /> : <Text size={200}>{name}</Text>}
            {nameContent ? <span className={styles.nameIndicators}>{nameContent}</span> : null}
          </div>
        </TableCell>
        {children}
      </TableRow>
      {expanded && identity && <TableRow className={styles.row}>
        <TableCell colSpan={columns}>
          <IdentityJson id={detailsId} name={name} identity={identity} heading={identityHeading} label={label} />
        </TableCell>
      </TableRow>}
      {additionalRows}
    </>
  )
}
