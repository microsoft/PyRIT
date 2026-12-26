import type { MouseEvent } from 'react'

import { Button, useRestoreFocusTarget } from '@fluentui/react-components'
import { EditRegular } from '@fluentui/react-icons'

import type { RegistryEntryOrigin } from '@/types'

import { useEditEntryStyles } from './EditEntry.styles'

interface EditEntryButtonProps {
  /** What the entry is, such as "converter", for the button's name. */
  singular: string
  name: string
  origin: RegistryEntryOrigin | null | undefined
  disabled?: boolean
  /** Opens the entry's edit dialog. The button is given back the keyboard when the dialog closes. */
  onEdit: (button: HTMLButtonElement) => void
}

/** The button that changes a saved entry, for a row's actions column. Only saved entries have a file to change. */
export default function EditEntryButton({ singular, name, origin, disabled = false, onEdit }: EditEntryButtonProps) {
  const styles = useEditEntryStyles()
  const restoreFocusTarget = useRestoreFocusTarget()
  if (origin !== 'saved') return null
  return (
    <Button
      {...restoreFocusTarget}
      className={styles.button}
      appearance="subtle"
      size="small"
      icon={<EditRegular />}
      disabled={disabled}
      aria-label={`Edit ${singular} ${name}`}
      onClick={(event: MouseEvent<HTMLButtonElement>) => { onEdit(event.currentTarget) }}
    />
  )
}
