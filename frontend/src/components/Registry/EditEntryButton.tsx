import type { MouseEvent } from 'react'

import { Button, Tooltip, useRestoreFocusTarget } from '@fluentui/react-components'
import { EditRegular } from '@fluentui/react-icons'

import type { RegistryEntryOrigin } from '@/types'

import { useEditEntryStyles } from './EditEntry.styles'

/** Why an entry that isn't saved can't be edited. */
const NOT_SAVED_REASONS: Readonly<Record<Exclude<RegistryEntryOrigin, 'saved'>, string>> = {
  configuration: "An initializer registered it, so it can't be edited here.",
  temporary: "It's temporary, so it has no saved settings to edit.",
}

interface EditEntryButtonProps {
  /** What the entry is, such as "converter", for the button's name. */
  singular: string
  name: string
  origin: RegistryEntryOrigin | null | undefined
  /** Why a saved entry can't be edited right now. */
  disabledReason?: string | undefined
  /** Opens the entry's edit dialog. The button is given back the keyboard when the dialog closes. */
  onEdit: (button: HTMLButtonElement) => void
}

/** The button that changes a saved entry, for a row's actions column. When it can't be edited it's grayed out and says why. */
export default function EditEntryButton({ singular, name, origin, disabledReason, onEdit }: EditEntryButtonProps) {
  const styles = useEditEntryStyles()
  const restoreFocusTarget = useRestoreFocusTarget()
  if (!origin) return null
  const reason = origin === 'saved' ? disabledReason : NOT_SAVED_REASONS[origin]
  // Beside the button, since above it the tooltip would cover the button of the row above.
  return (
    <Tooltip relationship="description" positioning="before" content={reason ?? 'Change its saved settings.'}>
      <Button
        {...restoreFocusTarget}
        className={styles.button}
        appearance="subtle"
        size="small"
        icon={<EditRegular />}
        aria-label={`Edit ${singular} ${name}`}
        disabledFocusable={reason !== undefined}
        onClick={(event: MouseEvent<HTMLButtonElement>) => { onEdit(event.currentTarget) }}
      />
    </Tooltip>
  )
}
