import type { ChangeEvent } from 'react'

import { Select, type SelectOnChangeData } from '@fluentui/react-components'

import HelpField from '@/components/HelpField'
import type { TargetInstance } from '@/types'
import { targetOptionLabel } from '@/utils/targetIdentity'

import { useTargetSelectStyles } from './TargetSelect.styles'

interface TargetSelectProps {
  targets: TargetInstance[]
  value: string
  onChange: (target: TargetInstance | null) => void
  label: string
  hint?: string
  readonly help?: string
  placeholder?: string
  disabled?: boolean
  required?: boolean
  validationMessage?: string | undefined
}

/** A controlled registry selector; the caller owns selection and persistence. */
export default function TargetSelect({
  targets,
  value,
  onChange,
  label,
  hint,
  help,
  placeholder = 'Select a target',
  disabled = false,
  required = false,
  validationMessage,
}: TargetSelectProps) {
  const styles = useTargetSelectStyles()
  return (
    <HelpField label={label} hint={hint} help={help} required={required} validationMessage={validationMessage}>
      <Select
        className={styles.select}
        value={value}
        disabled={disabled}
        onChange={(_: ChangeEvent<HTMLSelectElement>, data: SelectOnChangeData) => {
          onChange(targets.find((target: TargetInstance) => target.target_registry_name === data.value) ?? null)
        }}
      >
        <option value="">{placeholder}</option>
        {targets.map((target: TargetInstance) => (
          <option key={target.target_registry_name} value={target.target_registry_name}>
            {targetOptionLabel(target)}
          </option>
        ))}
      </Select>
    </HelpField>
  )
}
