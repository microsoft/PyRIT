import type { ChangeEvent, Ref } from 'react'

import { type FieldProps, Select, type SelectOnChangeData } from '@fluentui/react-components'

import HelpField from '@/components/HelpField'
import type { TargetInstance } from '@/types'
import { fluentRef } from '@/utils/fluentRef'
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
  validationMessage?: FieldProps['validationMessage']
  /** The select itself, so a problem's Go to link can focus it. */
  selectRef?: Ref<HTMLSelectElement>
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
  selectRef,
}: TargetSelectProps) {
  const styles = useTargetSelectStyles()
  return (
    <HelpField label={label} hint={hint} help={help} required={required} validationMessage={validationMessage}>
      <Select
        ref={fluentRef(selectRef)}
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
