import { useId, useState } from 'react'

import { Button, Select, Text } from '@fluentui/react-components'

import HelpField from '@/components/HelpField'
import type { RegistryReferenceOption } from '@/types'

import { useReferenceFieldStyles } from './ReferenceField.styles'

interface ReferenceFieldProps {
  label: string
  options: RegistryReferenceOption[]
  value: string | string[]
  multiple?: boolean | undefined
  disabled?: boolean
  required?: boolean
  hint?: string
  readonly help?: string | undefined
  readonly validationMessage?: string | undefined
  /** The empty option of a single reference; defaults to leaving the parameter unset. */
  readonly placeholder?: string | undefined
  onChange: (value: string | string[]) => void
}

/** Ordered registry references. Repeated entries are intentional. */
export default function ReferenceField({
  label, options, value, multiple = false, disabled = false, required = false, hint, help, validationMessage,
  placeholder, onChange,
}: ReferenceFieldProps) {
  const styles = useReferenceFieldStyles()
  const [pending, setPending] = useState('')
  const [entryIds, setEntryIds] = useState<string[]>([])
  const id = useId()
  const [nextId, setNextId] = useState(0)
  const selected = Array.isArray(value) ? value : []

  const move = (index: number, delta: number): void => {
    const target = index + delta
    if (index < 0 || target < 0 || index >= selected.length || target >= selected.length) return
    const next = [...selected]
    const ids = selected.map((_, position) => entryIds[position] ?? `${id}-initial-${position}`)
    const itemA = next[index]
    const itemB = next[target]
    const idA = ids[index]
    const idB = ids[target]
    if (itemA !== undefined && itemB !== undefined && idA !== undefined && idB !== undefined) {
      next[index] = itemB
      next[target] = itemA
      ids[index] = idB
      ids[target] = idA
      setEntryIds(ids)
      onChange(next)
    }
  }

  return (
    <div className={styles.root}>
      <HelpField label={label} hint={hint} help={help} required={required} validationMessage={validationMessage}>
        <Select
          className={styles.control}
          value={multiple ? pending : typeof value === 'string' ? value : ''}
          disabled={disabled}
          onChange={(_, data) => multiple ? setPending(data.value) : onChange(data.value)}
        >
          <option value="">{multiple ? 'Select an instance to add' : placeholder ?? 'Use default / not set'}</option>
          {options.map((option) => (
            <option key={option.name} value={option.name}>{option.name} ({option.type})</option>
          ))}
        </Select>
      </HelpField>
      {multiple && (
        <>
          <Button
            className={styles.action}
            disabled={disabled || !pending}
            onClick={() => {
              setEntryIds([...selected.map((_, index) => entryIds[index] ?? `${id}-initial-${index}`), `${id}-${nextId}`])
              setNextId(nextId + 1)
              onChange([...selected, pending])
            }}
          >Add to {label}</Button>
          {selected.map((name, index) => (
            <div className={styles.row} key={entryIds[index] ?? `${id}-initial-${index}`}>
              <Text>{index + 1}. {name}</Text>
              <Button className={styles.action} aria-label={`Move ${label} ${index + 1} up`}
                disabled={disabled || index === 0} onClick={() => move(index, -1)}>Up</Button>
              <Button className={styles.action} aria-label={`Move ${label} ${index + 1} down`}
                disabled={disabled || index === selected.length - 1} onClick={() => move(index, 1)}>Down</Button>
              <Button className={styles.action} aria-label={`Remove ${label} ${index + 1}`} disabled={disabled}
                onClick={() => {
                  setEntryIds(selected.map((_, position) => entryIds[position] ?? `${id}-initial-${position}`)
                    .filter((_, position) => position !== index))
                  onChange(selected.filter((_, position) => position !== index))
                }}>Remove</Button>
            </div>
          ))}
        </>
      )}
    </div>
  )
}
