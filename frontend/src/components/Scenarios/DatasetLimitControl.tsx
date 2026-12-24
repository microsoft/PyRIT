import { useRef } from 'react'

import { Button, Input } from '@fluentui/react-components'

import type { SeedGroupLimit } from '@/types'
import { fluentRef } from '@/utils/fluentRef'
import HelpField from '@/components/HelpField'
import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import { useScenarioDatasetTableStyles } from './ScenarioDatasetTable.styles'
import { parseCaseLimit } from './datasetPresentation'

interface DatasetLimitControlProps {
  value: SeedGroupLimit | null | undefined
  defaultValue: SeedGroupLimit
  /** Typed text that isn't a valid maximum yet, kept until it is one. */
  draft?: string | undefined
  error?: string | undefined
  disabled: boolean
  onChange: (value: SeedGroupLimit | 'default') => void
  onDraftChange: (text: string | null) => void
}

/** The run's maximum. The box starts with the default, and an empty box means all available. */
export default function DatasetLimitControl({
  value, defaultValue, draft, error, disabled, onChange, onDraftChange,
}: DatasetLimitControlProps) {
  const styles = useScenarioDatasetTableStyles()
  const inputRef = useRef<HTMLInputElement>(null)
  const limit = value ?? defaultValue
  return <HelpField label="Maximum total seed groups" help={HELP_DEFINITIONS.maxSeedGroups}
    hint="Blank uses all available." validationState={error ? 'error' : 'none'}
    {...(error ? { validationMessage: error } : {})}>
    {(fieldProps) => <div className={styles.controls}>
      <Input {...fieldProps} ref={fluentRef(inputRef)} className={styles.limitInput} inputMode="numeric" disabled={disabled}
        placeholder="All available" data-dataset-limit value={draft ?? (limit === 'all' ? '' : String(limit))}
        onChange={(_, data) => {
          if (data.value.trim() === '') {
            onDraftChange(null)
            onChange('all')
            return
          }
          onDraftChange(data.value)
          const parsed = parseCaseLimit(data.value)
          if (parsed !== null) onChange(parsed)
        }} />
      {(draft !== undefined || limit !== defaultValue) && <Button className={styles.button} disabled={disabled}
        onClick={() => {
          onDraftChange(null)
          onChange('default')
          // This button goes away, so the box takes its focus.
          inputRef.current?.focus()
        }}>Reset to {defaultValue === 'all' ? 'all available' : defaultValue}</Button>}
    </div>}
  </HelpField>
}
