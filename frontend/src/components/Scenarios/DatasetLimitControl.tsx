import { Input } from '@fluentui/react-components'

import type { SeedGroupLimit } from '@/types'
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
  onChange: (value: number | 'default') => void
  onDraftChange: (text: string | null) => void
}

/** The run's maximum. An empty box shows what the run uses in gray: the scenario's default, or a saved "all". */
export default function DatasetLimitControl({
  value, defaultValue, draft, error, disabled, onChange, onDraftChange,
}: DatasetLimitControlProps) {
  const styles = useScenarioDatasetTableStyles()
  return <HelpField label="Maximum total seed groups" help={HELP_DEFINITIONS.maxSeedGroups}
    validationState={error ? 'error' : 'none'} {...(error ? { validationMessage: error } : {})}>
    <Input className={styles.limitInput} inputMode="numeric" disabled={disabled} data-dataset-limit
      placeholder={(value ?? defaultValue) === 'all' ? 'All available' : String(defaultValue)}
      value={draft ?? (typeof value === 'number' ? String(value) : '')}
      onChange={(_, data) => {
        const limit = data.value.trim() === '' ? 'default' : parseCaseLimit(data.value)
        onDraftChange(limit === null ? data.value : null)
        if (limit !== null) onChange(limit)
      }} />
  </HelpField>
}
