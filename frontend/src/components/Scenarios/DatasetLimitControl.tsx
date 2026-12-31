import { Input, Text } from '@fluentui/react-components'

import type { SeedGroupLimit } from '@/types'
import HelpField from '@/components/HelpField'
import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import { useScenarioDatasetFieldsStyles } from './ScenarioDatasetFields.styles'
import { parseCaseLimit } from './datasetPresentation'

interface DatasetLimitControlProps {
  value: SeedGroupLimit | null | undefined
  defaultValue: SeedGroupLimit
  /** Typed text that isn't a valid maximum yet, kept until it is one. */
  draft?: string | undefined
  error?: string | undefined
  disabled: boolean
  /** How many stored seed groups the datasets and filters match, or null while that isn't known. */
  matchingCount?: number | null
  onChange: (value: number | 'default') => void
  onDraftChange: (text: string | null) => void
}

/** What the datasets and filters hold beside the maximum: the number drawn from, or all there is. */
function matchingText(limit: SeedGroupLimit, matching: number): string {
  return limit !== 'all' && matching < limit ? `only ${matching} match` : `of ${matching} that match`
}

/** The run's maximum. An empty box shows what the run uses in gray: the scenario's default, or a saved "all". */
export default function DatasetLimitControl({
  value, defaultValue, draft, error, disabled, matchingCount = null, onChange, onDraftChange,
}: DatasetLimitControlProps) {
  const styles = useScenarioDatasetFieldsStyles()
  return <HelpField label="Maximum total seed groups" help={HELP_DEFINITIONS.maxSeedGroups} orientation="horizontal"
    validationState={error ? 'error' : 'none'} {...(error ? { validationMessage: error } : {})}>
    <div className={styles.limitRow}>
      <Input className={styles.limitInput} inputMode="numeric" disabled={disabled} data-dataset-limit
        placeholder={(value ?? defaultValue) === 'all' ? 'All available' : String(defaultValue)}
        value={draft ?? (typeof value === 'number' ? String(value) : '')}
        onChange={(_, data) => {
          const limit = data.value.trim() === '' ? 'default' : parseCaseLimit(data.value)
          onDraftChange(limit === null ? data.value : null)
          if (limit !== null) onChange(limit)
        }} />
      {matchingCount !== null && (
        <Text size={200} className={styles.matchingCount}>{matchingText(value ?? defaultValue, matchingCount)}</Text>
      )}
    </div>
  </HelpField>
}
