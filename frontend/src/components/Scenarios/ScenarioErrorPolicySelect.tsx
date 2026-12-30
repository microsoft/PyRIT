import { Select } from '@fluentui/react-components'

import HelpField from '@/components/HelpField'
import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import type { ScenarioErrorPolicy } from '@/types'

import type { ScenarioErrorSetting } from './scenarioErrorSetting'
import { useScenarioErrorPolicySelectStyles } from './ScenarioErrorPolicySelect.styles'

const STOP_AT_FIRST_ERROR: ScenarioErrorPolicy = { max_error_percent: 0 }
const KEEP_RUNNING: ScenarioErrorPolicy = { max_error_percent: 100, max_starting_errors: null }

type Choice = 'default' | 'stop' | 'continue' | 'saved'

function choiceFor(value: ScenarioErrorSetting | null, savedPolicy: ScenarioErrorSetting | null): Choice {
  if (value === null) return 'default'
  if ('max_retries' in value) return value.max_retries === 0 ? 'stop' : 'saved'
  // The other limits have no effect once the first error stops the run.
  if (value.max_error_percent === 0) return 'stop'
  return value === savedPolicy ? 'saved' : 'continue'
}

function describeLimits(setting: ScenarioErrorSetting): string {
  if ('max_retries' in setting) return `${setting.max_retries} errors`
  const { max_error_percent: run, skip_technique_if_errors_over_percent: technique, max_starting_errors: start } = setting
  return [
    run === 100 ? 'none for the run' : run !== undefined && `${run}% of the run's attacks`,
    technique === null ? 'none for a technique' : technique !== undefined && `${technique}% of a technique's`,
    start === null ? 'none at the start' : start !== undefined && `${start} errors at the start`,
  ].filter(Boolean).join(', ')
}

interface ScenarioErrorPolicySelectProps {
  readonly label?: string
  /** The chosen policy, or null to leave it to the server, whose initializers may set one. */
  readonly value: ScenarioErrorSetting | null
  /** What the run this form copies did, or null for a new run. */
  readonly savedPolicy?: ScenarioErrorSetting | null
  readonly disabled: boolean
  readonly onChange: (policy: ScenarioErrorSetting | null) => void
}

/** Choose what a scenario run does when its attacks have errors. */
export default function ScenarioErrorPolicySelect({
  label = 'When attacks have errors', value, savedPolicy = null, disabled, onChange,
}: ScenarioErrorPolicySelectProps) {
  const styles = useScenarioErrorPolicySelectStyles()
  const policies: Record<Choice, ScenarioErrorSetting | null> = {
    default: null, stop: STOP_AT_FIRST_ERROR, continue: KEEP_RUNNING, saved: savedPolicy,
  }
  const choice = choiceFor(value, savedPolicy)
  return (
    <HelpField
      label={label}
      help={HELP_DEFINITIONS.scenarioErrorPolicy}
      hint={choice === 'saved' && savedPolicy ? `Its error limits: ${describeLimits(savedPolicy)}.` : undefined}
    >
      <Select
        className={styles.select}
        value={choice}
        disabled={disabled}
        onChange={(_, data) => onChange(policies[data.value as Choice])}
      >
        {savedPolicy && choiceFor(savedPolicy, savedPolicy) === 'saved'
          && <option value="saved">Same as the original run</option>}
        <option value="default">Use the default limits</option>
        <option value="stop">Stop at the first error</option>
        <option value="continue">Keep running, but skip broken techniques</option>
      </Select>
    </HelpField>
  )
}
