import { Select } from '@fluentui/react-components'

import HelpField from '@/components/HelpField'
import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import type { ScenarioErrorPolicy } from '@/types'

const STOP_AT_FIRST_ERROR: ScenarioErrorPolicy = { max_error_percent: 0 }
const KEEP_RUNNING: ScenarioErrorPolicy = { max_error_percent: 100, max_starting_errors: null }

type Choice = 'default' | 'stop' | 'continue' | 'saved'

function choiceFor(value: ScenarioErrorPolicy | null, savedPolicy: ScenarioErrorPolicy | null): Choice {
  if (value === null) return 'default'
  // The other limits have no effect once the first error stops the run.
  if (value.max_error_percent === 0) return 'stop'
  return value === savedPolicy ? 'saved' : 'continue'
}

interface ScenarioErrorPolicySelectProps {
  /** The chosen policy, or null to leave it to the server, whose initializers may set one. */
  readonly value: ScenarioErrorPolicy | null
  /** The policy of the run this form copies, or null for a new run. */
  readonly savedPolicy?: ScenarioErrorPolicy | null
  readonly disabled: boolean
  readonly onChange: (policy: ScenarioErrorPolicy | null) => void
}

/** Choose what a scenario run does when its attacks have errors. */
export default function ScenarioErrorPolicySelect({ value, savedPolicy = null, disabled, onChange }: ScenarioErrorPolicySelectProps) {
  const policies: Record<Choice, ScenarioErrorPolicy | null> = {
    default: null, stop: STOP_AT_FIRST_ERROR, continue: KEEP_RUNNING, saved: savedPolicy,
  }
  return (
    <HelpField label="When attacks have errors" help={HELP_DEFINITIONS.scenarioErrorPolicy}>
      <Select
        value={choiceFor(value, savedPolicy)}
        disabled={disabled}
        onChange={(_, data) => onChange(policies[data.value as Choice])}
      >
        {savedPolicy && choiceFor(savedPolicy, savedPolicy) === 'saved'
          && <option value="saved">Same as the original run</option>}
        <option value="default">Use the default limits</option>
        <option value="stop">Stop at the first error</option>
        <option value="continue">Keep running</option>
      </Select>
    </HelpField>
  )
}
