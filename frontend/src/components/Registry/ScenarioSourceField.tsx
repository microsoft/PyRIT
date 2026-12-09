import { Combobox, Field, Option, Radio, RadioGroup, type PositioningProps } from '@fluentui/react-components'

import ScenarioPicker from '@/components/Scenarios/ScenarioPicker'
import { useScenarioPickerStyles } from '@/components/Scenarios/ScenarioPicker.styles'
import type { RegisteredScenario, ScenarioPresetResponse } from '@/types'

import { addBlockedReason, type ScenarioSourceDraft } from './scenarioSource'
import { useSuiteDialogStyles } from './SuiteDialogs.styles'

// Stable nested values prevent Fluent from rebuilding the popup position manager on rerenders.
const SAVED_SCENARIO_POSITIONING: PositioningProps = {
  align: 'start',
  autoSize: 'height',
  fallbackPositions: ['above', 'after', 'after-top', 'before', 'before-top'],
  matchTargetSize: 'width',
  offset: { crossAxis: 0, mainAxis: 2 },
  position: 'below',
}

interface ScenarioSourceFieldProps {
  scenarios: RegisteredScenario[]
  /** Scenarios already saved, stored or defined in code; those with issues are listed but can't be picked. */
  saved: ScenarioPresetResponse[]
  value: ScenarioSourceDraft
  onChange: (value: ScenarioSourceDraft) => void
  disabled: boolean
}

/** Chooses a new scenario with its scenario's defaults or a scenario that is already saved. */
export default function ScenarioSourceField({ scenarios, saved, value, onChange, disabled }: ScenarioSourceFieldProps) {
  const styles = useSuiteDialogStyles()
  const pickerStyles = useScenarioPickerStyles()
  const options = [...saved].sort((left, right) => left.preset.name.localeCompare(right.preset.name))
  return (
    <>
      <Field label="Add">
        <RadioGroup
          value={value.kind}
          disabled={disabled}
          onChange={(_, data) => onChange({ ...value, kind: data.value === 'saved' ? 'saved' : 'new' })}
        >
          <Radio value="new" label="A new scenario with its defaults" />
          {/* A radio's own disabled overrides the group's, so it repeats the group's. */}
          <Radio value="saved" label="A saved scenario configuration" disabled={disabled || options.length === 0} />
        </RadioGroup>
      </Field>
      {value.kind === 'new' ? (
        <Field label="Scenario" required hint="You can change its techniques, datasets, and limits after adding it.">
          <ScenarioPicker
            className={styles.control}
            scenarios={scenarios}
            value={value.scenarioName}
            disabled={disabled}
            onChange={(scenarioName) => onChange({ ...value, scenarioName })}
          />
        </Field>
      ) : (
        <Field
          label="Scenario configuration"
          required
          hint="It is added as it is. Editing it later changes every preset that uses it."
        >
          <Combobox
            className={styles.control}
            listbox={{ className: pickerStyles.listbox }}
            positioning={SAVED_SCENARIO_POSITIONING}
            value={value.presetName}
            selectedOptions={value.presetName ? [value.presetName] : []}
            disabled={disabled}
            placeholder="Choose a scenario configuration"
            onOptionSelect={(_, data) => {
              if (data.optionValue) onChange({ ...value, presetName: data.optionValue })
            }}
          >
            {options.map((item) => {
              const blocked = addBlockedReason(item, 'picker')
              return (
                <Option
                  key={item.preset.name}
                  value={item.preset.name}
                  text={item.preset.name}
                  disabled={blocked !== null}
                >
                  {`${item.preset.name} (${item.preset.scenario_name})${blocked === null ? '' : ` - ${blocked}`}`}
                </Option>
              )
            })}
          </Combobox>
        </Field>
      )}
    </>
  )
}
