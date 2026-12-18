import { Combobox, Option, type PositioningProps } from '@fluentui/react-components'

import type { RegisteredScenario } from '@/types'

import { useScenarioPickerStyles } from './ScenarioPicker.styles'

// Stable nested values prevent Fluent from rebuilding the popup position manager on rerenders.
const SCENARIO_PICKER_POSITIONING: PositioningProps = {
  align: 'start',
  autoSize: 'height',
  fallbackPositions: ['above-start'],
  matchTargetSize: 'width',
  offset: { crossAxis: 0, mainAxis: 2 },
  overflowBoundary: 'window',
  position: 'below',
}

interface ScenarioPickerProps {
  scenarios: RegisteredScenario[]
  /** The selected scenario name, or an empty string for none. */
  value: string
  onChange: (scenarioName: string) => void
  disabled?: boolean
  className?: string
}

/** Picks one registered scenario by name. Wrap it in a `Field` to label it. */
export default function ScenarioPicker({
  scenarios,
  value,
  onChange,
  disabled = false,
  className,
}: ScenarioPickerProps) {
  const styles = useScenarioPickerStyles()
  return (
    <Combobox
      className={className}
      listbox={{ className: styles.listbox }}
      positioning={SCENARIO_PICKER_POSITIONING}
      value={value}
      selectedOptions={value ? [value] : []}
      disabled={disabled}
      placeholder="Choose a scenario"
      onOptionSelect={(_, data) => {
        if (data.optionValue) {
          onChange(data.optionValue)
        }
      }}
    >
      {scenarios.map((scenario) => (
        <Option key={scenario.scenario_name} value={scenario.scenario_name}>
          {scenario.scenario_name}
        </Option>
      ))}
    </Combobox>
  )
}
