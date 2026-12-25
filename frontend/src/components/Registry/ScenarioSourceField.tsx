import {
  Button,
  Combobox,
  Field,
  MessageBar,
  MessageBarActions,
  MessageBarBody,
  Option,
  Radio,
  RadioGroup,
  Spinner,
  type PositioningProps,
} from '@fluentui/react-components'

import PresetObjectiveScorerPicker from '@/components/ScenarioPresets/PresetObjectiveScorerPicker'
import ScenarioPresetConfigControls from '@/components/ScenarioPresets/ScenarioPresetConfigControls'
import ScenarioPicker from '@/components/Scenarios/ScenarioPicker'
import { useScenarioPickerStyles } from '@/components/Scenarios/ScenarioPicker.styles'
import type { ScenarioSourceDraftState } from '@/hooks/useScenarioSourceDraft'
import type { RegisteredScenario, ScenarioPresetResponse, ScorerInstance } from '@/types'
import { registeredScorerReference } from '@/utils/scorerPresentation'

import { addBlockedReason } from './scenarioSource'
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
  /** The choice and the new scenario's configuration, from `useScenarioSourceDraft`. */
  source: ScenarioSourceDraftState
  /** Registered scorers for a new scenario's objective scorer. */
  scorers: ScorerInstance[]
  scorersLoading?: boolean | undefined
  scorersError?: string | null | undefined
  disabled: boolean
}

/**
 * Chooses a new scenario, configured here starting from its scenario's defaults, or a scenario
 * that is already saved.
 */
export default function ScenarioSourceField({
  scenarios, saved, source, scorers, scorersLoading, scorersError, disabled,
}: ScenarioSourceFieldProps) {
  const styles = useSuiteDialogStyles()
  const pickerStyles = useScenarioPickerStyles()
  const { value, onChange, configuration } = source
  const options = [...saved].sort((left, right) => left.preset.name.localeCompare(right.preset.name))
  return (
    <>
      <Field label="Add">
        <RadioGroup
          value={value.kind}
          disabled={disabled}
          onChange={(_, data) => onChange({ ...value, kind: data.value === 'saved' ? 'saved' : 'new' })}
        >
          <Radio value="new" label="Configure a new scenario" />
          {/* A radio's own disabled overrides the group's, so it repeats the group's. */}
          <Radio value="saved" label="A saved scenario configuration" disabled={disabled || options.length === 0} />
        </RadioGroup>
      </Field>
      {value.kind === 'new' ? (
        <>
          <Field label="Scenario" required hint="Its techniques, datasets, and limits start from the scenario's defaults.">
            <ScenarioPicker
              className={styles.control}
              scenarios={scenarios}
              value={value.scenarioName}
              disabled={disabled}
              onChange={(scenarioName) => onChange({ ...value, scenarioName })}
            />
          </Field>
          {source.loading && <Spinner size="small" label="Loading scenario..." />}
          {source.loadError && (
            <MessageBar intent="error" layout="multiline">
              <MessageBarBody>{`Couldn't load ${value.scenarioName}. ${source.loadError}`}</MessageBarBody>
              <MessageBarActions>
                <Button className={styles.touchTarget} onClick={source.retryLoad}>Try again</Button>
              </MessageBarActions>
            </MessageBar>
          )}
          {configuration && (
            <ScenarioPresetConfigControls
              key={configuration.scenario.scenario_name}
              scenario={configuration.scenario}
              config={configuration.config}
              estimateRequest={source.estimateRequest}
              disabled={disabled}
              onChange={source.updateConfig}
              onScenarioParamChange={source.updateScenarioParam}
              onDatasetValidationChange={source.setDatasetError}
              offerGenerateDatasets={false}
              objectiveScorer={configuration.scenario.supports_objective_scorer
                ? registeredScorerReference(configuration.objectiveScorer, scorers) : null}
            >
              <PresetObjectiveScorerPicker
                scenario={configuration.scenario}
                value={configuration.objectiveScorer}
                scorers={scorers}
                scorersLoading={scorersLoading}
                scorersError={scorersError}
                disabled={disabled}
                onChange={source.updateObjectiveScorer}
              />
            </ScenarioPresetConfigControls>
          )}
          {source.validationError && (
            <MessageBar intent="warning">
              <MessageBarBody role="alert">{source.validationError}</MessageBarBody>
            </MessageBar>
          )}
        </>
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
