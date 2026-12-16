import { type ReactNode, useCallback, useEffect, useId, useMemo, useState } from 'react'

import { MessageBar, MessageBarBody, Spinner, Text } from '@fluentui/react-components'

import ParameterField from '@/components/Parameters/ParameterField'
import type { ParameterFormValue } from '@/components/Parameters/parameterForm'
import DatasetActions from '@/components/Scenarios/DatasetActions'
import ScenarioDatasetTable from '@/components/Scenarios/ScenarioDatasetTable'
import ScenarioTechniqueSelector from '@/components/Scenarios/ScenarioTechniqueSelector'
import {
  type DatasetSettingProblem, scenarioDatasetDefaults, scenarioDatasetOptions,
} from '@/components/Scenarios/datasetPresentation'
import {
  uniqueTechniqueOptions,
  type ScenarioConfigFields,
  type ScenarioConfigFormState,
} from '@/components/Scenarios/scenarioConfigForm'
import {
  acceptsAnyNamedDataset,
  scenarioDynamicParameters,
  usesCompatibleDatasetPicker,
} from '@/components/Scenarios/scenarioLaunchRequest'
import { useScenarioDatasets } from '@/hooks/useScenarioDatasets'
import { scenariosApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { RegisteredScenario, ScenarioRunSizeEstimateResponse } from '@/types'

import { useScenarioPresetConfigControlsStyles } from './ScenarioPresetConfigControls.styles'

const DATASET_PROJECTION_DEBOUNCE_MS = 250

interface DatasetProjectionResult {
  request: ScenarioConfigFields
  scenarioName: string
  error: string | null
}

interface ScenarioPresetConfigControlsProps {
  scenario: RegisteredScenario
  config: ScenarioConfigFormState
  /** The configuration as it would be saved, or null while it is invalid; the dataset preview follows it. */
  estimateRequest: ScenarioConfigFields | null
  disabled: boolean
  onChange: (patch: Partial<ScenarioConfigFormState>) => void
  onScenarioParamChange: (parameterName: string, value: ParameterFormValue) => void
  /** The first dataset setting that can't be used; the preset forms show one validation message at a time. */
  onDatasetValidationChange: (error: string | null) => void
  /** False inside a dialog: Generate datasets opens another page, which would drop the dialog's edits. */
  offerGenerateDatasets?: boolean
  /** Controls listed first under Parameters, such as the objective scorer. */
  children?: ReactNode
}

/**
 * The techniques, parameters, and dataset limits of one scenario configuration, shared by the
 * scenario editor and the dialogs that configure a new scenario for a preset.
 */
export default function ScenarioPresetConfigControls({
  scenario,
  config,
  estimateRequest,
  disabled,
  onChange,
  onScenarioParamChange,
  onDatasetValidationChange,
  offerGenerateDatasets = true,
  children,
}: ScenarioPresetConfigControlsProps) {
  const styles = useScenarioPresetConfigControlsStyles()
  const parametersTitleId = useId()
  const [datasetProjection, setDatasetProjection] = useState<ScenarioRunSizeEstimateResponse | null>(null)
  const [datasetProjectionResult, setDatasetProjectionResult] = useState<DatasetProjectionResult | null>(null)

  const datasetMetadata = useScenarioDatasets(scenario.scenario_name)
  const datasetBaseline = useMemo(
    () => ({
      defaults: datasetProjection?.dataset_defaults ?? scenarioDatasetDefaults(scenario),
      options: datasetProjection?.dataset_options ?? scenarioDatasetOptions(scenario),
    }),
    [datasetProjection, scenario],
  )
  const dynamicParameters = useMemo(() => scenarioDynamicParameters(scenario), [scenario])
  const reportDatasetProblems = useCallback(
    (problems: DatasetSettingProblem[]) => onDatasetValidationChange(problems[0]?.message ?? null),
    [onDatasetValidationChange],
  )
  const techniqueOptions = useMemo(() => uniqueTechniqueOptions(scenario).techniques, [scenario])

  const scenarioName = scenario.scenario_name
  const projectionIsCurrent = datasetProjectionResult?.request === estimateRequest
    && datasetProjectionResult?.scenarioName === scenarioName
  const datasetProjectionLoading = Boolean(estimateRequest && !projectionIsCurrent)
  const datasetProjectionError = projectionIsCurrent ? datasetProjectionResult?.error : null

  useEffect(() => {
    if (!estimateRequest) return

    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      void scenariosApi.estimateRun(scenarioName, estimateRequest, controller.signal)
        .then((response) => {
          if (controller.signal.aborted) return
          setDatasetProjection(response)
          setDatasetProjectionResult({ request: estimateRequest, scenarioName, error: null })
        })
        .catch((err: unknown) => {
          if (controller.signal.aborted) return
          setDatasetProjectionResult({ request: estimateRequest, scenarioName, error: toApiError(err).detail })
        })
    }, DATASET_PROJECTION_DEBOUNCE_MS)

    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [estimateRequest, scenarioName])

  return (
    <>
      <ScenarioTechniqueSelector
        techniqueOptions={techniqueOptions}
        selectedTechniques={config.techniques}
        includeBaseline={config.includeBaseline}
        isBaselineForbidden={scenario.baseline_policy === 'forbidden'}
        disabled={disabled}
        onTechniquesChange={(techniques) => onChange({ techniques })}
        onIncludeBaselineChange={(includeBaseline) => onChange({ includeBaseline })}
      />

      <section className={styles.section} aria-labelledby={parametersTitleId}>
        <Text id={parametersTitleId} as="h2" size={400} weight="semibold">
          Parameters
        </Text>
        <div className={styles.dynamicParameters}>
          {children}
          {dynamicParameters.map((parameter) => (
            <ParameterField
              key={parameter.name}
              parameter={parameter}
              value={config.scenarioParamValues[parameter.name] ?? ''}
              disabled={disabled}
              onChange={onScenarioParamChange}
              testIdPrefix="preset-param"
            />
          ))}
          {datasetProjectionLoading && <Spinner size="tiny" label="Updating dataset preview..." />}
          {datasetProjectionError && (
            <MessageBar intent="warning">
              <MessageBarBody>
                Dataset preview could not be updated: {datasetProjectionError}
              </MessageBarBody>
            </MessageBar>
          )}
          <ScenarioDatasetTable
            request={config.datasets}
            defaults={datasetBaseline.defaults}
            effective={datasetProjection?.effective_datasets ?? datasetBaseline.defaults}
            options={datasetBaseline.options}
            datasets={datasetMetadata.items}
            disabled={disabled}
            loading={datasetMetadata.loading}
            metadataError={datasetMetadata.error}
            compatibleOnly={usesCompatibleDatasetPicker(scenario)}
            onReload={datasetMetadata.reload}
            onChange={(datasets) => onChange({ datasets })}
            onValidationChange={reportDatasetProblems}
          />
          <DatasetActions
            scenarioName={scenarioName}
            canGenerate={offerGenerateDatasets && acceptsAnyNamedDataset(scenario, datasetBaseline.options)}
          />
        </div>
      </section>
    </>
  )
}
