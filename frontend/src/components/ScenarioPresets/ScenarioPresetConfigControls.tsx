import { type ReactNode, useCallback, useEffect, useId, useMemo, useState } from 'react'

import { MessageBar, MessageBarBody, Spinner, Text } from '@fluentui/react-components'

import ParameterField from '@/components/Parameters/ParameterField'
import type { ParameterFormValue } from '@/components/Parameters/parameterForm'
import GenerateSeedGroupsTab from '@/components/Scenarios/GenerateSeedGroupsTab'
import ReadinessMessages from '@/components/Scenarios/ReadinessMessages'
import ScenarioDatasetFields from '@/components/Scenarios/ScenarioDatasetFields'
import SeedGroupTabs from '@/components/Scenarios/SeedGroupTabs'
import ScenarioTechniqueSelector from '@/components/Scenarios/ScenarioTechniqueSelector'
import {
  type DatasetSettingProblem, queriedDatasetNames, scenarioDatasetDefaults, scenarioDatasetOptions,
} from '@/components/Scenarios/datasetPresentation'
import {
  uniqueTechniqueOptions,
  type ScenarioConfigFields,
  type ScenarioConfigFormState,
} from '@/components/Scenarios/scenarioConfigForm'
import { scenarioDynamicParameters } from '@/components/Scenarios/scenarioLaunchRequest'
import { scenarioSeedGroupTabs } from '@/components/Scenarios/scenarioLaunchForm'
import { presetReadinessProblems } from '@/components/Scenarios/scenarioReadiness'
import { generationDraft, type SeedGroupGenerationDraft } from '@/components/Scenarios/seedGroupGeneration'
import { usePromptGenerators } from '@/hooks/usePromptGenerators'
import { readinessRetryable, useReadinessCheck } from '@/hooks/useReadinessCheck'
import { useScenarioDatasets } from '@/hooks/useScenarioDatasets'
import { scenariosApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type {
  RegisteredComponentReference, RegisteredScenario, ScenarioRunSizeEstimateRequest, ScenarioRunSizeEstimateResponse,
} from '@/types'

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
  /** The registered objective scorer the configuration names, which readiness checks it with; null when none. */
  objectiveScorer?: RegisteredComponentReference | null
  /** Controls listed first under Parameters, such as the objective scorer. */
  children?: ReactNode
}

/**
 * The techniques, parameters, datasets, and maximum of one scenario configuration, shared by the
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
  objectiveScorer = null,
  children,
}: ScenarioPresetConfigControlsProps) {
  const styles = useScenarioPresetConfigControlsStyles()
  const parametersTitleId = useId()
  const [datasetProjection, setDatasetProjection] = useState<ScenarioRunSizeEstimateResponse | null>(null)
  const [datasetProjectionResult, setDatasetProjectionResult] = useState<DatasetProjectionResult | null>(null)

  // Kept while the other tab is open, so switching back doesn't lose what was typed.
  const [closedGeneration, setClosedGeneration] = useState<SeedGroupGenerationDraft>(
    () => generationDraft(null, scenario.seed_group_generators),
  )
  const generators = usePromptGenerators()
  const datasetMetadata = useScenarioDatasets(scenario.scenario_name)
  const datasetBaseline = useMemo(
    () => ({
      defaults: scenarioDatasetDefaults(scenario, datasetProjection),
      options: datasetProjection?.dataset_options ?? scenarioDatasetOptions(scenario),
    }),
    [datasetProjection, scenario],
  )
  const seedGroupTab = config.generation ? 'generate' : 'random'
  const seedGroupTabs = scenarioSeedGroupTabs(scenario, { exactList: false, selected: seedGroupTab })
  // Once shown, the fields stay, so clearing the maximum doesn't take away the box being typed in.
  const datasetsNeeded = !scenario.generates_default_seed_groups
    || queriedDatasetNames(config.seed_groups, datasetBaseline.defaults).length > 0
    || config.seed_groups.max_seed_groups != null
  const [datasetsShown, setDatasetsShown] = useState(datasetsNeeded)
  if (datasetsNeeded && !datasetsShown) setDatasetsShown(true)
  const dynamicParameters = useMemo(() => scenarioDynamicParameters(scenario), [scenario])
  const reportDatasetProblems = useCallback(
    (problems: DatasetSettingProblem[]) => onDatasetValidationChange(problems[0]?.message ?? null),
    [onDatasetValidationChange],
  )
  const techniqueOptions = useMemo(() => uniqueTechniqueOptions(scenario).techniques, [scenario])

  const scenarioName = scenario.scenario_name
  const projectionIsCurrent = datasetProjectionResult?.request === estimateRequest
    && datasetProjectionResult.scenarioName === scenarioName
  const datasetProjectionLoading = Boolean(estimateRequest && !projectionIsCurrent)

  // Readiness says whether this configuration, with the scorer it names, can launch; the estimate only sizes the
  // dataset preview. While readiness checks an edit, what it last found stays shown.
  const readinessRequest = useMemo<ScenarioRunSizeEstimateRequest | null>(
    () => (estimateRequest === null ? null : {
      ...estimateRequest,
      ...(objectiveScorer ? { objective_scorer: objectiveScorer } : {}),
    }),
    [estimateRequest, objectiveScorer],
  )
  const checkReadiness = useCallback(
    (request: ScenarioRunSizeEstimateRequest, signal: AbortSignal) =>
      scenariosApi.getReadiness(scenarioName, request, signal),
    [scenarioName],
  )
  const { readiness, shown: shownReadiness, retry: retryReadiness } = useReadinessCheck({
    request: readinessRequest,
    requestKey: readinessRequest === null ? null : JSON.stringify([scenarioName, readinessRequest]),
    check: checkReadiness,
    enabled: true,
    delayMs: DATASET_PROJECTION_DEBOUNCE_MS,
  })
  const launchProblems = shownReadiness === null ? [] : presetReadinessProblems({
    readiness: shownReadiness,
    techniques: scenario.all_techniques,
    namesObjectiveScorer: Boolean(objectiveScorer),
  })
  const readinessFailure = readiness.state === 'error' ? readiness : null
  const datasetProjectionError = projectionIsCurrent ? datasetProjectionResult.error : null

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
          <SeedGroupTabs tabs={seedGroupTabs} selected={seedGroupTab} disabled={disabled}
            onSelect={(tab) => {
              if (config.generation) setClosedGeneration(config.generation)
              onDatasetValidationChange(null)
              onChange({ generation: tab === 'generate' ? config.generation ?? closedGeneration : null })
            }}>
            {config.generation ? (
              <GenerateSeedGroupsTab
                value={config.generation}
                scenarioName={scenario.scenario_name}
                generatorNames={scenario.seed_group_generators}
                generators={generators}
                disabled={disabled}
                onChange={(generation) => onChange({ generation })}
              />
            ) : datasetsShown && (
              <ScenarioDatasetFields
                scenarioName={scenario.scenario_name}
                request={config.seed_groups}
                defaults={datasetBaseline.defaults}
                options={datasetBaseline.options}
                datasets={datasetMetadata.items}
                disabled={disabled}
                loading={datasetMetadata.loading}
                metadataError={datasetMetadata.error}
                incompatibleDatasetNames={datasetMetadata.incompatibleDatasetNames}
                onReload={datasetMetadata.reload}
                onChange={(seedGroups) => onChange({ seed_groups: seedGroups })}
                onValidationChange={reportDatasetProblems}
              />
            )}
          </SeedGroupTabs>
          {/* What the server says about this configuration sits under the tray, as the launch form has it, so
              a check that comes and goes doesn't move the tray. */}
          {datasetProjectionLoading && <Spinner size="tiny" label="Updating dataset preview..." />}
          <ReadinessMessages
            subject="this preset"
            checking={readiness.state === 'loading'}
            issues={launchProblems}
            failure={readinessFailure}
            issuesLabel="Preset configuration issues"
            errorLabel="Preset readiness error"
            issuesTitle="This configuration can't launch:"
            onRetry={retryReadiness}
          />
          {datasetProjectionError !== null && (
            <MessageBar intent="warning">
              <MessageBarBody>
                {/* A problem readiness reports is shown once, above; the preview then only says it couldn't update. */}
                {launchProblems.length > 0 || (readinessFailure !== null && !readinessRetryable(readinessFailure))
                  ? 'Dataset preview could not be updated.'
                  : `Dataset preview could not be updated: ${datasetProjectionError}`}
              </MessageBarBody>
            </MessageBar>
          )}
        </div>
      </section>
    </>
  )
}
