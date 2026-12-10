import { type FormEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import {
  Button,
  Field,
  MessageBar,
  MessageBarActions,
  MessageBarBody,
  Spinner,
  Text,
  Textarea,
} from '@fluentui/react-components'
import { useBeforeUnload, useBlocker, useNavigate, useParams } from 'react-router'

import ChatScorerPicker from '@/components/Chat/ChatScorerPicker'
import ConfirmDialog from '@/components/ConfirmDialog'
import ParameterField from '@/components/Parameters/ParameterField'
import type { ParameterFormValue } from '@/components/Parameters/parameterForm'
import DatasetActions from '@/components/Scenarios/DatasetActions'
import ScenarioDatasetTable from '@/components/Scenarios/ScenarioDatasetTable'
import ScenarioTechniqueSelector from '@/components/Scenarios/ScenarioTechniqueSelector'
import { scenarioDatasetDefaults, scenarioDatasetOptions } from '@/components/Scenarios/datasetPresentation'
import {
  uniqueTechniqueOptions,
  type ScenarioConfigFormState,
} from '@/components/Scenarios/scenarioConfigForm'
import {
  acceptsAnyNamedDataset,
  scenarioDynamicParameters,
  usesCompatibleDatasetPicker,
} from '@/components/Scenarios/scenarioLaunchRequest'
import { useScenarioDatasets } from '@/hooks/useScenarioDatasets'
import { scenarioPresetsApi, scenariosApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type {
  RegisteredScenario,
  ScenarioPresetResponse,
  ScenarioRunSizeEstimateRequest,
  ScenarioRunSizeEstimateResponse,
  ScorerInstance,
} from '@/types'
import { routerPathParamValue } from '@/utils/routeParams'
import { scorerNameReference } from '@/utils/scorerPresentation'

import { useScenarioPresetEditorStyles } from './ScenarioPresetEditor.styles'
import { presetDraftSignature, type PresetDraft } from './presetDraftSignature'
import { PRESETS_ROUTE } from './presetRoutes'
import {
  buildPresetScenarioConfig,
  configToPreset,
  presetToConfigState,
  uneditableScenarioParams,
} from './scenarioPresetForm'

const DATASET_PROJECTION_DEBOUNCE_MS = 250

type LoadStatus = 'loading' | 'ready' | 'not-found' | 'error'

interface DatasetProjectionResult {
  request: ScenarioRunSizeEstimateRequest
  scenarioName: string
  error: string | null
}

interface ScorerOptions {
  scorers: ScorerInstance[]
  scorersLoading?: boolean | undefined
  scorersError?: string | null | undefined
}

/**
 * Edits one scenario of a preset: a stored scenario preset's techniques, datasets,
 * parameters, objective scorer, and description. Its name and scenario are fixed;
 * presets create scenarios from the Registry's Scenario presets page.
 */
export default function ScenarioPresetEditor({ scorers = [], scorersLoading, scorersError }: Partial<ScorerOptions>) {
  const { presetName } = useParams<{ presetName: string }>()
  // Remount on navigation between two scenarios so every field resets to the
  // newly loaded document rather than retaining the previous one's edits.
  return (
    <ScenarioPresetEditorContent
      key={presetName}
      presetName={presetName ?? ''}
      scorers={scorers}
      scorersLoading={scorersLoading}
      scorersError={scorersError}
    />
  )
}

interface ScenarioPresetEditorContentProps extends ScorerOptions {
  presetName: string
}

function ScenarioPresetEditorContent({
  presetName, scorers, scorersLoading, scorersError,
}: ScenarioPresetEditorContentProps) {
  const styles = useScenarioPresetEditorStyles()
  const navigate = useNavigate()
  const decodedName = routerPathParamValue(presetName)
  const allowNavigation = useRef(false)
  const mounted = useRef(false)
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])

  const [status, setStatus] = useState<LoadStatus>('loading')
  const [loadError, setLoadError] = useState<string | null>(null)
  const [loaded, setLoaded] = useState<ScenarioPresetResponse | null>(null)

  const [description, setDescription] = useState('')
  const [objectiveScorer, setObjectiveScorer] = useState<string | null>(null)
  const [scenario, setScenario] = useState<RegisteredScenario | null>(null)
  const [scenarioLoading, setScenarioLoading] = useState(false)
  const [config, setConfig] = useState<ScenarioConfigFormState | null>(null)
  const [scenarioUnavailable, setScenarioUnavailable] = useState<string | null>(null)
  const [datasetError, setDatasetError] = useState<string | null>(null)
  const [datasetProjection, setDatasetProjection] = useState<ScenarioRunSizeEstimateResponse | null>(null)
  const [datasetProjectionResult, setDatasetProjectionResult] = useState<DatasetProjectionResult | null>(null)

  const [saving, setSaving] = useState(false)
  const [validationError, setValidationError] = useState<string | null>(null)
  const [saveError, setSaveError] = useState<string | null>(null)
  const [savedDraft, setSavedDraft] = useState<PresetDraft | null>(null)

  useEffect(() => {
    let cancelled = false

    const load = async (): Promise<void> => {
      let response: ScenarioPresetResponse
      try {
        response = await scenarioPresetsApi.get(decodedName)
      } catch (err) {
        if (cancelled) return
        const apiError = toApiError(err)
        setLoadError(apiError.detail)
        setStatus(apiError.status === 404 ? 'not-found' : 'error')
        return
      }
      if (cancelled) return
      setLoaded(response)
      setDescription(response.preset.description ?? '')
      setObjectiveScorer(response.preset.launch_defaults?.objective_scorer ?? null)
      setScenarioLoading(true)
      // The stored fields are the baseline for the leave guard as soon as
      // they are on screen. The configuration joins the baseline once it has
      // loaded; until then neither side holds one, so an untouched editor
      // stays clean while a typed edit is already protected.
      setSavedDraft({
        name: response.preset.name,
        description: response.preset.description ?? '',
        showInScanner: response.preset.show_in_scanner !== false,
        objectiveScorer: response.preset.launch_defaults?.objective_scorer ?? null,
        scenarioName: response.preset.scenario_name,
        config: null,
      })
      setStatus('ready')

      // The preset's scenario is fetched in full for the configured dataset caps the
      // form shows. A preset may legitimately name a scenario this deployment lacks;
      // that is an unavailable scenario, not a missing preset, so it is not a 404 here.
      try {
        const full = await scenariosApi.getScenario(response.preset.scenario_name)
        if (cancelled) return
        const hydrated = presetToConfigState(full, response.preset)
        setScenario(full)
        setConfig(hydrated)
        setSavedDraft((previous) => (previous ? { ...previous, config: hydrated } : previous))
      } catch (scenarioErr) {
        if (cancelled) return
        setScenarioUnavailable(toApiError(scenarioErr).detail)
      } finally {
        if (!cancelled) setScenarioLoading(false)
      }
    }

    void load()
    return () => {
      cancelled = true
    }
  }, [decodedName])

  // The name, scenario and scanner visibility are fixed here, so only the
  // description, objective scorer and configuration can differ from the saved baseline.
  const readOnly = loaded !== null && loaded.version === null
  const currentDraft: PresetDraft | null = savedDraft && { ...savedDraft, description, objectiveScorer, config }
  const hasUnsavedChanges = status === 'ready'
    && !readOnly
    && savedDraft !== null
    && currentDraft !== null
    && presetDraftSignature(currentDraft) !== presetDraftSignature(savedDraft)
  const shouldBlockNavigation = useCallback(
    (): boolean => hasUnsavedChanges && !allowNavigation.current,
    [hasUnsavedChanges],
  )
  const blocker = useBlocker(shouldBlockNavigation)

  useBeforeUnload(useCallback((event: BeforeUnloadEvent): void => {
    if (hasUnsavedChanges && !allowNavigation.current) {
      event.preventDefault()
      event.returnValue = ''
    }
  }, [hasUnsavedChanges]))

  const scenarioReady = scenario !== null && config !== null
  const datasetMetadata = useScenarioDatasets(scenario?.scenario_name ?? '', scenarioReady)
  const datasetBaseline = useMemo(
    () => (scenario
      ? {
        defaults: datasetProjection?.dataset_defaults ?? scenarioDatasetDefaults(scenario),
        options: datasetProjection?.dataset_options ?? scenarioDatasetOptions(scenario),
      }
      : null),
    [datasetProjection, scenario],
  )

  const dynamicParameters = useMemo(
    () => (scenario ? scenarioDynamicParameters(scenario) : []),
    [scenario],
  )
  const techniqueOptions = useMemo(
    () => (scenario ? uniqueTechniqueOptions(scenario).techniques : []),
    [scenario],
  )
  const carriedScenarioParams = useMemo(
    () => (scenario ? Object.keys(uneditableScenarioParams(scenario, loaded?.preset ?? null)) : []),
    [loaded, scenario],
  )
  const techniqueIssues = loaded?.issues.filter((issue) => issue.field === 'techniques') ?? []
  const storedScorer = loaded?.preset.launch_defaults?.objective_scorer ?? null
  // A scenario without a scorer control keeps the stored scorer until the operator removes it.
  const unsupportedScorer = scenario && !scenario.supports_objective_scorer && objectiveScorer === storedScorer
    ? storedScorer : null
  const builtConfig = useMemo(
    () => (scenario && config ? buildPresetScenarioConfig(scenario, config, loaded?.preset ?? null) : null),
    [config, loaded, scenario],
  )
  const scenarioName = scenario?.scenario_name
  const projectionRequest = builtConfig?.ok ? builtConfig.config : null
  const projectionIsCurrent = datasetProjectionResult?.request === projectionRequest
    && datasetProjectionResult?.scenarioName === scenarioName
  const datasetProjectionLoading = Boolean(scenarioName && projectionRequest && !projectionIsCurrent)
  const datasetProjectionError = projectionIsCurrent ? datasetProjectionResult?.error : null

  useEffect(() => {
    if (!scenarioName || !projectionRequest) return

    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      void scenariosApi.estimateRun(scenarioName, projectionRequest, controller.signal)
        .then((response) => {
          if (controller.signal.aborted) return
          setDatasetProjection(response)
          setDatasetProjectionResult({ request: projectionRequest, scenarioName, error: null })
        })
        .catch((err: unknown) => {
          if (controller.signal.aborted) return
          setDatasetProjectionResult({ request: projectionRequest, scenarioName, error: toApiError(err).detail })
        })
    }, DATASET_PROJECTION_DEBOUNCE_MS)

    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [projectionRequest, scenarioName])

  const updateConfig = (patch: Partial<ScenarioConfigFormState>): void => {
    setConfig((current) => (current ? { ...current, ...patch } : current))
    setValidationError(null)
  }

  const updateScenarioParam = useCallback((parameterName: string, value: ParameterFormValue) => {
    setConfig((current) => (current
      ? { ...current, scenarioParamValues: { ...current.scenarioParamValues, [parameterName]: value } }
      : current))
    setValidationError(null)
  }, [])

  const handleSubmit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault()
    if (saving || loaded === null) {
      return
    }
    setSaveError(null)
    if (!scenario || !config) {
      setValidationError('Wait for the scenario to finish loading.')
      return
    }
    if (!builtConfig?.ok) {
      setValidationError(builtConfig?.error ?? 'Wait for the scenario to finish loading.')
      return
    }
    if (datasetError) {
      setValidationError(datasetError)
      return
    }
    if (loaded.version === null) {
      setSaveError(`'${loaded.preset.name}' is defined in code and cannot be edited here.`)
      return
    }
    setValidationError(null)

    const preset = configToPreset(
      {
        name: loaded.preset.name,
        scenarioName: scenario.scenario_name,
        description,
        objectiveScorer: scenario.supports_objective_scorer ? objectiveScorer : unsupportedScorer,
      },
      builtConfig.config,
      { scenario, previous: loaded.preset },
    )

    setSaving(true)
    try {
      await scenarioPresetsApi.update(loaded.preset.name, preset, loaded.version)
      allowNavigation.current = true
      // A router navigate keeps working after unmount, so a save that finishes
      // once the operator has left must not pull them to the library.
      if (mounted.current) {
        void navigate(PRESETS_ROUTE)
      }
    } catch (err) {
      setSaveError(toApiError(err).detail)
      setSaving(false)
    }
  }

  if (status === 'loading') {
    return (
      <section className={styles.root}>
        <div className={styles.centeredState}>
          <Spinner label="Loading scenario..." />
        </div>
      </section>
    )
  }

  if (status !== 'ready' || loaded === null) {
    return (
      <section className={styles.root}>
        <div className={styles.centeredState} data-testid="editor-error-state">
          <MessageBar intent="error">
            <MessageBarBody>
              {status === 'not-found' ? `No scenario configuration named "${decodedName}".` : loadError}
            </MessageBarBody>
          </MessageBar>
          <Button appearance="primary" onClick={() => { void navigate(PRESETS_ROUTE) }}>
            Back to presets
          </Button>
        </div>
      </section>
    )
  }

  const discardAndLeave = (): void => {
    if (blocker.state === 'blocked') {
      blocker.proceed()
    }
  }

  const keepEditing = (): void => {
    if (blocker.state === 'blocked') {
      blocker.reset()
    }
  }

  return (
    <section
      className={styles.root}
      data-testid="scenario-preset-editor"
      aria-labelledby="scenario-preset-editor-title"
    >
      <div className={styles.headerText}>
        <Text id="scenario-preset-editor-title" as="h1" size={600} weight="semibold">
          Edit {loaded.preset.scenario_name}
        </Text>
        <Text size={300} className={styles.subtitle}>
          Scenario configuration: {loaded.preset.name}. The target, concurrency, and retries are chosen at launch.
        </Text>
      </div>

      <form className={styles.form} onSubmit={(event) => { void handleSubmit(event) }} noValidate>
        {saveError && (
          <MessageBar intent="error">
            <MessageBarBody role="alert">{saveError}</MessageBarBody>
          </MessageBar>
        )}
        {validationError && (
          <MessageBar intent="warning">
            <MessageBarBody role="alert">{validationError}</MessageBarBody>
          </MessageBar>
        )}
        {techniqueIssues.length > 0 && (
          <MessageBar intent="warning" data-testid="dropped-techniques-warning">
            <MessageBarBody>
              {techniqueIssues.map((issue) => issue.message).join(' ')} Stored techniques
              are preserved on save unless you remove them below.
            </MessageBarBody>
          </MessageBar>
        )}
        {carriedScenarioParams.length > 0 && (
          <MessageBar intent="info" data-testid="carried-params-notice">
            <MessageBarBody>
              This scenario carries parameters this editor has no field for
              ({carriedScenarioParams.join(', ')}). They are preserved as-is on save.
            </MessageBarBody>
          </MessageBar>
        )}
        {scenarioUnavailable && (
          <MessageBar intent="warning" data-testid="scenario-unavailable-warning">
            <MessageBarBody>
              {loaded.preset.scenario_name} is not available here ({scenarioUnavailable}). Its
              configuration cannot be edited in this deployment.
            </MessageBarBody>
          </MessageBar>
        )}

        <div className={styles.section}>
          <Field label="Description">
            <Textarea
              className={styles.control}
              value={description}
              disabled={saving}
              onChange={(_, data) => setDescription(data.value)}
              data-testid="preset-description-input"
            />
          </Field>
        </div>

        {scenarioLoading && <Spinner label="Loading scenario..." />}

        {scenario && config && (
          <>
            <ScenarioTechniqueSelector
              techniqueOptions={techniqueOptions}
              selectedTechniques={config.techniques}
              includeBaseline={config.includeBaseline}
              isBaselineForbidden={scenario.baseline_policy === 'forbidden'}
              disabled={saving}
              onTechniquesChange={(techniques) => updateConfig({ techniques })}
              onIncludeBaselineChange={(includeBaseline) => updateConfig({ includeBaseline })}
            />

            <section className={styles.section} aria-labelledby="preset-parameters-title">
              <Text id="preset-parameters-title" as="h2" size={400} weight="semibold">
                Parameters
              </Text>
              <div className={styles.dynamicParameters}>
                {scenario.supports_objective_scorer && (
                  <ChatScorerPicker
                    label="Objective scorer"
                    usage="scenario"
                    value={scorerNameReference(objectiveScorer, scorers)}
                    scorers={scorers}
                    loading={scorersLoading}
                    error={scorersError}
                    disabled={saving}
                    onChange={(value) => {
                      setObjectiveScorer(value?.registry_name ?? null)
                      setValidationError(null)
                    }}
                  />
                )}
                {unsupportedScorer && (
                  <MessageBar intent="warning" data-testid="unsupported-scorer-warning">
                    <MessageBarBody>
                      This saved scenario stores objective scorer {unsupportedScorer}, which {scenario.scenario_name}{' '}
                      cannot use. Presets that include it refuse to launch until you remove the scorer.
                    </MessageBarBody>
                    <MessageBarActions>
                      <Button disabled={saving} onClick={() => setObjectiveScorer(null)}>Remove scorer</Button>
                    </MessageBarActions>
                  </MessageBar>
                )}
                {dynamicParameters.map((parameter) => (
                  <ParameterField
                    key={parameter.name}
                    parameter={parameter}
                    value={config.scenarioParamValues[parameter.name] ?? ''}
                    disabled={saving}
                    onChange={updateScenarioParam}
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
                {datasetBaseline && <>
                  <ScenarioDatasetTable
                    request={config.datasets}
                    defaults={datasetBaseline.defaults}
                    effective={datasetProjection?.effective_datasets ?? datasetBaseline.defaults}
                    options={datasetBaseline.options}
                    datasets={datasetMetadata.items}
                    disabled={saving}
                    loading={datasetMetadata.loading}
                    metadataError={datasetMetadata.error}
                    compatibleOnly={usesCompatibleDatasetPicker(scenario)}
                    onReload={datasetMetadata.reload}
                    onChange={(datasets) => updateConfig({ datasets })}
                    onValidationChange={setDatasetError}
                  />
                  <DatasetActions
                    scenarioName={scenario.scenario_name}
                    canGenerate={acceptsAnyNamedDataset(scenario, datasetBaseline.options)}
                  />
                </>}
              </div>
            </section>
          </>
        )}

        <div className={styles.actions}>
          <Button
            className={styles.touchTarget}
            appearance="primary"
            type="submit"
            disabled={saving || !scenarioReady}
            data-testid="save-preset-btn"
          >
            {saving ? 'Saving...' : 'Save scenario'}
          </Button>
          <Button
            className={styles.touchTarget}
            appearance="secondary"
            disabled={saving}
            onClick={() => { void navigate(PRESETS_ROUTE) }}
          >
            Cancel
          </Button>
        </div>
      </form>

      <ConfirmDialog
        open={blocker.state === 'blocked'}
        title={saving ? 'Leave while saving?' : 'Discard unsaved changes?'}
        confirmLabel={saving ? 'Leave' : 'Discard changes'}
        cancelLabel={saving ? 'Stay' : 'Keep editing'}
        onConfirm={discardAndLeave}
        onCancel={keepEditing}
      >
        {saving
          ? 'The save continues after you leave. If it fails, you will not see the error.'
          : 'Your unsaved scenario changes will be lost if you continue.'}
      </ConfirmDialog>
    </section>
  )
}
