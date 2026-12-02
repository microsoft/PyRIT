import { type FormEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import {
  Button,
  Field,
  Input,
  type LabelProps,
  MessageBar,
  MessageBarActions,
  MessageBarBody,
  Option,
  Spinner,
  Combobox,
  Switch,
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
  initialScenarioConfigState,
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
import { fetchAllPages } from '@/utils/fetchAllPages'
import { routerPathParamValue } from '@/utils/routeParams'
import { scorerNameReference } from '@/utils/scorerPresentation'

import ScannerVisibilityLabel from './ScannerVisibilityLabel'
import { useScenarioPresetEditorStyles } from './ScenarioPresetEditor.styles'
import { presetDraftSignature, type PresetDraft } from './presetDraftSignature'
import { PRESETS_ROUTE } from './presetRoutes'
import {
  buildPresetScenarioConfig,
  configToPreset,
  presetToConfigState,
  uneditableScenarioParams,
  validatePresetName,
} from './scenarioPresetForm'

/** Items requested per catalog page while paging the scenario picker's options. */
const CATALOG_PAGE_SIZE = 200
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

interface ScenarioPresetEditorProps extends Partial<ScorerOptions> {
  mode: 'create' | 'edit'
}

export default function ScenarioPresetEditor({ mode, scorers = [], scorersLoading, scorersError }: ScenarioPresetEditorProps) {
  const { presetName } = useParams<{ presetName: string }>()
  // Remount on navigation between two presets so every field resets to the
  // newly loaded document rather than retaining the previous one's edits.
  return (
    <ScenarioPresetEditorContent
      key={presetName ?? 'new'}
      mode={mode}
      presetName={presetName}
      scorers={scorers}
      scorersLoading={scorersLoading}
      scorersError={scorersError}
    />
  )
}

interface ScenarioPresetEditorContentProps extends ScorerOptions {
  mode: 'create' | 'edit'
  presetName: string | undefined
}

function ScenarioPresetEditorContent({
  mode, presetName, scorers, scorersLoading, scorersError,
}: ScenarioPresetEditorContentProps) {
  const styles = useScenarioPresetEditorStyles()
  const navigate = useNavigate()
  const decodedName = presetName === undefined ? '' : routerPathParamValue(presetName)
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
  const [catalog, setCatalog] = useState<RegisteredScenario[]>([])
  const [loaded, setLoaded] = useState<ScenarioPresetResponse | null>(null)

  const [name, setName] = useState(mode === 'edit' ? decodedName : '')
  const [description, setDescription] = useState('')
  const [showInScanner, setShowInScanner] = useState(true)
  const [objectiveScorer, setObjectiveScorer] = useState<string | null>(null)
  const [selectedScenarioName, setSelectedScenarioName] = useState('')
  const [scenario, setScenario] = useState<RegisteredScenario | null>(null)
  const [scenarioLoading, setScenarioLoading] = useState(false)
  const scenarioRequestSequence = useRef(0)
  const [resolvedScenarioRequestSequence, setResolvedScenarioRequestSequence] = useState<number | null>(null)
  const [config, setConfig] = useState<ScenarioConfigFormState | null>(null)
  const [scenarioUnavailable, setScenarioUnavailable] = useState<string | null>(null)
  const [datasetError, setDatasetError] = useState<string | null>(null)
  const [datasetProjection, setDatasetProjection] = useState<ScenarioRunSizeEstimateResponse | null>(null)
  const [datasetProjectionResult, setDatasetProjectionResult] = useState<DatasetProjectionResult | null>(null)

  const [saving, setSaving] = useState(false)
  const [validationError, setValidationError] = useState<string | null>(null)
  const [saveError, setSaveError] = useState<string | null>(null)
  const [savedDraft, setSavedDraft] = useState<PresetDraft>({
    name: mode === 'edit' ? decodedName : '',
    description: '',
    showInScanner: true,
    objectiveScorer: null,
    scenarioName: '',
    config: null,
  })

  useEffect(() => {
    let cancelled = false

    const load = async (): Promise<void> => {
      try {
        const scenarios = await fetchAllPages(
          (cursor) => scenariosApi.listCatalog(CATALOG_PAGE_SIZE, cursor, false),
          undefined,
          (entry) => entry.scenario_name,
        )
        if (cancelled) return
        setCatalog(scenarios)

        if (mode === 'create') {
          setStatus('ready')
          return
        }

        const response = await scenarioPresetsApi.get(decodedName)
        if (cancelled) return
        setLoaded(response)
        setName(response.preset.name)
        setDescription(response.preset.description ?? '')
        setShowInScanner(response.preset.show_in_scanner !== false)
        setObjectiveScorer(response.preset.launch_defaults?.objective_scorer ?? null)
        setSelectedScenarioName(response.preset.scenario_name)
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

        // The list endpoint omits run-size estimates, so the preset's scenario is
        // re-fetched in full to get the configured dataset caps the form shows.
        // A preset may legitimately name a scenario this deployment lacks; that
        // is an unavailable scenario, not a missing preset, so it must not be
        // reported as a 404 on the preset itself.
        try {
          const full = await scenariosApi.getScenario(response.preset.scenario_name)
          if (cancelled) return
          const hydrated = presetToConfigState(full, response.preset)
          setScenario(full)
          setConfig(hydrated)
          setResolvedScenarioRequestSequence(scenarioRequestSequence.current)
          setSavedDraft((previous) => ({ ...previous, config: hydrated }))
        } catch (scenarioErr) {
          if (cancelled) return
          setScenarioUnavailable(toApiError(scenarioErr).detail)
        } finally {
          if (!cancelled) {
            setScenarioLoading(false)
            setValidationError(null)
          }
        }
      } catch (err) {
        if (cancelled) return
        const apiError = toApiError(err)
        setLoadError(apiError.detail)
        setStatus(apiError.status === 404 ? 'not-found' : 'error')
      }
    }

    void load()
    return () => {
      cancelled = true
      scenarioRequestSequence.current += 1
    }
  }, [decodedName, mode])

  const readOnly = loaded !== null && loaded.version === null
  const currentDraft: PresetDraft = {
    name, description, showInScanner, objectiveScorer, scenarioName: selectedScenarioName, config,
  }
  const hasUnsavedChanges = status === 'ready'
    && !readOnly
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

  const handleScenarioChange = useCallback(async (nextScenarioName: string): Promise<void> => {
    const requestSequence = scenarioRequestSequence.current + 1
    scenarioRequestSequence.current = requestSequence
    setSelectedScenarioName(nextScenarioName)
    setScenario(null)
    setConfig(null)
    setScenarioLoading(true)
    setSaveError(null)
    setValidationError(null)
    setDatasetError(null)
    setDatasetProjection(null)
    setDatasetProjectionResult(null)
    try {
      const full = await scenariosApi.getScenario(nextScenarioName)
      if (requestSequence !== scenarioRequestSequence.current) return
      if (full.scenario_name !== nextScenarioName) {
        setSaveError('Loaded metadata does not match the selected scenario. Select it again to retry.')
        return
      }
      setScenario(full)
      setConfig(initialScenarioConfigState(full))
      setResolvedScenarioRequestSequence(requestSequence)
    } catch (err) {
      if (requestSequence !== scenarioRequestSequence.current) return
      setSaveError(toApiError(err).detail)
    } finally {
      if (requestSequence === scenarioRequestSequence.current) {
        setScenarioLoading(false)
        setValidationError(null)
      }
    }
  }, [])

  const scenarioIsCurrent = scenario !== null && scenario.scenario_name === selectedScenarioName
  const datasetMetadata = useScenarioDatasets(selectedScenarioName, scenarioIsCurrent)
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
  const projectionRequest = !scenarioLoading && scenarioIsCurrent && builtConfig?.ok ? builtConfig.config : null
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
    if (saving) {
      return
    }
    // A programmatic submit can run before the selection's state updates commit.
    const selectionPending = scenarioLoading
      || (scenarioIsCurrent && resolvedScenarioRequestSequence !== scenarioRequestSequence.current)
    if (selectionPending || !scenarioIsCurrent) {
      setValidationError(selectionPending
        ? 'Wait for the selected scenario to finish loading.'
        : 'Select a scenario.')
      return
    }
    setSaveError(null)

    const trimmedName = name.trim()
    const nameError = validatePresetName(trimmedName)
    if (nameError) {
      setValidationError(nameError)
      return
    }
    if (!scenario || !config) {
      setValidationError('Select a scenario.')
      return
    }
    if (!builtConfig?.ok) {
      setValidationError(builtConfig?.error ?? 'Select a scenario.')
      return
    }
    if (datasetError) {
      setValidationError(datasetError)
      return
    }
    setValidationError(null)

    const preset = configToPreset(
      {
        name: trimmedName,
        scenarioName: scenario.scenario_name,
        description,
        showInScanner,
        objectiveScorer: scenario.supports_objective_scorer ? objectiveScorer : unsupportedScorer,
      },
      builtConfig.config,
      { scenario, previous: loaded?.preset ?? null },
    )

    setSaving(true)
    try {
      if (loaded === null) {
        await scenarioPresetsApi.create(preset)
      } else if (loaded.version === null) {
        setSaveError(`Preset '${loaded.preset.name}' is defined in code and cannot be edited here.`)
        setSaving(false)
        return
      } else {
        await scenarioPresetsApi.update(loaded.preset.name, preset, loaded.version)
      }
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
          <Spinner label="Loading preset..." />
        </div>
      </section>
    )
  }

  if (status !== 'ready') {
    return (
      <section className={styles.root}>
        <div className={styles.centeredState} data-testid="editor-error-state">
          <MessageBar intent="error">
            <MessageBarBody>
              {status === 'not-found' ? `No preset named "${decodedName}".` : loadError}
            </MessageBarBody>
          </MessageBar>
          <Button appearance="primary" onClick={() => { void navigate(PRESETS_ROUTE) }}>
            Back to presets
          </Button>
        </div>
      </section>
    )
  }

  const editing = loaded !== null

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
          {editing ? `Edit ${decodedName}` : 'New preset'}
        </Text>
        <Text size={300} className={styles.subtitle}>
          A preset stores what to test. The target, concurrency and retries are chosen at launch.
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
              This preset carries parameters this editor has no field for
              ({carriedScenarioParams.join(', ')}). They are preserved as-is on save.
            </MessageBarBody>
          </MessageBar>
        )}
        {scenarioUnavailable && (
          <MessageBar intent="warning" data-testid="scenario-unavailable-warning">
            <MessageBarBody>
              This preset targets {loaded?.preset.scenario_name}, which is not available here
              ({scenarioUnavailable}). Its configuration cannot be edited in this deployment.
            </MessageBarBody>
          </MessageBar>
        )}

        <div className={styles.section}>
          <Field
            label="Name"
            required
            hint="Lowercase letters, digits and underscores. Cannot be changed after creation."
          >
            <Input
              className={styles.control}
              value={name}
              disabled={editing || saving}
              onChange={(_, data) => {
                setName(data.value)
                setValidationError(null)
              }}
              data-testid="preset-name-input"
            />
          </Field>
          <Field label="Description">
            <Textarea
              className={styles.control}
              value={description}
              disabled={saving}
              onChange={(_, data) => setDescription(data.value)}
              data-testid="preset-description-input"
            />
          </Field>
          <Field label="Scenario" required hint="Changing the scenario resets the configuration below.">
            <Combobox
              className={styles.control}
              value={selectedScenarioName}
              selectedOptions={selectedScenarioName ? [selectedScenarioName] : []}
              disabled={editing || saving}
              placeholder="Select a scenario"
              onOptionSelect={(_, data) => {
                if (data.optionValue) {
                  void handleScenarioChange(data.optionValue)
                }
              }}
              data-testid="preset-scenario-select"
            >
              {catalog.map((entry) => (
                <Option key={entry.scenario_name} value={entry.scenario_name}>
                  {entry.scenario_name}
                </Option>
              ))}
            </Combobox>
          </Field>
          <Field
            label={{
              children: (_: unknown, slotProps: LabelProps) => <ScannerVisibilityLabel {...slotProps} />,
            }}
          >
            <Switch
              checked={showInScanner}
              disabled={saving}
              onChange={(_, data) => setShowInScanner(data.checked)}
              data-testid="preset-show-in-scanner"
            />
          </Field>
        </div>

        {scenarioLoading && <Spinner label="Loading scenario..." />}

        {scenarioIsCurrent && scenario && config && (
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
                      This preset stores objective scorer {unsupportedScorer}, which {scenario.scenario_name} cannot
                      use. Suite launches refuse this preset until you remove the scorer.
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
            disabled={saving || scenarioLoading || !scenarioIsCurrent || !config}
            data-testid="save-preset-btn"
          >
            {saving ? 'Saving...' : 'Save preset'}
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
          : 'Your unsaved preset changes will be lost if you continue.'}
      </ConfirmDialog>
    </section>
  )
}
