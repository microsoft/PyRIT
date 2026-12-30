import { type ReactNode, useCallback, useEffect, useLayoutEffect, useMemo, useReducer, useRef, useState } from 'react'

import {
  Button,
  Dialog,
  DialogActions,
  DialogBody,
  DialogContent,
  DialogSurface,
  DialogTitle,
  MessageBar,
  MessageBarBody,
  Select,
  Spinner,
  Switch,
  Text,
  Tooltip,
} from '@fluentui/react-components'
import {
  ArrowLeftRegular,
  ArrowSyncRegular,
  SettingsRegular,
} from '@fluentui/react-icons'
import { Link, useLocation, useNavigate, useParams, useSearchParams } from 'react-router'

import MarkdownContent from '@/components/Markdown/MarkdownContent'
import ContextualHelpLabel from '@/components/ContextualHelpLabel'
import HelpField from '@/components/HelpField'
import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import ConversationEditor, { type ConversationEditorHandle } from '@/components/Chat/ConversationEditor'
import { defaultTargetSelection } from '@/components/PromptGeneration/generationFormHelpers'
import { techniqueSeedGroupNotes, type ExactSeedGroup } from '@/components/Datasets/exactSeedGroups'
import ChatScorerPicker from '@/components/Chat/ChatScorerPicker'
import TargetSelect from '@/components/Config/TargetSelect'
import TechniqueEditor from '@/components/Techniques/TechniqueEditor'
import { useConversationDraft } from '@/hooks/useConversationDraft'
import { useDatasetAutoLoad } from '@/hooks/useDatasetAutoLoad'
import { useDatasetsDifferingFromPackaged } from '@/hooks/useDatasetsDifferingFromPackaged'
import { useExactSeedGroupProblems } from '@/hooks/useExactSeedGroupProblems'
import { usePromptGenerators } from '@/hooks/usePromptGenerators'
import { useRuntime } from '@/hooks/useRuntime'
import { useUserPreferences } from '@/hooks/useUserPreferences'
import { useRunTechniqueEditor } from '@/hooks/useRunTechniqueEditor'
import { useScenarioDatasets } from '@/hooks/useScenarioDatasets'
import { useScenarioDetail } from '@/hooks/useScenarioDetail'
import { useScenarioPreset } from '@/hooks/useScenarioPreset'
import {
  type ReadinessFailure, readinessErrorMessage, readinessRetryable, useReadinessCheck,
} from '@/hooks/useReadinessCheck'
import { useScenarioLaunch } from '@/hooks/useScenarioLaunch'
import { ESTIMATE_DEBOUNCE_MS, useScenarioRunEstimate } from '@/hooks/useScenarioRunEstimate'
import ParameterField from '@/components/Parameters/ParameterField'
import SingleStepSpinButton from '@/components/Parameters/SingleStepSpinButton'
import type { ParameterFormValue } from '@/components/Parameters/parameterForm'
import { PRESET_QUERY_PARAM, presetScannerRoutePath } from '@/components/ScenarioPresets/presetRoutes'
import type { ViewName } from '@/components/Sidebar/Navigation'
import { attacksApi, scenariosApi } from '@/services/api'
import { selectionProblemsMessage, toApiError } from '@/services/errors'
import type {
  AddMessageResponse,
  Parameter,
  RegisteredComponentReference,
  RegisteredScenario,
  RunScenarioRequest,
  ScenarioDatasetOptions,
  ScenarioPresetResponse,
  ScenarioRunSizeEstimateRequest,
  ScenarioRunSummary,
  ScorerInstance,
  SeedGroupQuery,
  TargetInstance,
} from '@/types'
import { findRegisteredScorer } from '@/utils/scorerPresentation'
import { newDraftMessage, toConversationDraft } from '@/utils/conversationDraft'
import {
  DATASET_QUERY_PARAM, datasetNamesFromSearchParams, routerPathParamValue, scenarioRunRoutePath,
} from '@/utils/routeParams'
import { targetModelName } from '@/utils/targetIdentity'

import ExactSeedGroupList from './ExactSeedGroupList'
import GenerateSeedGroupsTab from './GenerateSeedGroupsTab'
import { generationPreview, generatorProblem, parseLaunchGeneration } from './seedGroupGeneration'
import { useScenarioDetailStyles } from './ScenarioDetail.styles'
import ScenarioEstimateSection from './ScenarioEstimateSection'
import ScenarioLaunchProblems from './ScenarioLaunchProblems'
import ScenarioRunPreviewDialog from './ScenarioRunPreviewDialog'
import { readinessProblems, withReadinessProblems } from './scenarioReadiness'
import ScenarioTechniqueSection from './ScenarioTechniqueSection'
import SeedGroupTabs from './SeedGroupTabs'
import {
  datasetHasProvider, type DatasetSettingProblem, datasetsNeedingImport,
  datasetTotalLimit, queriedDatasetNames, scenarioDatasetDefaults, scenarioDatasetOptions,
} from './datasetPresentation'
import { formatCarriedParameterPreview } from './scenarioLaunchPresentation'
import { normalizeScenarioMarkdown } from './scenarioMarkdown'
import { carriedPresetScenarioParams, seedPresetTechniques, untouchedPresetScenarioParams } from './scenarioPresetSeed'
import { BASELINE_TECHNIQUE } from './scenarioConfigForm'
import {
  exceedsTechniqueLimit,
  initialScenarioLaunchForm,
  reduceScenarioLaunchForm,
  type ScenarioLaunchFormAction,
  type ScenarioLaunchFormRules,
  type ScenarioLaunchFormState,
  scenarioSeedGroupTabs,
  type SelectableTechnique,
  uniqueTechniqueOptions,
} from './scenarioLaunchForm'
import {
  buildEstimateRequest,
  buildRunRequest,
  CONVERSATION_PARAMETER_NAMES,
  type LaunchProblem,
  type LaunchProblemField,
  MAX_MAX_CONCURRENCY,
  MAX_MAX_RETRIES,
  MIN_MAX_CONCURRENCY,
  MIN_MAX_RETRIES,
  OBJECTIVE_PARAMETER_NAMES,
  type ScenarioLaunchInput,
  scenarioDynamicParameters,
  linkedDatasetProblem,
  omittedLinkedDatasetsMessage,
  minimumSelectionMessage,
  requiresDatasetSelection,
  supportsParameter,
  techniqueSelectionProblem,
  usesCompatibleDatasetPicker,
  usesScenarioDatasets,
} from './scenarioLaunchRequest'
import ScenarioDatasetFields from './ScenarioDatasetFields'
import { BACK_TO_LAUNCH_LABEL, launchBackPath, type ScenarioLaunchNavigationState } from './scenarioRunNavigation'
import { fluentRef } from '@/utils/fluentRef'

function targetOptionLabel(target: TargetInstance): string {
  const modelName = targetModelName(target)
  return modelName
    ? `${target.target_registry_name} (${modelName})`
    : target.target_registry_name
}

/** Resolves a Fluent `SpinButton` change event to a numeric value, preferring the parsed `value` over the raw `displayValue`. */
function resolveSpinButtonValue(data: { value?: number | null; displayValue?: string }, previous: number): number {
  if (typeof data.value === 'number') {
    return data.value
  }
  const parsed = data.displayValue !== undefined ? Number(data.displayValue) : NaN
  return Number.isFinite(parsed) ? parsed : previous
}

interface ScorerPickerData {
  scorers?: ScorerInstance[]
  scorersLoading?: boolean
  scorersError?: string | null
}

interface ScenarioDetailProps extends ScorerPickerData {
  /** A saved run to start from, or undefined for a fresh form. */
  initialRun?: RunScenarioRequest | undefined
  /** The scan the saved run came from, for the back link. */
  sourceRunId?: string | undefined
  targets: TargetInstance[]
  defaultObjectiveTarget: TargetInstance | null
  defaultAdversarialTarget: TargetInstance | null
  labels: Record<string, string>
  /** The saved Operation that new runs join, or null for none. */
  operationId?: string | null
  /** False while the current generation's server defaults are still loading. */
  defaultsReady?: boolean
  onNavigate: (view: ViewName) => void
}

export default function ScenarioDetail(props: ScenarioDetailProps) {
  const { scenarioName: encodedScenarioName } = useParams<{ scenarioName: string }>()
  const [searchParams] = useSearchParams()
  const conversationIds = searchParams.getAll('prepended_conversation_id')
  const initialConversationId = conversationIds.length === 1 ? (conversationIds[0]?.trim() ?? '') : ''
  const presetName = searchParams.get(PRESET_QUERY_PARAM)?.trim() ?? ''
  const datasetNames = datasetNamesFromSearchParams(searchParams)
  if (presetName && props.sourceRunId) return <ScenarioDetailStateFrame>
    <MessageBar intent="error"><MessageBarBody>Choose a saved run or a preset, not both.</MessageBarBody></MessageBar>
  </ScenarioDetailStateFrame>
  // A new scenario, conversation, preset, dataset, or saved-run link starts a fresh configuration form.
  return <ScenarioDetailContent
    key={JSON.stringify([encodedScenarioName, initialConversationId, presetName, props.sourceRunId, datasetNames])}
    encodedScenarioName={encodedScenarioName} initialConversationId={initialConversationId}
    presetName={presetName} datasetNames={datasetNames} {...props} />
}

interface ScenarioDetailContentProps extends ScenarioDetailProps {
  encodedScenarioName: string | undefined
  initialConversationId: string
  /** The saved preset that pre-fills the form, or empty for none. */
  presetName: string
  /** Explicit dataset names from a link; the server validates them when estimating and launching. */
  datasetNames: string[]
}

interface ScenarioDetailStateFrameProps {
  readonly children: ReactNode
}

function ScenarioDetailStateFrame({ children }: ScenarioDetailStateFrameProps) {
  const styles = useScenarioDetailStyles()
  const location = useLocation()
  return (
    <section className={styles.root} data-testid="scenario-detail" aria-label="Scenario detail">
      <div className={styles.content}>
        <Link to={launchBackPath(location.state as ScenarioLaunchNavigationState | null)} className={styles.backLink}>
          <ArrowLeftRegular /> {BACK_TO_LAUNCH_LABEL}
        </Link>
        {children}
      </div>
    </section>
  )
}

function ScenarioDetailContent({
  initialRun,
  sourceRunId,
  encodedScenarioName,
  initialConversationId,
  presetName,
  datasetNames,
  targets,
  defaultObjectiveTarget,
  defaultAdversarialTarget,
  defaultsReady = false,
  labels,
  operationId = null,
  onNavigate,
  scorers = [],
  scorersLoading = false,
  scorersError = null,
}: ScenarioDetailContentProps) {
  const styles = useScenarioDetailStyles()
  const decodedScenarioName = routerPathParamValue(encodedScenarioName)
  const { status: scenarioStatus, scenario, error: scenarioError, retry: retryScenario } = useScenarioDetail(decodedScenarioName)
  const { status: presetStatus, preset, error: presetError, retry: retryPreset } = useScenarioPreset(presetName)

  const handleRetry = (): void => {
    retryScenario()
    retryPreset()
  }

  if (scenarioStatus === 'loading' || presetStatus === 'loading') {
    return (
      <section className={styles.root} data-testid="scenario-detail" aria-label="Scenario detail">
        <div className={styles.centeredState}>
          <Spinner label="Loading scenario..." />
        </div>
      </section>
    )
  }

  const retryButton = (
    <Button
      className={styles.touchTarget}
      appearance="primary"
      icon={<ArrowSyncRegular />}
      onClick={handleRetry}
      data-testid="retry-btn"
    >
      Retry
    </Button>
  )

  if (scenarioStatus === 'not-found') {
    return (
      <ScenarioDetailStateFrame>
        <div className={styles.centeredState} data-testid="scenario-not-found">
          <Text size={400}>Scenario &quot;{decodedScenarioName}&quot; was not found</Text>
          <Text size={200}>It may have been renamed or is no longer registered.</Text>
        </div>
      </ScenarioDetailStateFrame>
    )
  }

  if (scenarioStatus === 'error') {
    return (
      <ScenarioDetailStateFrame>
        <div className={styles.centeredState} data-testid="scenario-error">
          <MessageBar intent="error">
            <MessageBarBody>{scenarioError}</MessageBarBody>
          </MessageBar>
          {retryButton}
        </div>
      </ScenarioDetailStateFrame>
    )
  }

  if (presetStatus === 'not-found') {
    return (
      <ScenarioDetailStateFrame>
        <div className={styles.centeredState} data-testid="preset-not-found">
          <Text size={400}>Preset &quot;{presetName}&quot; was not found</Text>
          <Text size={200}>It may have been renamed or deleted.</Text>
          <Link to={`/scanner/launch/${encodeURIComponent(decodedScenarioName)}`}>
            Open {decodedScenarioName} without a preset
          </Link>
        </div>
      </ScenarioDetailStateFrame>
    )
  }

  if (presetStatus === 'error') {
    return (
      <ScenarioDetailStateFrame>
        <div className={styles.centeredState} data-testid="preset-error">
          <MessageBar intent="error">
            <MessageBarBody>Preset &quot;{presetName}&quot; could not be loaded: {presetError}</MessageBarBody>
          </MessageBar>
          {retryButton}
        </div>
      </ScenarioDetailStateFrame>
    )
  }

  // Both loads succeeded from here on; each value is set together with its status.
  if (!scenario) {
    return null
  }

  if (preset && preset.preset.scenario_name !== scenario.scenario_name) {
    const { name, scenario_name: presetScenarioName } = preset.preset
    return (
      <ScenarioDetailStateFrame>
        <div className={styles.centeredState} data-testid="preset-scenario-mismatch">
          <MessageBar intent="error">
            <MessageBarBody>
              Preset &quot;{name}&quot; configures {presetScenarioName}, not {scenario.scenario_name}.
            </MessageBarBody>
          </MessageBar>
          <Link to={presetScannerRoutePath(presetScenarioName, name)}>
            Open {presetScenarioName} with this preset
          </Link>
        </div>
      </ScenarioDetailStateFrame>
    )
  }

  if (initialRun && scenario.scenario_name !== initialRun.scenario_name) return <ScenarioDetailStateFrame>
    <MessageBar intent="error"><MessageBarBody>The saved configuration belongs to a different scenario.</MessageBarBody></MessageBar>
  </ScenarioDetailStateFrame>
  return (
    <ScenarioLaunchForm
      key={scenario.scenario_name}
      scenario={scenario}
      preset={preset}
      initialRun={initialRun}
      sourceRunId={sourceRunId}
      initialConversationId={initialConversationId}
      linkedDatasetNames={datasetNames}
      targets={targets}
      defaultObjectiveTarget={defaultObjectiveTarget}
      defaultAdversarialTarget={defaultAdversarialTarget}
      labels={labels}
      operationId={operationId}
      defaultsReady={defaultsReady}
      onNavigate={onNavigate}
      scorers={scorers}
      scorersLoading={scorersLoading}
      scorersError={scorersError}
    />
  )
}

interface ScenarioLaunchFormProps extends ScorerPickerData {
  initialRun?: RunScenarioRequest | undefined
  sourceRunId?: string | undefined
  scenario: RegisteredScenario
  /** Seeds the initial form state only; edits are never written back to the preset. */
  preset?: ScenarioPresetResponse | null
  initialConversationId: string
  /** Explicit dataset names from a link; when the scenario takes datasets they replace the preset's. */
  linkedDatasetNames?: readonly string[]
  targets: TargetInstance[]
  defaultObjectiveTarget: TargetInstance | null
  defaultAdversarialTarget: TargetInstance | null
  labels: Record<string, string>
  operationId: string | null
  /** False while the current generation's server defaults are still loading. */
  defaultsReady?: boolean
  onNavigate: (view: ViewName) => void
}

function ScenarioLaunchForm({
  initialRun,
  sourceRunId,
  scenario,
  preset = null,
  initialConversationId,
  linkedDatasetNames = [],
  targets,
  defaultObjectiveTarget,
  defaultAdversarialTarget,
  labels,
  operationId,
  defaultsReady = false,
  onNavigate,
  scorers = [],
  scorersLoading = false,
  scorersError = null,
}: ScenarioLaunchFormProps) {
  const runtime = useRuntime()
  const { rememberScanTargets } = useUserPreferences()
  const [selectionGeneration, setSelectionGeneration] = useState(runtime.generation)
  const staleSelection = selectionGeneration !== runtime.generation
  const presetScorerName = preset?.preset.launch_defaults?.objective_scorer ?? null
  // The server binds a preset's scorer name to the current registration; an unbound name stays visibly unavailable.
  const [objectiveScorer, setObjectiveScorer] = useState<RegisteredComponentReference | null>(() => {
    if (!scenario.supports_objective_scorer) return null
    if (initialRun?.objective_scorer) return initialRun.objective_scorer
    if (!presetScorerName) return null
    return preset?.objective_scorer ?? { registry_name: presetScorerName, identifier_hash: '' }
  })
  const scoringTargetName = initialRun?.scoring_target_name ?? ''
  const scorerError = !objectiveScorer ? undefined
    : scorersLoading ? 'Loading objective scorers…'
      : scorersError ? 'Could not load objective scorers.'
        : !findRegisteredScorer(objectiveScorer, scorers)
          ? 'The selected objective scorer is unavailable. Select a scorer or use the scenario default.' : undefined
  const styles = useScenarioDetailStyles()
  const navigate = useNavigate()
  const formId = `scenario-launch-${encodeURIComponent(scenario.scenario_name).replace(/%/g, '-')}`

  const { techniques: techniqueOptions, defaultTechniques } = useMemo(
    () => uniqueTechniqueOptions(scenario),
    [scenario],
  )
  const catalogParameters = useMemo(() => scenarioDynamicParameters(scenario), [scenario])
  const savedScenarioParams = initialRun?.scenario_params ?? preset?.preset.scenario_params
  const [carriedScenarioParams] = useState(
    () => carriedPresetScenarioParams(savedScenarioParams, catalogParameters),
  )
  // Initially carried values stay read-only until remount, even if refreshed metadata adds a field.
  const dynamicParameters = useMemo(
    () => catalogParameters.filter(
      (parameter) => !Object.prototype.hasOwnProperty.call(carriedScenarioParams, parameter.name),
    ),
    [catalogParameters, carriedScenarioParams],
  )
  const [techniqueSeed] = useState(() => seedPresetTechniques(
    scenario,
    initialRun?.techniques ?? preset?.preset.techniques,
    new Set(techniqueOptions.map((technique) => technique.name)),
    scenario.scenario_name === 'technique.execute' ? [] : defaultTechniques,
  ))
  // Preset tokens with no checkbox are sent verbatim for the server to resolve, so they
  // must not read as a selection a runtime refresh made unavailable.
  const presetTokens = useMemo(() => new Set(techniqueSeed.tokensWithoutCheckbox), [techniqueSeed])
  const conversationConvertersParameter = dynamicParameters.some((parameter) => parameter.name === 'prepended_conversation_id')
    ? dynamicParameters.find((parameter) => parameter.name === 'apply_converters_to_prepended_history')
    : undefined
  const supportsObjectiveTarget = supportsParameter(scenario, 'objective_target')
  const supportsTechniques = supportsParameter(scenario, 'scenario_techniques')
  const supportsBaseline = supportsParameter(scenario, 'include_baseline')
  const supportsDatasets = supportsParameter(scenario, 'seed_groups')
  const datasetRequired = requiresDatasetSelection(scenario)
  const compatibleDatasetsOnly = usesCompatibleDatasetPicker(scenario)
  const declaredDatasetOptions = scenarioDatasetOptions(scenario)
  // Linked names replace the datasets, so only a scenario whose datasets can be chosen takes them.
  const takesLinkedDatasets = supportsDatasets && declaredDatasetOptions.supports_overrides
    && declaredDatasetOptions.mode !== 'fixed'
  const supportsConcurrency = supportsParameter(scenario, 'max_concurrency')
  const supportsRetries = supportsParameter(scenario, 'max_retries')
  const isBaselineForbidden = scenario.baseline_policy === 'forbidden'
  const singleTechnique = scenario.max_concrete_techniques === 1
  const adversarialTargets = targets.filter(
    (target: TargetInstance) => target.capabilities?.supports_multi_turn === true,
  )
  const [linkedNames] = useState(() => [...linkedDatasetNames])
  const linkedDatasetError = useMemo(
    () => linkedDatasetProblem(linkedNames, takesLinkedDatasets),
    [linkedNames, takesLinkedDatasets],
  )
  const location = useLocation()
  const searchWithoutDatasetLinks = new URLSearchParams()
  for (const [key, value] of new URLSearchParams(location.search)) {
    if (key !== DATASET_QUERY_PARAM) searchWithoutDatasetLinks.append(key, value)
  }
  const remainingSearch = searchWithoutDatasetLinks.toString()
  const pathWithoutDatasetLinks = `${location.pathname}${remainingSearch ? `?${remainingSearch}` : ''}`

  const formRules = useMemo<ScenarioLaunchFormRules>(() => ({
    techniqueNames: techniqueOptions.map((technique) => technique.name),
    maxConcreteTechniques: scenario.max_concrete_techniques ?? null,
    singleTechnique,
    presetTokens,
  }), [techniqueOptions, scenario.max_concrete_techniques, singleTechnique, presetTokens])
  const [form, dispatch] = useReducer(
    (state: ScenarioLaunchFormState, action: ScenarioLaunchFormAction) =>
      reduceScenarioLaunchForm(state, action, formRules),
    undefined,
    () => initialScenarioLaunchForm({
      scenario,
      targets,
      defaultObjectiveTarget,
      adversarialTargets,
      defaultAdversarialTarget,
      defaultTechniques,
      dynamicParameters,
      initialConversationId,
      preset,
      seededTechniques: techniqueSeed.techniques,
      initialRun,
      ...(takesLinkedDatasets && linkedDatasetNames.length > 0 ? { datasetNames: linkedDatasetNames } : {}),
    }),
  )
  const {
    targetName,
    adversarialTargetName,
    selectedTechniques,
    baselineChecked,
    seedGroupTab,
    seedGroupEdits,
    exactSeedGroups,
    generation,
    datasetProblems,
    maxConcurrency,
    maxRetries,
    scenarioParamValues,
  } = form
  // Each tab keeps its choices, and only the open one's are sent. The others are null.
  const seedGroupTabs = scenarioSeedGroupTabs(scenario, { exactList: true, selected: seedGroupTab })
  const drawsFromDatasets = seedGroupTab === 'random'
  const exactList = seedGroupTab === 'exact' ? exactSeedGroups : null
  const generators = usePromptGenerators()
  const generator = generators.generators.find((item) => item.name === generation.generator)
  // A run that names no generation target used its adversarial one.
  const sourceAdversarialName = initialRun?.adversarial_target_name ?? defaultAdversarialTarget?.target_registry_name
  const generationTarget = targets.find((target) => target.target_registry_name === sourceAdversarialName) ?? null
  const shownGeneration = useMemo(() => (generator && !(generator.name in generation.targets) ? {
    ...generation,
    targets: { ...generation.targets, [generator.name]: defaultTargetSelection(generator, generationTarget) },
  } : generation), [generation, generationTarget, generator])
  const generatorsProblem = generatorProblem(generators, generation.generator, scenario.seed_group_generators)
  // A generator this scenario can't use has its own problem, so the draft it holds is not sent.
  const seedGroupGeneration = useMemo(() => (seedGroupTab !== 'generate' ? null
    : generator && generatorsProblem === null ? parseLaunchGeneration(shownGeneration, generator)
      : { generation: null, errors: generatorsProblem ? [generatorsProblem] : [] }
  ), [generator, generatorsProblem, seedGroupTab, shownGeneration])
  const seedGroupList = useMemo(() => exactList?.map(({ entry }) => entry) ?? null, [exactList])
  const setSeedGroupEdits = useCallback(
    (edits: SeedGroupQuery) => dispatch({ type: 'setSeedGroupEdits', edits }),
    [dispatch],
  )
  const changeExactSeedGroups = useCallback(
    (change: (seedGroups: readonly ExactSeedGroup[]) => readonly ExactSeedGroup[]) =>
      dispatch({ type: 'changeExactSeedGroups', change }),
    [dispatch],
  )
  const setDatasetProblems = useCallback(
    (problems: DatasetSettingProblem[]) => dispatch({ type: 'setDatasetProblems', problems }),
    [dispatch],
  )
  const updateScenarioParam = (name: string, value: ParameterFormValue): void => {
    dispatch({ type: 'setParam', name, value })
  }

  const singleSelectedTechnique = singleTechnique && supportsTechniques && selectedTechniques.length === 1
    ? selectedTechniques[0]
    : undefined
  // A verbatim preset token names no registered technique to load settings from, so the
  // server alone decides what it supports.
  const opaqueSelectedTechnique = singleSelectedTechnique !== undefined && presetTokens.has(singleSelectedTechnique)
    && !techniqueOptions.some((technique) => technique.name === singleSelectedTechnique)
  const techniqueEditor = useRunTechniqueEditor(
    opaqueSelectedTechnique ? undefined : singleSelectedTechnique,
    runtime.generation, runtime.ready,
    initialRun?.technique_override && initialRun.technique_override.source_name === singleSelectedTechnique
      ? initialRun.technique_override : undefined,
  )
  const [pendingTechnique, setPendingTechnique] = useState<string | null>(null)
  const techniqueEditError = techniqueEditor.unresolved
    ? techniqueEditor.error ?? 'Loading selected technique settings.'
    : techniqueEditor.invalid ? 'Fix the technique settings before launch.'
      : techniqueEditor.pending ? 'Validating technique settings before launch.' : undefined
  const supportsPrependedConversation = !singleTechnique || opaqueSelectedTechnique
    || techniqueEditor.configuration?.supports_prepended_conversation === true
  const supportsPrompt = !singleTechnique || opaqueSelectedTechnique
    || techniqueEditor.configuration?.supports_prompt === true
  const objectiveParameters = dynamicParameters.filter((parameter) => OBJECTIVE_PARAMETER_NAMES.has(parameter.name))
  const historyParameters = dynamicParameters.filter((parameter) => CONVERSATION_PARAMETER_NAMES.has(parameter.name)
    && parameter.name !== conversationConvertersParameter?.name)
  const generalParameters = dynamicParameters.filter((parameter) =>
    !OBJECTIVE_PARAMETER_NAMES.has(parameter.name) && !CONVERSATION_PARAMETER_NAMES.has(parameter.name)
    && (parameter.name !== 'prompt' || supportsPrompt))
  const unavailableSelection = (
    supportsObjectiveTarget && targetName !== ''
    && !targets.some((target) => target.target_registry_name === targetName)
  ) || (supportsTechniques
    && selectedTechniques.some((name) => !presetTokens.has(name)
      && !techniqueOptions.some((technique) => technique.name === name)))
  const carriedScenarioParamNames = Object.keys(carriedScenarioParams)
  const presetScenarioParams = useMemo(
    () => ({
      ...carriedScenarioParams,
      ...untouchedPresetScenarioParams(savedScenarioParams, dynamicParameters, scenarioParamValues),
    }),
    [carriedScenarioParams, dynamicParameters, savedScenarioParams, scenarioParamValues],
  )
  const techniquesWithoutCheckbox = selectedTechniques.filter((name) => presetTokens.has(name)
    && !techniqueOptions.some((technique) => technique.name === name))

  // The one effective configuration both the estimate and the launch read.
  const launchInput = useMemo<ScenarioLaunchInput>(() => ({
    scenario,
    targetName,
    adversarialTargetName,
    scoringTargetName,
    techniques: selectedTechniques,
    techniqueOverride: techniqueEditor.override,
    techniqueEditError,
    supportsPrependedConversation,
    supportsPrompt,
    objectiveScorer,
    scorerError,
    dynamicParameters,
    scenarioParamValues,
    presetScenarioParams,
    seedGroupEdits,
    seedGroupList,
    seedGroupGeneration,
    datasetProblems,
    linkedDatasetError,
    maxConcurrency,
    maxRetries,
    includeBaseline: isBaselineForbidden ? false : baselineChecked,
    labels,
    operationId,
  }), [
    adversarialTargetName,
    baselineChecked,
    seedGroupEdits,
    seedGroupList,
    seedGroupGeneration,
    datasetProblems,
    dynamicParameters,
    isBaselineForbidden,
    labels,
    maxConcurrency,
    maxRetries,
    objectiveScorer,
    operationId,
    presetScenarioParams,
    scenario,
    scenarioParamValues,
    scorerError,
    scoringTargetName,
    selectedTechniques,
    supportsPrependedConversation,
    supportsPrompt,
    targetName,
    techniqueEditError,
    techniqueEditor.override,
    linkedDatasetError,
  ])
  const estimateResult = useMemo(() => buildEstimateRequest(launchInput), [launchInput])
  // The list's search runs under the form's other settings. While they don't make a request, the search
  // still finds rows, but nothing says what the run would do with them.
  const exactListScan = useMemo(() => {
    const result = buildEstimateRequest({ ...launchInput, seedGroupList: null, seedGroupEdits: {}, datasetProblems: [] })
    return result.ok ? result.request : null
  }, [launchInput])
  const estimateRequest = useMemo(
    () => estimateResult.ok ? estimateResult.request : null,
    [estimateResult],
  )
  const estimateRequestKey = useMemo(
    () => estimateRequest === null
      ? null
      : JSON.stringify({ scenarioName: scenario.scenario_name, request: estimateRequest, generation: runtime.generation }),
    [estimateRequest, scenario.scenario_name, runtime.generation],
  )
  const datasetMetadata = useScenarioDatasets(scenario.scenario_name,
    supportsDatasets || queriedDatasetNames({}, scenarioDatasetDefaults(scenario)).length > 0)
  // A compatible-only listing names every dataset this scenario may be able to use, so a linked name it omits
  // can't run. Once the first listing succeeds, leave those names out and say why, rather than keep a row
  // that only fails at launch. While the listing has failed, the Add picker is disabled but rows can
  // still be removed or limited; this filters the current selection, so those edits are kept and a row
  // already removed isn't named. Adjusted during render (React's "adjust state when props change" pattern)
  // rather than in an effect.
  const [omittedLinkedNames, setOmittedLinkedNames] = useState<string[] | null>(null)
  const compatibleListingReady = runtime.ready && compatibleDatasetsOnly && takesLinkedDatasets
    && !datasetMetadata.loading && datasetMetadata.error === null
  if (omittedLinkedNames === null && compatibleListingReady && linkedNames.length > 0) {
    const omitted = linkedNames.filter((name) => (seedGroupEdits.dataset_names ?? []).includes(name)
      && !datasetMetadata.items.some((item) => item.name === name))
    setOmittedLinkedNames(omitted)
    if (omitted.length > 0) {
      setSeedGroupEdits({
        ...seedGroupEdits,
        dataset_names: (seedGroupEdits.dataset_names ?? []).filter((name) => !omitted.includes(name)),
      })
    }
  }
  const runEstimate = useScenarioRunEstimate({
    scenarioName: scenario.scenario_name,
    request: estimateRequest,
    requestKey: estimateRequestKey,
    invalidReason: estimateResult.ok ? null : estimateResult.problems[0]?.message ?? null,
    ready: runtime.ready,
    paused: staleSelection,
  })
  const estimateState = runEstimate.state
  const datasetProjection = runEstimate.datasetProjection
  const datasetDefaults = useMemo(
    () => scenarioDatasetDefaults(scenario, datasetProjection), [scenario, datasetProjection],
  )
  const datasetOptions: ScenarioDatasetOptions = datasetProjection?.dataset_options
    ?? scenarioDatasetOptions(scenario)
  const prepareDatasetsInBackground = usesScenarioDatasets(scenario, datasetDefaults)
  // The other tabs choose no datasets, so none are loaded here.
  const selectedDatasetNames = queriedDatasetNames(seedGroupEdits, datasetDefaults).filter(() => drawsFromDatasets)
  const chosenDatasetNames = selectedDatasetNames.filter((name) => !datasetDefaults.required_datasets.includes(name))
  const datasetDifferences = useDatasetsDifferingFromPackaged(selectedDatasetNames)
  // The server enforces the scenario's declared minimum. Launch scan presents it on the required picker in the
  // library's wording; the estimate's own rejection can be about another field, so it stays in the run estimate.
  const minimumDatasets = scenario.dataset_options?.min_selected ?? 0
  const datasetPickerShown = supportsDatasets && drawsFromDatasets && datasetOptions.supports_overrides
    && datasetOptions.mode !== 'fixed'
  const datasetSelectionMessage = datasetPickerShown && chosenDatasetNames.length < minimumDatasets
    ? minimumSelectionMessage(minimumDatasets)
    : null
  const requestResult = useMemo(
    () => buildRunRequest({
      ...launchInput, prepareDatasetsInBackground, datasetSelectionError: datasetSelectionMessage,
    }),
    [launchInput, prepareDatasetsInBackground, datasetSelectionMessage],
  )
  // Readiness is the library's verdict on whether the scan can launch. Loading a dataset changes what it reads, so
  // the selected datasets that aren't loaded are part of the key.
  const readinessKey = estimateRequestKey === null ? null : JSON.stringify([
    estimateRequestKey,
    selectedDatasetNames.filter((name) => datasetMetadata.items.some((item) => item.name === name && !item.loaded)),
  ])
  const checkReadiness = useCallback(
    (request: ScenarioRunSizeEstimateRequest, signal: AbortSignal) =>
      scenariosApi.getReadiness(scenario.scenario_name, request, signal),
    [scenario.scenario_name],
  )
  // Too few datasets is the picker's own problem; readiness would report it again as a configuration issue.
  // While readiness checks an edit, the form keeps what its last answer found, so the list and the field messages
  // don't vanish and come back with each change.
  const { readiness, shown: shownReadiness, retry: retryReadiness, refuse: refuseReadiness } = useReadinessCheck({
    request: estimateRequest,
    requestKey: readinessKey,
    check: checkReadiness,
    enabled: runtime.ready && !staleSelection && datasetSelectionMessage === null,
    delayMs: ESTIMATE_DEBOUNCE_MS,
  })
  // A scenario that writes its own seed groups takes what it needs under Parameters. A maximum that a rerun or a
  // preset brings along still applies, so it stays visible. Once shown, the section stays, so clearing the maximum
  // doesn't take away the box being typed in.
  const datasetsNeeded = !drawsFromDatasets || (supportsDatasets && !scenario.generates_default_seed_groups)
    || queriedDatasetNames(seedGroupEdits, datasetDefaults).length > 0 || (omittedLinkedNames?.length ?? 0) > 0
    || seedGroupEdits.max_seed_groups != null
  const [datasetsShown, setDatasetsShown] = useState(datasetsNeeded)
  if (datasetsNeeded && !datasetsShown) setDatasetsShown(true)
  const datasetQueryShown = supportsDatasets && datasetsShown && drawsFromDatasets
  const readinessIssues = shownReadiness === null ? null : shownReadiness.issues
  // A rejected request is one more problem, since another try fails the same way; a server or network failure is not,
  // because Retry may pass. As the last answer's issues are, the rejection is kept while the next edit is checked.
  const answeredRejection = readiness.state === 'error' && !readinessRetryable(readiness) ? readiness : null
  const [lastRejection, setLastRejection] = useState<ReadinessFailure | null>(null)
  const readinessAnswered = readiness.state === 'ready' || readiness.state === 'error'
  if (readinessAnswered && lastRejection !== answeredRejection) {
    setLastRejection(answeredRejection)
  }
  const rejection = readinessAnswered ? answeredRejection : lastRejection
  const readinessRejection = rejection === null ? null : readinessErrorMessage(rejection, 'this scan')
  const exactListProblems = useExactSeedGroupProblems(readiness, exactList)
  // Each technique says what it won't run of the exact list, or of what a generator writes, beside the technique itself.
  const techniqueSeedGroupProblems = useMemo(
    () => (drawsFromDatasets ? undefined
      : techniqueSeedGroupNotes(shownReadiness?.seed_group_issues ?? [], exactList?.length ?? null)),
    [shownReadiness, exactList, drawsFromDatasets],
  )
  // A refusal of the exact seed groups belongs to their list, and goes with it once the scan uses datasets.
  const selectionProblems = rejection?.selectionProblems
  const selectionRejection = seedGroupList !== null && selectionProblems
    ? selectionProblemsMessage(selectionProblems) ?? readinessRejection : null
  const otherRejection = selectionProblems ? null : readinessRejection
  const launchRequestResult = useMemo(
    () => withReadinessProblems(requestResult, [
      ...(readinessIssues === null ? [] : readinessProblems({
        scenario, issues: readinessIssues, targetName, datasetNames: selectedDatasetNames, datasetsShown,
      })),
      ...(selectionRejection === null ? [] : [{ field: 'datasets' as const, message: selectionRejection }]),
      ...(otherRejection === null ? [] : [{ field: null, message: otherRejection }]),
    ]),
    [requestResult, readinessIssues, selectionRejection, otherRejection, scenario, targetName, selectedDatasetNames, datasetsShown],
  )
  // The server loads these before it checks the selection, so readiness leaves their contents to launch.
  const missingDatasets = shownReadiness?.missing_datasets ?? []
  const datasetSelectionKey = JSON.stringify(selectedDatasetNames)
  const reloadDatasetMetadata = datasetMetadata.reload
  const previousDatasetSelection = useRef(datasetSelectionKey)
  useEffect(() => {
    if (!compatibleDatasetsOnly && previousDatasetSelection.current !== datasetSelectionKey) {
      previousDatasetSelection.current = datasetSelectionKey
      reloadDatasetMetadata()
    }
  }, [datasetSelectionKey, reloadDatasetMetadata, compatibleDatasetsOnly])
  // Selected datasets that are missing and have a source load on their own, each name once per page visit
  // (scenario and runtime generation). Launch loads a missing compatible-only choice, and the preset editor never
  // loads. A catalog reload that still omits or reports a tried name as missing starts nothing.
  // A load plans the whole selection, so one selected dataset that is missing and has no source fails it before
  // anything is fetched. Nothing loads, and no Retry is offered, until that dataset is imported; the table names it.
  const selectionNeedsImport = datasetsNeedingImport(
    selectedDatasetNames.filter((name) => !datasetMetadata.incompatibleDatasetNames.includes(name)),
    datasetMetadata.items, !datasetMetadata.loading && datasetMetadata.error === null,
  ).length > 0
  const autoLoadNames = compatibleDatasetsOnly || staleSelection || !runtime.ready
    || estimateRequest === null || datasetMetadata.loading || datasetMetadata.error !== null || selectionNeedsImport
    ? [] : selectedDatasetNames.filter((name) => {
      const metadata = datasetMetadata.items.find((item) => item.name === name)
      return metadata !== undefined && !metadata.loaded && datasetHasProvider(metadata)
    })
  const loadSelectedDatasets = datasetMetadata.loadSelected
  const startDatasetLoad = useCallback((names: string[]) => {
    if (estimateRequest !== null) void loadSelectedDatasets(scenario.scenario_name, estimateRequest, names)
  }, [estimateRequest, loadSelectedDatasets, scenario.scenario_name])
  const retryDatasetLoads = useDatasetAutoLoad(
    JSON.stringify([scenario.scenario_name, runtime.generation]), autoLoadNames, startDatasetLoad,
  )
  // Nothing loads while the listing has failed, so a load Retry also checks the datasets again.
  const datasetListingFailed = datasetMetadata.error !== null
  const retryFailedDatasetLoads = useCallback((names: string[]) => {
    retryDatasetLoads(names)
    if (datasetListingFailed) reloadDatasetMetadata()
  }, [retryDatasetLoads, datasetListingFailed, reloadDatasetMetadata])
  const newAttackContext = useMemo(() => ({
    generation: runtime.generation,
    ready: runtime.ready && defaultsReady && !staleSelection,
    labels,
  }), [runtime.generation, runtime.ready, defaultsReady, staleSelection, labels])
  const conversation = useConversationDraft(newAttackContext)
  const conversationEditorRef = useRef<ConversationEditorHandle>(null)
  const conversationContextRef = useRef(newAttackContext)
  useLayoutEffect(() => { conversationContextRef.current = newAttackContext }, [newAttackContext])
  const conversationLoadSequence = useRef(0)
  useEffect(() => () => { conversationLoadSequence.current += 1 }, [])
  const [conversationParameter, setConversationParameter] = useState('')
  const [loadingConversation, setLoadingConversation] = useState(false)
  const [conversationError, setConversationError] = useState<string | null>(null)
  const conversationBusy = loadingConversation || conversation.draft !== null
  const configuredConversationId = scenarioParamValues.prepended_conversation_id
  const canEditConversation = typeof configuredConversationId === 'string' && Boolean(configuredConversationId.trim())

  const formScrollRef = useRef<HTMLElement>(null)
  const objectiveSectionRef = useRef<HTMLElement>(null)
  const targetSelectRef = useRef<HTMLSelectElement>(null)
  const scorerSelectRef = useRef<HTMLSelectElement>(null)
  const parametersSectionRef = useRef<HTMLElement>(null)
  const adversarialSelectRef = useRef<HTMLSelectElement>(null)
  const techniqueSectionRef = useRef<HTMLElement>(null)
  const firstTechniqueRef = useRef<HTMLInputElement>(null)
  const datasetSectionRef = useRef<HTMLElement>(null)
  const datasetPickerRef = useRef<HTMLInputElement>(null)
  const launchProblemsRef = useRef<HTMLDivElement>(null)
  const firstGoToRef = useRef<HTMLElement>(null)
  // A disabled control can't take focus, for example the picker while a compatible-only listing has failed.
  const enabledDatasetControl = (control: LaunchProblem['datasetControl']): HTMLElement | null => {
    if (control === undefined) return null
    const element = control === 'picker' ? datasetPickerRef.current
      : datasetSectionRef.current?.querySelector<HTMLInputElement>('[data-dataset-limit]')
    return element && !element.disabled ? element : null
  }

  /**
   * The part of the form's own scroll area that is on screen. Scrolling that area, unlike scrollIntoView, leaves
   * the app shell and its Scanner header in place.
   */
  const formViewport = (scroller: HTMLElement): { top: number, bottom: number } => {
    const box = scroller.getBoundingClientRect()
    return {
      top: box.top + (parseFloat(getComputedStyle(scroller).paddingTop) || 0),
      bottom: Math.min(box.bottom, window.innerHeight),
    }
  }

  /** Scrolls a problem's section to the top of the form and focuses the control that owns the problem. */
  const goToProblem = ({ field, datasetControl }: LaunchProblem): void => {
    const [section, control] = field === 'target' ? [objectiveSectionRef.current, targetSelectRef.current]
      : field === 'scorer' ? [objectiveSectionRef.current, scorerSelectRef.current]
        : field === 'adversarialTarget' ? [parametersSectionRef.current, adversarialSelectRef.current]
          : field === 'techniques' ? [techniqueSectionRef.current, firstTechniqueRef.current]
            : field === 'datasets'
              ? [datasetSectionRef.current, enabledDatasetControl(datasetControl) ?? datasetSectionRef.current]
              : [null, null]
    const scroller = formScrollRef.current
    if (section && scroller) {
      scroller.scrollTo({ top: scroller.scrollTop + section.getBoundingClientRect().top - formViewport(scroller).top })
    }
    // Focus scrolls again only when a tall section leaves its field out of view.
    control?.focus()
  }

  /**
   * After Launch scan finds problems, scrolls the form so the whole list is on screen (its top, when the list is
   * taller than the form's visible area), then focuses the first Go to link, or the list when it has none.
   */
  const revealLaunchProblems = (): void => {
    const list = launchProblemsRef.current
    const scroller = formScrollRef.current
    if (list && scroller) {
      const view = formViewport(scroller)
      const box = list.getBoundingClientRect()
      const belowTop = box.top - view.top
      const pastBottom = box.bottom - view.bottom
      const offset = belowTop < 0 ? belowTop : Math.min(Math.max(pastBottom, 0), belowTop)
      if (offset !== 0) scroller.scrollTo({ top: scroller.scrollTop + offset })
    }
    // The list is on screen now, so focus must not scroll it again.
    const entry = firstGoToRef.current ?? list
    entry?.focus({ preventScroll: true })
  }

  const recheckReadiness = (): void => {
    retryReadiness()
    // What readiness found may also have left the run without a size.
    runEstimate.retry()
  }

  const {
    previewOpen,
    submitting,
    apiError,
    launchProblems,
    isSubmitting,
    launchButtonRef,
    apiErrorRef,
    submitForm,
    dismissPreview,
    changePreviewOpen,
    confirmLaunch,
  } = useScenarioLaunch({
    requestResult: launchRequestResult,
    // A rejected request is answered: the list shows it, as it shows an issue.
    awaitingReadiness: requestResult.ok && (readiness.state === 'loading' || readiness.state === 'idle'
      || readinessRetryable(readiness)),
    recheckReadiness: requestResult.ok ? recheckReadiness : null,
    onSelectionRefused: refuseReadiness,
    revealProblems: revealLaunchProblems,
    submitBlocked: conversationBusy || Boolean(techniqueEditError),
    launchBlocked: conversationBusy || Boolean(techniqueEditError) || !runtime.ready || !defaultsReady
      || staleSelection || unavailableSelection,
    onLaunched: (summary: ScenarioRunSummary) => {
      // The launched request is the one this render built, so it is still current here.
      if (launchRequestResult.ok) rememberScanTargets(targets, launchRequestResult.request)
      if (!compatibleDatasetsOnly) datasetMetadata.reload()
      void navigate(scenarioRunRoutePath(summary.scenario_result_id), {
        state: {
          scenarioName: scenario.scenario_name,
          launchSearch: (location.state as ScenarioLaunchNavigationState | null)?.launchSearch,
        },
      })
    },
  })
  // After a press, each field also shows what the list found there, other than what its control already shows.
  const listedAt = (field: LaunchProblemField, shownByControl: readonly (string | null | undefined)[] = []): string[] => [
    ...new Set(launchProblems
      .filter((problem) => problem.field === field && !shownByControl.includes(problem.message))
      .map((problem) => problem.message)),
  ]
  // Launch scan's list is the one live announcement, so a field's own message drops Fluent's default alert role.
  const fieldMessage = (messages: readonly string[]) => messages.length > 0
    ? { children: messages.join(' '), role: undefined }
    : undefined
  const targetMessage = fieldMessage(listedAt('target'))
  // The picker already says why its scorer is loading or unavailable.
  const scorerMessage = fieldMessage(listedAt('scorer', [scorerError]))
  const adversarialTargetMessage = fieldMessage(listedAt('adversarialTarget'))
  // A listed press with too few datasets also marks the picker, as the target field is marked.
  const datasetPickerError = launchProblems.length > 0 ? datasetSelectionMessage : null
  // The library's issues with the selected datasets show above them; the table shows its own setting problems.
  const datasetIssues = listedAt('datasets', [
    datasetSelectionMessage, selectionRejection, ...datasetProblems.map((problem) => problem.message),
  ])
  const datasetIssueTexts = datasetIssues.map((issue) => (
    <Text key={issue} block className={styles.errorText} data-testid="dataset-launch-issue">{issue}</Text>
  ))

  const beginConversation = async (parameterName: string, edit: boolean): Promise<void> => {
    if (conversationBusy || previewOpen || isSubmitting()) return
    const sequence = ++conversationLoadSequence.current
    const initialContext = conversationContextRef.current
    setConversationParameter(parameterName)
    setConversationError(null)
    setLoadingConversation(edit)
    try {
      const value = scenarioParamValues[parameterName]
      if (edit && (typeof value !== 'string' || !value.trim())) {
        throw new Error('Enter a saved conversation ID before editing.')
      }
      const source = edit && typeof value === 'string' ? await attacksApi.getConversation(value.trim()) : null
      if (sequence !== conversationLoadSequence.current) return
      const currentContext = conversationContextRef.current
      if (!currentContext.ready || currentContext.generation !== initialContext.generation) {
        throw new Error('Runtime or default labels changed. Retry after default labels finish loading.')
      }
      conversation.begin({
        messages: source ? toConversationDraft(source.messages.messages) : [newDraftMessage()],
        objective: '', initialObjective: '',
        sourceAttackId: source?.attack.attack_result_id ?? null,
        sourceConversationId: source?.messages.conversation_id ?? null,
        target: null, labels: currentContext.labels,
      })
    } catch (error) {
      if (sequence === conversationLoadSequence.current) setConversationError(toApiError(error).detail)
    } finally {
      if (sequence === conversationLoadSequence.current) setLoadingConversation(false)
    }
  }

  const selectableTechniques = useMemo<SelectableTechnique[]>(
    () => [
      ...(supportsBaseline ? [{
        ...BASELINE_TECHNIQUE,
        isBaseline: true,
        disabled: isBaselineForbidden,
      }] : []),
      ...(supportsTechniques ? techniqueOptions.map((technique) => ({
        ...technique,
        isBaseline: false,
        disabled: false,
      })) : []),
    ],
    [isBaselineForbidden, supportsBaseline, supportsTechniques, techniqueOptions],
  )
  const datasetSelectionLimit = datasetTotalLimit(seedGroupEdits, datasetDefaults)
  const datasetSizeLabel = !datasetOptions.total_limit ? 'Not applicable'
    : datasetSelectionLimit === 'all' ? 'No total limit' : String(datasetSelectionLimit)

  const handleTechniqueChange = (technique: SelectableTechnique, checked: boolean): void => {
    if (technique.isBaseline) {
      dispatch({ type: 'setBaseline', checked })
    } else {
      if (singleTechnique && checked && technique.name !== selectedTechniques[0] && techniqueEditor.hasChanges) {
        setPendingTechnique(technique.name)
        return
      }
      if (singleTechnique && technique.name !== selectedTechniques[0]) techniqueEditor.discard()
      dispatch({ type: 'setTechnique', name: technique.name, checked })
    }
  }

  const isTechniqueSelected = (technique: SelectableTechnique): boolean => (
    technique.isBaseline ? baselineChecked : selectedTechniques.includes(technique.name)
  )

  const handleTagChange = (tag: string): void => {
    const members = selectableTechniques.filter(
      (technique) => !technique.disabled && technique.tags.includes(tag),
    )
    const select = members.some((technique) => !isTechniqueSelected(technique))
    const memberNames = members.filter((technique) => !technique.isBaseline).map((technique) => technique.name)
    if (select && exceedsTechniqueLimit(selectedTechniques, memberNames, scenario.max_concrete_techniques ?? null)) {
      return
    }
    dispatch({
      type: 'toggleTag',
      memberNames,
      includesBaseline: members.some((technique) => technique.isBaseline),
      select,
    })
  }

  const handleUnselectAll = (): void => {
    dispatch({
      type: 'clearTechniques',
      includesBaseline: selectableTechniques.some((technique) => technique.isBaseline && !technique.disabled),
    })
  }

  const techniqueSelectionOverLimit = supportsTechniques && scenario.max_concrete_techniques != null
    && selectedTechniques.length > scenario.max_concrete_techniques
  const techniqueSelectionError = techniqueSelectionProblem(scenario, selectedTechniques)
  // The section already shows its own selection error.
  const techniqueIssues = listedAt('techniques', [techniqueSelectionError])
  const selectedTechniqueCount = (supportsTechniques ? selectedTechniques.length : 0)
    + (supportsBaseline && baselineChecked && !isBaselineForbidden ? 1 : 0)
  const previewDatasets = queriedDatasetNames(seedGroupEdits, datasetDefaults)
  const previewHarmCategories = seedGroupEdits.harm_categories ?? datasetDefaults.harm_categories
  const previewDataTypes = seedGroupEdits.data_types ?? datasetDefaults.data_types

  const renderScenarioParameter = (parameter: Parameter): React.ReactElement => (
    <div key={parameter.name} className={styles.dynamicParameters}>
      <ParameterField
        parameter={parameter}
        value={scenarioParamValues[parameter.name] ?? ''}
        disabled={submitting || loadingConversation}
        onChange={updateScenarioParam}
        testIdPrefix="scenario-param"
      />
      {parameter.name === 'prepended_conversation_id' && <>
        <div className={styles.conversationActions}>
          <Button type="button" className={styles.touchTarget}
            disabled={submitting || conversationBusy || previewOpen || !newAttackContext.ready}
            onClick={() => { void beginConversation(parameter.name, false) }}>
            Add new conversation
          </Button>
          <Button type="button" className={styles.touchTarget}
            disabled={submitting || conversationBusy || previewOpen || !newAttackContext.ready || !canEditConversation}
            onClick={() => { void beginConversation(parameter.name, true) }}>
            Edit conversation
          </Button>
          {conversationConvertersParameter && (
            <Tooltip relationship="description"
              content="Apply request converters to stored history when the scan runs. The source conversation does not change. New outgoing turns are always converted.">
              <Switch label="Apply converters to conversation" className={styles.selectionControl}
                checked={scenarioParamValues[conversationConvertersParameter.name] === 'true'}
                disabled={submitting || loadingConversation || !newAttackContext.ready || !canEditConversation}
                onChange={(_, data) => updateScenarioParam(conversationConvertersParameter.name, String(data.checked))} />
            </Tooltip>
          )}
        </div>
        {loadingConversation && <Spinner size="tiny" label="Loading conversation..." />}
        {conversationError && <MessageBar intent="error">
          <MessageBarBody>{conversationError}</MessageBarBody>
        </MessageBar>}
      </>}
    </div>
  )

  return (
    <section
      ref={formScrollRef}
      className={styles.root}
      data-testid="scenario-detail"
      aria-labelledby="scenario-detail-title"
    >
      <div className={styles.content}>
        <Link
          to={sourceRunId
            ? scenarioRunRoutePath(sourceRunId)
            : launchBackPath(location.state as ScenarioLaunchNavigationState | null)}
          className={styles.backLink}
        >
          <ArrowLeftRegular /> {sourceRunId ? 'Back to scan' : BACK_TO_LAUNCH_LABEL}
        </Link>

        <div className={styles.headerText}>
          <Text id="scenario-detail-title" as="h2" size={600} weight="semibold">
            {scenario.scenario_name}
          </Text>
        </div>

        <div className={styles.layout}>
          <form
            id={formId}
            className={styles.formColumn}
            aria-label="Scenario run configuration"
            onSubmit={submitForm}
            noValidate
          >
            {preset && (
              <MessageBar intent="info" data-testid="preset-seed-banner">
                <MessageBarBody>
                  Pre-filled from preset <Text weight="semibold">{preset.preset.name}</Text>.
                  Changes apply to this run only and are not saved to the preset.
                  {preset.preset.description && <Text block size={200}>{preset.preset.description}</Text>}
                  {carriedScenarioParamNames.length > 0 && <Text block size={200}>
                    Also sends saved parameters this form has no field for: {carriedScenarioParamNames.join(', ')}.
                  </Text>}
                </MessageBarBody>
              </MessageBar>
            )}
            {preset && preset.issues.length > 0 && (
              <MessageBar intent="warning" data-testid="preset-issues">
                <MessageBarBody>
                  This preset may not run as saved here:
                  <ul className={styles.issueList}>
                    {preset.issues.map((issue) => (
                      <li key={`${issue.field}:${issue.message}`}><Text size={200}>{issue.message}</Text></li>
                    ))}
                  </ul>
                </MessageBarBody>
              </MessageBar>
            )}
            {linkedDatasetError && (
              <MessageBar intent="error" data-testid="linked-datasets-error">
                <MessageBarBody>
                  {linkedDatasetError}{' '}
                  <Link to={pathWithoutDatasetLinks}>Open without the linked datasets</Link>
                </MessageBarBody>
              </MessageBar>
            )}
            {(staleSelection || (targetName && unavailableSelection)) && (
              <MessageBar intent="warning">
                <MessageBarBody>
                  PyRIT was reinitialized. Review the refreshed target and technique selections before starting.
                  Your parameter drafts have been preserved.
                  <Button onClick={() => {
                    dispatch({ type: 'keepAvailableTechniques' })
                    setSelectionGeneration(runtime.generation)
                  }}>
                    I have reviewed the refreshed selections
                  </Button>
                </MessageBarBody>
              </MessageBar>
            )}
            {apiError && (
              <MessageBar intent="error" ref={fluentRef(apiErrorRef)} tabIndex={-1}>
                <MessageBarBody role="alert">{apiError}</MessageBarBody>
              </MessageBar>
            )}

            <section className={styles.section} aria-label="Scenario description">
              <MarkdownContent
                content={normalizeScenarioMarkdown(
                  scenario.description_markdown || scenario.description,
                )}
                className={styles.description}
                testId="scenario-detail-description"
              />
            </section>

            {(supportsTechniques || supportsBaseline) && (
              <ScenarioTechniqueSection
                formId={formId}
                techniques={selectableTechniques}
                selectedTechniques={selectedTechniques}
                supportsTechniques={supportsTechniques}
                singleTechnique={singleTechnique}
                maxConcreteTechniques={scenario.max_concrete_techniques ?? null}
                selectionOverLimit={techniqueSelectionOverLimit}
                selectionError={techniqueSelectionError}
                issues={techniqueIssues}
                seedGroupNotes={techniqueSeedGroupProblems}
                sectionRef={techniqueSectionRef}
                focusRef={firstTechniqueRef}
                disabled={submitting}
                tokensWithoutCheckbox={techniquesWithoutCheckbox}
                isSelected={isTechniqueSelected}
                onTechniqueChange={handleTechniqueChange}
                onTagChange={handleTagChange}
                onRemoveToken={(token) => {
                  dispatch({ type: 'replaceTechniques', names: selectedTechniques.filter((name) => name !== token) })
                }}
                onUnselectAll={handleUnselectAll}
              />
            )}

            {(supportsObjectiveTarget || objectiveParameters.length > 0 || scenario.supports_objective_scorer) && (
              <section ref={objectiveSectionRef} className={styles.section} aria-labelledby="objective-section-title">
                <Text id="objective-section-title" as="h2" aria-label="Objective" size={400} weight="semibold">
                  <ContextualHelpLabel term="Objective" labelProps={{ weight: 'semibold' }}>
                    The behavior you want to test for. A clear goal lets the attack and scorer work toward the same result.
                  </ContextualHelpLabel>
                </Text>
                {supportsObjectiveTarget && <>
                  <HelpField label="Objective Target" required help={HELP_DEFINITIONS.objectiveTarget}
                    validationMessage={targetMessage} validationState={targetMessage ? 'error' : 'none'}>
                    <Select
                      ref={fluentRef(targetSelectRef)}
                      className={styles.control}
                      value={targetName}
                      disabled={submitting}
                      onChange={(_, data) => { dispatch({ type: 'setTarget', name: data.value }); setSelectionGeneration(runtime.generation) }}
                      data-testid="scenario-target-select"
                    >
                      {!targets.some((target) => target.target_registry_name === targetName) && (
                        <option value={targetName} disabled>
                          {targets.length === 0 ? 'No targets configured' : 'Select an available target'}
                        </option>
                      )}
                      {targets.map((target) => (
                        <option key={target.target_registry_name} value={target.target_registry_name}>
                          {targetOptionLabel(target)}
                        </option>
                      ))}
                    </Select>
                  </HelpField>
                  {targets.length === 0 && (
                    <Button className={styles.touchTarget} appearance="secondary" icon={<SettingsRegular />}
                      type="button" onClick={() => onNavigate('registry')}>
                      Configure target to launch
                    </Button>
                  )}
                </>}
                {objectiveParameters.map(renderScenarioParameter)}
                {scenario.supports_objective_scorer && <ChatScorerPicker
                  label="Objective scorer" usage="scenario" value={objectiveScorer}
                  scorers={scorers} loading={scorersLoading} error={scorersError}
                  disabled={submitting || previewOpen || !runtime.ready}
                  validationMessage={scorerMessage} selectRef={scorerSelectRef}
                  onChange={(value) => { setObjectiveScorer(value); setSelectionGeneration(runtime.generation) }}
                />}
              </section>
            )}

            {((singleTechnique && supportsTechniques) || historyParameters.length > 0) && (
              <section className={styles.section} aria-labelledby="technique-parameters-section-title">
                <Text id="technique-parameters-section-title" as="h2" size={400} weight="semibold">
                  Technique Parameters
                </Text>
                {singleTechnique && supportsTechniques && <>
                  {opaqueSelectedTechnique && <Text size={200} className={styles.hint}>
                    {singleSelectedTechnique} is sent as the preset saved it, so its settings cannot be edited for this run.
                  </Text>}
                  {techniqueEditor.unresolved && !techniqueEditor.error && <Spinner size="tiny" label="Loading technique settings..." />}
                  {techniqueEditor.error && <MessageBar intent="error"><MessageBarBody>
                    {techniqueEditor.error}
                    <Button className={styles.touchTarget} type="button" onClick={techniqueEditor.retry}>Retry technique settings</Button>
                  </MessageBarBody></MessageBar>}
                  {techniqueEditor.hasChanges && <Button
                    className={styles.resetTechnique} appearance="outline" size="small" type="button"
                    disabled={submitting || previewOpen} onClick={techniqueEditor.reset}
                  >Edited - click to reset</Button>}
                  {techniqueEditor.original && <TechniqueEditor key={techniqueEditor.formKey}
                    original={techniqueEditor.original} initial={techniqueEditor.configuration}
                    autoApply onPending={techniqueEditor.markPending} onInvalid={techniqueEditor.markInvalid}
                    onApplied={techniqueEditor.apply}
                    disabled={!runtime.ready || staleSelection || submitting || previewOpen || conversationBusy} />}
                </>}
                {supportsPrependedConversation ? historyParameters.map(renderScenarioParameter)
                  : historyParameters.length > 0 && <>
                    <Text>This technique does not accept a prepended conversation.</Text>
                    {canEditConversation && <MessageBar intent="warning"><MessageBarBody>
                      Clear the saved conversation before launch. It is not compatible with this technique.
                      <Button className={styles.touchTarget} type="button" disabled={submitting}
                        onClick={() => dispatch({ type: 'clearPrependedConversation' })}>Clear saved conversation</Button>
                    </MessageBarBody></MessageBar>}
                  </>}
              </section>
            )}

            {datasetsShown && (
            <section ref={datasetSectionRef} className={styles.section} aria-labelledby="datasets-section-title"
              tabIndex={-1}>
              <div className={styles.sectionHeader}>
                <Text id="datasets-section-title" as="h2" aria-label="Datasets" size={400} weight="semibold">
                  <ContextualHelpLabel term="Datasets" labelProps={{ weight: 'semibold' }}>
                    {drawsFromDatasets
                      ? 'Seed groups used by this scan. Limits and filters control which seed groups are selected.'
                      : 'Seed groups used by this scan. It runs each of them, without limits or filters.'}
                  </ContextualHelpLabel>
                </Text>
              </div>
              <SeedGroupTabs tabs={seedGroupTabs} selected={seedGroupTab} disabled={submitting}
                onSelect={(tab) => dispatch({ type: 'setSeedGroupTab', tab })}>
                {/* Shown beside the selection it changed, like the listing's loading, error and empty states. */}
                {drawsFromDatasets && omittedLinkedNames !== null && omittedLinkedNames.length > 0 && (
                  <MessageBar intent="warning" data-testid="omitted-linked-datasets">
                    <MessageBarBody>{omittedLinkedDatasetsMessage(omittedLinkedNames)}</MessageBarBody>
                  </MessageBar>
                )}
                {missingDatasets.length > 0 && (
                  <Text size={200} className={styles.hint} data-testid="datasets-loaded-at-launch">
                    The dataset selection is checked when the scan starts, after {missingDatasets.join(', ')}
                    {missingDatasets.length === 1 ? ' loads' : ' load'}.
                  </Text>
                )}
                {exactList === null && datasetIssueTexts}
                {exactList !== null ? <ExactSeedGroupList
                  scenarioName={scenario.scenario_name} seedGroups={exactList} problems={exactListProblems}
                  maxSeedGroups={scenario.exact_selection.max_seed_groups}
                  scan={exactListScan}
                  datasets={datasetMetadata.items} searchableDatasetNames={datasetMetadata.searchableDatasetNames}
                  datasetsLoading={datasetMetadata.loading || datasetMetadata.loadingNames.length > 0}
                  datasetsError={datasetMetadata.error}
                  onReloadDatasets={datasetMetadata.reload} disabled={submitting} onChange={changeExactSeedGroups}
                >{datasetIssueTexts}</ExactSeedGroupList> : seedGroupGeneration !== null ? <GenerateSeedGroupsTab
                  value={shownGeneration} scenarioName={scenario.scenario_name}
                  generatorNames={scenario.seed_group_generators} generators={generators}
                  targets={targets} disabled={submitting}
                  onChange={(value) => dispatch({ type: 'setGeneration', generation: value })}
                /> : <ScenarioDatasetFields
                  scenarioName={scenario.scenario_name} request={seedGroupEdits} defaults={datasetDefaults}
                  options={supportsDatasets ? datasetOptions : { ...datasetOptions, mode: 'fixed', supports_overrides: false }}
                  datasets={datasetMetadata.items} disabled={submitting}
                  loading={datasetMetadata.loading} metadataError={datasetMetadata.error}
                  loadingNames={datasetMetadata.loadingNames} loadErrors={datasetMetadata.loadErrors}
                  differingNames={datasetDifferences.names} differenceCheckFailed={datasetDifferences.failed}
                  onRetryDifferenceCheck={datasetDifferences.retry}
                  {...(selectionNeedsImport ? {} : { onRetryLoad: retryFailedDatasetLoads })}
                  incompatibleDatasetNames={datasetMetadata.incompatibleDatasetNames}
                  loadsAtLaunch={prepareDatasetsInBackground}
                  required={datasetRequired} selectionError={datasetPickerError} pickerRef={datasetPickerRef}
                  onReload={datasetMetadata.reload} onChange={setSeedGroupEdits} onValidationChange={setDatasetProblems}
                />}
              </SeedGroupTabs>
            </section>
            )}

            {(generalParameters.length > 0 || scenario.uses_default_adversarial_target
              || supportsConcurrency || supportsRetries) && (
            <section ref={parametersSectionRef} className={styles.section} aria-labelledby="parameters-section-title">
              <Text id="parameters-section-title" as="h2" size={400} weight="semibold">
                Parameters
              </Text>
              <div className={styles.dynamicParameters}>
                {generalParameters.map(renderScenarioParameter)}
                {scenario.uses_default_adversarial_target && (
                  <TargetSelect
                    targets={adversarialTargets}
                    value={adversarialTargetName}
                    onChange={(target: TargetInstance | null) => {
                      dispatch({ type: 'setAdversarialTarget', name: target?.target_registry_name ?? '' })
                    }}
                    label="Adversarial Target"
                    help={HELP_DEFINITIONS.adversarialTarget}
                    placeholder="Use server default"
                    disabled={submitting}
                    validationMessage={adversarialTargetMessage}
                    selectRef={adversarialSelectRef}
                  />
                )}
                {supportsConcurrency && <HelpField label="Max concurrency" help={HELP_DEFINITIONS.maxConcurrency}>
                  <SingleStepSpinButton
                    className={styles.numberInput}
                    value={maxConcurrency}
                    min={MIN_MAX_CONCURRENCY}
                    max={MAX_MAX_CONCURRENCY}
                    disabled={submitting}
                    onChange={(_, data) => dispatch({ type: 'setMaxConcurrency', value: resolveSpinButtonValue(data, maxConcurrency) })}
                    data-testid="max-concurrency-input"
                  />
                </HelpField>}
                {supportsRetries && <HelpField label="Max retries" help={HELP_DEFINITIONS.maxRetries}>
                  <SingleStepSpinButton
                    className={styles.numberInput}
                    value={maxRetries}
                    min={MIN_MAX_RETRIES}
                    max={MAX_MAX_RETRIES}
                    disabled={submitting}
                    onChange={(_, data) => dispatch({ type: 'setMaxRetries', value: resolveSpinButtonValue(data, maxRetries) })}
                    data-testid="max-retries-input"
                  />
                </HelpField>}
              </div>
            </section>
            )}

            <ScenarioEstimateSection
              state={estimateState}
              showDatasetSize={datasetQueryShown}
              datasetSizeLabel={datasetSizeLabel}
              showTechniqueCount={supportsTechniques || supportsBaseline}
              techniqueCount={selectedTechniqueCount}
              dynamicParameters={dynamicParameters}
              scenarioParamValues={scenarioParamValues}
            />

            <ScenarioLaunchProblems problems={launchProblems} onGoTo={goToProblem} containerRef={launchProblemsRef}
              firstLinkRef={firstGoToRef} checking={readiness.state === 'loading'} />
            <section className={styles.launchSection} aria-label="Launch scan">
              <Button
                ref={fluentRef(launchButtonRef)}
                className={styles.launchButton}
                appearance="primary"
                type="submit"
                disabled={!runtime.ready || !defaultsReady || staleSelection || unavailableSelection || submitting || conversationBusy || Boolean(techniqueEditError) || linkedDatasetError !== null}
                data-testid="launch-scenario-btn"
              >
                Launch scan
              </Button>
            </section>
          </form>

          <Dialog open={pendingTechnique !== null} onOpenChange={(_, data) => {
            if (!data.open) setPendingTechnique(null)
          }}>
            <DialogSurface><DialogBody>
              <DialogTitle>Discard technique edits?</DialogTitle>
              <DialogContent>Switching technique removes the edits for this run. The registered technique stays unchanged.</DialogContent>
              <DialogActions>
                <Button className={styles.touchTarget} onClick={() => setPendingTechnique(null)}>Cancel</Button>
                <Button className={styles.touchTarget} appearance="primary" onClick={() => {
                  if (pendingTechnique) {
                    techniqueEditor.discard()
                    dispatch({ type: 'replaceTechniques', names: [pendingTechnique] })
                  }
                  setPendingTechnique(null)
                }}>Discard edits and switch</Button>
              </DialogActions>
            </DialogBody></DialogSurface>
          </Dialog>

          {conversation.draft && <Dialog open onOpenChange={(_, data) => {
            if (!data.open) conversationEditorRef.current?.cancel()
          }}>
            <DialogSurface className={styles.conversationSurface}>
              <DialogBody>
                <DialogTitle>{conversation.draft.sourceConversationId ? 'Edit conversation' : 'New conversation'}</DialogTitle>
                <DialogContent className={styles.conversationContent}>
                  <ConversationEditor key={conversation.draft.id} ref={conversationEditorRef} controller={conversation}
                    saveDestination="new_attack" saveLabel="Add to attack"
                    newAttackDisabledReason={!newAttackContext.ready ? 'Default labels are not ready.' : undefined}
                    onSaved={(response: AddMessageResponse) => {
                      updateScenarioParam(conversationParameter, response.messages.conversation_id)
                      conversation.discard()
                    }} />
                </DialogContent>
              </DialogBody>
            </DialogSurface>
          </Dialog>}

          <ScenarioRunPreviewDialog
            open={previewOpen}
            submitting={submitting}
            confirmDisabled={submitting || conversationBusy || !runtime.ready || !defaultsReady
              || !launchRequestResult.ok || readiness.state !== 'ready'}
            onOpenChange={changePreviewOpen}
            onCancel={dismissPreview}
            onConfirm={() => void confirmLaunch()}
            objectiveTarget={supportsObjectiveTarget ? targetName : null}
            objectiveScorer={scenario.supports_objective_scorer
              ? objectiveScorer?.registry_name ?? 'Use scenario default' : null}
            adversarialTarget={scenario.uses_default_adversarial_target ? adversarialTargetName || 'Use server default' : null}
            techniques={supportsTechniques || supportsBaseline ? {
              baseline: supportsBaseline && baselineChecked && !isBaselineForbidden,
              names: supportsTechniques ? selectedTechniques : [],
            } : null}
            techniqueOverride={techniqueEditor.override}
            exactList={exactList && { seedGroups: exactList, problems: exactListProblems }}
            generation={seedGroupGeneration && generator ? generationPreview(shownGeneration, generator) : null}
            datasets={datasetQueryShown ? {
              names: previewDatasets,
              custom: previewDatasets.length > 0,
              sizeLabel: datasetSizeLabel,
              harmCategories: previewHarmCategories,
              dataTypes: previewDataTypes,
            } : null}
            dynamicParameters={dynamicParameters}
            scenarioParamValues={scenarioParamValues}
            carriedParameters={carriedScenarioParamNames.map((name) => ({
              name, value: formatCarriedParameterPreview(carriedScenarioParams[name]),
            }))}
            estimateState={estimateState}
            readiness={{
              checking: readiness.state === 'loading',
              // A rejection is already one of the issues, worded as the form words it.
              failure: readiness.state === 'error' && readinessRetryable(readiness) ? readiness : null,
              // The kept list is the last answer's; the preview lists only what the current answer found.
              issues: launchRequestResult.ok || readiness.state === 'loading'
                ? [] : launchRequestResult.problems.map((problem) => problem.message),
              onRetry: retryReadiness,
            }}
          />
        </div>
      </div>
    </section>
  )
}
