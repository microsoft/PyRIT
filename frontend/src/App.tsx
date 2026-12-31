import { lazy, startTransition, Suspense, useState, useCallback, useEffect, useLayoutEffect, useRef, useMemo, useTransition } from 'react'
import { Routes, Route, Navigate, useNavigate, useLocation, useParams, useSearchParams, matchPath } from 'react-router'
import { useMsal } from '@azure/msal-react'
import { Button, MessageBar, MessageBarBody, Spinner } from '@fluentui/react-components'
import { Joyride } from 'react-joyride'
import { ThemeProvider, useTheme } from './hooks/useTheme'
import { UserPreferencesProvider, useUserPreferences } from './hooks/useUserPreferences'
import { RuntimeBanner, RuntimeProvider, useRuntime } from '@/hooks/useRuntime'
import AppToaster from './components/Layout/AppToaster'
import MainLayout from './components/Layout/MainLayout'
import AgentPane from './components/Agent/AgentPane'
import PageNotFound from './components/Layout/PageNotFound'
import AttackNotFound from './components/Chat/AttackNotFound'
import Home from './components/Home/Home'
import { useScorerRegistry } from './hooks/useScorerRegistry'
import type { RegisteredComponentReference, ManualContinuation } from './types'
import FeatureNavigation from './components/Layout/FeatureNavigation'
import { NEW_PRESET_ROUTE, PRESETS_ROUTE, presetEditorRoutePath } from './components/ScenarioPresets/presetRoutes'
import { SCANNER_PRESETS_ROUTE } from './components/ScenarioSuites/suiteRoutes'
import {
  NEW_PROMPT_GENERATION_PATH,
  PROMPT_GENERATION_ROUTE,
  PROMPT_GENERATIONS_PATH,
} from './components/PromptGeneration/promptGenerationRoutes'
import type { HistoryFilters } from './components/History/historyFilters'
import { ConnectionBanner } from './components/ConnectionBanner'
import { ErrorBoundary } from './components/ErrorBoundary'
import { ScreenLoading, ScreenLoadingProvider } from './components/ScreenLoading'
import { useScreenLoadingTracker } from './hooks/useScreenLoadingTracker'
import FeedbackDialogLoading from './components/Feedback/FeedbackDialogLoading'
import { useAttackTargetResolution } from './hooks/useAttackTargetResolution'
import { useAuthConfig } from './auth/AuthConfigContext'
import { useTargetPreferences } from './hooks/useTargetPreferences'
import { RegisteredTargetsContext } from './hooks/useReadinessCheck'
import { useTargetRegistry } from './hooks/useTargetRegistry'
import { useTargetCapabilityDetection } from './hooks/useTargetCapabilityDetection'
import { useOperationSelection } from './hooks/useOperationSelection'
import { useLiveAttackMetadata } from './hooks/useLiveAttackMetadata'
import { useScenarioLaunchSeed } from './hooks/useScenarioLaunchSeed'
import { ConnectionHealthProvider, useConnectionHealth } from './hooks/useConnectionHealth'
import { DEFAULT_GLOBAL_LABELS } from './components/Labels/labelDefaults'
import { filtersFromSearchParams, filtersToSearchParams } from './components/History/historyFilters'
import {
  scenarioHistoryFiltersFromSearchParams,
  scenarioHistoryFiltersToSearchParams,
} from './components/History/scenarioHistoryFilters'
import type { ScenarioHistoryFilters } from './components/History/scenarioHistoryFilters'
import type { ViewName } from './components/Sidebar/Navigation'
import type {
  AttackMetadata, AttackOutcome, AttackSummary, BackendScore, Operation, TargetInfo, TargetInstance, TargetReference,
  AttackConversationReferencesView, ConversationMessagesResponse, ScenarioActiveConversation, UserPreferences,
} from './types'
import {
  resolveTargetReference,
  sameTarget,
  targetReference,
  targetEndpoint,
  targetIdentifierHash,
  targetModelName,
  targetType,
} from './utils/targetIdentity'
import { attacksApi, authApi, scenariosApi, versionApi } from './services/api'
import { readRecordedScanConversations } from './services/recordedScanConversations'
import { toApiError } from './services/errors'
import { generateClientId } from './utils/clientId'
import { resolveChatScorerReference } from '@/utils/scorerPresentation'
import { getOperationWarning } from '@/utils/operationWarnings'
import { useTour } from './hooks/useTour'
import { PREFETCH_ORDER, screenLoaders } from './screenLoaders'
import { scheduleIdlePrefetch } from './utils/idlePrefetch'
import { ChatDraftProvider, useChatDraftHandoff } from './hooks/useChatDraftHandoff'
import { AgentPaneProvider } from './hooks/useAgentPane'
import { useAgentConversation } from './hooks/useAgentConversation'
import { useAgentPageReference } from './hooks/useAgentPageReference'
import { useAgentStatus } from './hooks/useAgentStatus'
import {
  attackConversationRoutePath,
  attackRoutePath,
  catalogPathFromNavigationState,
  chatOriginFromNavigationState,
  DATASET_DETAIL_PATH,
  DATASETS_PATH,
  isChatPath,
  isDatasetsPath,
  routerPathParamValue,
  scenarioRunProvenance,
  findingEvidenceOrigin,
  scenarioRunRoutePath,
} from './utils/routeParams'

// Screens load on first visit, so the startup bundle carries only the layout and Home. After
// startup, a few likely next screens are fetched in the background with the same loaders.
const ChatWindow = lazy(screenLoaders.chatWindow)
const TargetConfig = lazy(screenLoaders.targetConfig)
const ConverterRegistry = lazy(screenLoaders.converterRegistry)
const TechniqueRegistry = lazy(screenLoaders.techniqueRegistry)
const RegistryLayout = lazy(screenLoaders.registryLayout)
const ScorerRegistry = lazy(screenLoaders.scorerRegistry)
const ScenarioPresetRegistry = lazy(screenLoaders.scenarioPresetRegistry)
const Configuration = lazy(screenLoaders.configuration)
const AttackHistory = lazy(screenLoaders.attackHistory)
const AnalyticsPage = lazy(screenLoaders.analyticsPage)
const OperationDetailPage = lazy(screenLoaders.operationDetailPage)
const OperationsPage = lazy(screenLoaders.operationsPage)
const ScenarioHistory = lazy(screenLoaders.scenarioHistory)
const ScenarioCatalog = lazy(screenLoaders.scenarioCatalog)
const ScenarioDetail = lazy(screenLoaders.scenarioDetail)
const ScenarioRunPage = lazy(screenLoaders.scenarioRunPage)
const ScanConversationRedirect = lazy(screenLoaders.scanConversationRedirect)
const ScenarioQueuePage = lazy(screenLoaders.scenarioQueuePage)
const ScenarioPresetEditor = lazy(screenLoaders.scenarioPresetEditor)
const ScannerPresetsPage = lazy(screenLoaders.scannerPresetsPage)
const ScenarioSuiteExecutionPage = lazy(screenLoaders.scenarioSuiteExecutionPage)
const DatasetCatalog = lazy(screenLoaders.datasetCatalog)
const DatasetSelection = lazy(screenLoaders.datasetSelection)
const PromptGenerationsPage = lazy(screenLoaders.promptGenerationsPage)
const NewPromptGenerationPage = lazy(screenLoaders.newPromptGenerationPage)
const PromptGenerationPage = lazy(screenLoaders.promptGenerationPage)
const FeedbackDialog = lazy(screenLoaders.feedbackDialog)

const AUTO_DISMISS_MS = 5_000
const HISTORY_ATTACKS_PATH = '/attack/history'
const HISTORY_SCANNER_PATH = '/scanner/history'

/** Maps each navigable view to its canonical URL path. */
const VIEW_PATHS: Record<ViewName, string> = {
  home: '/',
  chat: '/attack/chat',
  analytics: '/analytics',
  operations: '/operations',
  registry: '/registry/targets',
  scenarios: '/scanner/launch',
  datasets: DATASETS_PATH,
  configuration: '/config',
}

/**
 * Resolves the active view from a URL path, or null for unknown
 * paths. Scanner catalog routes and persisted scanner-history routes are
 * prefix-matched since they carry path parameters rather than single canonical
 * `VIEW_PATHS` entries.
 */
function viewFromPath(pathname: string): ViewName | null {
  if (pathname === '/attack/history') {
    return 'chat'
  }
  if (pathname === '/targets' || pathname.startsWith('/registry')) {
    return 'registry'
  }
  if (pathname.startsWith(`${VIEW_PATHS.operations}/`)) {
    return 'operations'
  }
  if (pathname === '/scanner' || pathname.startsWith('/scanner/')) {
    return 'scenarios'
  }
  if (
    pathname === VIEW_PATHS.datasets
    || pathname.startsWith(`${VIEW_PATHS.datasets}/`)
  ) {
    return 'datasets'
  }
  const match = (Object.entries(VIEW_PATHS) as [ViewName, string][]).find(
    ([, path]) => path === pathname,
  )
  return match ? match[0] : null
}

// Screens with ids in the URL. Matching on the pattern keeps the ids out of the screen key, so
// moving between attacks, conversations or runs doesn't remount the screen. Add every new route
// with an id in its path here; otherwise each id gets its own key and remounts the screen.
const SCREEN_PATHS = [
  '/attack/chat/*',
  '/registry/*',
  '/scanner/launch/:scenarioName',
  '/scanner/history/suites/executions/:executionId',
  '/scanner/history/:scenarioResultId/*',
  '/operations/:operationId',
  // Listed before the `:generationId` pattern, which would otherwise also match `new`.
  NEW_PROMPT_GENERATION_PATH,
  PROMPT_GENERATION_ROUTE,
]

function screenKey(pathname: string): string {
  return SCREEN_PATHS.find((path) => matchPath(path, pathname)) ?? pathname
}

function LegacyPresetEditorRedirect() {
  const { presetName } = useParams<{ presetName: string }>()
  return <Navigate replace to={presetEditorRoutePath(routerPathParamValue(presetName))} />
}

function LegacyAttackRedirect() {
  const { attackId, conversationId } = useParams<{ attackId: string; conversationId?: string }>()
  const location = useLocation()
  const path = conversationId === undefined
    ? attackRoutePath(routerPathParamValue(attackId))
    : attackConversationRoutePath(routerPathParamValue(attackId), routerPathParamValue(conversationId))

  return <Navigate replace to={`${path}${location.search}${location.hash}`} state={location.state as unknown} />
}

/** Status of the in-flight attack load for an /attack/chat/:id route. */
type AttackLoadStatus = 'loading' | 'success' | 'not-found' | 'error'

/** Attack data named by the URL; `id` marks which attack the data belongs to. */
interface LoadedAttack {
  id: string
  loadSequence: number
  targetSource: 'persisted' | 'created'
  targetGeneration?: string
  mainConversationId: string | null
  labels: Record<string, string> | null
  operator: string | null
  operationId: string | null
  operationName: string | null
  target: TargetInfo | null
  targetUnbound?: boolean
  createdTarget?: TargetInstance
  knownConversationIds: string[]
  relatedConversationCount: number
  objective: string
  outcome: NonNullable<AttackSummary['outcome']>
  automatedScore: BackendScore | null
  humanScore: BackendScore | null
  chatScorer?: RegisteredComponentReference | null
  chatScorerInherited?: boolean
  executionReadOnly?: boolean
  /** A scan is still running this attack; it is read from the live run until its result is saved. */
  inProgress?: boolean
  /** The scan run that produced this attack. */
  scenarioResultId?: string | null
  /** Verified SDK provenance for interrupted evidence that has no saved attack result. */
  recordedConversations?: ScenarioActiveConversation[] | undefined
  manualContinuation?: ManualContinuation | null
  lastResponseMessagePieceId: string | null
  status: AttackLoadStatus
}

type SavedAttackFields = Omit<LoadedAttack, 'id' | 'loadSequence' | 'targetSource' | 'targetGeneration'
  | 'createdTarget' | 'knownConversationIds' | 'status'>

/** The attack fields Chat shows, as read from the attack's metadata. */
function savedAttackFields(attack: AttackMetadata): SavedAttackFields {
  return {
    mainConversationId: attack.conversation_id,
    labels: attack.labels,
    operator: attack.operator ?? null,
    operationId: attack.operation_id ?? null,
    operationName: attack.operation_name ?? null,
    target: attack.target ?? null,
    targetUnbound: attack.target_unbound === true,
    relatedConversationCount: attack.related_conversation_count,
    objective: attack.objective,
    outcome: attack.outcome ?? 'undetermined',
    automatedScore: attack.automated_score ?? null,
    humanScore: attack.human_score ?? null,
    chatScorer: attack.chat_scorer ?? null,
    chatScorerInherited: attack.chat_scorer_inherited ?? false,
    executionReadOnly: attack.execution_read_only,
    inProgress: attack.in_progress ?? false,
    scenarioResultId: attack.scenario_result_id ?? null,
    recordedConversations: undefined,
    manualContinuation: attack.manual_continuation ?? null,
    lastResponseMessagePieceId: attack.last_response_message_piece_id,
  }
}

interface ServerDefaults {
  generation: string
  revision: number
  labels: Record<string, string>
  /** A configured Operation name to propose; it is never resolved to a saved Operation automatically. */
  operation: string | null
  error: string | null
}

/**
 * Renders nothing. As a sibling of the routes inside their Suspense boundary, its effect runs only
 * when the boundary commits its content rather than its loading spinner. A nested boundary, such
 * as a Registry tab, can still show its own spinner, and a redirect route commits before the
 * screen it leads to, so callers also check for loading spinners.
 */
function ScreenCommitted({ onCommit }: { onCommit: () => void }) {
  useEffect(() => {
    // A transition, so a redirect issued in this commit renders together with this update.
    startTransition(onCommit)
  }, [onCommit])
  return null
}

function ConnectionBannerContainer() {
  const { status, reconnectCount } = useConnectionHealth()
  // Track how many reconnects the user has already had the banner dismissed for.
  // `showReconnected` is derived: the banner is visible whenever there are
  // un-dismissed reconnects. The auto-dismiss timer bumps `dismissedCount` so
  // we avoid calling setState synchronously in an effect body.
  const [dismissedCount, setDismissedCount] = useState(0)
  const showReconnected = reconnectCount > dismissedCount

  useEffect(() => {
    if (!showReconnected) return
    const timer = setTimeout(() => setDismissedCount(reconnectCount), AUTO_DISMISS_MS)
    return () => clearTimeout(timer)
  }, [showReconnected, reconnectCount])

  if (status === 'connected' && !showReconnected) {
    return null
  }

  return <ConnectionBanner status={status} />
}

function AppContent({ operatorAlias }: { operatorAlias: string | null }) {
  const { generation, ready } = useRuntime()
  const navigate = useNavigate()
  const [isNavigatingToCreatedAttack, startCreatedAttackTransition] = useTransition()
  const location = useLocation()
  const registry = useTargetRegistry()
  const agentStatus = useAgentStatus(registry.targets)
  const scorerRegistry = useScorerRegistry()
  const { preferences, updatePreferences, error: preferenceError } = useUserPreferences()
  const defaultChatScorer = preferences.chatScorer !== undefined ? preferences.chatScorer
    : resolveChatScorerReference(preferences.lastUsedChatScorer, scorerRegistry.scorers)
  const scorerDefaultsReady = preferences.chatScorer !== undefined
    || preferences.lastUsedChatScorer == null || !scorerRegistry.loading
  const targetDefaults = useTargetPreferences(registry.targets)
  const draftHandoff = useChatDraftHandoff()
  const { clearPreservedDraft, dismissPendingImport } = draftHandoff
  const [draftSession, setDraftSession] = useState<{
    pathname: string
    key: number
    target: TargetReference | null
  }>({ pathname: location.pathname, key: 0, target: targetDefaults.objectiveReference })
  if (draftSession.pathname !== location.pathname) {
    const unsavedPreserved = draftHandoff.getPreservedDraft(null, null)
    const isReturningToUnsavedChatWithPreservedDraft =
      location.pathname === VIEW_PATHS.chat &&
      unsavedPreserved?.originatingAttackId === null
    const nextTarget = isReturningToUnsavedChatWithPreservedDraft && unsavedPreserved.draft.target !== undefined
      ? unsavedPreserved.draft.target
      : targetDefaults.objectiveReference
    setDraftSession({
      pathname: location.pathname,
      key: draftSession.key + (location.pathname === VIEW_PATHS.chat && !isReturningToUnsavedChatWithPreservedDraft ? 1 : 0),
      target: nextTarget,
    })
  }
  const draftTarget = !registry.loading && !registry.error && draftSession.target
    ? resolveTargetReference(draftSession.target, registry.targets) : null
  const setDefaultTarget = (role: 'adversarial', target: TargetInstance | null): void => {
    if (target) registry.rememberTarget(target)
    targetDefaults.setDefault(role, target)
  }
  const capabilityDetection = useTargetCapabilityDetection({
    generation,
    onTargetDetected: (updated, previous, requested) => {
      registry.rememberTarget(updated)
      // Startup's detections must not change what the user saved.
      if (requested && sameTarget(targetDefaults.adversarialTarget, previous)) {
        targetDefaults.setDefault('adversarial', updated.capabilities?.supports_multi_turn ? updated : null)
      }
    },
  })
  const { follow: followDetections } = capabilityDetection
  useEffect(() => { followDetections(registry.targets) }, [followDetections, registry.targets])

  // The URL is the source of truth for which attack/conversation is open.
  const conversationMatch = matchPath(
    { path: '/attack/chat/:attackId/conversations/:conversationId', end: true },
    location.pathname,
  )
  const attackMatch = matchPath({ path: '/attack/chat/:attackId', end: true }, location.pathname)
  const routeAttackId = conversationMatch?.params.attackId ?? attackMatch?.params.attackId ?? null
  const routeConversationId = conversationMatch?.params.conversationId ?? null
  const pathView = routeAttackId !== null ? 'chat' : viewFromPath(location.pathname)
  const currentView: ViewName = pathView ?? 'home'
  const [canManageConfiguration, setCanManageConfiguration] = useState(false)

  // Warm up likely next screens once the runtime is ready and the first screen has rendered.
  // On a cold deep link the first screen is itself a lazy chunk, so wait until it has committed
  // and no loading spinner is showing, including a Registry tab's; otherwise prefetch competes
  // with its download. Loading spinners are only tracked until then.
  // Only code is fetched; screens are not mounted and their data is not requested.
  const [screenCommitted, setScreenCommitted] = useState(false)
  const markScreenCommitted = useCallback(() => setScreenCommitted(true), [])
  const { loadingCount: screensLoading, isLoading: isScreenLoading, track: trackScreenLoading } = useScreenLoadingTracker()
  const [initialScreenShown, setInitialScreenShown] = useState(false)
  useEffect(() => {
    if (screenCommitted && screensLoading === 0 && !isScreenLoading()) setInitialScreenShown(true)
  }, [screenCommitted, screensLoading, isScreenLoading])
  useEffect(() => {
    if (!ready || !initialScreenShown) return
    return scheduleIdlePrefetch(PREFETCH_ORDER.map((name) => screenLoaders[name]))
  }, [ready, initialScreenShown])
  const [chatToolbarContainer, setChatToolbarContainer] = useState<HTMLDivElement | null>(null)

  useEffect(() => {
    let cancelled = false
    authApi.getAccess()
      .then((access) => {
        if (!cancelled) setCanManageConfiguration(access.isAdmin)
      })
      .catch(() => {
        if (!cancelled) setCanManageConfiguration(false)
      })
    return () => {
      cancelled = true
    }
  }, [generation])

  const [serverDefaults, setServerDefaults] = useState<ServerDefaults | null>(null)
  const [defaultsRevision, setDefaultsRevision] = useState(0)
  const defaultLabels = serverDefaults?.labels ?? DEFAULT_GLOBAL_LABELS
  const defaultsCurrent = serverDefaults !== null
    && serverDefaults.generation === generation
    && serverDefaults.revision === defaultsRevision
  const defaultsError = defaultsCurrent ? serverDefaults.error : null
  const defaultsReady = defaultsCurrent && !defaultsError
  const globalLabels = useMemo<Record<string, string>>(() => {
    const merged: Record<string, string | null> = {
      ...defaultLabels,
      ...preferences.labels,
      ...(operatorAlias ? { operator: operatorAlias } : {}),
    }
    return Object.fromEntries(
      Object.entries(merged).filter((entry): entry is [string, string] => entry[1] !== null),
    )
  }, [defaultLabels, preferences.labels, operatorAlias])
  const operatorLabel = globalLabels.operator ?? null
  const agentConversation = useAgentConversation(operatorLabel)
  const agentPageReference = useAgentPageReference(location.pathname, pathView)

  const rerunValues = matchPath('/scanner/launch/:scenarioName', location.pathname)
    ? new URLSearchParams(location.search).getAll('rerun') : []
  const rerunId = rerunValues.length ? (rerunValues.length === 1 ? (rerunValues[0] ?? '') : '') : null
  const rerun = useScenarioLaunchSeed(rerunId, generation, ready)
  const { updateAttribution: updateRerunAttribution } = rerun
  const launchLabels = useMemo<Record<string, string>>(() => rerun.active
    ? { ...(rerun.request?.labels ?? {}), ...(operatorAlias ? { operator: operatorAlias } : {}) }
    : globalLabels, [rerun.active, rerun.request?.labels, operatorAlias, globalLabels])
  const operationSelection = rerun.active
    ? rerun.request?.operation_id ? { id: rerun.request.operation_id } : null
    : preferences.operation !== undefined ? preferences.operation
    : defaultsCurrent && serverDefaults.operation ? { name: serverDefaults.operation } : null
  const operation = useOperationSelection(operationSelection, generation)
  const operationReady = operation.state.status === 'empty' || operation.state.status === 'resolved'
  const operationId = operation.state.status === 'resolved' ? operation.state.operation.id : null
  const newActivityReady = defaultsReady && operationReady && !registry.loading && !registry.error
    && (!rerun.active || Boolean(rerun.request))
  const operationBlockedReason = defaultsReady && !operationReady && operation.state.status !== 'loading'
    ? getOperationWarning(operation.state)
    : undefined
  const { remember: rememberOperation } = operation
  const handleOperationChange = useCallback((selected: Operation | null) => {
    if (selected) rememberOperation(selected)
    if (rerun.active) {
      updateRerunAttribution({ operation_id: selected?.id ?? null })
      return
    }
    updatePreferences((current: UserPreferences) => ({ ...current, operation: selected ? { id: selected.id } : null }))
  }, [rememberOperation, rerun.active, updateRerunAttribution, updatePreferences])

  const handleGlobalLabelsChange = useCallback((labels: Record<string, string>) => {
    if (rerun.active) {
      updateRerunAttribution({ labels })
      return
    }
    const changedKeys = Object.keys({ ...globalLabels, ...labels })
      .filter((key: string) => !(operatorAlias && key === 'operator') && labels[key] !== globalLabels[key])
    updatePreferences((current: UserPreferences) => {
      const overrides = new Map(Object.entries(current.labels))
      for (const key of changedKeys) {
        if (labels[key] === defaultLabels[key]) {
          overrides.delete(key)
        } else {
          overrides.set(key, labels[key] ?? null)
        }
      }
      return { ...current, labels: Object.fromEntries(overrides) }
    })
  }, [defaultLabels, globalLabels, operatorAlias, rerun.active, updateRerunAttribution, updatePreferences])

  // History filters live in the URL query string so they are shareable and
  // survive refresh. The breadcrumb ref remembers the last /history query so
  // the History nav button can restore filters after visiting another view.
  const [searchParams, setSearchParams] = useSearchParams()
  const historyFilters = useMemo(() => filtersFromSearchParams(searchParams), [searchParams])
  const scenarioHistoryFilters = useMemo(
    () => scenarioHistoryFiltersFromSearchParams(searchParams),
    [searchParams],
  )
  const scenarioResultId = useMemo(
    () => scenarioRunProvenance(searchParams),
    [searchParams],
  )
  const routeAttackKey = JSON.stringify([routeAttackId, scenarioResultId])
  const [metadataRevision, setMetadataRevision] = useState(0)
  const findingEvidenceId = useMemo(
    () => findingEvidenceOrigin(searchParams),
    [searchParams],
  )
  const lastHistorySearch = useRef('')
  const lastScenarioHistorySearch = useRef('')
  const lastAnalyticsLocation = useRef('')
  const lastDatasetsLocation = useRef<{ path: string; state: unknown }>({ path: '', state: null })
  const lastChatLocation = useRef<{ path: string; state: unknown }>({ path: '', state: null })
  const pendingNewAttack = useRef<{ readonly id: string; readonly fromKey: string } | null>(null)
  useEffect(() => {
    if (location.pathname === HISTORY_ATTACKS_PATH) {
      lastHistorySearch.current = location.search
    }
    if (location.pathname === HISTORY_SCANNER_PATH) {
      lastScenarioHistorySearch.current = location.search
    }
    if (location.pathname === VIEW_PATHS.analytics) {
      lastAnalyticsLocation.current = location.search + location.hash
    }
    if (matchPath(DATASETS_PATH, location.pathname) || matchPath(DATASET_DETAIL_PATH, location.pathname)) {
      lastDatasetsLocation.current = {
        path: location.pathname + location.search + location.hash,
        state: location.state,
      }
    }
    if (matchPath(VIEW_PATHS.chat, location.pathname) || routeAttackId !== null) {
      lastChatLocation.current = {
        path: location.pathname + location.search + location.hash,
        state: location.state,
      }
    }
    if (!isDatasetsPath(location.pathname) && !isChatPath(location.pathname)) {
      dismissPendingImport()
    }
  }, [location.pathname, location.search, location.hash, location.state, routeAttackId, dismissPendingImport])

  const handleFiltersChange = useCallback((filters: HistoryFilters) => {
    // The label search is controlled by this URL state and must not lag behind typing.
    setSearchParams(filtersToSearchParams(filters), { replace: true, flushSync: true })
  }, [setSearchParams])

  const handleScenarioHistoryFiltersChange = useCallback((filters: ScenarioHistoryFilters) => {
    setSearchParams(scenarioHistoryFiltersToSearchParams(filters), { replace: true })
  }, [setSearchParams])

  /** App version display, attached to feedback context */
  const [appVersion, setAppVersion] = useState<string>('')
  /** Whether the feedback dialog is currently open */
  const [feedbackOpen, setFeedbackOpen] = useState(false)

  /** Attack named by the URL, hydrated by the loader effect below. */
  const [loadedAttack, setLoadedAttack] = useState<LoadedAttack | null>(null)
  // When set, the loader skips exactly one fetch for this id — used after
  // first-message/branch creation seeds the data, avoiding a redundant getAttack.
  const skipNextLoadForAttackId = useRef<string | null>(null)
  const attackLoadSequence = useRef(0)
  // The attack whose deep-linked conversation id we have already validated.
  const validatedConversationForAttack = useRef<string | null>(null)

  // User choices remain separate, so a late response cannot replace an edit.
  useEffect(() => {
    if (!ready) return
    let ignore = false

    async function initLabels(): Promise<void> {
      try {
        const data = await versionApi.getVersion()
        if (ignore) return
        setServerDefaults({
          generation,
          revision: defaultsRevision,
          labels: { ...DEFAULT_GLOBAL_LABELS, ...data.default_labels },
          operation: data.default_operation ?? null,
          error: null,
        })
        if (data.display || data.version) {
          setAppVersion(data.display ?? data.version)
        }
      } catch (error: unknown) {
        if (ignore) return
        setServerDefaults((previous) => ({
          generation,
          revision: defaultsRevision,
          labels: previous?.labels ?? DEFAULT_GLOBAL_LABELS,
          operation: previous?.operation ?? null,
          error: toApiError(error).detail,
        }))
      }
    }

    void initLabels()
    return () => { ignore = true }
  }, [generation, ready, defaultsRevision])

  // Validate the initial selected conversation without downloading all references.
  // Once loaded, in-app conversation navigation does not refetch the metadata.
  useEffect(() => {
    if (!routeAttackId) {
      // Intentional cleanup of async-sourced state, not a derivable render value.
      setLoadedAttack(null)
      validatedConversationForAttack.current = null
      return
    }
    if (skipNextLoadForAttackId.current === routeAttackId) {
      skipNextLoadForAttackId.current = null
      return
    }
    if (validatedConversationForAttack.current === routeAttackKey) return
    validatedConversationForAttack.current = null
    let cancelled = false
    const loadSequence = attackLoadSequence.current + 1
    attackLoadSequence.current = loadSequence
    setLoadedAttack({
      id: routeAttackId,
      loadSequence,
      targetSource: 'persisted',
      status: 'loading',
      mainConversationId: null,
      labels: null,
      operator: null,
      operationId: null,
      operationName: null,
      target: null,
      knownConversationIds: [],
      relatedConversationCount: 0,
      objective: '',
      outcome: 'undetermined',
      automatedScore: null,
      humanScore: null,
      lastResponseMessagePieceId: null,
    })
    const request = routeConversationId
      ? attacksApi.getAttackMetadata(routeAttackId, routeConversationId)
      : attacksApi.getAttackMetadata(routeAttackId)
    request
      .then((attack: AttackMetadata): SavedAttackFields & Pick<LoadedAttack, 'knownConversationIds'> => ({
        ...savedAttackFields(attack),
        knownConversationIds: attack.selected_conversation_valid ? [attack.selected_conversation_id] : [],
      }))
      .catch(async (cause: unknown): Promise<SavedAttackFields & Pick<LoadedAttack, 'knownConversationIds'>> => {
        if (toApiError(cause).status !== 404 || !scenarioResultId || !routeConversationId) throw cause
        const records = await readRecordedScanConversations(scenarioResultId, routeAttackId, routeConversationId)
        const selected = records?.find((record: ScenarioActiveConversation) => record.conversation_id === routeConversationId)
        if (!records || !selected) throw cause
        try {
          const saved = await attacksApi.getAttackMetadata(routeAttackId, routeConversationId)
          return {
            ...savedAttackFields(saved),
            knownConversationIds: saved.selected_conversation_valid ? [saved.selected_conversation_id] : [],
          }
        } catch (savedCause: unknown) {
          if (toApiError(savedCause).status !== 404) throw savedCause
        }
        return {
          mainConversationId: null, labels: {}, operator: null, operationId: null, operationName: null, target: null,
          knownConversationIds: records.map((record: ScenarioActiveConversation) => record.conversation_id),
          relatedConversationCount: Math.max(0, records.length - 1), objective: selected.objective,
          outcome: 'undetermined', automatedScore: null, humanScore: null, lastResponseMessagePieceId: null,
          executionReadOnly: true, inProgress: false, scenarioResultId, recordedConversations: records,
        }
      })
      .then((fields: SavedAttackFields & Pick<LoadedAttack, 'knownConversationIds'>) => {
        if (cancelled) return
        setLoadedAttack({
          id: routeAttackId,
          loadSequence,
          targetSource: 'persisted',
          ...fields,
          status: 'success',
        })
      })
      .catch((err: unknown) => {
        if (cancelled) return
        // A genuine 404 means the id is wrong/deleted; any other failure
        // (network, timeout, 5xx) is transient and must not be reported as
        // "not found", which would wrongly imply the attack does not exist.
        const isMissing = toApiError(err).status === 404
        setLoadedAttack({
          id: routeAttackId,
          loadSequence,
          targetSource: 'persisted',
          status: isMissing ? 'not-found' : 'error',
          mainConversationId: null,
          labels: null,
          operator: null,
          operationId: null,
          operationName: null,
          target: null,
          knownConversationIds: [],
          relatedConversationCount: 0,
          objective: '',
          outcome: 'undetermined',
          automatedScore: null,
          humanScore: null,
          lastResponseMessagePieceId: null,
        })
      })
    // Drop a stale response once the route has moved on to another attack.
    return () => { cancelled = true }
  }, [routeAttackId, routeConversationId, routeAttackKey, scenarioResultId, metadataRevision])

  // Only the attack named by the current URL may drive the chat. While a new
  // attack is loading, loadedAttack still holds the previous one, so this keeps
  // its data from being mixed with the new route's id (the stale-conv guard).
  const attackForRoute = loadedAttack && loadedAttack.id === routeAttackId ? loadedAttack : null
  const readyAttack = attackForRoute?.status === 'success' ? attackForRoute : null
  const isAttackNotFound = attackForRoute?.status === 'not-found'
  const isAttackError = attackForRoute?.status === 'error'
  const isEvidenceConversationMissing = useMemo(
    () => Boolean(
      findingEvidenceId && readyAttack && routeConversationId
      && routeConversationId !== readyAttack.mainConversationId
      && !readyAttack.knownConversationIds.includes(routeConversationId),
    ),
    [findingEvidenceId, readyAttack, routeConversationId],
  )
  const isLoadingAttack = isNavigatingToCreatedAttack
    || (routeAttackId !== null && !readyAttack && !isAttackNotFound && !isAttackError)

  // While a scan runs the attack, follow its conversations; once its result is saved, show that in place.
  const handleLiveAttackMetadata = useCallback((metadata: AttackMetadata) => {
    setLoadedAttack((current) => {
      if (current?.id !== metadata.attack_result_id || current.status !== 'success') return current
      return metadata.in_progress
        ? {
            ...current,
            mainConversationId: metadata.conversation_id,
            relatedConversationCount: metadata.related_conversation_count,
            lastResponseMessagePieceId: metadata.last_response_message_piece_id,
          }
        : { ...current, ...savedAttackFields(metadata) }
    })
  }, [])
  const handleLiveAttackGone = useCallback(() => {
    validatedConversationForAttack.current = null
    setMetadataRevision((current) => current + 1)
  }, [])
  useLiveAttackMetadata({
    attackResultId: readyAttack?.inProgress ? readyAttack.id : null,
    onMetadata: handleLiveAttackMetadata,
    onGone: handleLiveAttackGone,
  })
  const {
    activeTarget: resolvedChatTarget,
    resolutionStatus: targetResolutionStatus,
    retryResolution: retryTargetResolution,
  } = useAttackTargetResolution({
    attackId: readyAttack?.id ?? null,
    attackLoadSequence: readyAttack?.loadSequence ?? 0,
    attackTarget: readyAttack?.target ?? null,
    attackTargetSource: readyAttack?.targetSource ?? 'persisted',
    createdTarget: readyAttack?.createdTarget,
    targetUnbound: readyAttack?.targetUnbound,
    createdTargetGeneration: readyAttack?.targetGeneration,
  })
  const [unboundTarget, setUnboundTarget] = useState<{ attackId: string; target: TargetReference | null } | null>(null)
  const selectedUnboundTarget = !registry.loading && !registry.error
    && unboundTarget?.attackId === routeAttackId && unboundTarget.target
    ? resolveTargetReference(unboundTarget.target, registry.targets) : null
  const activeTarget = targetResolutionStatus === 'unbound'
    ? selectedUnboundTarget
    : routeAttackId ? resolvedChatTarget : draftTarget
  const activeConversationId = readyAttack
    ? routeConversationId ?? readyAttack.mainConversationId
    : null

  // Validate a deep-linked conversation id once per attack load. In-app navigation from ChatWindow is
  // trusted (it targets conversations ChatWindow just created or listed and marks them known); any
  // other conversation of the open attack, such as one an agent reply links to, is checked first.
  useEffect(() => {
    if (!readyAttack) return
    const isKnown = !routeConversationId
      || routeConversationId === readyAttack.mainConversationId
      || readyAttack.knownConversationIds.includes(routeConversationId)
    const showMainConversation = (): void => {
      void navigate(attackRoutePath(readyAttack.id, scenarioResultId), { replace: true, state: location.state as unknown })
    }
    if (validatedConversationForAttack.current !== routeAttackKey) {
      validatedConversationForAttack.current = routeAttackKey
      if (!isKnown && !findingEvidenceId) showMainConversation()
      return
    }
    if (isKnown || findingEvidenceId || !routeConversationId) return
    let cancelled = false
    attacksApi.getAttackMetadata(readyAttack.id, routeConversationId).then((attack: AttackMetadata) => {
      if (cancelled) return
      if (!attack.selected_conversation_valid) {
        showMainConversation()
        return
      }
      setLoadedAttack((current) => (
        current?.id === readyAttack.id && !current.knownConversationIds.includes(routeConversationId)
          ? { ...current, knownConversationIds: [...current.knownConversationIds, routeConversationId] }
          : current
      ))
    }).catch(() => {
      // A check that couldn't run leaves the conversation to ChatWindow, which reports its own load failure.
    })
    return () => { cancelled = true }
  }, [readyAttack, routeConversationId, routeAttackKey, navigate, scenarioResultId, findingEvidenceId, location.state])

  const handleNavigate = useCallback((view: ViewName) => {
    if (view === 'analytics') {
      void navigate(VIEW_PATHS.analytics + lastAnalyticsLocation.current)
      return
    }
    if (view === 'datasets') {
      if (matchPath(DATASET_DETAIL_PATH, location.pathname)) {
        const chatOrigin = chatOriginFromNavigationState(location.state)
        void navigate(catalogPathFromNavigationState(location.state), {
          state: chatOrigin ? { chatOrigin } : null,
        })
      } else if (isChatPath(location.pathname)) {
        const previousState = lastDatasetsLocation.current.state
        const inheritedState = previousState !== null && typeof previousState === 'object' ? previousState : {}
        void navigate(lastDatasetsLocation.current.path || VIEW_PATHS.datasets, {
          state: {
            ...inheritedState,
            chatOrigin: {
              path: location.pathname + location.search + location.hash,
              state: location.state as unknown,
              attackId: routeAttackId,
              conversationId: activeConversationId,
            },
          },
        })
      } else if (lastDatasetsLocation.current.path) {
        const state = lastDatasetsLocation.current.state
        void navigate(lastDatasetsLocation.current.path, {
          state: isDatasetsPath(location.pathname) ? state
            : state !== null && typeof state === 'object' ? { ...state, chatOrigin: undefined } : state,
        })
      } else {
        void navigate(VIEW_PATHS.datasets)
      }
      return
    }
    if (view === 'chat') {
      if (matchPath(VIEW_PATHS.chat, location.pathname) || routeAttackId !== null) return
      const targetDraft = draftHandoff.getPreservedDraft()
      if (targetDraft?.originatingPath) {
        void navigate(targetDraft.originatingPath, { state: targetDraft.originatingState })
        return
      }
      if (lastChatLocation.current.path) {
        void navigate(lastChatLocation.current.path, { state: lastChatLocation.current.state })
        return
      }
      void navigate(VIEW_PATHS.chat)
      return
    }
    void navigate(VIEW_PATHS[view])
  }, [navigate, draftHandoff, location.pathname, location.search, location.hash, location.state, routeAttackId, activeConversationId])

  const handleNewAttack = useCallback(() => {
    const id = generateClientId()
    pendingNewAttack.current = { id, fromKey: location.key }
    void navigate(VIEW_PATHS.chat, { state: { newAttackRequestId: id } })
  }, [location.key, navigate])

  useLayoutEffect(() => {
    const request = pendingNewAttack.current
    const state: unknown = location.state
    if (!request || location.key === request.fromKey || state === null || typeof state !== 'object'
      || !('newAttackRequestId' in state) || state.newAttackRequestId !== request.id) return
    pendingNewAttack.current = null
    clearPreservedDraft()
    dismissPendingImport()
    lastChatLocation.current = { path: VIEW_PATHS.chat, state: null }
    // Keep the editor mounted until the router has committed an allowed navigation.
    setDraftSession((current) => ({
      ...current,
      key: current.key + 1,
      target: targetDefaults.objectiveReference,
    }))
  }, [location, clearPreservedDraft, dismissPendingImport, targetDefaults.objectiveReference])

  const handleConversationCreated = useCallback((
    arId: string,
    convId: string,
    objective?: string,
    selectedTarget?: TargetInstance | null,
  ) => {
    // Seed the freshly-created attack synchronously and tell the loader to skip
    // its next fetch for this id, so the attack opens without a redundant load.
    const createdTarget = selectedTarget === undefined ? activeTarget : selectedTarget
    const target: TargetInfo | null = createdTarget
      ? {
          target_type: targetType(createdTarget),
          target_registry_name: createdTarget.target_registry_name,
          endpoint: targetEndpoint(createdTarget),
          model_name: targetModelName(createdTarget),
          identifier_hash: targetIdentifierHash(createdTarget),
          ...(createdTarget.binding !== undefined ? { binding: createdTarget.binding } : {}),
        }
      : null
    skipNextLoadForAttackId.current = arId
    const loadSequence = attackLoadSequence.current + 1
    attackLoadSequence.current = loadSequence
    setLoadedAttack({
      id: arId,
      loadSequence,
      targetSource: 'created',
      targetGeneration: generation,
      mainConversationId: convId,
      // New attack uses the current user's labels, so it is never operator-locked.
      labels: null,
      operator: null,
      operationId: null,
      operationName: null,
      target,
      targetUnbound: createdTarget === null,
      ...(createdTarget ? { createdTarget } : {}),
      knownConversationIds: [convId],
      relatedConversationCount: 0,
      objective: objective ?? '',
      outcome: 'undetermined',
      automatedScore: null,
      humanScore: null,
      lastResponseMessagePieceId: null,
      status: 'success',
    })
    // Replace when promoting an empty /chat to its conversation URL (first message);
    // push when branching from an existing attack so Back returns to the source.
    // Keep sends blocked until the new route exposes the created attack's identity.
    startCreatedAttackTransition(() => {
      void navigate(attackConversationRoutePath(arId, convId), { replace: routeAttackId === null })
    })
  }, [activeTarget, generation, routeAttackId, navigate, startCreatedAttackTransition])

  const handleObjectiveChange = useCallback((objective: string) => {
    setLoadedAttack((current) => current ? { ...current, objective } : current)
  }, [])

  const handleHumanScoreChange = useCallback((humanScore: BackendScore | null, outcome: AttackOutcome) => {
    setLoadedAttack((current) => current?.id === routeAttackId ? { ...current, humanScore, outcome } : current)
  }, [routeAttackId])

  const handleAttackChange = useCallback((attack: AttackSummary) => {
    setLoadedAttack((current) => (
      current && current.id === attack.attack_result_id
        ? {
            ...current,
            labels: attack.labels,
            operator: attack.operator ?? null,
            operationId: attack.operation_id ?? null,
            operationName: attack.operation_name ?? null,
            target: attack.target ?? null,
            targetUnbound: attack.target_unbound === true,
            targetSource: 'persisted',
            relatedConversationCount: attack.related_conversations
              ? attack.related_conversations.filter((reference) => reference.conversation_type === 'pruned').length
              : attack.related_conversation_ids.length,
            objective: attack.objective,
            outcome: attack.outcome ?? 'undetermined',
            automatedScore: attack.automated_score ?? null,
            humanScore: attack.human_score ?? null,
            chatScorer: attack.chat_scorer ?? null,
            chatScorerInherited: attack.chat_scorer_inherited ?? false,
            executionReadOnly: attack.execution_read_only ?? false,
            manualContinuation: attack.manual_continuation ?? null,
            lastResponseMessagePieceId: attack.last_response?.id ?? null,
          }
        : current
    ))
  }, [])

  const handleSelectConversation = useCallback((convId: string) => {
    if (!routeAttackId) return
    setLoadedAttack((current) => (
      current?.id === routeAttackId && !current.knownConversationIds.includes(convId)
        ? { ...current, knownConversationIds: [...current.knownConversationIds, convId] }
        : current
    ))
    void navigate(attackConversationRoutePath(routeAttackId, convId, scenarioResultId), { state: location.state as unknown })
  }, [routeAttackId, navigate, scenarioResultId, location.state])

  const handleOpenAttack = useCallback((openAttackResultId: string) => {
    void navigate(attackRoutePath(openAttackResultId))
  }, [navigate])

  const handleOpenScenarioRun = useCallback((scenarioResultId: string) => {
    void navigate(scenarioRunRoutePath(scenarioResultId), {
      state: {
        fromScenarioHistory: true,
        scenarioHistorySearch: location.search,
      },
    })
  }, [location.search, navigate])

  const recordedConversations = readyAttack?.recordedConversations
  const recordedRunId = readyAttack?.scenarioResultId
  const recordedAttackId = readyAttack?.id
  const readRecordedMessages = useCallback(async (conversationId: string): Promise<ConversationMessagesResponse> => {
    if (!recordedRunId || !recordedConversations?.some((record: ScenarioActiveConversation) => record.conversation_id === conversationId)) {
      throw new Error('This conversation is not part of the recorded scan attack.')
    }
    return scenariosApi.getRunConversation(recordedRunId, conversationId)
  }, [recordedRunId, recordedConversations])
  const readRecordedReferences = useCallback(async (attackResultId: string): Promise<AttackConversationReferencesView> => {
    if (attackResultId !== recordedAttackId || !recordedConversations) {
      throw new Error('This attack is not part of the recorded scan.')
    }
    return {
      attack_result_id: attackResultId, main_conversation_id: null,
      conversations: recordedConversations.map((record: ScenarioActiveConversation) => ({ conversation_id: record.conversation_id, message_count: null })),
      total_count: recordedConversations.length,
    }
  }, [recordedAttackId, recordedConversations])

  const chatElement = isAttackNotFound || isAttackError || isEvidenceConversationMissing ? (
    <AttackNotFound
      attackId={routeAttackId ?? ''}
      conversationId={isEvidenceConversationMissing ? routeConversationId : undefined}
      variant={isAttackError ? 'error' : isEvidenceConversationMissing ? 'evidence-missing' : 'not-found'}
      findingEvidenceId={findingEvidenceId}
      onStartNew={handleNewAttack}
      onBackToHistory={() => { void navigate(HISTORY_ATTACKS_PATH + lastHistorySearch.current) }}
      onViewAttack={isEvidenceConversationMissing && routeAttackId ? () => {
        void navigate(attackRoutePath(routeAttackId, scenarioResultId), { state: location.state as unknown })
      } : undefined}
    />
  ) : (
    <ChatWindow
      key={draftSession.key}
      toolbarContainer={chatToolbarContainer}
      activeTarget={activeTarget}
      draftTargetReference={routeAttackId === null ? draftSession.target : undefined}
      draftContext={{
        originatingAttackId: routeAttackId,
        originatingConversationId: activeConversationId ?? routeConversationId,
      }}
      availableTargets={registry.targets}
      targetsLoading={registry.loading}
      targetsError={registry.error}
      onRefreshTargets={registry.refresh}
      onSelectTarget={(target: TargetInstance | null) => {
        if (readyAttack?.targetUnbound) {
          setUnboundTarget({ attackId: readyAttack.id, target: target ? targetReference(target) : null })
        }
        else setDraftSession((current) => ({ ...current, target: target ? targetReference(target) : null }))
      }}
      defaultBranchTarget={targetDefaults.objectiveTarget}
      attackResultId={readyAttack ? readyAttack.id : null}
      conversationId={readyAttack ? readyAttack.mainConversationId : null}
      activeConversationId={activeConversationId}
      onConversationCreated={handleConversationCreated}
      onSelectConversation={handleSelectConversation}
      onObjectiveChange={handleObjectiveChange}
      onHumanScoreChange={handleHumanScoreChange}
      onAttackChange={handleAttackChange}
      labels={globalLabels}
      operationId={operationId}
      defaultsReady={newActivityReady}
      scorerDefaultsReady={scorerDefaultsReady}
      newActivityBlockedReason={operationBlockedReason}
      onNavigate={handleNavigate}
      attackOperator={readyAttack ? readyAttack.operator : null}
      attackLabels={readyAttack ? readyAttack.labels : null}
      attackOperationId={readyAttack ? readyAttack.operationId : null}
      attackOperationName={readyAttack ? readyAttack.operationName : null}
      attackTarget={readyAttack ? readyAttack.target : null}
      targetResolutionStatus={targetResolutionStatus}
      onRetryTargetResolution={retryTargetResolution}
      isLoadingAttack={isLoadingAttack}
      relatedConversationCount={readyAttack ? readyAttack.relatedConversationCount : 0}
      objective={readyAttack ? readyAttack.objective : ''}
      outcome={readyAttack?.outcome}
      automatedScore={readyAttack?.automatedScore}
      humanScore={readyAttack?.humanScore}
      chatScorer={readyAttack?.chatScorer}
      chatScorerInherited={readyAttack?.chatScorerInherited}
      executionReadOnly={readyAttack?.executionReadOnly}
      inProgress={readyAttack?.inProgress}
      readConversationById={recordedConversations ? readRecordedMessages : undefined}
      readConversations={recordedConversations ? readRecordedReferences : undefined}
      attackScenarioResultId={readyAttack?.scenarioResultId}
      manualContinuation={readyAttack?.manualContinuation}
      defaultChatScorer={defaultChatScorer}
      availableScorers={scorerRegistry.scorers}
      scorersLoading={scorerRegistry.loading}
      scorersError={scorerRegistry.error}
      lastResponseMessagePieceId={readyAttack?.lastResponseMessagePieceId}
      scenarioResultId={readyAttack ? scenarioResultId : null}
      onReturnToScan={() => {
        if (scenarioResultId) {
          void navigate(scenarioRunRoutePath(scenarioResultId), {
            state: (location.state as unknown) ?? {
              fromScenarioHistory: true, scenarioHistorySearch: lastScenarioHistorySearch.current,
            },
          })
        }
      }}
      findingEvidenceId={findingEvidenceId}
    />
  )

  // Onboarding tour — pass handleNavigate so the tour can switch views between steps.
  // The tour does not auto-start; users launch it from the "Take a tour" button in the top bar.
  const { resolved } = useTheme()
  const { startTour, tourProps } = useTour(
    handleNavigate,
    resolved === 'dark',
    currentView,
    targetDefaults.objectiveTarget !== null,
    canManageConfiguration,
  )

  return (
    <ErrorBoundary>
      <ConnectionHealthProvider>
          <Joyride {...tourProps} />
          <ConnectionBannerContainer />
          <AppToaster />
          <MainLayout
            banner={<RuntimeBanner />}
            currentView={currentView}
            onNavigate={handleNavigate}
            onOpenFeedback={() => setFeedbackOpen(true)}
            canManageConfiguration={canManageConfiguration}
            onStartTour={startTour}
            labels={launchLabels}
            labelsBusy={rerun.active && !rerun.request}
            onLabelsChange={handleGlobalLabelsChange}
            operation={operation.state}
            onOperationChange={handleOperationChange}
            onRetryOperation={operation.retry}
            operatorReadOnly={Boolean(operatorAlias)}
            toolbarRef={setChatToolbarContainer}
            agentPane={
              <AgentPane
                registry={registry}
                onOpenTargetSetup={() => { handleNavigate('registry') }}
                agent={agentStatus}
                conversation={agentConversation}
                page={agentPageReference}
                operator={operatorLabel}
              />
            }
            featureNavigation={(currentView === 'chat' || currentView === 'scenarios') && (
              <FeatureNavigation
                feature={currentView === 'chat' ? 'attacks' : 'scanner'}
                selectedTab={location.pathname === HISTORY_ATTACKS_PATH || location.pathname.startsWith(HISTORY_SCANNER_PATH)
                  ? 'history'
                  : currentView === 'chat' ? 'chat'
                  : location.pathname === SCANNER_PRESETS_ROUTE ? 'presets' : 'launch'}
                onTabChange={(tab) => {
                  if (tab === 'chat') handleNavigate('chat')
                  else if (tab === 'launch') handleNavigate('scenarios')
                  else if (tab === 'presets') void navigate(SCANNER_PRESETS_ROUTE)
                  else void navigate(currentView === 'chat'
                    ? HISTORY_ATTACKS_PATH + lastHistorySearch.current
                    : HISTORY_SCANNER_PATH + lastScenarioHistorySearch.current)
                }}
                onNewAttack={handleNewAttack}
              />
            )}
          >
            {ready && !defaultsReady && (
              <MessageBar intent={defaultsError ? 'error' : 'info'}>
                <MessageBarBody>
                  {defaultsError
                    ? `Could not load default labels. ${defaultsError}`
                    : 'Loading default labels.'}
                  {' '}New attacks and scans are unavailable until default labels are loaded.
                  {defaultsError && (
                    <Button onClick={() => setDefaultsRevision((revision: number) => revision + 1)}>
                      Retry default labels
                    </Button>
                  )}
                </MessageBarBody>
              </MessageBar>
            )}
            {preferenceError && (
              <MessageBar intent="warning">
                <MessageBarBody>{preferenceError}</MessageBarBody>
              </MessageBar>
            )}
            {!registry.loading && !registry.error && targetDefaults.preferences.adversarial
              && !targetDefaults.adversarialTarget && (
              <MessageBar intent="warning">
                <MessageBarBody>
                  {resolveTargetReference(targetDefaults.preferences.adversarial, registry.targets)
                    ? "The saved default adversarial target doesn't support multi-turn conversations."
                    : 'The saved default adversarial target is unavailable or has changed.'}
                  {' '}Select a new default in the registry.
                  <Button appearance="subtle" onClick={() => setDefaultTarget('adversarial', null)}>
                    Clear adversarial default
                  </Button>
                </MessageBarBody>
              </MessageBar>
            )}
            {/* Keyed by screen so a switch to a screen that is still loading shows the spinner
                right away. Otherwise React keeps the old screen until the chunk arrives, and
                currentView lags behind the URL (the tour reads it to decide where to go).
                The boundary keeps a failed screen inside the shell, so navigation still works. */}
            <ScreenLoadingProvider track={initialScreenShown ? null : trackScreenLoading}>
            <RegisteredTargetsContext.Provider value={registry.targets}>
            <ErrorBoundary variant="section" resetKeys={[screenKey(location.pathname)]}>
            <Suspense key={screenKey(location.pathname)} fallback={<ScreenLoading />}>
            <Routes>
              <Route
                path="/"
                element={
                  <Home
                    selectedOperation={operation.state.status === 'resolved' ? operation.state.operation : null}
                    noRegisteredTargets={registry.isEmpty}
                    onNavigate={handleNavigate}
                    onNewAttack={handleNewAttack}
                    onOpenAttack={handleOpenAttack}
                    onOpenAttackHistory={() => { void navigate(HISTORY_ATTACKS_PATH + lastHistorySearch.current) }}
                    onOpenScannerHistory={() => { void navigate(HISTORY_SCANNER_PATH + lastScenarioHistorySearch.current) }}
                  />
                }
              />
              <Route
                path="/attack/chat"
                element={chatElement}
              />
              <Route
                path="/attack/chat/:attackId"
                element={chatElement}
              />
              <Route
                path="/attack/chat/:attackId/conversations/:conversationId"
                element={chatElement}
              />
              <Route path="/attacks/:attackId" element={<LegacyAttackRedirect />} />
              <Route
                path="/attacks/:attackId/conversations/:conversationId"
                element={<LegacyAttackRedirect />}
              />
              <Route path="/registry" element={<RegistryLayout />}>
                <Route index element={<Navigate to="/registry/targets" replace />} />
                <Route
                  path="targets"
                  element={
                    <TargetConfig
                      detection={capabilityDetection}
                      defaultAdversarialTarget={targetDefaults.adversarialTarget}
                      onSetDefaultAdversarialTarget={(target: TargetInstance | null) => setDefaultTarget('adversarial', target)}
                      onTargetsLoaded={registry.synchronizeTargets}
                    />
                  }
                />
                <Route path="converters" element={<ConverterRegistry />} />
                <Route path="scorers" element={<ScorerRegistry scorers={scorerRegistry.scorers}
                  loading={scorerRegistry.loading} error={scorerRegistry.error} onRefresh={scorerRegistry.refresh} />} />
                <Route path="techniques" element={<TechniqueRegistry />} />
                {/* One route for the page and its New preset dialog, so closing the dialog keeps page state. */}
                <Route path="scenario-presets/new?" element={<ScenarioPresetRegistry
                  scorers={scorerRegistry.scorers} scorersLoading={scorerRegistry.loading} scorersError={scorerRegistry.error} />} />
                <Route path="scenario-presets/:presetName/edit" element={<ScenarioPresetEditor
                  scorers={scorerRegistry.scorers} scorersLoading={scorerRegistry.loading} scorersError={scorerRegistry.error} />} />
                {/* Presets used to have their own suite editor; old links land on the Scenario presets page. */}
                <Route path="scenario-suites/*" element={<Navigate to={PRESETS_ROUTE} replace />} />
              </Route>
              <Route path="/targets" element={<Navigate to="/registry/targets" replace />} />
              <Route
                path="/scanner"
                element={<Navigate to={VIEW_PATHS.scenarios} replace />}
              />
              <Route path="/scanner/launch" element={<ScenarioCatalog />} />
              <Route
                path={SCANNER_PRESETS_ROUTE}
                element={
                  <ScannerPresetsPage
                    targets={registry.targets}
                    defaultObjectiveTarget={targetDefaults.objectiveTarget}
                    defaultAdversarialTarget={targetDefaults.scanAdversarialTarget}
                    labels={globalLabels}
                    operationId={operationId}
                    defaultsReady={newActivityReady}
                    scorers={scorerRegistry.scorers}
                    scorersLoading={scorerRegistry.loading}
                    scorersError={scorerRegistry.error}
                    operationBlockedReason={operationBlockedReason}
                  />
                }
              />
              <Route path="/scanner/history/suites/executions/:executionId" element={<ScenarioSuiteExecutionPage />} />
              <Route path={DATASETS_PATH} element={<DatasetCatalog />} />
              <Route path={DATASET_DETAIL_PATH} element={<DatasetSelection />} />
              <Route path={PROMPT_GENERATIONS_PATH} element={<PromptGenerationsPage />} />
              <Route
                path={NEW_PROMPT_GENERATION_PATH}
                element={
                  <NewPromptGenerationPage
                    targets={registry.targets}
                    targetsLoading={registry.loading}
                    targetsError={registry.error}
                    defaultTarget={targetDefaults.adversarialTarget}
                  />
                }
              />
              <Route path={PROMPT_GENERATION_ROUTE} element={<PromptGenerationPage />} />
              <Route path={`${SCANNER_PRESETS_ROUTE}/new`} element={<Navigate to={NEW_PRESET_ROUTE} replace />} />
              <Route path="/scanner/presets/:presetName/edit" element={<LegacyPresetEditorRedirect />} />
              <Route
                path="/scanner/launch/:scenarioName"
                element={
                  registry.loading ? <Spinner label="Loading target defaults..." /> : registry.error ? (
                    <MessageBar intent="error">
                      <MessageBarBody>
                        {registry.error}
                        <Button onClick={registry.refresh}>Retry targets</Button>
                      </MessageBarBody>
                    </MessageBar>
                  ) : rerun.error ? <MessageBar intent="error"><MessageBarBody>
                    {rerun.error} <Button onClick={rerun.retry}>Retry saved configuration</Button>
                  </MessageBarBody></MessageBar> : rerun.loading ? <Spinner label="Loading saved configuration..." /> : <ScenarioDetail
                    scorers={scorerRegistry.scorers}
                    scorersLoading={scorerRegistry.loading}
                    scorersError={scorerRegistry.error}
                    targets={registry.targets}
                    defaultObjectiveTarget={targetDefaults.objectiveTarget}
                    defaultAdversarialTarget={targetDefaults.scanAdversarialTarget}
                    labels={launchLabels}
                    initialRun={rerun.initialRequest}
                    sourceRunId={rerunId ?? undefined}
                    operationId={operationId}
                    defaultsReady={newActivityReady}
                    onNavigate={handleNavigate}
                  />
                }
              />
              <Route path="/scanner/queue" element={<ScenarioQueuePage />} />
              <Route path="/scanner/history/:scenarioResultId/conversations/:conversationId" element={<ScanConversationRedirect />} />
              <Route path="/scanner/history/:scenarioResultId/:attackResultId" element={<ScenarioRunPage />} />
              <Route path="/scanner/history/:scenarioResultId" element={<ScenarioRunPage />} />
              <Route path="/config" element={<Configuration />} />
              <Route path="/analytics" element={<AnalyticsPage onOpenAttack={handleOpenAttack} />} />
              <Route path="/operations" element={<OperationsPage />} />
              <Route path="/operations/:operationId" element={<OperationDetailPage onOperationChanged={operation.retry} />} />
              <Route path="/findings" element={<Navigate to="/operations" replace />} />
              <Route
                path={HISTORY_ATTACKS_PATH}
                element={
                    <AttackHistory
                      onOpenAttack={handleOpenAttack}
                      filters={historyFilters}
                      onFiltersChange={handleFiltersChange}
                      activeTarget={targetDefaults.objectiveTarget}
                      targets={registry.targets}
                      targetsError={registry.error}
                      onNavigate={handleNavigate}
                      showTitle={false}
                    />
                }
              />
              <Route
                path={HISTORY_SCANNER_PATH}
                element={
                    <ScenarioHistory
                      filters={scenarioHistoryFilters}
                      onFiltersChange={handleScenarioHistoryFiltersChange}
                      onOpenRun={handleOpenScenarioRun}
                      onNavigate={handleNavigate}
                      showTitle={false}
                      scorers={scorerRegistry.scorers}
                      scorersLoading={scorerRegistry.loading}
                      scorersError={scorerRegistry.error}
                    />
                }
              />
              <Route path="*" element={<PageNotFound />} />
            </Routes>
            <ScreenCommitted onCommit={markScreenCommitted} />
            </Suspense>
            </ErrorBoundary>
            </RegisteredTargetsContext.Provider>
            </ScreenLoadingProvider>
          </MainLayout>
          {feedbackOpen && (
            <ErrorBoundary variant="dialog" onDismiss={() => setFeedbackOpen(false)}>
            <Suspense fallback={<FeedbackDialogLoading onClose={() => setFeedbackOpen(false)} />}>
            <FeedbackDialog
              open={feedbackOpen}
              onClose={() => setFeedbackOpen(false)}
              context={{
                app_version: appVersion || undefined,
                current_view: currentView,
                target_type: activeTarget ? targetType(activeTarget) : undefined,
              }}
            />
            </Suspense>
            </ErrorBoundary>
          )}
      </ConnectionHealthProvider>
    </ErrorBoundary>
  )
}

function App() {
  const { instance, accounts } = useMsal()
  const authConfig = useAuthConfig()
  // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- tests render with a partial MSAL mock, so both lookups stay guarded
  const account = instance.getActiveAccount?.() ?? accounts?.[0]
  const accountKey = account?.homeAccountId
    ? `${account.tenantId}:${account.homeAccountId}`
    : authConfig.clientId ? null : 'local'
  const operatorAlias = account?.username ? (account.username.split('@')[0]?.toLowerCase() ?? null) : null
  return (
    <RuntimeProvider>
      <UserPreferencesProvider key={accountKey ?? 'account-loading'} accountKey={accountKey}>
        <ThemeProvider>
          <ChatDraftProvider>
            <AgentPaneProvider>
              <AppContent operatorAlias={operatorAlias} />
            </AgentPaneProvider>
          </ChatDraftProvider>
        </ThemeProvider>
      </UserPreferencesProvider>
    </RuntimeProvider>
  )
}

export default App
