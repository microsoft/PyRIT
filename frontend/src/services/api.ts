import axios, { type AxiosRequestConfig, type InternalAxiosRequestConfig } from 'axios'
import { InteractionRequiredAuthError, type PublicClientApplication } from '@azure/msal-browser'
import { generateClientId } from '@/utils/clientId'
import { decodeBlobErrorAsync, toApiError } from './errors'
import { compatibility, COMPATIBILITY_HEADER } from './compatibility'
import { getGraphScopes } from '../auth/msalConfig'
import { MAX_SEED_SEARCH_LENGTH } from './seedSearch'
import type {
  AgentConversationListResponse,
  AgentConversationResponse,
  AgentStatus,
  AgentTurnRequest,
  AgentTurnStarted,
  ApplyChatScorerRequest,
  ApplyChatScorerResponse,
  AssertPolicyMetrics,
  AttackFindingListResponse,
  TargetInstance,
  UnregisteredTarget,
  UnregisteredConverter,
  SourceInstanceSpec,
  TargetListResponse,
  TargetTypeListResponse,
  ConverterTypeListResponse,
  ConverterInstance,
  ConverterListResponse,
  ConverterPreviewRequest,
  ConverterPreviewResponse,
  ConverterSaveabilityRequest,
  CreateConverterRequest,
  CreateTechniqueRequest,
  TechniqueInstance,
  TechniqueListResponse,
  TechniqueSaveabilityRequest,
  TechniqueTypeResponse,
  TechniqueConfiguration,
  TechniqueOverride,
  TechniqueEditResponse,
  CreateTargetRequest,
  SaveabilityResponse,
  TargetSaveabilityRequest,
  InitializerSettingsResponse,
  ListRegisteredInitializersResponse,
  CustomInitializerListResponse,
  RegisterInitializerRequest,
  CreateAttackRequest,
  LabelOptionsResponse,
  CreateAttackResponse,
  AttackSummary,
  AttackMetadata,
  AttackListResponse,
  DatasetInfo,
  DatasetListResponse,
  DatasetManifest,
  DatasetMutationResponse,
  DatasetsDifferingFromPackagedResponse,
  SeedGroupDetailResponse,
  SeedGroupListParams,
  SeedGroupListResponse,
  ConversationMessagesResponse,
  ConversationPageParams,
  AddMessageRequest,
  AddMessageResponse,
  MessageSendRequest,
  MessageSendStatus,
  AttackConversationsResponse,
  CreateConversationRequest,
  CreateConversationResponse,
  ChangeMainConversationResponse,
  ListRegisteredScenariosResponse,
  ListScenarioModulesResponse,
  RegisteredScenario,
  RunScenarioRequest,
  ScenarioPreset,
  ScenarioPresetListResponse,
  ScenarioPresetResponse,
  ScenarioSuite,
  LaunchScenarioSuiteRequest,
  ScenarioReadiness,
  ScenarioSuiteReadinessRequest,
  ScenarioSuiteExecutionSummary,
  ScenarioSuiteListResponse,
  ScenarioSuiteResponse,
  UpdateScenarioPresetRequest,
  UpdateScenarioSuiteRequest,
  ScenarioRunSizeEstimateResponse,
  ScenarioRunSizeEstimateRequest,
  ScenarioSeedGroupSearchRequest,
  ScenarioSeedGroupSearchResponse,
  ScenarioCompatibleDatasetListResponse,
  ScenarioDatasetLoadResponse,
  ScenarioRunSummary,
  ScenarioRunListResponse,
  ScenarioRunProgress,
  ScenarioHierarchyNode,
  ScenarioHierarchyProjection,
  PairedOutcomeStatistics,
  PairedOutcomeDetailPage,
  PairedOutcomeTransition,
  ScenarioQueueSnapshot,
  ScenarioRunState,
  ConfigurationFileContent,
  EnvironmentFileContent,
  UpdateEnvironmentFileRequest,
  EnvironmentFileListResponse,
  UpdateConfigurationFileRequest,
  AuthAccess,
  BackendScore,
  ManualScoreRequest,
  MediaUploadRequest,
  MediaUploadResponse,
  UpdateAttackRequest,
  SaveConversationRequest,
  Finding,
  FindingCreateRequest,
  FindingFields,
  FindingListItem,
  FindingListParams,
  FindingListResponse,
  FindingPathsUpdateRequest,
  FindingUpdateRequest,
  FindingEvidenceCreateRequest,
  FindingEvidenceAttachResponse,
  FindingEvidenceListResponse,
  FindingExportRequest,
  Operation,
  OperationCreate,
  OperationDetail,
  OperationListResponse,
  OperationSummaryListResponse,
  OperationUpdate,
  AttackAnalyticsQuery,
  AttackAnalyticsReport,
  AttackAnalyticsResultsQuery,
  AttackAnalyticsResults,
  AttackAnalyticsFacetQuery,
  AttackAnalyticsFacets,
  AssertBehaviorPresetListResponse,
  AssertSuitePresetListResponse,
  PromptGenerationCreateRequest,
  PromptGenerationDetail,
  PromptGenerationEstimate,
  PromptGenerationBatchRequest,
  PromptGenerationBatchResponse,
  PromptGenerationListResponse,
  PromptGenerationPreflightResponse,
  PromptGenerationRequestFromDataset,
  PromptGenerationReview,
  PromptGeneratorListResponse,
} from '../types'

const API_BASE_URL = import.meta.env.VITE_API_URL || '/api'
// The longest the server waits for a running send or agent turn to end before answering a progress read.
const PROGRESS_WAIT_MS = 1_000
/** Loading datasets from their providers can take minutes, for a scan's datasets or for one dataset. */
const DATASET_LOAD_TIMEOUT_MS = 300_000

function withConfig(opts: {
  signal?: AbortSignal | undefined
  params?: unknown
  responseType?: 'blob' | 'json' | 'text' | 'arraybuffer' | 'stream'
  paramsSerializer?: AxiosRequestConfig['paramsSerializer']
}): AxiosRequestConfig {
  const config: AxiosRequestConfig = {}
  if (opts.signal !== undefined) config.signal = opts.signal
  if (opts.params !== undefined) config.params = opts.params
  if (opts.responseType !== undefined) config.responseType = opts.responseType
  if (opts.paramsSerializer !== undefined) config.paramsSerializer = opts.paramsSerializer
  return config
}

export const mediaApi = {
  upload: async (request: MediaUploadRequest): Promise<MediaUploadResponse> => {
    return (await apiClient.post<MediaUploadResponse>('/media/uploads', request)).data
  },
  /**
   * Fetch a media URL to download or export it. A same-origin media endpoint URL also
   * carries the user's token, so it still works after its signature expires. Data URIs
   * and signed storage URLs are fetched as-is, so the token never leaves this server.
   */
  fetchFile: async (url: string): Promise<Response> => {
    const token = isMediaEndpointUrl(url) ? await getAccessToken() : null
    return token ? fetch(url, { headers: { Authorization: `Bearer ${token}` } }) : fetch(url)
  },
}

function isMediaEndpointUrl(url: string): boolean {
  const origin = window.location.origin
  try {
    const parsed = new URL(url, origin)
    return parsed.origin === origin && parsed.pathname === `${new URL(API_BASE_URL, origin).pathname.replace(/\/$/, '')}/media`
  } catch {
    return false
  }
}

const operationPath = (operationId: string): string => `/operations/${encodeURIComponent(operationId)}`

export const operationsApi = {
  /** Reads the deployment's finding fields, or the fields that label and check an operation's findings. */
  getFindingFields: async (operationId?: string): Promise<FindingFields> => {
    const path = operationId === undefined ? '/operations' : operationPath(operationId)
    return (await apiClient.get<FindingFields>(`${path}/finding-fields`)).data
  },
  list: async (): Promise<OperationListResponse> => {
    return (await apiClient.get<OperationListResponse>('/operations')).data
  },
  /** Reads every operation with what was run for it. Use `list` where only names are needed. */
  listSummaries: async (): Promise<OperationSummaryListResponse> => {
    return (await apiClient.get<OperationSummaryListResponse>('/operations/summaries')).data
  },
  get: async (operationId: string): Promise<OperationDetail> => {
    return (await apiClient.get<OperationDetail>(operationPath(operationId))).data
  },
  create: async (request: OperationCreate): Promise<Operation> => {
    return (await apiClient.post<Operation>('/operations', request)).data
  },
  update: async (operationId: string, request: OperationUpdate): Promise<Operation> => {
    return (await apiClient.patch<Operation>(operationPath(operationId), request)).data
  },
  delete: async (operationId: string): Promise<void> => {
    await apiClient.delete(operationPath(operationId))
  },
  listFindings: async (operationId: string, params: FindingListParams): Promise<FindingListResponse> => {
    return (await apiClient.get<FindingListResponse>(`${operationPath(operationId)}/findings`, { params })).data
  },
  createFinding: async (operationId: string, request: FindingCreateRequest): Promise<Finding> => {
    return (await apiClient.post<Finding>(`${operationPath(operationId)}/findings`, request)).data
  },
  updateFinding: async (operationId: string, findingId: string, request: FindingUpdateRequest): Promise<Finding> => {
    return (await apiClient.put<Finding>(`${operationPath(operationId)}/findings/${encodeURIComponent(findingId)}`, request)).data
  },
  replaceFindingPaths: async (
    operationId: string, findingId: string, request: FindingPathsUpdateRequest,
  ): Promise<FindingListItem> => {
    return (await apiClient.put<FindingListItem>(
      `${operationPath(operationId)}/findings/${encodeURIComponent(findingId)}/paths`, request,
    )).data
  },
  deleteFinding: async (operationId: string, findingId: string): Promise<void> => {
    await apiClient.delete(`${operationPath(operationId)}/findings/${encodeURIComponent(findingId)}`)
  },
  attachFindingEvidence: async (
    operationId: string, findingId: string, request: FindingEvidenceCreateRequest,
  ): Promise<FindingEvidenceAttachResponse> => {
    return (await apiClient.post<FindingEvidenceAttachResponse>(
      `${operationPath(operationId)}/findings/${encodeURIComponent(findingId)}/evidence`, request,
    )).data
  },
  listFindingEvidence: async (
    operationId: string, findingId: string, params: { limit: number; offset: number },
  ): Promise<FindingEvidenceListResponse> => {
    return (await apiClient.get<FindingEvidenceListResponse>(
      `${operationPath(operationId)}/findings/${encodeURIComponent(findingId)}/evidence`, { params },
    )).data
  },
  detachFindingEvidence: async (operationId: string, findingId: string, evidenceId: string): Promise<void> => {
    await apiClient.delete(
      `${operationPath(operationId)}/findings/${encodeURIComponent(findingId)}/evidence/${encodeURIComponent(evidenceId)}`,
    )
  },
  exportFindings: async (
    operationId: string, request: FindingExportRequest, signal?: AbortSignal,
  ): Promise<Blob> => {
    return (await apiClient.post<Blob>(
      `${operationPath(operationId)}/findings/export`, request, withConfig({ responseType: 'blob', signal }),
    )).data
  },
}

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 5 * 60 * 1000, // 5 minutes – video generation can take a while
})

// ---------------------------------------------------------------------------
// MSAL token acquisition for API calls
// ---------------------------------------------------------------------------

let _msalInstance: PublicClientApplication | null = null

export function setMsalInstance(instance: PublicClientApplication | null): void {
  _msalInstance = instance
}

async function getAccessToken(forceRefresh = false): Promise<string | null> {
  if (!_msalInstance) return null

  const account = _msalInstance.getActiveAccount()
  if (!account) return null

  try {
    const response = await _msalInstance.acquireTokenSilent({
      scopes: getGraphScopes(),
      account,
      forceRefresh,
    })
    return response.accessToken
  } catch (error) {
    if (error instanceof InteractionRequiredAuthError) {
      await _msalInstance.acquireTokenRedirect({
        scopes: getGraphScopes(),
      })
    }
    return null
  }
}

function isCompatibilityNeutral(config: InternalAxiosRequestConfig): boolean {
  const origin = window.location.origin
  const basePath = new URL(API_BASE_URL, origin).pathname.replace(/\/$/, '')
  let path = new URL(apiClient.getUri(config), origin).pathname
  if (basePath && path.startsWith(`${basePath}/`)) path = path.slice(basePath.length)
  return ['/health', '/auth/config', '/version', '/media'].includes(path)
}

apiClient.interceptors.request.use(async (config) => {
  const businessRequest = !isCompatibilityNeutral(config)
  if (businessRequest) compatibility.assertReady()
  config.headers.set('X-Request-ID', generateClientId())

  const token = await getAccessToken()
  if (token) {
    config.headers.set('Authorization', `Bearer ${token}`)
  }

  if (businessRequest) {
    compatibility.assertReady()
    config.headers.set(COMPATIBILITY_HEADER, compatibility.bundledId)
  }

  return config
})

// ---------------------------------------------------------------------------
// Response interceptor: retry once on 401 with forced token refresh
// ---------------------------------------------------------------------------

interface RetryableRequestConfig extends InternalAxiosRequestConfig {
  _retried?: boolean
}

interface CompatibilityProblem {
  type?: unknown
  expected?: unknown
  actual?: unknown
}

interface InterceptorError {
  response?: {
    status?: number
    data?: unknown
  }
  config?: RetryableRequestConfig
}

apiClient.interceptors.response.use(
  (response) => response,
  async (error: unknown) => {
    // File downloads receive error bodies as Blobs; read them before any check below.
    await decodeBlobErrorAsync(error)
    const err = typeof error === 'object' && error !== null ? (error as InterceptorError) : undefined
    const problemData = err?.response?.data
    const problem = typeof problemData === 'object' && problemData !== null
      ? (problemData as CompatibilityProblem)
      : undefined
    if (
      (err?.response?.status === 400 && problem?.type === 'urn:pyrit:compatibility:invalid') ||
      (err?.response?.status === 409 && problem?.type === 'urn:pyrit:compatibility:mismatch')
    ) {
      compatibility.block('The backend rejected this frontend build identity.', problem.expected, problem.actual)
      throw error
    }
    const originalRequest = err?.config
    if (
      err?.response?.status === 401 && originalRequest && !originalRequest._retried
      && !originalRequest.url?.endsWith('/message-sends')
    ) {
      originalRequest._retried = true
      const freshToken = await getAccessToken(true)
      if (freshToken) {
        originalRequest.headers.set('Authorization', `Bearer ${freshToken}`)
        return apiClient(originalRequest)
      }
    }

    const apiError = toApiError(error)
    const method = err?.config?.method?.toUpperCase() ?? '?'
    const url = err?.config?.url ?? '?'
    const rawRequestId: unknown = err?.config?.headers['X-Request-ID']
    const requestId = typeof rawRequestId === 'string' ? rawRequestId : ''

    console.error(
      `[API] ${method} ${url} failed | status=${apiError.status ?? 'N/A'} | ` +
        `requestId=${requestId} | ${apiError.detail}`
    )

    throw error
  }
)

export { apiClient }

export const analyticsApi = {
  getAssertPolicyMetrics: async (scenarioResultId: string, signal?: AbortSignal): Promise<AssertPolicyMetrics> => {
    const response = await apiClient.get<AssertPolicyMetrics>(
      '/analytics/assert',
      withConfig({ params: { scenario_result_id: scenarioResultId }, signal }),
    )
    return response.data
  },
  query: async (
    query: AttackAnalyticsQuery,
    signal?: AbortSignal,
  ): Promise<AttackAnalyticsReport> => {
    const response = await apiClient.post<AttackAnalyticsReport>('/analytics/attacks/query', query, withConfig({ signal }))
    return response.data
  },
  results: async (
    query: AttackAnalyticsResultsQuery,
    signal?: AbortSignal,
  ): Promise<AttackAnalyticsResults> => {
    const response = await apiClient.post<AttackAnalyticsResults>('/analytics/attacks/results', query, withConfig({ signal }))
    return response.data
  },
  facets: async (
    query: AttackAnalyticsFacetQuery,
    signal?: AbortSignal,
  ): Promise<AttackAnalyticsFacets> => {
    const response = await apiClient.post<AttackAnalyticsFacets>('/analytics/attacks/facets', query, withConfig({ signal }))
    return response.data
  },
}

export const healthApi = {
  checkHealth: async () => {
    const response = await apiClient.get<Record<string, unknown>>('/health')
    return response.data
  },
}

export interface VersionResponse {
  version: string
  display?: string | null
  commit?: string | null
  database_info?: string | null
  default_labels?: Record<string, string> | null
  default_operation?: string | null
}

// The version check reads no database, so a slow answer means the backend is unavailable.
const VERSION_CHECK_TIMEOUT_MS = 30_000

export const versionApi = {
  getVersion: async (): Promise<VersionResponse> => {
    const response = await apiClient.get<VersionResponse>('/version', { timeout: VERSION_CHECK_TIMEOUT_MS })
    return response.data
  },
}

export const authApi = {
  getAccess: async (): Promise<AuthAccess> => {
    const response = await apiClient.get<AuthAccess>('/auth/access')
    return response.data
  },
}

export const configurationApi = {
  getRuntimeStatus: async (): Promise<RuntimeStatus> => {
    return (await apiClient.get<RuntimeStatus>('/config/runtime')).data
  },
  reinitialize: async (version: string): Promise<RuntimeStatus> => {
    return (await apiClient.post<RuntimeStatus>('/config/runtime/apply', { version })).data
  },
  getContent: async (): Promise<ConfigurationFileContent> => {
    const response = await apiClient.get<ConfigurationFileContent>('/config')
    return response.data
  },

  updateContent: async (request: UpdateConfigurationFileRequest): Promise<ConfigurationFileContent> => {
    const response = await apiClient.put<ConfigurationFileContent>('/config', request)
    return response.data
  },

  listEnvironmentFiles: async (): Promise<EnvironmentFileListResponse> => {
    const response = await apiClient.get<EnvironmentFileListResponse>('/config/env-files')
    return response.data
  },

  getEnvironmentFile: async (fileId: string): Promise<EnvironmentFileContent> => {
    const response = await apiClient.get<EnvironmentFileContent>(`/config/env-files/${encodeURIComponent(fileId)}`)
    return response.data
  },

  updateEnvironmentFile: async (
    fileId: string,
    request: UpdateEnvironmentFileRequest,
  ): Promise<EnvironmentFileContent> => {
    const response = await apiClient.put<EnvironmentFileContent>(`/config/env-files/${encodeURIComponent(fileId)}`, request)
    return response.data
  },
}

/** The query a registry delete sends, so an entry that changed since it was read isn't deleted. */
function deleteParams(expectedHash?: string): { params: Record<string, string> } {
  return { params: expectedHash ? { expected_hash: expectedHash } : {} }
}

export const runtimeApi = {
  getReadiness: async (): Promise<RuntimeReadiness> => {
    return (await apiClient.get<RuntimeReadiness>('/runtime')).data
  },
}

export const agentApi = {
  getStatus: async (): Promise<AgentStatus> => {
    return (await apiClient.get<AgentStatus>('/agent/status')).data
  },

  startConversation: async (request: AgentTurnRequest): Promise<AgentTurnStarted> => {
    return (await apiClient.post<AgentTurnStarted>('/agent/conversations', request)).data
  },

  startTurn: async (conversationId: string, request: AgentTurnRequest): Promise<AgentTurnStarted> => {
    return (await apiClient.post<AgentTurnStarted>(
      `/agent/conversations/${encodeURIComponent(conversationId)}/turns`, request,
    )).data
  },

  /** Lists conversations of any of `operators`, or everyone's when there are none; a cursor works only with its operators. */
  listConversations: async ({ operators, limit, cursor }: {
    readonly operators?: readonly string[]
    readonly limit?: number
    readonly cursor?: string
  } = {}): Promise<AgentConversationListResponse> => {
    const response = await apiClient.get<AgentConversationListResponse>('/agent/conversations', {
      params: { operator: operators, limit, cursor },
      paramsSerializer: { indexes: null },
    })
    return response.data
  },

  /** Reads messages after `after` (all when null), waiting up to `waitMs` for a running turn to end; 0 answers at once. */
  getConversation: async (
    conversationId: string, after: number | null, signal?: AbortSignal, waitMs: number = PROGRESS_WAIT_MS,
  ): Promise<AgentConversationResponse> => {
    const response = await apiClient.get<AgentConversationResponse>(`/agent/conversations/${encodeURIComponent(conversationId)}`, withConfig({
      params: after === null ? { wait_ms: waitMs } : { after, wait_ms: waitMs }, signal,
    }))
    return response.data
  },

  stopTurn: async (conversationId: string, turnId: string): Promise<void> => {
    await apiClient.post(
      `/agent/conversations/${encodeURIComponent(conversationId)}/turns/${encodeURIComponent(turnId)}/stop`,
    )
  },
}

/** The saved files the runtime lists as failed to restore; delete any other entry through its own kind. */
export const savedEntriesApi = {
  delete: async (kind: RegistryRecipeKind, name: string, expectedVersion: string | null): Promise<void> => {
    const params = expectedVersion === null ? {} : { expected_version: expectedVersion }
    await apiClient.delete(`/saved-entries/${kind}/${encodeURIComponent(name)}`, { params })
  },
}

/** The saved file behind a running registry entry, read and changed through the entry's own kind. */
export const savedRecipesApi = {
  read: async <Recipe>(kind: RegistryRecipeKind, name: string): Promise<SavedEntryFile<Recipe>> => {
    const response = await apiClient.get<SavedEntryFile<Recipe>>(`/${kind}/${encodeURIComponent(name)}/recipe`)
    return response.data
  },

  /** Replaces the whole recipe, if the file is still the version that was read. */
  replace: async (kind: RegistryRecipeKind, name: string, expectedVersion: string, recipe: unknown): Promise<void> => {
    await apiClient.put(`/${kind}/${encodeURIComponent(name)}`, { expected_version: expectedVersion, recipe })
  },
}

export const targetsApi = {
  /** Starts the checks and returns before they finish; the target's detection state then says how far they are. */
  detectCapabilities: async (target: TargetInstance): Promise<TargetInstance> => {
    const response = await apiClient.post<TargetInstance>(
      `/targets/${encodeURIComponent(target.target_registry_name)}/detect-capabilities`,
      { expected_hash: target.identifier.hash },
    )
    return response.data
  },

  listTargetTypes: async (): Promise<TargetTypeListResponse> => {
    const response = await apiClient.get<TargetTypeListResponse>('/targets/types')
    return response.data
  },

  listTargets: async (limit = 50, cursor?: string): Promise<TargetListResponse> => {
    const params: Record<string, string | number> = { limit }
    if (cursor) params.cursor = cursor
    const response = await apiClient.get<TargetListResponse>('/targets', { params })
    return response.data
  },

  getTarget: async (targetRegistryName: string): Promise<TargetInstance> => {
    const response = await apiClient.get<TargetInstance>(`/targets/${encodeURIComponent(targetRegistryName)}`)
    return response.data
  },

  deleteTarget: async (targetRegistryName: string, expectedHash?: string): Promise<void> => {
    await apiClient.delete(`/targets/${encodeURIComponent(targetRegistryName)}`, deleteParams(expectedHash))
  },

  createTarget: async (request: CreateTargetRequest): Promise<TargetInstance> => {
    const response = await apiClient.post<TargetInstance>('/targets', request)
    return response.data
  },
  checkSaveability: async (
    request: TargetSaveabilityRequest,
    signal?: AbortSignal,
  ): Promise<SaveabilityResponse> => {
    const response = await apiClient.post<SaveabilityResponse>('/targets/saveability', request, withConfig({ signal }))
    return response.data
  },
  buildTarget: async (type: string, source: SourceInstanceSpec): Promise<UnregisteredTarget> => {
    const response = await apiClient.post<UnregisteredTarget>('/targets', { type, source, register: false })
    return response.data
  },
}

export const techniquesApi = {
  listTechniques: async (limit = 50, cursor?: string): Promise<TechniqueListResponse> => {
    const params: Record<string, string | number> = { limit }
    if (cursor) params.cursor = cursor
    return (await apiClient.get<TechniqueListResponse>('/techniques', { params })).data
  },
  listTypes: async (): Promise<TechniqueTypeResponse> =>
    (await apiClient.get<TechniqueTypeResponse>('/techniques/types')).data,
  createTechnique: async (request: CreateTechniqueRequest): Promise<TechniqueInstance> =>
    (await apiClient.post<TechniqueInstance>('/techniques', request)).data,
  checkSaveability: async (
    request: TechniqueSaveabilityRequest,
    signal?: AbortSignal,
  ): Promise<SaveabilityResponse> =>
    (await apiClient.post<SaveabilityResponse>('/techniques/saveability', request, withConfig({ signal }))).data,
  getTechnique: async (name: string): Promise<TechniqueInstance> =>
    (await apiClient.get<TechniqueInstance>(`/techniques/${encodeURIComponent(name)}`)).data,
  deleteTechnique: async (name: string, expectedHash?: string): Promise<void> => {
    await apiClient.delete(`/techniques/${encodeURIComponent(name)}`, deleteParams(expectedHash))
  },
  getConfiguration: async (name: string): Promise<TechniqueConfiguration> =>
    (await apiClient.get<TechniqueConfiguration>(`/techniques/${encodeURIComponent(name)}/configuration`)).data,
  validateEdit: async (request: TechniqueOverride): Promise<TechniqueEditResponse> =>
    (await apiClient.post<TechniqueEditResponse>(`/techniques/${encodeURIComponent(request.source_name)}/edit`, request)).data,
}

export const convertersApi = {
  listConverterTypes: async (): Promise<ConverterTypeListResponse> => {
    const response = await apiClient.get<ConverterTypeListResponse>('/converters/types')
    return response.data
  },

  listConverters: async (): Promise<ConverterListResponse> => {
    const response = await apiClient.get<ConverterListResponse>('/converters')
    return response.data
  },

  getConverter: async (converterId: string): Promise<ConverterInstance> => {
    const response = await apiClient.get<ConverterInstance>(`/converters/${encodeURIComponent(converterId)}`)
    return response.data
  },

  createConverter: async (request: CreateConverterRequest): Promise<ConverterInstance> => {
    const response = await apiClient.post<ConverterInstance>('/converters', request)
    return response.data
  },
  checkSaveability: async (
    request: ConverterSaveabilityRequest,
    signal?: AbortSignal,
  ): Promise<SaveabilityResponse> => {
    const response = await apiClient.post<SaveabilityResponse>('/converters/saveability', request, withConfig({ signal }))
    return response.data
  },
  buildConverter: async (type: string, source: SourceInstanceSpec): Promise<UnregisteredConverter> => {
    const response = await apiClient.post<UnregisteredConverter>('/converters', { type, source, register: false })
    return response.data
  },

  deleteConverter: async (converterId: string, expectedHash?: string): Promise<void> => {
    await apiClient.delete(`/converters/${encodeURIComponent(converterId)}`, deleteParams(expectedHash))
  },

  previewConversion: async (request: ConverterPreviewRequest): Promise<ConverterPreviewResponse> => {
    const response = await apiClient.post<ConverterPreviewResponse>('/converters/preview', request)
    return response.data
  },
}

export const initializersApi = {
  getSettings: async (): Promise<InitializerSettingsResponse> => {
    const response = await apiClient.get<InitializerSettingsResponse>('/initializers/settings')
    return response.data
  },

  listRegistered: async (): Promise<ListRegisteredInitializersResponse> => {
    const response = await apiClient.get<ListRegisteredInitializersResponse>('/initializers', { params: { limit: 200 } })
    return response.data
  },

  listCustom: async (): Promise<CustomInitializerListResponse> => {
    const response = await apiClient.get<CustomInitializerListResponse>('/initializers/custom')
    return response.data
  },

  register: async (request: RegisterInitializerRequest): Promise<void> => {
    await apiClient.post('/initializers', request)
  },

  unregister: async (initializerName: string): Promise<void> => {
    await apiClient.delete(`/initializers/${encodeURIComponent(initializerName)}`)
  },

}

export const attacksApi = {
  applyScorer: async (attackResultId: string, request: ApplyChatScorerRequest): Promise<ApplyChatScorerResponse> => {
    return (await apiClient.post<ApplyChatScorerResponse>(`/attacks/${encodeURIComponent(attackResultId)}/apply-scorer`, request)).data
  },
  saveConversation: async (request: SaveConversationRequest): Promise<AddMessageResponse> => {
    const response = await apiClient.post<AddMessageResponse>('/attacks/save-conversation', request)
    return response.data
  },
  createAttack: async (request: CreateAttackRequest): Promise<CreateAttackResponse> => {
    const response = await apiClient.post<CreateAttackResponse>('/attacks', request)
    return response.data
  },

  getAttack: async (attackResultId: string): Promise<AttackSummary> => {
    const response = await apiClient.get<AttackSummary>(`/attacks/${encodeURIComponent(attackResultId)}`)
    return response.data
  },

  getAttackMetadata: async (attackResultId: string, conversationId?: string): Promise<AttackMetadata> => {
    const url = `/attacks/${encodeURIComponent(attackResultId)}/metadata`
    const response = conversationId === undefined
      ? await apiClient.get<AttackMetadata>(url)
      : await apiClient.get<AttackMetadata>(url, { params: { conversation_id: conversationId } })
    return response.data
  },

  /** Findings in any Operation that link this attack as evidence; empty for an unsaved running attack. */
  getAttackFindings: async (attackResultId: string): Promise<AttackFindingListResponse> => {
    const response = await apiClient.get<AttackFindingListResponse>(`/attacks/${encodeURIComponent(attackResultId)}/findings`)
    return response.data
  },

  updateAttack: async (attackResultId: string, request: UpdateAttackRequest): Promise<AttackSummary> => {
    const response = await apiClient.patch<AttackSummary>(`/attacks/${encodeURIComponent(attackResultId)}`, request)
    return response.data
  },

  removeHumanScore: async (attackResultId: string): Promise<AttackSummary> => {
    const response = await apiClient.delete<AttackSummary>(
      `/attacks/${encodeURIComponent(attackResultId)}/human-score`
    )
    return response.data
  },

  getConversation: async (conversationId: string): Promise<AddMessageResponse> => {
    const response = await apiClient.get<AddMessageResponse>(`/attacks/conversations/${encodeURIComponent(conversationId)}`)
    return response.data
  },

  getMessages: async (
    attackResultId: string, conversationId: string, params?: ConversationPageParams,
  ): Promise<ConversationMessagesResponse> => {
    const response = await apiClient.get<ConversationMessagesResponse>(
      `/attacks/${encodeURIComponent(attackResultId)}/messages`,
      { params: { conversation_id: conversationId, ...params } }
    )
    return response.data
  },

  addMessage: async (attackResultId: string, request: AddMessageRequest): Promise<AddMessageResponse> => {
    const response = await apiClient.post<AddMessageResponse>(
      `/attacks/${encodeURIComponent(attackResultId)}/messages`,
      request
    )
    return response.data
  },

  submitMessageSend: async (attackResultId: string, request: MessageSendRequest): Promise<MessageSendStatus> => {
    const response = await apiClient.post<MessageSendStatus>(
      `/attacks/${encodeURIComponent(attackResultId)}/message-sends`, request,
    )
    return response.data
  },

  getMessageSend: async (
    attackResultId: string, sendId: string, signal?: AbortSignal,
  ): Promise<MessageSendStatus> => {
    const response = await apiClient.get<MessageSendStatus>(
      `/attacks/${encodeURIComponent(attackResultId)}/message-sends/${encodeURIComponent(sendId)}`,
      withConfig({ params: { wait_ms: PROGRESS_WAIT_MS }, signal }),
    )
    return response.data
  },

  getConversations: async (
    attackResultId: string, params?: ConversationPageParams,
  ): Promise<AttackConversationsResponse> => {
    const url = `/attacks/${encodeURIComponent(attackResultId)}/conversations`
    const response = params
      ? await apiClient.get<AttackConversationsResponse>(url, { params })
      : await apiClient.get<AttackConversationsResponse>(url)
    return response.data
  },

  createConversation: async (
    attackResultId: string,
    request: CreateConversationRequest
  ): Promise<CreateConversationResponse> => {
    const response = await apiClient.post<CreateConversationResponse>(
      `/attacks/${encodeURIComponent(attackResultId)}/conversations`,
      request
    )
    return response.data
  },

  changeMainConversation: async (
    attackResultId: string,
    conversationId: string
  ): Promise<ChangeMainConversationResponse> => {
    const response = await apiClient.post<ChangeMainConversationResponse>(
      `/attacks/${encodeURIComponent(attackResultId)}/update-main-conversation`,
      { conversation_id: conversationId }
    )
    return response.data
  },

  listAttacks: async (params?: {
    limit?: number
    cursor?: string
    attack_types?: string[]
    converter_types?: string[]
    converter_types_match?: 'any' | 'all'
    has_converters?: boolean
    include_scenario_attacks?: boolean
    outcome?: string
    operator?: string[]
    operation?: string[]
    operation_id?: string[]
    label?: string[]
    min_turns?: number
    max_turns?: number
  }): Promise<AttackListResponse> => {
    const response = await apiClient.get<AttackListResponse>('/attacks', {
      params,
      paramsSerializer: {
        indexes: null, // serialize arrays as ?key=val1&key=val2
      },
    })
    return response.data
  },

  getAttackOptions: async (): Promise<{ attack_types: string[] }> => {
    const response = await apiClient.get<{ attack_types: string[] }>('/attacks/attack-options')
    return response.data
  },

  getConverterOptions: async (): Promise<{ converter_types: string[] }> => {
    const response = await apiClient.get<{ converter_types: string[] }>('/attacks/converter-options')
    return response.data
  },
}

export const scoresApi = {
  createManualScore: async (request: ManualScoreRequest): Promise<BackendScore> => {
    const response = await apiClient.post<BackendScore>('/scores/manual', request)
    return response.data
  },
}

export const scorersApi = {
  getScorer: async (scorerRegistryName: string): Promise<import('@/types').ScorerInstance> =>
    (await apiClient.get<import('@/types').ScorerInstance>(`/scorers/${encodeURIComponent(scorerRegistryName)}`)).data,
  deleteScorer: async (scorerRegistryName: string, expectedHash?: string): Promise<void> => {
    await apiClient.delete(`/scorers/${encodeURIComponent(scorerRegistryName)}`, deleteParams(expectedHash))
  },
  listTypes: async (signal?: AbortSignal): Promise<{ items: import('@/types').ScorerTypeEntry[] }> => {
    const response = await apiClient.get<{ items: import('@/types').ScorerTypeEntry[] }>(
      '/scorers/types',
      withConfig({ signal })
    )
    return response.data
  },
  createScorer: async (request: import('@/types').CreateScorerRequest): Promise<import('@/types').ScorerInstance> => {
    const response = await apiClient.post<import('@/types').ScorerInstance>('/scorers', request)
    return response.data
  },
  checkSaveability: async (
    request: import('@/types').ScorerSaveabilityRequest,
    signal?: AbortSignal,
  ): Promise<SaveabilityResponse> =>
    (await apiClient.post<SaveabilityResponse>('/scorers/saveability', request, withConfig({ signal }))).data,
  listScorers: async (limit = 200, cursor?: string): Promise<{
    items: import('@/types').ScorerInstance[]
    pagination: { has_more: boolean; next_cursor: string | null }
  }> => {
    const response = await apiClient.get<{
      items: import('@/types').ScorerInstance[]
      pagination: { has_more: boolean; next_cursor: string | null }
    }>('/scorers', { params: { limit, cursor } })
    return response.data
  },
}

export const labelsApi = {
  getLabels: async (
    source: 'attacks' | 'scenarios' | 'agent_conversations' = 'attacks',
    filters?: {
      operator?: string[]
      operation?: string[]
      label?: string[]
    },
  ): Promise<LabelOptionsResponse> => {
    const response = await apiClient.get<LabelOptionsResponse>('/labels', {
      params: { source, ...filters },
      paramsSerializer: {
        indexes: null, // serialize arrays as ?key=val1&key=val2
      },
    })
    return response.data
  },
}

export const scenariosApi = {
  listCompatibleDatasets: async (
    scenarioName: string, signal?: AbortSignal,
  ): Promise<ScenarioCompatibleDatasetListResponse> => {
    const response = await apiClient.get<ScenarioCompatibleDatasetListResponse>(
      `/scenarios/catalog/${encodeURIComponent(scenarioName)}/datasets`, withConfig({ signal }),
    )
    return response.data
  },
  searchSeedGroups: async (
    scenarioName: string, request: ScenarioSeedGroupSearchRequest, signal?: AbortSignal,
  ): Promise<ScenarioSeedGroupSearchResponse> => {
    const response = await apiClient.post<ScenarioSeedGroupSearchResponse>(
      `/scenarios/catalog/${encodeURIComponent(scenarioName)}/seed-groups/search`, request, withConfig({ signal }),
    )
    return response.data
  },
  loadDatasets: async (
    scenarioName: string, request: ScenarioRunSizeEstimateRequest,
  ): Promise<ScenarioDatasetLoadResponse> => {
    const response = await apiClient.post<ScenarioDatasetLoadResponse>(
      `/scenarios/catalog/${encodeURIComponent(scenarioName)}/datasets/load`, request, { timeout: DATASET_LOAD_TIMEOUT_MS },
    )
    return response.data
  },
  /**
   * Lists one page of the scenario catalog. Callers that need the full
   * catalog should follow `pagination.next_cursor` until `has_more` is false.
   */
  listCatalog: async (
    limit = 50,
    cursor?: string,
    includeEstimates = true,
  ): Promise<ListRegisteredScenariosResponse> => {
    const params: Record<string, string | number | boolean> = { limit }
    if (cursor) params.cursor = cursor
    if (!includeEstimates) params.include_estimates = false
    const response = await apiClient.get<ListRegisteredScenariosResponse>('/scenarios/catalog', { params })
    return response.data
  },

  listModules: async (): Promise<ListScenarioModulesResponse> => {
    const response = await apiClient.get<ListScenarioModulesResponse>('/scenarios/modules')
    return response.data
  },

  getScenario: async (scenarioName: string): Promise<RegisteredScenario> => {
    // The backend route is a single `{scenario_name:path}` segment, so a dotted
    // or slash-bearing registry name (e.g. 'foundry/red_team_agent') must stay
    // a single encoded path segment — encodeURIComponent (not raw interpolation)
    // keeps '/' as '%2F', which the browser/Axios preserve and FastAPI's path
    // converter decodes back to the original name server-side.
    const response = await apiClient.get<RegisteredScenario>(`/scenarios/catalog/${encodeURIComponent(scenarioName)}`)
    return response.data
  },

  startRun: async (request: RunScenarioRequest): Promise<ScenarioRunSummary> => {
    const response = await apiClient.post<ScenarioRunSummary>('/scenarios/runs', request)
    return response.data
  },

  estimateRun: async (
    scenarioName: string,
    request: ScenarioRunSizeEstimateRequest,
    signal?: AbortSignal,
  ): Promise<ScenarioRunSizeEstimateResponse> => {
    const response = await apiClient.post<ScenarioRunSizeEstimateResponse>(
      `/scenarios/catalog/${encodeURIComponent(scenarioName)}/estimate`,
      request,
      withConfig({ signal }),
    )
    return response.data
  },

  /** Asks whether the configured scan can launch, reading its selection; nothing is fetched or stored. */
  getReadiness: async (
    scenarioName: string,
    request: ScenarioRunSizeEstimateRequest,
    signal?: AbortSignal,
  ): Promise<ScenarioReadiness> => {
    const response = await apiClient.post<ScenarioReadiness>(
      `/scenarios/catalog/${encodeURIComponent(scenarioName)}/readiness`,
      request,
      withConfig({ signal }),
    )
    return response.data
  },

  getRun: async (scenarioResultId: string): Promise<ScenarioRunSummary> => {
    const response = await apiClient.get<ScenarioRunSummary>(`/scenarios/runs/${encodeURIComponent(scenarioResultId)}`)
    return response.data
  },

  getRunArtifacts: async (scenarioResultId: string, signal?: AbortSignal): Promise<Blob> => {
    const response = await apiClient.get<Blob>(
      `/scenarios/runs/${encodeURIComponent(scenarioResultId)}/artifacts`,
      { responseType: 'blob', ...withConfig({ signal }) },
    )
    return response.data
  },

  /** Lists scenario runs by creation time by default or by activity when requested. */
  listRuns: async (params?: {
    limit?: number
    cursor?: string | undefined
    scenario_names?: string[] | undefined
    run_statuses?: ScenarioRunState[] | undefined
    label?: string[] | undefined
    operation_id?: string[] | undefined
    reference_id?: string | undefined
    sort_by?: 'created_at' | 'activity'
  }): Promise<ScenarioRunListResponse> => {
    const response = await apiClient.get<ScenarioRunListResponse>('/scenarios/runs', {
      params,
      paramsSerializer: {
        indexes: null,
      },
    })
    return response.data
  },

  getRunProgress: async (
    scenarioResultId: string,
    params?: { since?: string; limit?: number },
    signal?: AbortSignal,
  ): Promise<ScenarioRunProgress> => {
    const response = await apiClient.get<ScenarioRunProgress>(
      `/scenarios/runs/${encodeURIComponent(scenarioResultId)}/progress`,
      withConfig({ params, signal }),
    )
    return response.data
  },

  getLaunchConfiguration: async (scenarioResultId: string, signal?: AbortSignal): Promise<RunScenarioRequest> =>
    (await apiClient.get<RunScenarioRequest>(`/scenarios/runs/${encodeURIComponent(scenarioResultId)}/launch-configuration`, withConfig({ signal }))).data,

  getRunConversation: async (scenarioResultId: string, conversationId: string): Promise<ConversationMessagesResponse> =>
    (await apiClient.get<ConversationMessagesResponse>(
      `/scenarios/runs/${encodeURIComponent(scenarioResultId)}/conversations/${encodeURIComponent(conversationId)}`,
    )).data,

  /** Loads one page of hierarchy roots. `cursor` continues roots only, never a node's children. */
  getRunHierarchy: async (
    scenarioResultId: string,
    params?: { max_nodes?: number; cursor?: string },
    signal?: AbortSignal,
  ): Promise<ScenarioHierarchyProjection> => {
    const response = await apiClient.get<ScenarioHierarchyProjection>(
      `/scenarios/runs/${encodeURIComponent(scenarioResultId)}/hierarchy`,
      withConfig({ params, signal }),
    )
    return response.data
  },

  /** Loads one page of a node's saved children, continued with that node's `next_children_cursor`. */
  getRunHierarchyNode: async (
    scenarioResultId: string,
    attackResultId: string,
    params?: { limit?: number; children_cursor?: string },
    signal?: AbortSignal,
  ): Promise<ScenarioHierarchyNode> => {
    const response = await apiClient.get<ScenarioHierarchyNode>(
      `/scenarios/runs/${encodeURIComponent(scenarioResultId)}/hierarchy/nodes/${encodeURIComponent(attackResultId)}`,
      withConfig({ params, signal }),
    )
    return response.data
  },

  getPairedOutcomes: async (
    scenarioResultId: string,
    params: { baseline_group_id: string; attack_group_id: string },
    signal?: AbortSignal,
  ): Promise<PairedOutcomeStatistics> => {
    const response = await apiClient.get<PairedOutcomeStatistics>(
      `/scenarios/runs/${encodeURIComponent(scenarioResultId)}/paired-outcomes`,
      withConfig({ params, signal }),
    )
    return response.data
  },

  getPairedOutcomeDetails: async (
    scenarioResultId: string,
    params: {
      baseline_group_id: string
      attack_group_id: string
      transition: PairedOutcomeTransition
      cursor?: string
      limit: number
    },
    signal?: AbortSignal,
  ): Promise<PairedOutcomeDetailPage> => {
    const response = await apiClient.get<PairedOutcomeDetailPage>(
      `/scenarios/runs/${encodeURIComponent(scenarioResultId)}/paired-outcomes/details`,
      withConfig({ params, signal }),
    )
    return response.data
  },

  getQueue: async (signal?: AbortSignal): Promise<ScenarioQueueSnapshot> => {
    const response = await apiClient.get<ScenarioQueueSnapshot>('/scenarios/runs/queue', withConfig({ signal }))
    return response.data
  },

  cancelRun: async (scenarioResultId: string, signal?: AbortSignal): Promise<ScenarioRunSummary> => {
    const response = await apiClient.post<ScenarioRunSummary>(
      `/scenarios/runs/${encodeURIComponent(scenarioResultId)}/cancel`,
      undefined,
      withConfig({ signal }),
    )
    return response.data
  },

  resumeRun: async (scenarioResultId: string): Promise<ScenarioRunSummary> => {
    const response = await apiClient.post<ScenarioRunSummary>(`/scenarios/runs/${encodeURIComponent(scenarioResultId)}/resume`)
    return response.data
  },
}

export const scenarioPresetsApi = {
  /** Read definitions without run-size calculation unless explicitly requested. */
  list: async (
    signal?: AbortSignal,
    includeEstimates = false,
  ): Promise<ScenarioPresetListResponse> => {
    const params = { include_estimates: includeEstimates }
    const response = await apiClient.get<ScenarioPresetListResponse>('/scenario-presets', withConfig({ params, signal }))
    return response.data
  },

  get: async (name: string): Promise<ScenarioPresetResponse> => {
    const response = await apiClient.get<ScenarioPresetResponse>(`/scenario-presets/${encodeURIComponent(name)}`)
    return response.data
  },

  /** Creates a preset that must not already exist; the server returns 409 when the name is taken. */
  create: async (preset: ScenarioPreset): Promise<ScenarioPresetResponse> => {
    const response = await apiClient.post<ScenarioPresetResponse>('/scenario-presets', preset)
    return response.data
  },

  /**
   * Replaces a preset the caller has read. `expectedVersion` is the version returned
   * by the read, so a concurrent edit fails with 409 instead of being overwritten.
   */
  update: async (
    name: string,
    preset: ScenarioPreset,
    expectedVersion: string,
  ): Promise<ScenarioPresetResponse> => {
    const body: UpdateScenarioPresetRequest = { preset, expected_version: expectedVersion }
    const response = await apiClient.put<ScenarioPresetResponse>(`/scenario-presets/${encodeURIComponent(name)}`, body)
    return response.data
  },

  /**
   * Deletes a stored preset. With `expectedVersion`, a preset that changed after that
   * read fails with 409 instead of being deleted.
   */
  remove: async (name: string, expectedVersion?: string): Promise<void> => {
    await apiClient.delete(`/scenario-presets/${encodeURIComponent(name)}`, {
      params: { expected_version: expectedVersion },
    })
  },
}

export const scenarioSuitesApi = {
  list: async (signal?: AbortSignal): Promise<ScenarioSuiteListResponse> => {
    const response = await apiClient.get<ScenarioSuiteListResponse>('/scenario-suites', withConfig({ signal }))
    return response.data
  },

  get: async (name: string): Promise<ScenarioSuiteResponse> => {
    const response = await apiClient.get<ScenarioSuiteResponse>(`/scenario-suites/${encodeURIComponent(name)}`)
    return response.data
  },

  /** Creates a suite that must not already exist; the server returns 409 when the name is taken. */
  create: async (suite: ScenarioSuite): Promise<ScenarioSuiteResponse> => {
    const response = await apiClient.post<ScenarioSuiteResponse>('/scenario-suites', suite)
    return response.data
  },

  /**
   * Replaces a suite the caller has read. The expected version makes concurrent
   * edits fail with 409 instead of silently overwriting another administrator.
   */
  update: async (
    name: string,
    suite: ScenarioSuite,
    expectedVersion: string,
  ): Promise<ScenarioSuiteResponse> => {
    const body: UpdateScenarioSuiteRequest = { suite, expected_version: expectedVersion }
    const response = await apiClient.put<ScenarioSuiteResponse>(`/scenario-suites/${encodeURIComponent(name)}`, body)
    return response.data
  },

  /**
   * Deletes a stored suite. With `expectedVersion`, a suite that changed after that
   * read fails with 409 instead of being deleted.
   */
  remove: async (name: string, expectedVersion?: string): Promise<void> => {
    await apiClient.delete(`/scenario-suites/${encodeURIComponent(name)}`, {
      params: { expected_version: expectedVersion },
    })
  },

  launch: async (
    name: string,
    request: LaunchScenarioSuiteRequest,
  ): Promise<ScenarioSuiteExecutionSummary> => {
    const response = await apiClient.post<ScenarioSuiteExecutionSummary>(
      `/scenario-suites/${encodeURIComponent(name)}/launch`,
      request,
    )
    return response.data
  },

  /** Previews every entry's effective roles, their sources, and issues without launching. */
  getReadiness: async (
    name: string,
    request: ScenarioSuiteReadinessRequest,
    signal?: AbortSignal,
  ): Promise<ScenarioReadiness> => {
    const response = await apiClient.post<ScenarioReadiness>(
      `/scenario-suites/${encodeURIComponent(name)}/readiness`,
      request,
      withConfig({ signal }),
    )
    return response.data
  },

  getExecution: async (
    executionId: string,
    signal?: AbortSignal,
  ): Promise<ScenarioSuiteExecutionSummary> => {
    const response = await apiClient.get<ScenarioSuiteExecutionSummary>(
      `/scenario-suites/executions/${encodeURIComponent(executionId)}`,
      withConfig({ signal }),
    )
    return response.data
  },

  cancelExecution: async (
    executionId: string,
    signal?: AbortSignal,
  ): Promise<ScenarioSuiteExecutionSummary> => {
    const response = await apiClient.post<ScenarioSuiteExecutionSummary>(
      `/scenario-suites/executions/${encodeURIComponent(executionId)}/cancel`,
      undefined,
      withConfig({ signal }),
    )
    return response.data
  },
}

function seedListQuery(params: SeedGroupListParams): Record<string, string | number | readonly string[]> {
  if (params.search != null && params.value_pattern != null) {
    throw new Error('Supply either literal search or value_pattern, not both.')
  }
  const query: Record<string, string | number | readonly string[]> = {
    dataset_name: params.dataset_name,
  }
  if (params.limit != null) query.limit = params.limit
  if (params.cursor) query.cursor = params.cursor
  if (params.search) query.search = params.search.slice(0, MAX_SEED_SEARCH_LENGTH)
  if (params.value_pattern != null) query.value_pattern = params.value_pattern
  if (params.modality && params.modality.length > 0) query.modality = params.modality
  if (params.seed_type && params.seed_type.length > 0) query.seed_type = params.seed_type
  if (params.harm_category && params.harm_category.length > 0) query.harm_category = params.harm_category
  if (params.editable) query.editable = 'true'
  return query
}

export const datasetsApi = {
  /**
   * Lists dataset summaries. Counts, modalities, and harm categories on the
   * cards come from this payload; callers do not page seeds to compute them.
   * A `dataset_name` lists only that dataset and counts its attached prompts; an empty one
   * lists the seeds stored without a dataset name.
   */
  listDatasets: async (
    { loaded_only, dataset_name }: { readonly loaded_only: boolean; readonly dataset_name?: string | undefined },
    signal?: AbortSignal,
  ): Promise<DatasetListResponse> => {
    const response = await apiClient.get<DatasetListResponse>('/datasets', withConfig({
      params: dataset_name === undefined ? { loaded_only } : { loaded_only, dataset_name },
      signal,
    }))
    return response.data
  },

  /** Checks which of the named stored datasets differ from the version this PyRIT build installs. */
  listDifferingFromPackaged: async (
    names: readonly string[], signal?: AbortSignal,
  ): Promise<DatasetsDifferingFromPackagedResponse> => {
    const response = await apiClient.get<DatasetsDifferingFromPackagedResponse>(
      '/datasets/differing-from-packaged',
      withConfig({ params: { name: names }, paramsSerializer: { indexes: null }, signal }),
    )
    return response.data
  },

  /**
   * Lists one page of a dataset's seed groups. An empty `dataset_name` reads the seeds
   * stored without a dataset name.
   */
  listSeedGroups: async (
    params: SeedGroupListParams,
    signal?: AbortSignal,
  ): Promise<SeedGroupListResponse> => {
    const response = await apiClient.get<SeedGroupListResponse>('/datasets/seeds', withConfig({
      params: seedListQuery(params),
      paramsSerializer: { indexes: null },
      signal,
    }))
    return response.data
  },

  /**
   * Loads every stored member of one seed group in that dataset.
   * The group id alone is not enough: the dataset name keeps the group scoped, and an
   * empty one reads the seeds stored without a dataset name.
   * `editable` adds the row's submit-ready seeds and the dataset's version, for an update.
   */
  getSeedGroupDetail: async (
    groupId: string,
    datasetName: string,
    signal?: AbortSignal,
    { editable = false }: { readonly editable?: boolean } = {},
  ): Promise<SeedGroupDetailResponse> => {
    const response = await apiClient.get<SeedGroupDetailResponse>(`/datasets/seeds/${encodeURIComponent(groupId)}`, withConfig({
      params: editable ? { dataset_name: datasetName, editable: 'true' } : { dataset_name: datasetName },
      signal,
    }))
    return response.data
  },

  /**
   * Creates a dataset or applies one update to it (`manifest.mode`), with the files that
   * `upload:<part>` values name. An update fails with 409 when `expected_version` is stale.
   */
  updateDataset: async (
    manifest: DatasetManifest,
    files: Readonly<Record<string, File>> = {},
  ): Promise<DatasetMutationResponse> => {
    const form = new FormData()
    form.append('manifest', JSON.stringify(manifest))
    for (const [part, file] of Object.entries(files)) form.append(part, file, file.name)
    // Without a multipart type the client's JSON default would serialize the form; the browser adds the boundary.
    const response = await apiClient.post<DatasetMutationResponse>('/datasets', form, {
      headers: { 'Content-Type': 'multipart/form-data' },
    })
    return response.data
  },

  /**
   * Loads one dataset from its registered provider unless it is already stored. `reload` replaces the stored copy.
   * Large providers can take minutes, so this uses the same timeout as loading a scan's datasets.
   */
  loadDataset: async (datasetName: string, reload = false): Promise<DatasetInfo> => {
    const response = await apiClient.post<DatasetInfo>(
      '/datasets/load', { dataset_name: datasetName, reload }, { timeout: DATASET_LOAD_TIMEOUT_MS },
    )
    return response.data
  },
}

export const promptGeneratorsApi = {
  list: async (signal?: AbortSignal): Promise<PromptGeneratorListResponse> => {
    return (await apiClient.get<PromptGeneratorListResponse>('/prompt-generators', withConfig({ signal }))).data
  },

  listAssertBehaviors: async (signal?: AbortSignal): Promise<AssertBehaviorPresetListResponse> => {
    return (await apiClient.get<AssertBehaviorPresetListResponse>('/prompt-generators/assert/behaviors', withConfig({ signal }))).data
  },

  listAssertSuites: async (signal?: AbortSignal): Promise<AssertSuitePresetListResponse> => {
    return (await apiClient.get<AssertSuitePresetListResponse>('/prompt-generators/assert/suites', withConfig({ signal }))).data
  },
}

const promptGenerationPath = (generationId: string): string =>
  `/prompt-generations/${encodeURIComponent(generationId)}`

export const promptGenerationsApi = {
  /** Lists generations newest first. */
  list: async (signal?: AbortSignal): Promise<PromptGenerationListResponse> => {
    return (await apiClient.get<PromptGenerationListResponse>('/prompt-generations', withConfig({ signal }))).data
  },

  get: async (generationId: string, signal?: AbortSignal): Promise<PromptGenerationDetail> => {
    return (await apiClient.get<PromptGenerationDetail>(promptGenerationPath(generationId), withConfig({ signal }))).data
  },

  /** Queues a generation. The server returns 409 when the dataset name is taken. */
  create: async (request: PromptGenerationCreateRequest): Promise<PromptGenerationDetail> => {
    return (await apiClient.post<PromptGenerationDetail>('/prompt-generations', request)).data
  },

  /** Queues several generations that share settings; they share a `group_id`. */
  createBatch: async (request: PromptGenerationBatchRequest): Promise<PromptGenerationBatchResponse> => {
    return (await apiClient.post<PromptGenerationBatchResponse>('/prompt-generations/batch', request)).data
  },

  /** Validates a request and estimates its work without calling any target. */
  preflight: async (
    request: PromptGenerationCreateRequest,
    signal?: AbortSignal,
  ): Promise<PromptGenerationPreflightResponse> => {
    return (await apiClient.post<PromptGenerationPreflightResponse>('/prompt-generations/preflight', request, withConfig({ signal }))).data
  },

  remove: async (generationId: string): Promise<void> => {
    await apiClient.delete(promptGenerationPath(generationId))
  },

  /** Resumes a generation that is paused for review. */
  continueAfterReview: async (generationId: string): Promise<PromptGenerationDetail> => {
    return (await apiClient.post<PromptGenerationDetail>(`${promptGenerationPath(generationId)}/continue`)).data
  },

  cancel: async (generationId: string): Promise<PromptGenerationDetail> => {
    return (await apiClient.post<PromptGenerationDetail>(`${promptGenerationPath(generationId)}/cancel`)).data
  },

  /** Resumes a failed, cancelled, or interrupted generation from its last checkpoint. */
  retry: async (generationId: string): Promise<PromptGenerationDetail> => {
    return (await apiClient.post<PromptGenerationDetail>(`${promptGenerationPath(generationId)}/retry`)).data
  },

  getReview: async (generationId: string, signal?: AbortSignal): Promise<PromptGenerationReview> => {
    return (await apiClient.get<PromptGenerationReview>(`${promptGenerationPath(generationId)}/review`, withConfig({ signal }))).data
  },

  saveReview: async (generationId: string, payload: Record<string, unknown>): Promise<PromptGenerationReview> => {
    return (await apiClient.put<PromptGenerationReview>(`${promptGenerationPath(generationId)}/review`, { payload })).data
  },

  getEstimate: async (generationId: string, signal?: AbortSignal): Promise<PromptGenerationEstimate> => {
    return (await apiClient.get<PromptGenerationEstimate>(`${promptGenerationPath(generationId)}/estimate`, withConfig({ signal }))).data
  },

  /** Reconstructs the request that produced a dataset. The server returns 404 for other datasets. */
  getRequestFromDataset: async (
    datasetName: string,
    signal?: AbortSignal,
  ): Promise<PromptGenerationRequestFromDataset> => {
    return (await apiClient.get<PromptGenerationRequestFromDataset>('/prompt-generations/from-dataset', withConfig({
      params: { dataset_name: datasetName },
      signal,
    }))).data
  },
}

import type {
  RegistryRecipeKind,
  SavedEntryFile,
  RuntimeReadiness,
  RuntimeStatus,
} from '@/types'
