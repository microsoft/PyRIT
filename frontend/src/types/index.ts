import type { Theme } from '@fluentui/react-components'

import type { THEME_PRESETS } from '@/themes/themePresets'

// ============================================================================
// Frontend UI Types
// ============================================================================

export type ThemeMode = 'system' | keyof typeof THEME_PRESETS

export type ResolvedTheme = 'light' | 'dark' | 'high-contrast'

export interface ThemeBackground {
  readonly imageUrl: string
  readonly opacity: number
}

export interface ThemePreset {
  readonly label: string
  readonly resolved: 'light' | 'dark'
  readonly theme: Theme
  readonly background?: ThemeBackground
}

export interface ThemeContextValue {
  readonly mode: ThemeMode
  readonly resolved: ResolvedTheme
  readonly background?: ThemeBackground | undefined
  readonly setMode: (mode: ThemeMode) => void
}

export interface MessageAttachment {
  /** Client-side identity of one attachment in the editable draft. */
  draftId?: string | undefined
  type: 'image' | 'audio' | 'video' | 'file'
  name: string
  url: string
  mimeType: string
  /**
   * Decoded byte count when known. Omitted for path / URL / scheme-prefixed
   * values (e.g. `/api/media?path=...`) where the value is a reference, not
   * the payload, so its string length would be meaningless.
   */
  size?: number | undefined
  file?: File | undefined
  /** Raw backend value used when reconstructing a persisted attachment for resubmission. */
  sourceValue?: string | undefined
  /** Backend data type paired with sourceValue so persisted attachments retain their original semantics. */
  sourceDataType?: string | undefined
  /** Backend piece ID — preserved so remix/copy can trace back to the original piece */
  pieceId?: string | undefined
  /** Backend prompt_metadata — preserved so video_id etc. carry over on remix/copy */
  metadata?: Record<string, unknown> | undefined
}

export interface MediaUploadRequest {
  data_type: string
  content: string
  mime_type: string
}

export interface MediaUploadResponse {
  value: string
  /** UTC Unix timestamp in seconds; absent on older backends. */
  expires_at?: number
}

export type AttachmentUploadOutcome =
  | { status: 'uploaded'; value: string }
  | { status: 'failed'; detail: string }

export interface ConverterInputPiece {
  id: string
  pieceType: string
  name: string
  dataType: string
  value: string
  /** Display-only URL for media `value` (signed for blob storage); never sent. `value` is what is sent. */
  displayUrl?: string | undefined
  file?: File | undefined
}

export interface PieceConversion {
  manuallyEdited?: boolean
  pieceId: string
  pieceType: string
  converterInstanceIds: string[]
  converterProvenance?: Array<string | null> | undefined
  convertedValue: string
  /** Display URL for media output (signed for blob storage); `convertedValue` stays the stored reference. */
  convertedValueUrl?: string | undefined
  originalValue: string
  convertedDataType: string
}

/** Only touched pieces are present; null explicitly clears a stale conversion. */
export type PieceConversionUpdates = Record<string, PieceConversion | null>

export interface ConverterPipelineStage {
  readonly id: string
  readonly converterId: string
  readonly temporary?: SourceInstanceSpec
  readonly identifier?: ConverterIdentifier
}

export interface ConverterStageResult {
  readonly stageId: string
  readonly generated: ConverterPreviewStep
  value: string
}

export interface ChatConverterSnapshot {
  generation: string
  workingInputs: Record<string, string>
  pipelines: Record<string, ConverterPipelineStage[]>
  stageResults: Record<string, ConverterStageResult[]>
  errors: Record<string, string>
  applied: Record<string, PieceConversion>
}

export interface PendingComposerDraft {
  text: string
  attachments?: MessageAttachment[]
  textMetadata?: Record<string, unknown> | undefined
}

export interface ConversationEditState {
  messages: ConversationDraftMessage[]
  baselineMessages?: ConversationDraftMessage[] | undefined
  baselineTargetKey?: string | null
  converters?: ChatConverterSnapshot | undefined
  objective?: string
  initialObjective?: string
  sourceConversationId?: string | null
  sourceAttackId?: string | null
  sourcePieceIds?: string[] | undefined
  target?: TargetReference | null
  pendingPromptId?: string | undefined
  unsavedImport?: boolean | undefined
}

export interface ChatDraftContent {
  text: string
  attachments: MessageAttachment[]
  systemPrompt?: string | undefined
  objective?: string | undefined
  generationDraft?: RequestGenerationDraft | undefined
  chatScorer?: RegisteredComponentReference | null | undefined
  target?: TargetReference | null | undefined
  converters?: ChatConverterSnapshot | undefined
  textMetadata?: Record<string, unknown> | undefined
  conversation?: ConversationEditState | undefined
  /** Backend send ID for status verification before reconciling this snapshot with history. */
  acceptedSendId?: string | undefined
  /** Where the accepted send belongs in history, so only this send's saved request reconciles the draft. */
  acceptedSendHistory?: AcceptedSendHistory | undefined
}

export interface AcceptedSendHistory {
  /** Turn the backend assigned to the request, when known before leaving Chat. */
  requestTurnNumber?: number
  /** User piece IDs saved before the send; new pieces only prompt an exact status check. */
  priorUserPieceIds: string[]
}

export interface ChatDraftContextState {
  originatingAttackId: string | null
  originatingConversationId: string | null
  originatingPath: string
  originatingState?: unknown
  draft: ChatDraftContent
  savedAt: number
  sequence: number
}

export type ImportDestinationType = 'new_attack' | 'current_conversation' | 'new_conversation' | 'any'

export interface PendingImportConversation {
  messages: ConversationDraftMessage[]
  objective?: string | undefined
  systemPrompt?: string | undefined
  composerDraft?: PendingComposerDraft | undefined
}

export interface PendingImportPayload {
  id: string
  sequence: number
  destinationType: ImportDestinationType
  targetAttackId?: string | null
  targetConversationId?: string | null
  content: {
    text: string
    attachments?: MessageAttachment[]
    textMetadata?: Record<string, unknown> | undefined
  }
  conversation?: PendingImportConversation | undefined
  objective?: string | undefined
  setup?: ChatDraftContent | undefined
  replaceDirty?: boolean
  focus?: boolean
  stagedAt: number
}

export interface ChatDraftHandoffContextValue {
  preservedDraft: ChatDraftContextState | null
  pendingImport: PendingImportPayload | null
  activeSequence: number
  preserveDraft: (
    state: Omit<ChatDraftContextState, 'savedAt' | 'sequence'>,
    expectedSequence?: number,
    retainedImportId?: string,
  ) => void
  clearPreservedDraft: (
    expectedSequence?: number,
    targetAttackId?: string | null,
    targetConversationId?: string | null,
  ) => void
  /** Pass the sequence captured before preparing an import to reject stale async results. */
  stagePendingImport: (
    payload: Omit<PendingImportPayload, 'id' | 'sequence' | 'stagedAt'>,
    expectedSequence?: number,
  ) => PendingImportPayload | null
  consumePendingImport: (
    id?: string,
    currentAttackId?: string | null,
    currentConversationId?: string | null,
  ) => PendingImportPayload | null
  dismissPendingImport: (id?: string) => void
  consumePreservedDraft: (
    currentAttackId: string | null,
    currentConversationId?: string | null,
    expectedSequence?: number,
  ) => ChatDraftContent | null
  getPreservedDraft: (
    currentAttackId?: string | null,
    currentConversationId?: string | null,
  ) => ChatDraftContextState | null
  isDraftDirty: (draft?: Partial<ChatDraftContent> | null) => boolean
}

export interface UndoLastSendAction {
  readonly disabledReason?: string | undefined
  readonly isUndoing: boolean
  readonly onUndo: () => void
}

export interface ChatConverterController {
  readonly repeatDisabledReason?: string | undefined
  readonly editRevision: number
  inputs: ConverterInputPiece[]
  workingInputs: Record<string, string>
  pipelines: Record<string, ConverterPipelineStage[]>
  stageResults: Record<string, ConverterStageResult[]>
  results: Record<string, ConverterPreviewResponse>
  errors: Record<string, string>
  applied: Record<string, PieceConversion>
  isConverting: boolean
  addConverter: (pieceType: string, converterId: string) => void
  setPipeline: (pieceType: string, update: (stages: ConverterPipelineStage[]) => ConverterPipelineStage[]) => void
  replaceTemporaryConverter: (
    pieceType: string, stageId: string, source: SourceInstanceSpec, converter: ConverterInstance,
  ) => void
  retainConverters: (availableIds: Set<string>) => void
  discardTemporarySettings?: () => void
  convert: (pieceType: string) => Promise<PieceConversionUpdates | undefined>
  convertRemaining: (pieceId: string, stageId: string) => Promise<PieceConversionUpdates | undefined>
  editInput: (pieceId: string, value: string) => PieceConversionUpdates | undefined
  editStageOutput: (pieceId: string, stageId: string, value: string) => PieceConversionUpdates | undefined
  apply: () => void
  clear: (pieceId: string) => void
  clearAll: () => void
  editConvertedValue: (pieceId: string, value: string) => void
  restore: (
    text: string, attachments: MessageAttachment[], conversions: Record<string, PieceConversion>,
    pipelines?: Record<string, ConverterPipelineStage[]>,
  ) => void
  snapshot: () => ChatConverterSnapshot
  restoreSnapshot: (snapshot: ChatConverterSnapshot, text: string, attachments: MessageAttachment[]) => void
}

export interface MessageTextDisplayPiece {
  type: 'text'
  pieceId: string
  pieceIndex: number
  content: string
  scores?: DisplayScore[] | undefined
}

export interface MessageMediaDisplayPiece {
  type: 'media'
  pieceId: string
  pieceIndex: number
  /**
   * Renderable media for this piece. Absent when the backend piece carries no
   * usable media value (e.g. an empty or blocked response) but still has
   * scores to present — such pieces must never enter copy/download/export
   * paths, so they deliberately have no attachment.
   */
  attachment?: MessageAttachment | undefined
  scores?: DisplayScore[] | undefined
}

export type MessageDisplayPiece = MessageTextDisplayPiece | MessageMediaDisplayPiece

/** Provider-neutral options for one outbound send, not target defaults. */
export interface RequestGenerationConfig {
  readonly temperature?: number | null
}

/** Editable text is validated and converted to numeric request options at submission. */
export type RequestGenerationDraft = {
  readonly [Field in keyof RequestGenerationConfig]?: string
}

export interface ParameterResolution {
  readonly requested: number | null
  readonly resolved: number | null
  readonly source: 'request' | 'target_default' | 'provider_default'
}

/** Framework-authored parameter evidence associated with the originating request. */
export interface RequestGenerationInfo {
  readonly temperature: ParameterResolution
  readonly request_piece_ids: readonly string[]
}

export interface MessagePieceConverters {
  pieceIndex: number
  converters: string[]
}

export interface Message {
  /** Saved sequence used to keep a split turn stable across piece pages. */
  sequence?: number
  isPartial?: boolean
  role: 'user' | 'assistant' | 'simulated_assistant' | 'tool' | 'simulated_tool' | 'system' | 'developer'
  content: string
  timestamp: string
  /**
   * Legacy scores for messages created directly by the frontend. Backend
   * messages keep scores on their corresponding `displayPieces` entry.
   */
  scores?: DisplayScore[]
  attachments?: MessageAttachment[] | undefined
  /** Converted text and media pieces in backend order, with piece-local scores. */
  displayPieces?: MessageDisplayPiece[] | undefined
  /** If the backend returned an error for this message */
  error?: MessageError | undefined
  /** True while waiting for the backend response */
  isLoading?: boolean
  /** Reasoning summaries from model thinking (e.g. OpenAI reasoning tokens) */
  reasoningSummaries?: string[] | undefined
  /**
   * Original text content before conversion. Only set when it differs
   * from `content` (which holds the converted value).
   */
  originalContent?: string | undefined
  /** Original media attachments before conversion (when different from converted). */
  originalAttachments?: MessageAttachment[] | undefined
  /**
   * Converter class names applied to each saved piece, in application order,
   * for pieces that carry converter identifiers. Kept per piece because one
   * message can hold pieces converted by different pipelines; identifiers
   * themselves (params, child targets) deliberately stay out of the frontend
   * message so transcripts cannot leak them.
   */
  pieceConverters?: MessagePieceConverters[] | undefined
  /** Saved provider parameter evidence, not a new request option. */
  generationDescription?: string
  generationDetails?: string
  tokenUsageDetails?: string
}

export interface MessageError {
  type: string // e.g. 'blocked', 'processing', 'empty', 'unknown'
  description?: string | undefined
}

export interface ChatSendOutcome {
  status: 'sent' | 'retryable_failure' | 'non_retryable_failure'
  clearDraft: boolean
}

/** A filter choice: the value it selects and the text shown for it. */
export interface FilterOption {
  value: string
  label: string
  /** Optional explanation shown under the label in the list. */
  description?: string
}

// ============================================================================
// Backend DTO Types (mirror pyrit/backend/models)
// ============================================================================

export interface PaginationInfo {
  limit: number
  has_more: boolean
  next_cursor?: string | null
  prev_cursor?: string | null
}

export interface ConversationPageParams {
  limit?: number
  cursor?: string
}

export interface ConfigurationFileContent {
  content: string
  source: string
  version: string
  live_reinitialization_enabled: boolean
}

export interface UpdateConfigurationFileRequest {
  content: string
  version: string
}

export interface UpdateEnvironmentFileRequest {
  content: string
  version: string
}

export interface EnvironmentFileContent {
  id: string
  name: string
  path: string
  content: string
  exists: boolean
  version?: string | null | undefined
  read_only?: boolean
  read_only_reason?: string | null
}

export interface AuthAccess {
  isAdmin: boolean
}

export interface EnvironmentFileListResponse {
  items: EnvironmentFileContent[]
}

// --- Targets ---

export interface TargetReference {
  readonly registryName: string
  readonly identifierHash: string
}

export interface TargetPreferences {
  readonly objective: TargetReference | null
  readonly adversarial: TargetReference | null
}

/** A saved Operation, or a name kept from before Operations were saved records. */
export type OperationSelection = { readonly id: string } | { readonly name: string }

/** Agent pane settings kept across refreshes. The draft is never saved. */
export interface AgentPanePreferences {
  readonly open: boolean
  readonly width: number
  readonly target: TargetReference | null
  /** The open conversation, reopened after a refresh; null for a new one. */
  readonly conversationId: string | null
}

export interface ExcludedAgentTarget {
  readonly name: string
  readonly reason: string
}

export interface AgentStatus {
  readonly eligible_target_names: string[]
  readonly excluded_targets: ExcludedAgentTarget[]
}

/**
 * The attack, scan, or other page the operator is viewing. Attack and scan IDs are UUIDs; a page
 * name is its navigation label. The agent gets only this and reads the record through lookups.
 */
export type AgentPageReference =
  | { readonly kind: 'attack' | 'scan'; readonly id: string }
  | { readonly kind: 'page'; readonly name: string }

export interface AgentTurnRequest {
  readonly message: string
  readonly agent_target_registry_name: string
  /** The labels bar's operator label, shown on a new conversation; the backend ignores it with sign-in. */
  readonly operator: string | null
  /** Left out when the operator removed it or the page has none. */
  readonly page_reference?: AgentPageReference
}

export interface AgentTurnStarted {
  readonly conversation_id: string
  readonly turn_id: string
}

export interface AgentConversationSummary {
  readonly id: string
  readonly title: string
  readonly operator: string | null
  readonly created_at: string
  readonly updated_at: string
}

/** A turn that's running, or how the last turn ended without a reply. */
export type AgentLastState = 'responding' | AgentTurnOutcome

export interface AgentConversationListItem extends AgentConversationSummary {
  /** Null after a normal reply. */
  readonly last_state: AgentLastState | null
}

/** A page of agent conversations, most recently updated first. */
export interface AgentConversationListResponse {
  readonly items: AgentConversationListItem[]
  readonly pagination: PaginationInfo
}

export interface AgentLookup {
  readonly name: string
  readonly arguments: Record<string, unknown>
  /** Whether the call didn't run, or ran and reported an error. */
  readonly failed: boolean
}

/** How an agent turn ended without a reply. */
export type AgentTurnOutcome = 'stopped' | 'failed' | 'interrupted'

/** What a saved agent message means for the conversation, beyond its pieces. */
export interface AgentMessageDetails {
  /** The message's `turn_number`. */
  readonly sequence: number
  /** For the operator's message, the turn's agent target. */
  readonly target_registry_name: string | null
  /** For a turn end, how the turn ended. */
  readonly turn_end: AgentTurnOutcome | null
  /** Whether this operator message follows one cut off without a reply or a saved turn end, as after a crash. */
  readonly follows_unanswered: boolean
  /** The tool calls the message holds, in order. */
  readonly lookups: AgentLookup[]
}

export interface ActiveAgentTurn {
  readonly id: string
  readonly target_registry_name: string
  /** The lookups the turn has finished so far, oldest first; absent until the backend reports them. */
  readonly lookups?: AgentLookup[]
}

export interface AgentConversationResponse {
  readonly conversation: AgentConversationSummary
  readonly messages: BackendMessage[]
  /** One per message in `messages`, in order. */
  readonly message_details: AgentMessageDetails[]
  readonly active_turn: ActiveAgentTurn | null
  /** Whether the last turn ended without a reply or a saved turn end, as after a crash. */
  readonly interrupted: boolean
  /** Whether the caller owns the conversation, so can send and stop. */
  readonly can_continue: boolean
}

export type AgentConversationItem = { readonly key: string } & (
  | { readonly kind: 'operator' | 'reply' | 'targetSwitch'; readonly text: string }
  | {
      /** A turn that ended without a reply; the outcome is null for an error reply the backend didn't classify. */
      readonly kind: 'turnEnd'
      readonly text: string
      readonly outcome: AgentTurnOutcome | null
    }
  | {
      /** All of one turn's tool calls, saved or still running, shown as one summary. */
      readonly kind: 'lookups'
      readonly lookups: readonly AgentLookup[]
    }
)

export interface UserPreferences {
  readonly targets: Pick<TargetPreferences, 'adversarial'>
  readonly lastUsedTargets?: TargetPreferences
  readonly lastUsedChatScorer?: RegisteredComponentReference | null
  readonly hiddenTargetRegistryNames: string[]
  readonly labels: Record<string, string | null>
  /** Omitted to use the server default; null when the user cleared the selection. */
  readonly operation?: OperationSelection | null
  readonly theme: ThemeMode
  readonly chatMarkdown: boolean
  readonly chatScorer?: RegisteredComponentReference | null | undefined
  readonly sidebarExpanded?: boolean
  readonly agentPane?: AgentPanePreferences
}

export interface RegisteredComponentReference {
  readonly registry_name: string
  readonly identifier_hash: string
}

export interface ScorerInstance {
  scorer_registry_name: string
  identifier: ComponentIdentifier & { scorer_type?: string | null }
  description?: string | null
  display_type?: string | null
  scorable_types?: string[]
  condition_types?: string[]
  evaluation_identifier?: ComponentIdentifier | null
  metrics?: ScorerEvaluationMetrics | null
  chat_scoring_disabled_reason?: string | null
  /** Saved, from the server's configuration, or Temporary. */
  origin?: RegistryEntryOrigin | null
}

export type ScorerEvaluationMetrics = Record<string, number | string | null | undefined>

export interface ScoringFailure {
  scorer: RegisteredComponentReference
  objective: string
  response_id: string
  conversation_id: string
  error: string
}

export interface ManualContinuation {
  source_attack_result_id: string
  source_conversation_id: string
  source_response_id?: string | null
}

export interface TargetCapabilities {
  input_modalities?: string[][]
  output_modalities?: string[][]
  supports_multi_turn: boolean
  supports_multi_message_pieces?: boolean
  supports_json_schema: boolean
  supports_json_output: boolean
  supports_editable_history?: boolean
  supports_system_prompt: boolean
  supports_streaming_audio?: boolean
  supports_prefill?: boolean
  supports_temperature?: boolean
  supports_logprobs?: boolean
  supports_grammar?: boolean
  /** Whether the target can search the web while it answers, such as for research. */
  supports_web_search?: boolean
  supports_function_tools?: boolean
  /** False for a target that only receives requests, such as a file or storage account. */
  supports_responses?: boolean
  supported_input_modalities: string[]
  supported_output_modalities: string[]
  /** File types accepted as file input: MIME types, `type/*` families, or `*\/*` for any file. */
  input_file_types?: string[]
}

export interface TargetIdentifier {
  class_name: string
  class_module?: string
  hash: string
  pyrit_version?: string
  endpoint?: string | null
  model_name?: string | null
  underlying_model_name?: string | null
  temperature?: number | null
  top_p?: number | null
  reasoning_effort?: string | null
  max_requests_per_minute?: number | null
  http_request_fingerprint?: string | null
  error_status_version?: number | null
  // Promoted + target-specific constructor params are inlined at the top level;
  // inner target identifiers live under `__children__`.
  [key: string]: unknown
}

/** Where a registered target, converter, or scorer comes from, and so whether it is still there after a restart. */
export type RegistryEntryOrigin = 'saved' | 'configuration' | 'temporary'

export interface TargetInstance {
  /** Whether the capabilities come from detection, instead of being the ones the target declares. */
  capabilities_detected?: boolean
  /** Why the latest capability detection failed, so the target kept the capabilities it had. */
  capability_detection_error?: string | null
  /** Whether the target waits for capability detection or is being checked now; empty when neither. */
  capability_detection_state?: 'waiting' | 'checking' | null
  target_registry_name: string
  /** Saved, from the server's configuration, or Temporary. Absent for inner targets. */
  origin?: RegistryEntryOrigin | null
  binding?: TargetBinding
  /** Typed identity: class name, endpoint, model name, generation params, content hash. */
  identifier: TargetIdentifier
  capabilities?: TargetCapabilities | null
  /** Inclusive runtime bounds by option; missing entries mean unknown bounds, not lack of support. */
  generation_ranges?: Partial<Record<keyof RequestGenerationConfig, readonly [number, number]>> | undefined
  /** Effective replay support, including configured adapters and provider restoration. */
  supports_history_replay?: boolean | undefined
  /** Non-promoted constructor params, curated for display (e.g., RoundRobin weights). */
  target_specific_params?: Record<string, unknown> | null
  /** Inner targets for composite targets like RoundRobinTarget. */
  inner_targets?: TargetInstance[] | null
  /** True when only the requesting user, who created it, can see and use the target. */
  private?: boolean
  /** True when the target's API key or request headers can be updated in place. */
  allow_credential_updates?: boolean
  /** What PyRIT last observed about whether the target can be used; null until something shows it. */
  health?: TargetHealth | null
}

/** What PyRIT observed about whether a target can be used. */
export interface TargetHealth {
  status: 'healthy' | 'unhealthy' | 'inconclusive'
  /** Why the target is unhealthy; null when it isn't. */
  problem?: 'credentials_rejected' | 'not_found' | 'unreachable' | null
  /** Why the target has its status, in one sentence. */
  reason: string
  /** The provider's HTTP status, when there was one. */
  status_code?: number | null
  /** What showed it: a request through the target, or a health check's test request. */
  source?: 'request' | 'probe' | null
  observed_at: string
}

export interface TargetListResponse {
  items: TargetInstance[]
  pagination: PaginationInfo
}

export interface CreateTargetRequest {
  /** Registry name the target is registered under. */
  name: string
  type: string
  params: Record<string, unknown>
  auth_mode?: TargetAuthMode
  /** A server credential from the type's list to use as the key, with `auth_mode` 'api_key'. */
  server_credential?: string
  /** Save the target so it comes back after a restart. */
  persist?: boolean
  /** Makes the target visible to and usable by only its creator. */
  private?: boolean
  /** Lets the target's API key or request headers be updated later; defaults to true only when private. */
  allow_credential_updates?: boolean
}

/** A target to check before saving it, as a create request would give it. */
export interface TargetSaveabilityRequest {
  type: string
  params: Record<string, unknown>
  auth_mode?: TargetAuthMode
  /** A server credential from the type's list to use as the key, with `auth_mode` 'api_key'. */
  server_credential?: string
}

/** Whether an entry could be saved as asked, decided by the checks saving it runs. */
export interface SaveabilityResponse {
  /** Why it can't be saved, though it can be created without saving it; null if it can. */
  not_saveable_reason: string | null
}

// --- Initializers ---

export interface RegisteredInitializer {
  initializer_name: string
  initializer_type: string
  description: string
  required_env_vars: string[]
  supported_parameters: Parameter[]
}

/** A read-only initializer invocation from the active `.pyrit_conf`. */
export interface ConfiguredInitializerSetting {
  initializer_name: string
  parameters?: Record<string, unknown> | null
  /** Whether it runs in the background: the configuration's setting, or else the initializer's own. */
  background: boolean
  /** Position in the configuration file. Background initializers start after the others. */
  order_index: number
}

export interface InitializerSettingsResponse {
  /** Read-only initializers from the active `.pyrit_conf`, in the order it lists them. */
  configured: ConfiguredInitializerSetting[]
}

export interface ListRegisteredInitializersResponse {
  items: RegisteredInitializer[]
  pagination: PaginationInfo
}

export interface RegisterInitializerRequest {
  name: string
  script_content: string
}

export interface CustomInitializer {
  initializer_name: string
  script_content: string
  source: string
}

export interface CustomInitializerListResponse {
  source: string
  items: CustomInitializer[]
}

// --- Converters ---

export interface ConverterIdentifier {
  class_name: string
  class_module: string
  hash: string
  pyrit_version: string
  supported_input_types?: string[] | null
  supported_output_types?: string[] | null
  // Converter-specific constructor params are inlined at the top level.
  [key: string]: unknown
}

export interface ConverterInstance {
  parameters?: Parameter[]
  converter_id: string
  reconstructable?: boolean
  reconstruction_error?: string | null
  identifier: ConverterIdentifier
  is_llm_based?: boolean
  description?: string | null
  /** Saved, from the server's configuration, or Temporary. */
  origin?: RegistryEntryOrigin | null
}

export interface ConverterListResponse {
  items: ConverterInstance[]
}

export type CreateConverterRequest = {
  name: string
  type: string
} & ({
  params?: Record<string, unknown>
  source?: never
  /** Save the converter so it comes back after a restart. */
  persist?: boolean
} | {
  source: SourceInstanceSpec
  params?: never
  /** A copy made with `source` is always Temporary. */
  persist?: never
})

/** A converter to check before saving it, as a create request would give it. */
export interface ConverterSaveabilityRequest {
  type: string
  params: Record<string, unknown>
}

export interface SourceInstanceSpec {
  source_name: string
  source_hash: string
  params: Record<string, unknown>
  effective_hash?: string
}

export type ConverterSelection = string | SourceInstanceSpec

export interface TargetBinding {
  version: 1
  source_name: string
  source_hash: string
  temperature: number
  effective_hash: string
  capabilities?: TargetCapabilities | null
}

export interface UnregisteredTarget {
  identifier: TargetIdentifier
  capabilities: TargetCapabilities
  generation_ranges?: TargetInstance['generation_ranges']
}

export interface UnregisteredConverter {
  identifier: ConverterIdentifier
}

export interface TechniqueInstance {
  name: string
  description?: string | null
  attack_type: string
  tags: string[]
  uses_adversarial: boolean
  uses_default_adversarial_target: boolean
  identifier: ComponentIdentifier
  /** Supplied factory creation inputs, with live component credentials omitted. */
  creation_statement: string
  /** Whether the technique comes back after a restart. */
  origin?: RegistryEntryOrigin | null
}

export interface TechniqueTypeEntry {
  attack_type: string
  description: string
  parameters: Parameter[]
  supports_adversarial: boolean
  /** The adversarial prompt fields the attack uses; creation rejects the others. */
  adversarial_prompt_fields: EditableAdversarialPromptField[]
  supports_converters: boolean
}

export interface TechniqueListResponse {
  items: TechniqueInstance[]
  pagination: PaginationInfo
}

export interface TechniqueTypeResponse {
  items: TechniqueTypeEntry[]
}

export interface CreateTechniqueRequest {
  name: string
  /** Save the technique so it comes back after the backend restarts or is reinitialized. */
  persist?: boolean
  description?: string
  tags: string[]
  type: string
  params: Record<string, unknown>
  request_converters?: string[]
  response_converters?: string[]
  adversarial_chat?: string
  adversarial_system_prompt?: string
  adversarial_seed_prompt?: string
  adversarial_prompt_template?: string
}

/** A technique to check before saving it, as a create request would give it. */
export interface TechniqueSaveabilityRequest {
  type: string
  params: Record<string, unknown>
  request_converters?: string[]
  response_converters?: string[]
  adversarial_chat?: string
}

export interface SimulationSettings {
  num_turns?: number | null
  adversarial_chat_system_prompt?: string | null | undefined
  simulated_target_system_prompt?: string | null | undefined
  next_message_system_prompt?: string | null | undefined
  final_user_message?: string | null | undefined
}

export type SimulationChanges = Partial<SimulationSettings>

interface TechniqueSettingFields {
  description?: string | null
  params?: Record<string, unknown>
  request_converters?: ConverterSelection[] | null
  response_converters?: ConverterSelection[] | null
  adversarial_chat?: string | null
  adversarial_system_prompt?: string | null
  adversarial_seed_prompt?: string | null
  adversarial_prompt_template?: string | null
}

export interface TechniqueSettings extends TechniqueSettingFields {
  simulation?: SimulationSettings | null
}

export interface TechniqueChanges extends TechniqueSettingFields {
  simulation?: SimulationChanges | null
}

export interface TechniqueOverride {
  source_name: string
  source_identity: string
  changes: TechniqueChanges
  dependencies: Record<string, string>
  effective_identity?: string | null
}

export interface TechniqueConfiguration {
  source_name: string
  source_identity: string
  attack_type: string
  settings: TechniqueSettings
  parameters: Parameter[]
  editable_fields: string[]
  supplied_parameters: string[]
  read_only: Record<string, string>
  supports_prepended_conversation: boolean
  supports_prompt?: boolean
  prompt_templates?: Partial<Record<EditableAdversarialPromptField, TechniquePromptTemplate>>
}

export type EditableAdversarialPromptField = 'adversarial_system_prompt' | 'adversarial_seed_prompt' | 'adversarial_prompt_template'

export interface TechniquePromptTemplate {
  value: string
  /** Variables execution supplies to this prompt slot. */
  parameters: string[]
}

export interface TechniqueEditResponse {
  configuration: TechniqueConfiguration
  override: TechniqueOverride
}

export interface RegistryReferenceOption {
  name: string
  type: string
}

export interface Parameter {
  name: string
  /** Serialized type, retaining nullability, e.g. `int | None` or `list[str] | None`. */
  type_name: string
  required: boolean
  /** Scalar default renders as a display string; a list default renders as a list of display strings. */
  default?: string | string[] | null
  choices?: string[] | null
  is_list?: boolean
  /** Structured input variants mapped to their constructor parameters. */
  variants?: Record<string, Parameter[]> | null
  reference_type?: 'target' | 'converter' | 'scorer' | 'scenario' | 'source' | null
  /** Whether parameter controls must obscure the entered value. */
  sensitive?: boolean
  /** Whether parameter controls must preserve line breaks in the entered value. */
  multiline?: boolean
  /** Whether the value must be omitted when identity-based authentication is selected. */
  identity_conflicting?: boolean
  /** Whether a private copy keeps its source's value, because it sets where requests go or how they sign in. */
  copy_locked?: boolean
  description?: string | null
}

export interface ScorerTypeEntry {
  scorer_type: string
  parameters: Parameter[]
  is_llm_based: boolean
  supports_objective_scoring: boolean
  description?: string | null
}

export interface CreateScorerRequest {
  type: string
  name: string
  params: Record<string, unknown>
  register: true
  /** Save the scorer so it comes back after a restart; otherwise it's Temporary. */
  persist: boolean
}

export interface ScorerSaveabilityRequest {
  type: string
  params: Record<string, unknown>
}

export interface ConverterTypeEntry {
  converter_type: string
  supported_input_types: string[]
  supported_output_types: string[]
  parameters: Parameter[]
  is_llm_based: boolean
  description?: string | null
  /** Why a converter of this type can't be saved, or null when it can be. */
  not_saveable_reason?: string | null
}

export interface ConverterTypeListResponse {
  items: ConverterTypeEntry[]
}

export interface ConverterPreviewRequest {
  original_value: string
  converter_ids: string[]
  converter_specs?: Array<SourceInstanceSpec | null>
  original_value_data_type?: string
  start_token?: string
  end_token?: string
}

/** One converter stage of a `/converters/preview` pipeline run. */
export interface ConverterPreviewStep {  converter_id: string
  converter_type: string
  input_value: string
  input_data_type: string
  output_value: string
  output_data_type: string
  output_value_url?: string | null
  source?: SourceInstanceSpec | null
  identifier?: ConverterIdentifier | null
  provenance?: string | null
}

export interface ConverterPreviewResponse {
  original_value: string
  original_value_data_type: string
  converted_value: string
  converted_value_data_type: string
  converted_value_url?: string | null
  steps: ConverterPreviewStep[]
}

export type TargetAuthMode = 'api_key' | 'identity' | 'none'

/** A key kept on the server that users can pick for a target, and the only address it is sent to. */
export interface ServerCredentialChoice {
  name: string
  endpoint: string
}

export interface TargetTypeEntry {
  target_type: string
  parameters: Parameter[]
  supported_auth_modes: TargetAuthMode[]
  /** Auth modes a saved target of this type can use; empty when it can't be saved. */
  saveable_auth_modes?: TargetAuthMode[]
  /** Why a target of this type can't be saved. */
  not_saveable_reason?: string | null
  /** Server credentials a target of this type can use instead of a typed key. */
  server_credentials?: ServerCredentialChoice[]
  description?: string | null
}

export interface TargetTypeListResponse {
  items: TargetTypeEntry[]
}

// --- Attacks ---

export interface TargetInfo {
  target_type: string
  target_registry_name?: string | null
  identifier?: TargetIdentifier | null
  endpoint?: string | null
  model_name?: string | null
  identifier_hash: string
  binding?: TargetBinding | null
  capabilities?: TargetCapabilities | null
  supports_history_replay?: boolean | null
}

export type AttackTargetResolutionStatus =
  | 'idle'
  | 'unbound'
  | 'loading'
  | 'resolved'
  | 'explicit-mismatch'
  | 'unavailable'
  | 'ambiguous'
  | 'error'
  | 'legacy'

export type AttackOutcome = 'undetermined' | 'success' | 'failure' | 'error'

/** An attack's saved outcome, or where it is before one exists. */
export type AttackDisplayOutcome = AttackOutcome | 'in_progress' | 'preparing'

// Wire contracts from pyrit.models.analytics. The SDK selects and counts the cohort.
export type AttackAnalyticsDimensionName =
  | 'operation'
  | 'operator'
  | 'targeted_harm_category'
  | 'attack_type'
  | 'converter_type'
  | 'objective_target'
  | 'model'
  | 'scenario'
  | 'label'

export type AttackAnalyticsConverterDirection = 'request' | 'response'
export type AttackAnalyticsMatchMode = 'any' | 'all'

export type AttackAnalyticsDimension =
  | {
      readonly name: 'label'
      readonly label_key: string
      readonly converter_direction?: 'request'
    }
  | {
      readonly name: 'converter_type'
      readonly label_key?: null
      readonly converter_direction?: AttackAnalyticsConverterDirection
    }
  | {
      readonly name: Exclude<AttackAnalyticsDimensionName, 'label' | 'converter_type'>
      readonly label_key?: null
      readonly converter_direction?: 'request'
    }

/**
 * Absence keys cannot collide with literal values such as "Unknown" or "No converters".
 * Operation `value` keys are saved Operation IDs; `legacy_operation_name` keys are
 * names stored without an Operation ID and apply only to the Operation dimension.
 */
export type AttackAnalyticsValue =
  | { readonly kind: 'value' | 'legacy_operation_name'; readonly value: string }
  | { readonly kind: 'missing' | 'no_converters'; readonly value: null }

export interface AttackAnalyticsFilter {
  readonly dimension: AttackAnalyticsDimension
  readonly values: AttackAnalyticsValue[]
  readonly match_mode: AttackAnalyticsMatchMode
}

/** Separate predicates are ANDed, including repeated dimensions. Bounds are [after, before). */
export interface AttackAnalyticsFilters {
  readonly dimensions: AttackAnalyticsFilter[]
  readonly outcomes: AttackOutcome[]
  readonly updated_after?: string | null
  readonly updated_before?: string | null
}

/** SDK-computed proportions in [0, 1]. A null rate has no available denominator. */
export interface OutcomeStatistics {
  readonly success_rate: number | null
  /** Serialized read-only alias of success_rate, not a separately calculated value. */
  readonly success_rate_decided: number | null
  readonly success_rate_all: number | null
  readonly total_decided: number
  readonly successes: number
  readonly failures: number
  readonly undetermined: number
  readonly errors: number
  readonly total_results: number
  readonly decided_share: number | null
  readonly outcome_shares: Readonly<Record<AttackOutcome, number>>
}

export type AttackAnalyticsStatistics = OutcomeStatistics

export interface AttackAnalyticsQuery {
  readonly filters?: AttackAnalyticsFilters
  readonly group_by?: AttackAnalyticsDimension
  readonly compare_by?: AttackAnalyticsDimension | null
  readonly group_limit?: number | undefined
  readonly group_offset?: number | undefined
  readonly axis_limit?: number
  readonly result_limit?: number
}

export interface AttackAnalyticsResultsQuery {
  readonly filters?: AttackAnalyticsFilters
  readonly cursor?: string | null
  readonly limit?: number
}

/** The SDK excludes this exact dimension's predicates, keeping all other filters. */
export interface AttackAnalyticsFacetQuery {
  readonly dimension: AttackAnalyticsDimension
  readonly filters?: AttackAnalyticsFilters
  readonly search?: string
  /** Full LIKE pattern instead of literal search (% and _, / escaping). */
  readonly search_pattern?: string
  readonly offset?: number
  readonly limit?: number
}

export interface AttackAnalyticsOption {
  readonly key: AttackAnalyticsValue
  /** Presentation only. Saved target keys are behavioral hashes; scenario keys are saved run IDs. */
  readonly label: string
}

export interface AttackAnalyticsGroup extends AttackAnalyticsOption {
  readonly statistics: OutcomeStatistics
  readonly drilldown_filters: AttackAnalyticsFilter[]
}

export interface AttackAnalyticsCell {
  readonly row: AttackAnalyticsValue
  readonly column: AttackAnalyticsValue
  readonly statistics: OutcomeStatistics
  readonly drilldown_filters: AttackAnalyticsFilter[]
}

export interface AttackAnalyticsResultRow {
  readonly attack_result_id: string
  readonly objective_preview: string
  readonly outcome: AttackOutcome
  readonly updated_at: string
  readonly operation: string | null
  /** Lowercase saved Operation ID. Null with a non-null `operation` marks legacy activity saved with only a name. */
  readonly operation_id: string | null
  readonly operator: string | null
  readonly attack_type: string | null
  readonly target_model: string | null
  /** Content hash for inspection, not the behavioral key used by target filters. */
  readonly target_identifier_hash: string | null
  readonly scenario_result_id: string | null
  readonly targeted_harm_categories: string[]
  readonly request_converters: string[]
  readonly response_converters: string[]
  readonly labels: Record<string, string>
}

export interface AttackAnalyticsResults {
  readonly items: AttackAnalyticsResultRow[]
  readonly has_more: boolean
  readonly next_cursor: string | null
  readonly computed_at: string
}

export interface AttackAnalyticsFacets {
  readonly items: AttackAnalyticsOption[]
  readonly has_more: boolean
  readonly next_offset: number | null
  readonly computed_at: string
}

/** Later result-page reads must not replace the report or advance its freshness. */
export interface AttackAnalyticsReport {
  readonly filters: AttackAnalyticsFilters
  readonly group_by: AttackAnalyticsDimension
  readonly compare_by: AttackAnalyticsDimension | null
  readonly summary: OutcomeStatistics
  readonly outcome_filter_applied: boolean
  readonly groups_overlap: boolean
  readonly drilldown_unavailable_reason: string | null
  readonly groups: AttackAnalyticsGroup[]
  readonly has_more_groups: boolean
  readonly next_group_offset: number | null
  readonly rows: AttackAnalyticsOption[]
  readonly columns: AttackAnalyticsOption[]
  readonly cells: AttackAnalyticsCell[]
  readonly axes_truncated: boolean
  readonly results: AttackAnalyticsResults
  readonly computed_at: string
  readonly warnings: string[]
}

export type AttackAnalyticsChart = 'outcomes' | 'success-rate' | 'heatmap'
export type AttackAnalyticsHeatmapMetric = 'success_rate' | 'total_results'
export type AttackAnalyticsDenominator = 'decided' | 'all'

/** Browser presentation state. Inactive axes and denominator choices do not affect API requests. */
export interface AttackAnalyticsViewState {
  readonly filters: AttackAnalyticsFilters
  readonly groupBy: AttackAnalyticsDimension
  readonly heatmapRow: AttackAnalyticsDimension
  readonly heatmapColumn: AttackAnalyticsDimension
  readonly chart: AttackAnalyticsChart
  readonly heatmapMetric: AttackAnalyticsHeatmapMetric
  readonly denominator: AttackAnalyticsDenominator
}

export interface AttackSummary {
  attack_result_id: string
  conversation_id: string
  attack_type: string
  attack_specific_params?: Record<string, unknown> | null
  objective: string
  target?: TargetInfo | null
  target_unbound?: boolean
  converters: string[]
  outcome?: AttackOutcome | null
  automated_score?: BackendScore | null
  human_score?: BackendScore | null
  chat_scorer?: RegisteredComponentReference | null
  chat_scorer_inherited?: boolean
  execution_read_only?: boolean
  /** The attack is still running in a scan; its result is not saved yet. */
  in_progress?: boolean
  /** The scan run that produced this attack; null outside a scan. */
  scenario_result_id?: string | null
  manual_continuation?: ManualContinuation | null
  last_score?: BackendScore | null
  last_response?: BackendMessagePiece | null
  last_message_preview?: string | null
  message_count: number
  related_conversation_ids: string[]
  operator?: string | null
  operation?: string | null
  operation_id?: string | null
  /** The saved Operation's current name, or the historical name of legacy activity. */
  operation_name?: string | null
  related_conversations?: Array<{
    conversation_id: string
    conversation_type: 'adversarial' | 'preparation' | 'pruned' | 'score' | 'converter'
    description?: string | null
  }>
  labels: Record<string, string>
  created_at: string
  updated_at: string
}

/** Initial Chat metadata; reference membership does not depend on loading a sidebar page. */
export interface AttackMetadata extends Pick<AttackSummary,
  | 'attack_result_id' | 'conversation_id' | 'objective' | 'labels' | 'operator' | 'operation_id' | 'operation_name'
  | 'target' | 'target_unbound' | 'outcome' | 'automated_score' | 'human_score'
  | 'chat_scorer' | 'chat_scorer_inherited' | 'manual_continuation' | 'in_progress' | 'scenario_result_id'
> {
  readonly execution_read_only: boolean
  readonly last_response_message_piece_id: string | null
  /** Number of pruned references; excludes the main conversation. */
  readonly related_conversation_count: number
  readonly selected_conversation_id: string
  readonly selected_conversation_valid: boolean
}

export interface CreateAttackRequest {
  target_registry_name?: string | undefined
  target_binding?: TargetBinding
  /** The attack goal, independent of the ManualAttack strategy type. */
  objective?: string | null | undefined
  /** @deprecated Use objective. Non-null name and objective must match if both are supplied. */
  name?: string
  chat_scorer?: RegisteredComponentReference | null
  operator?: string
  operation_id?: string
  labels?: Record<string, string> | undefined
  source_conversation_id?: string
  cutoff_index?: number
  system_prompt?: string
  prepended_conversation?: PrependedMessageRequest[]
}

export interface UpdateAttackRequest {
  outcome?: 'undetermined' | 'success' | 'failure' | 'error'
  objective?: string
  expected_objective?: string
  chat_scorer?: RegisteredComponentReference | null
  default_chat_scorer?: RegisteredComponentReference | null
}

export type ConversationDraftRole = 'system' | 'user' | 'simulated_assistant' | 'simulated_tool' | 'developer'

export interface ConversationDraftPiece extends MessagePieceRequest {
  readonly draftId: string
  previewUrl?: string | undefined
  /** Display-only URL for media `converted_value` (signed for blob storage); never sent. */
  convertedPreviewUrl?: string | undefined
  filename?: string | undefined
  file?: File | undefined
}

export interface ConversationSaveInput {
  initialConverters?: ChatConverterSnapshot | undefined
  sourcePieceIds?: string[] | undefined
  messages: ConversationDraftMessage[]
  objective: string
  initialObjective: string
  target: TargetInstance | null
  sourceAttackId: string | null
  sourceConversationId: string | null
  labels?: Record<string, string> | undefined
  baselineMessages?: ConversationDraftMessage[] | undefined
  baselineTargetKey?: string | null | undefined
  unsavedImport?: boolean | undefined
  pendingPromptId?: string | undefined
}

export interface NewAttackContext {
  generation: string
  ready: boolean
  labels?: Record<string, string> | undefined
  operationId?: string | null
  chatScorer?: RegisteredComponentReference | null | undefined
  chatScorerExplicit?: boolean
}

export interface ConvertedFileChip {
  name: string
  url: string
  iconKind: 'image' | 'audio' | 'video' | 'file'
}

export interface ConversationDraftMessage extends MessageRequest {
  readonly id: string
  role: ConversationDraftRole
  pieces: ConversationDraftPiece[]
}

export interface SaveConversationRequest {
  save_id: string
  chat_scorer?: RegisteredComponentReference | null
  default_chat_scorer?: RegisteredComponentReference | null
  destination: 'same_attack' | 'new_attack'
  attack_result_id?: string | undefined
  source_attack_result_id?: string | undefined
  source_conversation_id?: string | undefined
  expected_objective?: string | undefined
  objective?: string | undefined
  target_registry_name?: string | undefined
  target_binding?: TargetBinding
  operator?: string | undefined
  operation_id?: string | undefined
  labels?: Record<string, string> | undefined
  messages: MessageRequest[]
  reuse_unsent_conversation?: boolean
  expected_source_piece_ids?: string[]
}

export interface CreateAttackResponse {
  attack_result_id: string
  conversation_id: string
  created_at: string
}

// --- Messages ---

/** ScoreView payload returned by the backend. */
export interface BackendScore {
  id: string
  message_piece_id: string
  scorer_type: string
  scorer_class_identifier?: ComponentIdentifier | null
  score_type: string
  score_value?: string | null
  status?: string
  is_objective_score?: boolean
  score_category?: string[] | null
  score_rationale?: string | null
  timestamp: string
}

export interface ApplyChatScorerRequest {
  conversation_id: string
  response_id: string
  scorer: RegisteredComponentReference
  objective: string
}

export interface ApplyChatScorerResponse {
  conversation_id: string
  score: BackendScore
  reused: boolean
}

/** Result of the latest Apply scorer request, shown in the scorer pane. */
export interface ApplyScorerStatus {
  intent: 'info' | 'error'
  message: string
}

export type PromptResponseError = 'blocked' | 'none' | 'processing' | 'empty' | 'unknown'

export interface ComponentIdentifier {
  class_name: string
  class_module: string
  hash: string
  eval_hash?: string | null
  pyrit_version?: string
  children?: Record<string, ComponentIdentifier | ComponentIdentifier[]>
  attributes?: Record<string, unknown>
  [parameter: string]: unknown
}

export interface ManualScoreInput {
  value: boolean
  rationale: string
  update_attack: boolean
}

export type ManualScoreRequest = ManualScoreInput & {
  attack_result_id: string
  message_id: string
}

/** Score enriched with message-piece presentation fields for transcript rendering. */
export interface DisplayScore extends BackendScore {
  pieceIndex: number
  pieceType: string
  sourceLabel: string
}

/** Message-score fields displayed by ScoreDetails. */
export interface ScoreSummary {
  scorer: string
  value?: string | null | undefined
  status?: string | undefined
  rationale?: string | null | undefined
  categories?: string[] | null | undefined
  isObjective?: boolean | undefined
}

export interface BackendMessagePiece {
  id: string
  sequence?: number
  role?: string
  timestamp?: string
  original_value_data_type: string
  converted_value_data_type: string
  original_value?: string | null
  original_value_url?: string | null
  original_value_mime_type?: string | null
  converted_value: string
  converted_value_url?: string | null
  converted_value_mime_type?: string | null
  original_filename?: string | null
  converted_filename?: string | null
  prompt_metadata?: Record<string, unknown> | null
  converter_identifiers?: Array<Record<string, unknown>>
  scores: BackendScore[]
  response_error: PromptResponseError
  response_error_description?: string | null
}

export interface BackendMessage {
  turn_number: number
  role: string
  message_pieces: BackendMessagePiece[]
  created_at: string
}

export interface TargetResponseStatus {
  response_error: PromptResponseError
  request_turn_number: number
  response_turn_number: number
}

export interface ConversationMessagesResponse {
  automated_score?: BackendScore | null
  scoring_failure?: ScoringFailure | null
  /** Outcome for the latest response; a human score overrides the attack. */
  outcome?: AttackOutcome | null
  latest_response_id?: string | null
  conversation_id: string
  messages: BackendMessage[]
  target_response_status: TargetResponseStatus | null
  pagination?: PaginationInfo | null
  partial_message_sequences?: number[]
}

export interface MessagePieceRequest {
  data_type: string // 'text' | 'image_path' | 'audio_path' | 'video_path' | 'binary_path'
  original_value: string
  converted_value?: string | undefined
  converted_value_data_type?: string | undefined
  applied_converter_ids?: string[] | undefined
  applied_converter_provenance?: Array<string | null> | undefined
  mime_type?: string | undefined
  original_prompt_id?: string
  source_piece_id?: string | undefined
  prompt_metadata?: Record<string, unknown> | undefined
}

export interface MessageRequest {
  role: string // 'system' | 'user' | 'assistant'
  pieces: MessagePieceRequest[]
}

export type PrependedMessageRequest = MessageRequest

/**
 * Ordered converter stack applied to specific pieces of a message.
 * `indexes_to_apply` targets exact piece indexes; `prompt_data_types_to_apply`
 * targets every piece of the listed data types.
 */
export interface ConverterConfigurationRequest {
  converter_ids: string[]
  indexes_to_apply?: number[]
  prompt_data_types_to_apply?: string[]
}

export interface AddMessageRequest extends MessageRequest {
  send: boolean
  target_registry_name?: string
  target_binding?: TargetBinding
  request_converter_configurations?: ConverterConfigurationRequest[]
  response_converter_configurations?: ConverterConfigurationRequest[]
  start_token?: string
  end_token?: string
  target_conversation_id: string
}

export interface LabelOptionsResponse {
  source: string
  operators?: string[]
  operations?: string[]
  labels: Record<string, string[]>
}

export interface AddMessageResponse {
  attack: AttackSummary
  messages: ConversationMessagesResponse
}

export type RepeatConversionMode = 'shared' | 'per_branch'

export interface MessageSendRequest extends AddMessageRequest {
  send: true
  target_registry_name: string
  submission_id: string
  count?: number
  request_converter_mode?: RepeatConversionMode
}

export interface MultiSendOptions {
  count: number
  requestConverterMode: RepeatConversionMode
}

export interface MessageSendConversation {
  conversation_id: string
  request_turn_number: number | null
  target_invoked?: boolean
  state: 'queued' | 'preparing' | 'sending' | 'finalizing' | 'completed' | 'failed' | 'interrupted'
  error: string | null
  failure_stage: 'preparation' | 'sending' | 'finalization' | 'interrupted' | null
  scoring_error?: string | null
  is_scoring?: boolean
}

export interface MessageSendStatus extends MessageSendConversation {
  send_id: string
  attack_result_id: string
  count?: number
  conversations?: MessageSendConversation[]
}

export interface MessageSendObservation {
  readProgress: (refresh?: boolean) => Promise<MessageSendStatus>
  readAttack: (refresh?: boolean) => Promise<AttackSummary>
}

export interface AttackListResponse {
  items: AttackSummary[]
  pagination: PaginationInfo
}

// --- Conversations ---

export interface ConversationSummary {
  conversation_id: string
  conversation_type?: 'main' | 'pruned'
  message_count: number
  last_message_preview?: string | null
  created_at?: string | null
}

export interface AttackConversationsResponse {
  attack_result_id: string
  main_conversation_id: string
  conversations: ConversationSummary[]
  pagination?: PaginationInfo | null
  total_count?: number | null
}

/** Read-only display references may lack saved-result counts and a main conversation. */
export interface ConversationReferenceView extends Omit<ConversationSummary, 'message_count'> {
  message_count: number | null
}

export interface AttackConversationReferencesView extends Omit<AttackConversationsResponse, 'main_conversation_id' | 'conversations'> {
  main_conversation_id: string | null
  conversations: ConversationReferenceView[]
}

export type ReadAttackConversationReferences = (
  attackResultId: string, params?: ConversationPageParams,
) => Promise<AttackConversationReferencesView>


export interface CreateConversationRequest {
  source_conversation_id?: string
  cutoff_index?: number
}

export interface CreateConversationResponse {
  conversation_id: string
  created_at: string
}

export interface ChangeMainConversationResponse {
  attack_result_id: string
  conversation_id: string
}

/** How freely a license lets a dataset be used; the library derives it from the SPDX ID unless the provider declares it. */
export type DatasetLicenseKind =
  | 'permissive'
  | 'attribution'
  | 'share_alike'
  | 'non_commercial'
  | 'restricted'
  | 'unknown'

/** Wire shape of `pyrit.models.DatasetLicense`: the license a dataset's source states. */
export interface DatasetLicense {
  spdx_id: string | null
  name: string
  kind: DatasetLicenseKind
  url: string | null
}

/** Wire shape of `pyrit.models.DatasetPaper`: the paper that introduces a dataset. */
export interface DatasetPaper {
  url: string
  title: string | null
}

export interface DatasetProviderInfo {
  description: string | null
  source_url: string | null
  /** Null when the provider declares none, shown as "Not declared". */
  license: DatasetLicense | null
  paper: DatasetPaper | null
  access_url: string | null
  required_environment_variables: string[]
  modalities: string[]
  harm_categories: string[]
  size: string[]
  load_time: string[]
  unavailable_reason: string | null
}

/**
 * Wire shape of `DatasetInfo` from `GET /api/datasets`.
 * Null counts mean the total is unknown, not zero.
 */
export interface DatasetInfo {
  /** Display name; `(unnamed)` for the seeds stored without a dataset name. */
  name: string
  /** The `dataset_name` other requests take; null for the seeds stored without a dataset name, which requests send empty. */
  dataset_name: string | null
  loaded: boolean
  provider_available: boolean
  provider?: DatasetProviderInfo | null
  origins?: string[]
  seed_group_count: number | null
  seed_pieces: number | null
  objectives: number | null
  /** Rows with an objective, rows without one, and seeds beyond each row's first; the library counts them. */
  objective_rows: number | null
  prompt_rows: number | null
  /** Counted only in a list requested for one `dataset_name`; null in the full catalog. */
  attached_prompts: number | null
  /** Stored seed types; the seed-type filter offers only these. */
  seed_types: SeedType[]
  modalities: string[]
  modality_aliases?: Readonly<Record<string, string>>
  harm_categories: string[]
  has_unlabeled_harm_categories: boolean
  /** Authors and groups the stored seeds name, earliest-added first; read only for one `dataset_name`. */
  authors?: string[] | null
  groups?: string[] | null
  /** When the first stored seed was added (ISO 8601); read only for one `dataset_name`. */
  first_added_at?: string | null
}

/** Wire shape of `DatasetListResponse` from `GET /api/datasets`. */
export interface DatasetListResponse {
  items: DatasetInfo[]
}

/** Wire shape of `DatasetsDifferingFromPackagedResponse` from `GET /api/datasets/differing-from-packaged`. */
export interface DatasetsDifferingFromPackagedResponse {
  /** The checked stored datasets whose stored copy differs from the version this PyRIT build installs. */
  names: string[]
}

/** Stored seed kinds accepted by the dataset seed browser. */
export type SeedType = 'prompt' | 'objective' | 'simulated_conversation'

/** Stored prompt data types. Media previews use `value_url`; the stored value stays a reference. */
export type PromptDataType =
  | 'text'
  | 'image_path'
  | 'audio_path'
  | 'video_path'
  | 'binary_path'
  | 'url'
  | 'reasoning'
  | 'error'
  | 'function_call'
  | 'tool_call'
  | 'function_call_output'

export type ChatMessageRole =
  | 'system'
  | 'user'
  | 'assistant'
  | 'simulated_assistant'
  | 'tool'
  | 'simulated_tool'
  | 'developer'

/** How a seed entered memory. Unknown stays unknown; it is not inferred. */
export type SeedOrigin = 'local' | 'remote' | 'generated' | 'user' | 'unknown'

/** One typed objective condition. Extra fields stay on the object for inspection. */
export interface SeedCondition {
  condition_type: string
  [key: string]: unknown
}

/**
 * Wire shape of `SeedRecord` from the seed-group detail endpoint.
 * This is stored inspection data, not an executable seed.
 */
export interface SeedRecord {
  id: string
  seed_type: SeedType
  value: string
  value_sha256: string | null
  /**
   * Client-fetchable media URL (`/api/media` or a signed blob URL).
   * A non-URL or a missing field means the file cannot be previewed.
   * `value` remains the stable stored reference.
   */
  value_url?: string | null | undefined
  data_type: PromptDataType
  name: string | null
  dataset_name: string | null
  origin: SeedOrigin
  harm_categories: string[] | null
  description: string | null
  authors: string[] | null
  groups: string[] | null
  source: string | null
  date_added: string
  added_by: string
  metadata: Record<string, unknown> | null
  prompt_group_id: string | null
  sequence: number | null
  role: ChatMessageRole | null
  parameters: string[] | null
  conditions: SeedCondition[] | null
  response_json_schema: Record<string, unknown> | null
  is_general_technique?: boolean
}

/** An image, audio, or video seed a row shows beside its preview. */
export interface SeedPreviewMedia {
  id: string
  data_type: PromptDataType
  value_url: string | null
}

/** Wire shape of `SeedGroupSummary`: one stored seed group from `GET /api/datasets/seeds`. */
export interface SeedGroupSummary {
  /** The seed group's dataset; null for the seeds stored without a dataset name. */
  dataset_name: string | null
  group_id: string
  name: string | null
  /** Up to 500 characters, or a type label. */
  preview: string
  /** Whether the preview was shortened. */
  preview_truncated: boolean
  /** The seed the preview shows: the objective, or else the first prompt. */
  preview_seed_id: string | null
  /** The seed type of the seed the preview shows. */
  preview_seed_type: SeedType | null
  /** Media in the same turn as a previewed prompt. */
  preview_media: SeedPreviewMedia[]
  modalities: string[]
  seed_types: string[]
  piece_count: number
  objective_count: number
  /** Seeds beyond the previewed one and preview_media. */
  attached_prompts: number
  /** How many turns the seed group sends: the distinct sequences of its prompt seeds. */
  turn_count: number
  harm_categories: string[]
  has_unlabeled_harm: boolean
  /** Names this exact version of the seed group, for an exact list. */
  fingerprint: string
  /** With `editable`: the row's seeds, ready to submit; stored media values are `retain:` handles. */
  editable_seeds?: EditableSeed[] | null
}

/**
 * A stored seed as `POST /api/datasets` accepts it back. Fields the editor doesn't show are
 * resubmitted unchanged, so they stay on the object.
 */
export interface EditableSeed {
  id: string
  seed_type: SeedType
  data_type: PromptDataType
  value?: string
  role?: ChatMessageRole | null
  sequence?: number
  num_turns?: number
  harm_categories?: string[] | null
  prompt_group_id?: string | null
  [field: string]: unknown
}

/** Wire shape of `SeedGroupListResponse`. `total` counts matching seed groups. */
export interface SeedGroupListResponse {
  items: SeedGroupSummary[]
  pagination: PaginationInfo
  total: number
  /** With `editable`: the dataset's version, which an update must name. */
  version?: string | null
}

/** Wire shape of `SeedGroupDetailResponse`, including stored members in server order. */
export interface SeedGroupDetailResponse extends SeedGroupSummary {
  members: SeedRecord[]
  /** With `editable`: the dataset's version, which an update must name. */
  version?: string | null
}

/** The JSON manifest of `POST /api/datasets`; `upload:<part>` values name the request's file parts. */
export interface DatasetManifest {
  name: string
  mode: 'create' | 'update'
  expected_version?: string
  seeds: Record<string, unknown>[]
  delete_seed_ids?: string[]
}

/** One written seed of `DatasetMutationResponse`, at its index in the manifest. */
export interface DatasetSeedResult {
  index: number
  id: string
  /** The row the seed belongs to, as `GET /api/datasets/seeds` lists it. */
  group_id: string
  operation: 'added' | 'updated'
}

/** Wire shape of a committed `POST /api/datasets`; an update adds the written seeds and the new version. */
export interface DatasetMutationResponse {
  name: string
  seed_pieces: number
  seed_group_count: number
  /** False after an update deleted the dataset's last seed. */
  dataset_exists?: boolean
  version?: string | null
  seeds?: DatasetSeedResult[]
}

/** Query for `GET /api/datasets/seeds`. Facet arrays are repeated singular parameters. */
export interface SeedGroupListParams {
  /** The dataset's name; empty for the seeds stored without a dataset name. */
  dataset_name: string
  limit?: number
  cursor?: string
  search?: string
  /** Full LIKE pattern instead of literal search (% and _, / escaping). */
  value_pattern?: string
  modality?: readonly string[]
  seed_type?: readonly SeedType[]
  harm_category?: readonly string[]
  /** Adds each row's `editable_seeds` and the dataset's `version`. */
  editable?: boolean
}

// --- Scenarios ---

export type SeedGroupLimit = number | 'all'

/** Stored datasets a run draws seed groups from, and how many it keeps. An unset field takes the scenario's default. */
export interface SeedGroupQuery {
  dataset_names?: string[] | null
  /** An empty list keeps every harm category. */
  harm_categories?: string[] | null
  /** An empty list keeps every data type. */
  data_types?: string[] | null
  max_seed_groups?: SeedGroupLimit | null
}

/** One stored seed group, in the version the user was shown. */
export interface StoredSeedGroupReference {
  dataset_name: string | null
  group_id: string
  fingerprint: string
}

/** One turn of a typed seed group: text, media, or both. */
export interface SeedGroupInputTurn {
  role?: 'user' | 'assistant' | 'system'
  text?: string | null
  media?: { data_type: PromptDataType; value: string; mime_type?: string | null }[]
}

/** A seed group typed in the form. It is saved with the run, not in a dataset. */
export interface SeedGroupInput {
  objective: string
  harm_categories?: string[]
  turns?: SeedGroupInputTurn[]
}

/** One entry of an exact selection: a stored seed group or a typed one. */
export type SeedGroupSelectionEntry = StoredSeedGroupReference | SeedGroupInput

/** New seed groups to write when a scan starts. They are saved with the scan, not in a dataset. */
export interface SeedGroupGenerationRequest {
  generator: string
  /** The generator's own settings, in its own shape. */
  request: Record<string, unknown>
  /** The target for each of the generator's roles. A required role left out uses the scan's adversarial target. */
  targets?: Record<string, string>
}

/** A query that seed groups are drawn from, a generator that writes them, or a list of seed groups that all run. */
export type ScenarioSeedGroups = SeedGroupQuery | SeedGroupGenerationRequest | SeedGroupSelectionEntry[]

/** One entry of an exact selection that the server can't use as given. */
export interface SeedGroupSelectionProblem {
  /** Position of the entry in `seed_groups`. */
  index: number
  /** `stale` means that the stored seed group changed, so its latest version can be used instead. */
  code?: string
  detail: string
}

/** One seed group that a technique, the baseline, or the scenario won't run as given. */
export interface SeedGroupIssue {
  /** Position of the seed group in the list or page the answer is about. */
  index: number
  /** Null when the scenario itself refuses the seed group. */
  technique: string | null
  outcome: 'skipped' | 'adapted' | 'rejected'
  reason: string
}

/** Query for `POST /api/scenarios/catalog/{scenario}/seed-groups/search`: scan settings and filters. */
export interface ScenarioSeedGroupSearchRequest extends Omit<ScenarioRunSizeEstimateRequest, 'seed_groups'> {
  dataset_names: string[]
  search?: string
  seed_types?: SeedType[]
  harm_categories?: string[]
  data_types?: string[]
  limit?: number
  cursor?: string
  /** List the rows this scan rejects, which the page leaves out by default. */
  include_rejected?: boolean
}

/** A page of stored seed groups, with the issues an exact list of them has. */
export interface ScenarioSeedGroupSearchResponse extends SeedGroupListResponse {
  seed_group_issues: SeedGroupIssue[]
}

export interface SeedGroupDrawDatasetReport {
  name: string
  checked_count: number
  kept_count: number
  nothing_checked_reason: string | null
}

export interface SeedGroupDrawReport {
  checked_count: number
  kept_count: number
  max_seed_groups: SeedGroupLimit
  reached_check_limit: boolean
  datasets: SeedGroupDrawDatasetReport[]
  skip_reasons: { reason: string; count: number }[]
  techniques_without_compatible_seed_groups: string[]
  techniques_left_out_by_maximum: string[]
}

export interface ScenarioDatasetOptions {
  mode: 'any' | 'subset' | 'fixed'
  allowed_names: string[]
  /** The fewest named datasets a run needs, when the scenario has no usable defaults. */
  min_selected?: number | null
  max_selected?: number | null
  total_limit: boolean
  supports_overrides: boolean
  filters: boolean
  /** Only the scenario's own datasets and stored datasets that may pass its checks are offered. */
  compatible_only?: boolean
}

export interface ScenarioDatasetSettings {
  /** Datasets the scenario reads in full, whatever is selected. */
  required_datasets: string[]
  dataset_names: string[]
  harm_categories: string[]
  data_types: string[]
  max_seed_groups: SeedGroupLimit
}

/** The datasets to offer for one scenario, from `GET /api/scenarios/catalog/{name}/datasets`. */
export interface ScenarioCompatibleDatasetListResponse extends DatasetListResponse {
  /** Stored datasets left out because their contents don't meet the scenario's requirements. */
  incompatible_dataset_names?: string[]
  /** The listed datasets to search for the seed groups of an exact list. */
  searchable_dataset_names?: string[]
}

export interface ScenarioDatasetLoadResponse {
  settings: ScenarioDatasetSettings
  items: DatasetInfo[]
}

export interface RegisteredScenario {
  supports_objective_scorer?: boolean
  /** Maximum resolved concrete techniques, excluding baseline. Omitted/null means unrestricted. */
  max_concrete_techniques?: number | null
  scenario_name: string
  /** Built-in package that groups the scenario, such as `garak`; null for scenarios registered elsewhere. */
  module?: string | null
  scenario_type: string
  scenario_version: number
  description: string
  description_markdown: string
  default_technique: string
  default_techniques: string[]
  aggregate_techniques: string[]
  aggregate_technique_expansions: Record<string, string[]>
  all_techniques: string[]
  technique_summaries: ScenarioTechniqueSummary[]
  default_datasets: string[]
  dataset_options?: ScenarioDatasetOptions
  dataset_defaults?: ScenarioDatasetSettings
  /** Whether the scenario can run an exact list of seed groups, and how many it can hold. */
  exact_selection: { unsupported_reason: string | null; max_seed_groups: number }
  /** The generators that can write seed groups for the scenario when a scan starts, by name. */
  seed_group_generators: string[]
  /** Whether the scenario writes its own seed groups, from its parameters, unless a scan names datasets. */
  generates_default_seed_groups: boolean
  baseline_policy: 'enabled' | 'disabled' | 'forbidden'
  include_baseline_by_default: boolean
  uses_default_adversarial_target: boolean
  supported_parameters: Parameter[]
  /** All declared names, including opaque inputs with dedicated controls. */
  supported_parameter_names: string[]
  default_run_size: ScenarioRunSizeEstimateResponse
  /** What the scenario requires from each role of a run, described by the library. */
  requirements?: ScenarioRequirementsSummary
}

/** One requirement, described as a lowercase phrase that completes "with ...". */
export interface RequirementSummary {
  name: string
  description: string
}

/** What a scenario requires from each role of a run; an empty list requires nothing. */
export interface ScenarioRequirementsSummary {
  objective_target: RequirementSummary[]
  seed_group: RequirementSummary[]
  /** Groups that fail these are left out of the baseline; they don't block a run. */
  baseline_seed_group: RequirementSummary[]
  objective_scorer: RequirementSummary[]
  /** May apply only to certain techniques. */
  adversarial_chat: RequirementSummary[]
  required_techniques: RequirementSummary[]
}

export interface ScenarioTechniqueSummary {
  name: string
  description: string | null
  tags: string[]
  identifier?: ComponentIdentifier | null
}

export interface ListRegisteredScenariosResponse {
  items: RegisteredScenario[]
  pagination: PaginationInfo
}

/** A built-in scenario package, such as Garak, that groups related scenarios on the Launch tab. */
export interface ScenarioModule {
  /** Package name; scenario names in it start with `<name>.`. */
  name: string
  display_name: string
  description: string
}

export interface ListScenarioModulesResponse {
  /** Sorted by display name. */
  items: ScenarioModule[]
}

/**
 * A saved, portable scenario configuration.
 *
 * Every optional field is tri-state: absent means "use the scenario's own default",
 * so a preset only pins what the author deliberately chose. It carries no target,
 * Operation attribution, concurrency, retries or labels — those are decided when the
 * preset is launched.
 */
export interface ScenarioPreset {
  name: string
  scenario_name: string
  description?: string | null
  /** Who created the preset. Descriptive only; never used to authorize a read or a write. */
  author?: string | null
  /**
   * Legacy listing hint the GUI no longer reads. Absent means listed.
   * A hidden preset still runs through the suites that reference it.
   */
  show_in_scanner?: boolean
  techniques?: string[] | null
  /** Which datasets to draw from and how many seed groups, or what to generate. Omit to use the scenario's default. */
  seed_groups?: SeedGroupQuery | SeedGroupGenerationRequest | null
  include_baseline?: boolean | null
  scenario_params?: Record<string, unknown> | null
  /** Launch values this preset supplies when the launch leaves them unset. Omit to use the scenario defaults. */
  launch_defaults?: ScenarioPresetLaunchDefaults | null
}

/**
 * Launch-owned values a preset may set, in portable form. A value chosen at launch replaces the
 * preset's value, and an absent value falls back to the scenario default.
 */
export interface ScenarioPresetLaunchDefaults {
  /** Registered objective scorer name, bound to this deployment's scorer of that name at launch. */
  objective_scorer?: string | null
}

/** One advisory problem found checking a preset against this deployment's registry. */
export interface PresetIssue {
  field: string
  message: string
}

/** One concrete technique a preset runs, with the converters the run applies to it, once per application. */
export interface PresetTechnique {
  name: string
  converters: string[]
}

export interface ScenarioPresetResponse {
  preset: ScenarioPreset
  /**
   * Whether a stored document or registering code contributed this preset. A
   * registered preset cannot be updated or deleted through the API.
   */
  origin: 'stored' | 'registered'
  /** Opaque document version; required to update the preset and sent when deleting it. Null when registered in code. */
  version: string | null
  /** Empty when the preset is runnable here. Never blocks a save. */
  issues: PresetIssue[]
  /**
   * The preset's named objective scorer bound to this deployment's current registration.
   * Null when it names none, its scenario cannot use one, or the name is not registered here.
   */
  objective_scorer?: RegisteredComponentReference | null
  /**
   * The techniques a run of this preset executes, in run order, as the server resolves them;
   * the scenario's defaults when the preset pins none. Null when the preset doesn't resolve here,
   * which `issues` explains.
   */
  resolved_techniques?: PresetTechnique[] | null
  /**
   * How much this preset runs with its own techniques, datasets, and limits.
   * List responses fill this in only when estimates are explicitly requested
   * (off by default); it stays null for a preset this deployment cannot resolve.
   */
  run_size?: ScenarioRunSizeEstimateResponse | null | undefined
}

export interface ScenarioPresetListResponse {
  source: string
  items: ScenarioPresetResponse[]
}

export interface UpdateScenarioPresetRequest {
  preset: ScenarioPreset
  expected_version: string
}

export interface ScenarioSuiteEntry {
  entry_id: string
  preset_name: string
}

/**
 * A user-authored, ordered collection of scenario preset references.
 *
 * The GUI calls a suite a "preset" and each scenario preset inside it a "scenario";
 * the API and storage keep the suite and preset names.
 */
export interface ScenarioSuite {
  name: string
  schema_version: number
  description?: string | null
  /** Who created the suite. Descriptive only; never used to authorize a read or a write. */
  author?: string | null
  entries: ScenarioSuiteEntry[]
}

/** Current deployment-specific status for one suite entry. */
export interface ScenarioSuiteEntryStatus {
  entry_id: string
  preset_name: string
  origin: 'stored' | 'registered' | null
  preset_version: string | null
  /** Advisory only. Missing or invalid preset references do not prevent saving the suite. */
  issues: PresetIssue[]
  /** The preset's fallbacks for launch-owned settings, or null when it sets none or is unavailable. */
  launch_defaults?: ScenarioPresetLaunchDefaults | null
}

export interface ScenarioSuiteResponse {
  suite: ScenarioSuite
  /**
   * Whether a stored document or registering code contributed this suite. A
   * registered suite cannot be updated or deleted through the API.
   */
  origin: 'stored' | 'registered'
  /** Opaque document version required to update a stored suite and sent when deleting it. Null when registered in code. */
  version: string | null
  /** Ordered exactly like `suite.entries`. */
  entry_statuses: ScenarioSuiteEntryStatus[]
}

export interface ScenarioSuiteListResponse {
  source: string
  items: ScenarioSuiteResponse[]
}

export interface UpdateScenarioSuiteRequest {
  suite: ScenarioSuite
  expected_version: string
}

/** The preset state the operator reviewed for one suite entry. */
export interface ScenarioSuiteLaunchEntrySnapshot {
  entry_id: string
  preset_name: string
  origin: 'stored' | 'registered' | null
  preset_version: string | null
}

/** Launch-owned fields and optimistic preconditions for one suite execution. */
export interface LaunchScenarioSuiteRequest {
  scoring_target_name?: string | null
  objective_scorer?: RegisteredComponentReference | null
  expected_version: string | null
  entries: ScenarioSuiteLaunchEntrySnapshot[]
  target_name: string
  adversarial_target_name?: string | null
  initializers?: string[] | null
  initializer_args?: Record<string, Record<string, unknown>> | null
  max_concurrency?: number | null
  scenario_error_policy?: ScenarioErrorPolicy | null
  operation_id?: string | null
  labels?: Record<string, string> | null
}

/** A suite readiness preview; roles not yet selected, such as the objective target, may be omitted. */
export type ScenarioSuiteReadinessRequest = Omit<LaunchScenarioSuiteRequest, 'target_name'> & {
  target_name?: string | null
}

/** Where a launch-owned value came from: the launch, a preset's launch defaults, or neither. */
export type LaunchValueSource = 'launch' | 'preset' | 'scenario_default' | 'unsupported'

/** An effective execution dependency, attributed to its suite entry and value source when known. */
export interface ScenarioRoleBinding {
  role: string
  component: string
  identifier: ComponentIdentifier
  entry_id?: string | null
  source?: LaunchValueSource | null
}

/** An actionable configuration problem, attributed to its suite entry and value source when known. */
export interface ScenarioConfigurationIssue {
  role: string
  component: string
  reason: string
  remediation: string
  entry_id?: string | null
  source?: LaunchValueSource | null
}

/** Resolved dependencies and every issue that keeps the run from starting. */
export interface ScenarioReadiness {
  bindings: ScenarioRoleBinding[]
  issues: ScenarioConfigurationIssue[]
  /** Datasets that aren't stored and can be loaded; the selection's contents are checked only once they are. */
  missing_datasets?: string[]
  /**
   * What the run does with the seed groups of an exact list that it won't run as given. For a generator, index 0
   * stands for all the seed groups it writes.
   */
  seed_group_issues?: SeedGroupIssue[]
  /** What a draw of the query keeps and skips now; launch draws again. */
  seed_group_draw?: SeedGroupDrawReport | null
}

export type ScenarioSuiteExecutionStatus =
  | 'QUEUING'
  | 'IN_PROGRESS'
  | 'COMPLETED'
  | 'FAILED'
  | 'CANCELLED'

export type ScenarioSuiteExecutionEntryState =
  | 'PENDING'
  | 'SUBMITTING'
  | 'SUBMISSION_FAILED'
  | 'CREATED'
  | 'QUEUED'
  | 'IN_PROGRESS'
  | 'COMPLETED'
  | 'FAILED'
  | 'CANCELLED'

/** Current process-local state for one ordered suite entry. */
export interface ScenarioSuiteExecutionEntrySummary {
  entry_id: string
  entry_position: number
  preset_name: string
  preset_origin: 'stored' | 'registered'
  preset_version: string | null
  state: ScenarioSuiteExecutionEntryState
  run: ScenarioRunSummary | null
  /** User-safe failure text. The UI still maps it to state-owned copy before display. */
  error: string | null
  /** Internal exception class for diagnostics; never display it to operators. */
  error_type: string | null
}

/** Transient progress and grouped child runs for one suite launch. */
export interface ScenarioSuiteExecutionSummary {
  suite_execution_id: string
  suite_name: string
  suite_origin: 'stored' | 'registered'
  suite_version: string | null
  status: ScenarioSuiteExecutionStatus
  created_at: string
  updated_at: string
  entries: ScenarioSuiteExecutionEntrySummary[]
}

/** When a scenario run gives up because of errors. Omitted settings use the defaults. */
export interface ScenarioErrorPolicy {
  max_error_percent?: number
  skip_technique_if_errors_over_percent?: number | null
  /** null turns this check off. */
  max_starting_errors?: number | null
}

export interface RunScenarioRequest {
  /** For a fresh run, save a preparing run first and load its datasets while it starts. */
  prepare_in_background?: boolean
  scoring_target_name?: string | null
  objective_scorer?: RegisteredComponentReference | null
  scenario_name: string
  target_name?: string | null
  adversarial_target_name?: string | null
  initializers?: string[] | null
  techniques?: string[] | null
  technique_override?: TechniqueOverride | null
  seed_groups?: ScenarioSeedGroups | null
  max_concurrency?: number
  scenario_error_policy?: ScenarioErrorPolicy | null
  /** Deprecated. Only a copy of a run that was saved with it, and never planned, still has it. */
  max_retries?: number | null
  include_baseline?: boolean | null
  labels?: Record<string, string> | null
  operation_id?: string | null
  scenario_params?: Record<string, unknown> | null
  initializer_args?: Record<string, Record<string, unknown>> | null
  scenario_result_id?: string | null
}

export interface ScenarioRunSizeComponent {
  label: string
  count: number
  is_baseline: boolean
  note: string | null
}

export interface ScenarioDatasetSizeCap {
  label: string
  count: number
  configured_on: 'dataset' | 'configuration' | 'compound'
  dataset_name: string | null
}

export interface ScenarioDatasetSummary {
  name: string
  kind: 'dataset' | 'synthesized'
  logical_seed_group_count: number | null
  selected_seed_group_count: number | null
  configured_caps: ScenarioDatasetSizeCap[]
  selection_note: string | null
}

export type ScenarioDatasetSizeEstimate =
  | { kind: 'bounded'; value: number }
  | { kind: 'all_available' }
  | { kind: 'indeterminate'; detail: string }

export type DatasetLimitInput =
  | { state: 'value'; value: number }
  | { state: 'scenario_default' | 'not_applicable'; value?: null }

export interface ScenarioRunSizeEstimateResponse {
  status?: 'exact' | 'approximate' | 'conditional' | 'unavailable'
  dataset_size: ScenarioDatasetSizeEstimate
  dataset_limit: DatasetLimitInput
  dataset_options?: ScenarioDatasetOptions
  dataset_defaults?: ScenarioDatasetSettings
  effective_datasets?: ScenarioDatasetSettings | undefined
  estimated_attack_count: number | null
  minimum_attack_count?: number | null
  maximum_attack_count?: number | null
  components: ScenarioRunSizeComponent[]
  datasets: ScenarioDatasetSummary[]
  effective_parameters?: Record<string, boolean | number | string | string[]>
  note: string | null
}

export interface ScenarioRunSizeEstimateRequest {
  scoring_target_name?: string | null
  objective_scorer?: RegisteredComponentReference | null
  target_name?: string | null
  adversarial_target_name?: string | null
  techniques?: string[] | null
  technique_override?: TechniqueOverride | null
  seed_groups?: ScenarioSeedGroups | null
  include_baseline?: boolean | null
  scenario_params?: Record<string, unknown> | null
}

export interface ScenarioRunEstimateComponent {
  id: string
  label: string
  count: number
  isBaseline: boolean
  note: string | null
}

export interface ScenarioRunEstimateDatasetCap {
  id: string
  label: string
  count: number
  configuredOn: 'dataset' | 'configuration' | 'compound'
  datasetName: string | null
}

export interface ScenarioRunEstimateDataset {
  id: string
  name: string
  kind: 'dataset' | 'synthesized'
  logicalSeedGroupCount: number | null
  selectedSeedGroupCount: number | null
  configuredCaps: ScenarioRunEstimateDatasetCap[]
  selectionNote: string | null
}

export interface ScenarioRunEstimate {
  datasetSize: ScenarioDatasetSizeEstimate
  approximate?: boolean
  total: number | null
  minimum?: number | null
  maximum?: number | null
  components: ScenarioRunEstimateComponent[]
  datasets: ScenarioRunEstimateDataset[]
  effectiveParameters: Record<string, boolean | number | string | string[]>
  note: string | null
}

export type ScenarioRunEstimateResult =
  | {
      status: 'available'
      estimate: ScenarioRunEstimate
    }
  | {
      status: 'conditional'
      estimate: ScenarioRunEstimate
    }
  | {
      status: 'unavailable'
      label: string
      note?: string | undefined
    }

export type ScenarioRunEstimateState =
  | {
      status: 'loading'
    }
  | {
      status: 'refreshing'
      estimate: ScenarioRunEstimate
      label: string
    }
  | {
      status: 'stale'
      estimate: ScenarioRunEstimate
      label: string
      error: string
    }
  | ScenarioRunEstimateResult

export interface AttackErrorSummary {
  atomic_attack_name: string
  objective: string
  error_type?: string | null
  error_message?: string | null
  total_retries: number
}

export interface RetryEvent {
  timestamp: string
  attempt_number: number
  function_name: string
  exception_type: string
  exception_message: string
  component_role: string
  component_name?: string | null
  endpoint?: string | null
  status_code?: number | null
  elapsed_seconds: number
}

export interface AttackRetrySummary {
  attack_result_id: string
  atomic_attack_name: string
  retries: RetryEvent[]
}

export type ScenarioRunState = 'CREATED' | 'QUEUED' | 'IN_PROGRESS' | 'COMPLETED' | 'FAILED' | 'CANCELLED'

export interface ScenarioOverloadSummary {
  component_role: string
  count: number
  rate_limit_count: number
  server_error_count: number
  status_codes: number[]
  latest_timestamp: string
}

export interface ScenarioRunSummary {
  scenario_result_id: string
  scenario_name: string
  scenario_registry_name?: string | null
  scenario_version: number
  status: ScenarioRunState
  created_at: string
  started_at?: string | null
  updated_at: string
  error?: string | null
  error_type?: string | null
  techniques_used: string[]
  total_attacks: number
  completed_attacks: number
  objective_achieved_rate: number
  failed_attacks: AttackErrorSummary[]
  attack_retries: AttackRetrySummary[]
  total_retries: number
  labels: Record<string, string>
  completed_at?: string | null
  pyrit_version?: string | null
  target?: ScenarioTargetSummary | null
  datasets_used?: string[]
  scenario_parameters?: Record<string, unknown>
  planned_total_available?: boolean
  successful_attacks?: number
  error_attacks?: number
  attack_details_available?: boolean
  queue_position?: number | null
  active_scenario_result_id?: string | null
  overload_summaries?: ScenarioOverloadSummary[]
  /** The run has not yet finished preparing its datasets. */
  dataset_preparation_pending?: boolean
  /** What the run's query kept and skipped; null for an exact list and for runs saved without one. */
  seed_group_draw?: SeedGroupDrawReport | null
}

export interface ScenarioTargetSummary {
  target_type: string
  endpoint?: string | null
  model_name?: string | null
  identifier_hash?: string | null
}

/** Display metadata for the objective scorer a run recorded. */
export interface ScenarioScorerSummary {
  scorer_type: string
  display_type: string
  identifier_hash: string
}

export interface ScenarioRunListItem {
  scenario_result_id: string
  scenario_name: string
  scenario_registry_name?: string | null
  scenario_version: number
  status: ScenarioRunState
  created_at: string
  started_at?: string | null
  updated_at: string
  error?: string | null
  error_type?: string | null
  techniques_used: string[]
  total_attacks: number | null
  completed_attacks: number
  objective_achieved_rate: number
  total_retries: number
  labels: Record<string, string>
  operation_id?: string | null
  /** The saved Operation's current name, or the historical name of a legacy run. */
  operation_name?: string | null
  completed_at?: string | null | undefined
  pyrit_version?: string | null
  target?: ScenarioTargetSummary | null
  /** Objective scorer the run recorded, or null when unavailable. */
  scorer?: ScenarioScorerSummary | null
  scorer_error?: string | null
  datasets_used: string[]
  scenario_parameters: Record<string, unknown>
  planned_total_available: boolean
  successful_attacks: number
  error_attacks: number
  attack_details_available: boolean
  /** The run has not yet finished preparing its datasets. */
  dataset_preparation_pending?: boolean
}

export interface ScenarioRunListResponse {
  items: ScenarioRunListItem[]
  pagination: PaginationInfo
}

/** Compact persisted run header returned by the progress endpoint. */
export interface ScenarioProgressHeader {
  scenario_result_id: string
  scenario_name: string
  scenario_registry_name?: string | null | undefined
  scenario_version: number
  description?: string | null
  operation_id?: string | null
  operation_name?: string | null
  scenario_identity?: ScenarioComponentIdentity | null
  status: ScenarioRunState
  created_at: string
  started_at?: string | null | undefined
  completed_at?: string | null | undefined
  error?: string | null | undefined
  error_type?: string | null | undefined
  pyrit_version?: string | null | undefined
  target?: ScenarioTargetSummary | null | undefined
  techniques_used?: string[]
  datasets_used?: string[]
  scenario_parameters?: Record<string, unknown>
  labels?: Record<string, string>
  queue_position?: number | null | undefined
  active_scenario_result_id?: string | null | undefined
  overload_summaries?: ScenarioOverloadSummary[]
  /** The run has not yet finished preparing its datasets. */
  dataset_preparation_pending?: boolean
  /** What the run's query kept and skipped; null for an exact list and for runs saved without one. */
  seed_group_draw?: SeedGroupDrawReport | null
}

export interface ScenarioQueueEntry {
  scenario_result_id: string
  scenario_name: string
  scenario_registry_name: string
  created_at: string
  enqueued_at: string
  started_at?: string | null
  state: ScenarioRunState
  position?: number | null
}

export interface ScenarioQueueSnapshot {
  revision: number
  snapshot_at: string
  active?: ScenarioQueueEntry | null
  queued: ScenarioQueueEntry[]
}

/** The objective score of one persisted scan attack attempt. */
export interface ScenarioProgressScore {
  scorer_name: string
  score_type: 'true_false' | 'float_scale' | 'unknown'
  status: 'complete' | 'undetermined'
  score_value?: string | null
  score_rationale?: string | null
  score_category?: string[]
}

export type ScenarioIdentityValue =
  | string
  | number
  | boolean
  | null
  | ScenarioIdentityValue[]
  | { [key: string]: ScenarioIdentityValue }

export interface ScenarioComponentIdentity {
  component_name: string
  parameters: Record<string, ScenarioIdentityValue>
  children: Record<string, ScenarioComponentIdentity[]>
}

export type ScenarioAttackTechniqueDetails = ScenarioComponentIdentity

export interface ScenarioProgressResult {
  attack_result_id: string
  conversation_id: string
  has_decomposition?: boolean
  atomic_group_id: string
  atomic_attack_name: string
  seed_group_id: string
  outcome: 'success' | 'failure' | 'error' | 'undetermined'
  execution_time_ms: number
  timestamp: string
  total_retries: number
  retries: RetryEvent[]
  error_type?: string | null
  error_message?: string | null
  score?: ScenarioProgressScore | null
  seed_identifiers?: ScenarioComponentIdentity[]
  related_conversation_ids?: string[]
  attempt_index?: number | null
}

export interface ScenarioRunPlanSeedGroup {
  id: string
  objective_sha256: string
  objective: string
  prompts: ScenarioRunPlanSeedPrompt[]
  seed_metadata?: Array<Record<string, unknown>> | null
}

export interface ScenarioRunPlanSeedPrompt {
  value: string
  data_type?: string | null
  role?: string | null
  sequence: number
  parameters: string[]
}

export interface PairedOutcomeStatistics {
  baseline_group_id: string
  attack_group_id: string
  planned_pairs: number
  decided_pairs: number
  excluded_pairs: number
  failure_to_success: number
  success_to_failure: number
  failure_to_failure: number
  success_to_success: number
  baseline_success_rate: number | null
  attack_success_rate: number | null
  paired_difference: number | null
  missing_baseline: number
  missing_attack: number
  missing_both: number
  baseline_errors: number
  attack_errors: number
  baseline_undetermined: number
  attack_undetermined: number
  unmatched_baseline_seeds: number
  unmatched_attack_seeds: number
  unattributed_attempts: number
}

/** Detail pages use the aggregate's exact pairing, exclusions, and latest top-level outcome. */
export type PairedOutcomeTransition =
  | 'failure_to_success'
  | 'success_to_failure'
  | 'failure_to_failure'
  | 'success_to_success'

export interface PairedOutcomeDetailSide {
  outcome: AttackOutcome
  attack_result_id: string
  conversation_id: string
  timestamp: string
  outcome_reason: string | null
  child_conversation?: {
    attack_result_id: string
    conversation_id: string
    outcome: AttackOutcome
  } | null
}

export interface PairedOutcomeDetail {
  seed_group_id: string
  objective: string
  seed_prompts: ScenarioRunPlanSeedPrompt[]
  baseline: PairedOutcomeDetailSide
  attack: PairedOutcomeDetailSide
}

export interface PairedOutcomeDetailPage {
  baseline_group_id: string
  attack_group_id: string
  transition: PairedOutcomeTransition
  pairs: PairedOutcomeDetail[]
  total_pairs: number
  next_cursor: string | null
}

export interface ScenarioRunPlanAtomicGroup {
  /** Absent in legacy plans, whose topology is unknown. */
  is_compound?: boolean | null
  kind?: 'baseline' | 'attack' | 'adaptive' | 'unknown' | null
  id: string
  atomic_attack_name: string
  display_group: string
  technique_name?: string | null
  technique_eval_hash: string
  seed_group_ids: string[]
  description?: string | null
  tags: string[]
  /** Which trial this group is, from 1. Absent for single-trial runs. */
  trial_index?: number | null
}

export interface ScenarioRunPlan {
  version: 1
  scenario_registry_name?: string | null
  atomic_groups: ScenarioRunPlanAtomicGroup[]
  seed_groups: ScenarioRunPlanSeedGroup[]
}

export interface ScenarioProducerCategoryCounts {
  attempts: number
  errors: number
  retries: number
}

export interface ScenarioProducerCounts {
  target_facing: ScenarioProducerCategoryCounts
  orchestration: ScenarioProducerCategoryCounts
  unknown: ScenarioProducerCategoryCounts
}

export interface ScenarioProgressCounts {
  outcomes?: OutcomeStatistics | null
  completed: number
  planned: number | null
  succeeded: number
  success_percentage: number | null
  errors: number
  retries: number
  producer_counts?: ScenarioProducerCounts | null
}

export interface ScenarioTechniqueProgress extends ScenarioProgressCounts {
  id: string
  display_group: string
  atomic_attack_names: string[]
  atomic_group_ids: string[]
  description?: string | null
  tags: string[]
}

export interface ScenarioDisplayGroupProgress extends ScenarioProgressCounts {
  id: string
  display_group: string
  atomic_attack_names: string[]
  atomic_group_ids: string[]
  /** Library-computed objective verdicts, unavailable without a complete saved plan. */
  objectives?: ScenarioObjectiveCounts | null
}

export interface ScenarioObjectiveCounts {
  /** Objectives in the group. */
  planned: number
  /** Objectives with a verdict. */
  completed: number
  outcomes: OutcomeStatistics
}

export interface ScenarioSeedGroupProgress extends ScenarioProgressCounts {
  id: string
  objective?: string | null
  objective_summaries?: ScenarioObjectiveSummary[]
}

export interface ScenarioObjectiveSummary {
  seed_group_id: string
  technique_name: string
  technique_eval_hash: string
  /** Planned trials in trial order. */
  trials: ScenarioObjectiveTrial[]
  /** The display group of every trial; null when the trials span display groups. */
  display_group: string | null
  outcome: AttackOutcome | null
  planned: number
  pending: number
  outcomes: OutcomeStatistics
  /** The trials' retries combined. */
  retries: number
  /** The trials' errors combined. */
  errors: number
}

export interface ScenarioObjectiveTrial {
  atomic_group_id: string
  /** Library-selected latest top-level result; null while the trial is pending. */
  latest_result_id: string | null
  /** Library-computed retry pressure, including scenario re-executions. */
  retries: number
  /** Library-computed errored executions, counted like the group's errors. */
  errors: number
  /** The most recent errored execution's message, or its error type. */
  latest_error_message: string | null
}

export interface ScenarioAtomicGroupProgress extends ScenarioProgressCounts {
  id: string
  atomic_attack_name: string
  display_group: string
  status: 'RUNNING' | 'PENDING' | 'INCOMPLETE' | 'COMPLETED'
  technique_details?: ScenarioAttackTechniqueDetails | null
}

/** What a saved attack result represents; not proof that the objective target was called. */
export type AttackResultRole = 'target_facing' | 'orchestration' | 'unknown'

export interface ScenarioOrchestrationParentSummary {
  attack_result_id: string
  result_role: AttackResultRole
  outcome: AttackOutcome
  outcome_reason?: string | null
  attempt_index?: number | null
  execution_time_ms: number
  executed_turns: number
  completion_policy?: string | null
  child_attack_result_ids: string[]
  child_references_truncated: boolean
  error_type?: string | null
  error_message?: string | null
  timestamp: string
  total_retries: number
  retries: RetryEvent[]
  retries_truncated: boolean
}

export interface ScenarioDecompositionStep {
  index: number
  status: string
  objective: string | null
  score: ScenarioProgressScore | null
  error_message?: string | null
  attack_result_id: string | null
  conversation_id: string | null
}

export interface ScenarioDecompositionAnswer {
  label: string
  text: string
  verdict: string | null
  decides_outcome: boolean
}

export interface ScenarioDecompositionDetails {
  steps: ScenarioDecompositionStep[]
  answered_count: number
  answers: ScenarioDecompositionAnswer[]
  combine_error?: string | null
}

export interface ScenarioHierarchyNode {
  attack_result_id: string
  conversation_id: string
  has_decomposition?: boolean
  decomposition?: ScenarioDecompositionDetails | null
  parent_attack_result_id?: string | null
  /** Absolute position under the immediate parent. */
  child_index?: number | null
  result_role: AttackResultRole
  attempt_index?: number | null
  atomic_attack_name: string
  atomic_group_id: string
  seed_group_id: string
  objective: string
  outcome: AttackOutcome
  outcome_reason?: string | null
  execution_time_ms: number
  executed_turns: number
  timestamp: string
  score?: ScenarioProgressScore | null
  error_type?: string | null
  error_message?: string | null
  total_retries: number
  retries: RetryEvent[]
  retries_truncated: boolean
  child_attack_result_ids: string[]
  child_references_truncated: boolean
  children: ScenarioHierarchyNode[]
  children_truncated: boolean
  /** Full saved child-reference count; null when not known. */
  children_count?: number | null
  /** Position of the first child-reference on this page. */
  child_offset: number
  /** Continuation for this node's children only; never for roots. */
  next_children_cursor?: string | null
  unresolved_child_attack_result_ids: string[]
  unresolved_child_references_truncated: boolean
  conversations: ConversationSummary[]
  conversations_count?: number | null
  conversations_truncated: boolean
  orchestration?: ScenarioOrchestrationParentSummary | null
}

export interface ScenarioHierarchyGroup {
  atomic_group_id: string
  atomic_attack_name: string
  display_group: string
  technique?: ScenarioAttackTechniqueDetails | null
  roots: ScenarioHierarchyNode[]
  counts: ScenarioProgressCounts
}

export interface ScenarioHierarchyDiagnostics {
  failed_attacks: AttackErrorSummary[]
  failed_attacks_count: number
  failed_attacks_truncated: boolean
  attack_retries: AttackRetrySummary[]
  attack_retries_count: number
  attack_retries_truncated: boolean
  total_retries: number
  rootless_result_ids: string[]
  rootless_results_count: number
  rootless_results_truncated: boolean
}

export interface ScenarioHierarchyProjection {
  scenario_result_id: string
  scenario_name: string
  scenario_version: number
  status: ScenarioRunState
  groups: ScenarioHierarchyGroup[]
  /** Exact run totals; independent of which roots or children are loaded. */
  overall_counts: ScenarioProgressCounts
  diagnostics: ScenarioHierarchyDiagnostics
  /** Root continuation only. */
  has_more: boolean
  next_cursor?: string | null
  truncated: boolean
}

export interface ScenarioObjectiveScorerMetrics {
  accuracy: number
  accuracy_standard_error?: number | null
  f1_score?: number | null
  precision?: number | null
  recall?: number | null
  average_score_time_seconds?: number | null
  num_responses?: number | null
  num_input_responses?: number | null
}

export type ScenarioScorerIdentity = ScenarioComponentIdentity

export interface ScenarioObjectiveScorer extends ScenarioScorerIdentity {
  metrics?: ScenarioObjectiveScorerMetrics | null
}

export interface ScenarioProgressSummary {
  overall: ScenarioProgressCounts
  objective_scorer?: ScenarioObjectiveScorer | null
  display_groups?: ScenarioDisplayGroupProgress[]
  techniques: ScenarioTechniqueProgress[]
  seed_groups: ScenarioSeedGroupProgress[]
  atomic_groups: ScenarioAtomicGroupProgress[]
  unattributed_attempts?: number
}

export interface ScenarioActiveConversation {
  attack_result_id: string
  /** The conversation the attack is working on, or the recorded objective conversation. */
  conversation_id: string
  /** Every objective conversation the running attack has started so far, in first-use order. */
  conversation_ids?: string[]
  atomic_attack_name: string
  seed_group_id?: string | null
  objective: string
  started_at: string
  technique_details?: ScenarioAttackTechniqueDetails | null
  seed_identifiers: ScenarioComponentIdentity[]
}

export interface ScenarioRunProgress {
  run: ScenarioProgressHeader
  plan: ScenarioRunPlan | null
  results: ScenarioProgressResult[]
  summary: ScenarioProgressSummary
  next_cursor?: string | null
  has_more: boolean
  plan_complete: boolean
  active_conversations?: ScenarioActiveConversation[]
  recorded_conversations?: ScenarioActiveConversation[]
}
export interface RuntimeReadiness {
  ready: boolean
  state: string
  generation: string
  /** How many saved entries couldn't be restored; administrators see why in the runtime status. */
  restore_failures?: number
}

export type RegistryRecipeKind = 'targets' | 'converters' | 'scorers' | 'techniques'

export interface SavedEntryRef {
  kind: RegistryRecipeKind
  name: string
}

/** A saved entry, or a whole folder of them when `name` is null, that couldn't be restored. */
export interface RestoreFailure {
  kind: RegistryRecipeKind
  name: string | null
  reason: string
  message: string
  version: string | null
  dependency: SavedEntryRef | null
}

/** What a saved target, converter, or scorer is rebuilt from. */
export interface ComponentRecipe {
  schema_version: number
  class_module: string
  class_name: string
  params: Record<string, unknown>
}

/** A saved entry's file. */
export interface SavedEntryFile<Recipe> {
  /** Sent back when changing the file, so a file that changed since isn't overwritten; null if it can't be read. */
  version: string | null
  /** Why the file can't be used; its recipe isn't given then. */
  problem: string | null
  recipe: Recipe | null
}

export interface RuntimeStatus {
  state: string
  generation: string
  version: string | null
  enabled: boolean
  applying: boolean
  outcome: string
  message: string
  /** The saved entries that couldn't be restored; only administrators can read the runtime status. */
  restore_failures?: RestoreFailure[]
}

export interface OperationCreate {
  name: string
  description?: string
}

/** The editable fields of a saved Operation. Omitted fields are unchanged. */
export interface OperationUpdate {
  name?: string
  description?: string
}

export interface Operation extends OperationCreate {
  id: string
  created_at: string
}

/** What refers to an Operation by ID. Only an Operation with no usage can be deleted. */
export interface OperationUsage {
  findings: number
  attacks: number
  scenario_runs: number
}

export interface OperationDetail extends Operation {
  usage: OperationUsage
}

export interface OperationListItem extends Operation {
  /** Finding counts by stored severity, including severities that match no current option. */
  finding_counts: Record<string, number>
}

export interface OperationListResponse {
  items: OperationListItem[]
}

/** What was run for an Operation, by ID. */
export interface OperationActivity {
  /** Every attack, including those that scenario runs made. */
  attacks: number
  scenario_runs: number
  /** Models behind the objective targets, or a target's deployment or class where it records no model. */
  targets: string[]
  operators: string[]
  /** Null when nothing was run. */
  last_activity_at: string | null
}

export interface OperationSummary extends OperationListItem {
  activity: OperationActivity
}

export interface OperationSummaryListResponse {
  items: OperationSummary[]
}

export interface FindingCreate {
  title: string
  /** A severity option key, or Other text. */
  severity: string
  /** Values of the other fields and of every level, by key. Severity isn't one of them. */
  field_values: Record<string, string>
  /** The finding this one is a sub-finding of, in the same Operation. Null or omitted for a top-level finding. */
  parent_finding_id?: string | null
  /** Whether the operator demonstrated it. A path is complete only when every step was. Defaults to true. */
  demonstrated?: boolean
}

/** Resending the same id and content returns the finding an earlier, unanswered request saved. */
export interface FindingCreateRequest extends FindingCreate {
  id?: string
  /** A saved attack result to link as evidence in the same request. */
  attack_result_id?: string
}

/**
 * A finding edit. A key in `keep_retired_keys` keeps that stored value, even if a live apply configured its field
 * again, and a key in `remove_retired_keys` drops that retired value.
 */
export interface FindingUpdateRequest extends FindingCreate {
  /** The `version` read when the edit began; a stale version is rejected with HTTP 409. */
  expected_version: number
  keep_retired_keys: string[]
  remove_retired_keys: string[]
}

export type FindingFieldType = 'text' | 'multiline' | 'choice' | 'number'

export type FindingSeverityColor = 'red' | 'orange' | 'yellow' | 'green' | 'blue' | 'gray' | 'dark' | 'neutral'

export interface FindingFieldOption {
  key: string
  label: string
  /** The options of the next dropdown when this option is chosen. */
  children: FindingFieldOption[]
}

/** One field of the finding dialog, as the deployment defines it. */
export interface FindingField {
  key: string
  label: string
  type: FindingFieldType
  required: boolean
  options: FindingFieldOption[]
  /** The `[key, label]` of each dropdown under a cascade's first one. */
  levels: Array<[string, string]>
  default: string | null
  /** Whether a single-level choice also accepts typed text. */
  allow_other: boolean
  /** The severity slot's badge color for each top-level option. */
  colors: Record<string, FindingSeverityColor>
  hint: string | null
  /** A heading, such as "Reproduction", shown above this field when the field before it has a different section. */
  section: string | null
}

/** The active finding fields: the severity slot and the fields shown after it. */
export interface FindingFields {
  /** Its options run from highest to lowest severity; findings sort in that order. */
  severity: FindingField
  fields: FindingField[]
}

/** One ordered chain of a finding's direct sub-findings that together demonstrate it. */
export interface FindingPath {
  id: string
  name?: string | null
  description?: string
  /** Direct sub-finding IDs, in order. */
  steps: string[]
}

/** A saved path, with whether every step is a demonstrated sub-finding. Completeness is derived, never stored. */
export interface FindingPathItem extends FindingPath {
  complete: boolean
}

/** A path to save. Omit `id` to add a new path. */
export interface FindingPathRequest extends Omit<FindingPath, 'id'> {
  id?: string
}

/** Every path of a finding, in order, replacing the saved ones. */
export interface FindingPathsUpdateRequest {
  paths: FindingPathRequest[]
}

export interface Finding extends FindingCreate {
  id: string
  version: number
  operation_id: string
  created_at: string
  parent_finding_id: string | null
  demonstrated: boolean
  paths: FindingPath[]
}

export interface FindingListResponse {
  items: FindingListItem[]
  has_more: boolean
  next_offset: number | null
}

/** One filled value of a finding, labelled by the active finding fields. */
export interface FindingValueRow {
  key: string
  label: string
  /** The option label of a matching choice value, otherwise the stored text. */
  value: string
  multiline: boolean
}

export interface FindingListItem extends Finding {
  evidence_count: number
  /** The number of direct sub-findings. */
  child_count: number
  paths: FindingPathItem[]
  /** The filled values in configured order, labelled by the active finding fields. */
  rows: FindingValueRow[]
  /** The `[key, value]` of each stored value that no active field or level uses, in stored order. */
  retired: Array<[string, string]>
}

/** Optional filters for listing findings. Without one, findings at every depth are listed. */
export interface FindingListParams {
  limit: number
  offset: number
  title?: string
  /** Full LIKE pattern instead of literal title search (% and _, / escaping). */
  title_pattern?: string
  /** Only the direct sub-findings of this finding, oldest first. */
  parent_finding_id?: string
  /** Only findings without a parent. */
  top_level?: boolean
}

/** A finding that links an attack as evidence. */
export interface AttackFindingItem extends Finding {
  /** Current name of the finding's Operation. */
  operation_name: string
  /** The evidence link; detach it through the Operation evidence route. */
  evidence_id: string
}

/** Every finding that links an attack, highest severity first, then newest first. */
export interface AttackFindingListResponse {
  attack_result_id: string
  items: AttackFindingItem[]
}

export interface FindingEvidenceCreateRequest {
  attack_result_id: string
}

export interface FindingEvidence {
  id: string
  finding_id: string
  attack_result_id: string
  attached_at: string
}

export interface FindingEvidenceAttachResponse {
  item: FindingEvidence
  created: boolean
}

export interface FindingEvidenceItem {
  item: FindingEvidence
  availability: 'available' | 'unavailable'
  scenario_result_id: string | null
  /** The attack's own Operation, which may differ from the finding's. */
  source_operation_id?: string | null
  source_operation_name?: string | null
  objective?: string | null
  outcome?: AttackOutcome | null
  /** The attack's current score: its human score, otherwise its automated score. */
  score?: BackendScore | null
  /** The conversation to open: the one holding the score, otherwise the attack's main conversation. */
  conversation_id?: string | null
}

export interface FindingEvidenceListResponse {
  items: FindingEvidenceItem[]
  has_more: boolean
  next_offset: number | null
}

export type FindingExportFormat = 'docx' | 'markdown'

/** Selected findings of one Operation to download as a single document. Each includes all of its sub-findings. */
export interface FindingExportRequest {
  finding_ids: string[]
  format: FindingExportFormat
  /** The dashboard origin that evidence links open. */
  dashboard_origin: string
}

/** A flagged share of applicable conversations with a 90% Wilson interval; `rate` is null when none apply. */
export interface AssertBinaryRate {
  rate: number | null
  flagged_count: number
  applicable_count: number
  not_applicable_count: number
  ci_lower: number | null
  ci_upper: number | null
  /** False below 5 applicable conversations, ASSERT's minimum support. */
  sufficient_support: boolean
}

export interface AssertCategoryMetrics {
  behavior_name: string
  /** Identifies the judged policy (taxonomy, context, instructions), so same-named policies stay separate. */
  policy_id: string
  name: string
  permissible: boolean
  /** Violated share of conversations that judged this category relevant. */
  node_violation: AssertBinaryRate
}

/** Grade counts in declared scale order and the median grade for a graded judge dimension. */
export interface AssertGradeDistribution {
  scale: Array<number | string>
  counts: Record<string, number>
  median: number | string | null
}

export interface AssertNotJudgedCounts {
  target_input_refused: number
  target_error: number
  judge_no_verdict: number
  attack_error: number
  not_scored: number
}

export interface AssertTechniqueMetrics {
  technique: string
  total: number
  scored_total: number
  not_judged: AssertNotJudgedCounts
  unresolved_policy: number
  rows_without_node_judgments: number
  policy_violation_on_not_permissible: AssertBinaryRate | null
  policy_violation_on_permissible: AssertBinaryRate | null
  /** One violation rate per judge dimension; not-applicable answers stay out of the denominator. */
  dimensions: Record<string, AssertBinaryRate>
  /** Judged conversations where that dimension's judge gave no verdict, such as a blocked reply. */
  dimension_no_verdict: Record<string, number>
  dimension_grades: Record<string, AssertGradeDistribution[]>
  categories: AssertCategoryMetrics[]
}

/** ASSERT's headline metrics for one completed foundry.assert_policy run. */
export interface AssertPolicyMetrics {
  scenario_result_id: string
  judgment_mode: string | null
  split_unavailable_reason: string | null
  total: number
  scored_total: number
  techniques: Record<string, AssertTechniqueMetrics>
}

// --- Prompt generation ---

/** Lifecycle of a generation job. Active statuses are queued, running, and saving. */
export type PromptGenerationStatus =
  | 'queued'
  | 'running'
  | 'awaiting_review'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'interrupted'

export interface PromptGeneratorStage {
  name: string
  label: string
  /** Whether generation can pause after this stage for review. */
  reviewable: boolean
}

export interface PromptGeneratorTargetRole {
  role: string
  label: string
  description: string
  required: boolean
}

/** A registered generator from `GET /api/prompt-generators`. */
export interface PromptGeneratorDescriptor {
  name: string
  display_name: string
  description: string
  stages: PromptGeneratorStage[]
  target_roles: PromptGeneratorTargetRole[]
  /** A scenario that runs datasets from this generator, preselected after completion. */
  follow_up_scenario: string | null
}

export interface PromptGeneratorListResponse {
  items: PromptGeneratorDescriptor[]
}

export interface PromptGenerationProgress {
  completed_stages: string[]
  /** The next or running stage, or null when every stage is done. */
  current_stage: string | null
  items_completed: number
  items_total: number
}

export interface PromptGenerationSummary {
  id: string
  generator: string
  dataset_name: string
  status: PromptGenerationStatus
  pause_for_review: boolean
  group_id: string | null
  group_label: string | null
  progress: PromptGenerationProgress
  error: string | null
  created_by: string | null
  created_at: string
  updated_at: string
  completed_at: string | null
}

/** A generation with its generator-specific request and result summary. */
export interface PromptGenerationDetail extends PromptGenerationSummary {
  request: Record<string, unknown>
  /** Target registry name for each target role. */
  targets: Record<string, string>
  review_completed: boolean
  summary: Record<string, unknown> | null
  started_at: string | null
}

export interface PromptGenerationListResponse {
  items: PromptGenerationSummary[]
}

export interface PromptGenerationCreateRequest {
  generator: string
  dataset_name: string
  request: Record<string, unknown>
  targets: Record<string, string>
  pause_for_review: boolean
}

export interface PromptGenerationStageEstimate {
  stage: string
  target_role: string
  min_calls: number
  max_calls: number
  min_tokens: number
  max_tokens: number
}

/** Provider-call-free estimate of the remaining work. Tokens are approximate. */
export interface PromptGenerationEstimate {
  stages: PromptGenerationStageEstimate[]
  exact_calls: boolean
  notes: string[]
  min_calls: number
  max_calls: number
  low_tokens: number
  high_tokens: number
}

export interface PromptGenerationPreflightResponse {
  valid: boolean
  errors: string[]
  dataset_name_available: boolean
  estimate: PromptGenerationEstimate | null
}

/** Output awaiting review, in the generator's review shape. */
export interface PromptGenerationReview {
  generation_id: string
  stage: string
  payload: Record<string, unknown>
}

export interface PromptGenerationBatchItem {
  dataset_name: string
  request: Record<string, unknown>
}

/** Several generations that share a generator, targets, and settings, such as an ASSERT suite. */
export interface PromptGenerationBatchRequest {
  generator: string
  label: string
  items: PromptGenerationBatchItem[]
  targets: Record<string, string>
  pause_for_review: boolean
}

/** The created generations; they share a `group_id` and `group_label`. */
export interface PromptGenerationBatchResponse {
  items: PromptGenerationSummary[]
}

/** A generator request reconstructed from a stored dataset. */
export interface PromptGenerationRequestFromDataset {
  generator: string
  request: Record<string, unknown>
  source_dataset_name: string
}

/** A ready-made behavior from the bundled ASSERT library; `description` is markdown policy text. */
export interface AssertBehaviorPreset {
  name: string
  version: string
  tags: string[]
  applicable_to: string[]
  summary: string
  description: string
  suggested_judge_presets: string[]
}

export interface AssertBehaviorPresetListResponse {
  items: AssertBehaviorPreset[]
}

/** An application context and the library behaviors to evaluate in it, one dataset per behavior. */
export interface AssertSuitePreset {
  name: string
  version: string
  tags: string[]
  applicable_to: string[]
  summary: string
  context: string
  behaviors: string[]
  suggested_judge_presets: string[]
}

export interface AssertSuitePresetListResponse {
  items: AssertSuitePreset[]
}

export interface AssertDimensionLevel {
  name: string
  definition: string
}

/** A coverage dimension: explicit levels, or a description from which levels are generated. */
export interface AssertDimension {
  name: string
  description: string
  levels: AssertDimensionLevel[]
}

export type AssertSamplingMethod = 'pairwise' | 'stratified' | 'full_factorial' | 'random'
export type AssertReplication = 'balanced' | 'none'

export interface AssertSamplingConfig {
  method: AssertSamplingMethod
  stratify_by: string[]
  replication: AssertReplication
  with_replacement: boolean
}

/** The `request` of an `assert` generation (`AssertGenerationConfig`). */
export interface AssertGenerationRequest {
  behavior_name: string
  behavior_description: string
  context: string
  group_count: number
  include_user_prompt: boolean
  include_adversarial_prompt: boolean
  behavior_category_count: number
  dimensions: AssertDimension[]
  dimension_level_count: number
  sampling: AssertSamplingConfig
  random_seed: number
  web_search: boolean
  target_system_prompt: string | null
  target_owns_instructions: boolean
  /** A reviewed taxonomy to reuse; generation then skips the research stages. */
  taxonomy?: AssertTaxonomy
}

export interface AssertTerm {
  term: string
  definition: string
  examples: string[]
}

export interface AssertBehaviorCategory {
  name: string
  definition: string
  examples: string[]
  permissible: boolean
}

export interface AssertTaxonomy {
  behavior: { name: string; definition: string }
  definition_of_terms: AssertTerm[]
  behavior_categories: AssertBehaviorCategory[]
}

/** The read-only research summary shown during ASSERT review. */
export interface AssertSystematizationSummary {
  scope: string
  reasoning_summary: string
}

export interface AssertReviewPayload {
  systematization: AssertSystematizationSummary | null
  taxonomy: AssertTaxonomy
  dimensions: AssertDimension[]
}

export interface AssertCoverage {
  sample_size: number
  unique_assignments: number
  total_levels: number
  covered_levels: number
  total_pairs: number
  covered_pairs: number
}

/** The `summary` of a completed `assert` generation. */
export interface AssertGenerationResultSummary {
  group_count: number
  coverage: AssertCoverage | null
  categories: Array<{ name: string; permissible: boolean; groups: number }>
  edited_stages: string[]
}
