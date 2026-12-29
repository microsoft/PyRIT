import type { FilterOption, TargetCapabilities, TargetInstance } from '@/types'
import { targetType } from '@/utils/targetIdentity'

/** Who can see and use a target: everyone (`shared`) or only the requesting user (`yours`). */
export type TargetAccount = 'shared' | 'yours'

/** Display name for each account, shared by the table and the filters. */
export const TARGET_ACCOUNT_LABELS: Readonly<Record<TargetAccount, string>> = {
  shared: 'Shared',
  yours: 'Yours',
}

export function targetAccount(target: Pick<TargetInstance, 'private'>): TargetAccount {
  return target.private === true ? 'yours' : 'shared'
}

/** Display name for each known modality, shared by the table icons and the filters. */
export const MODALITY_LABELS: Readonly<Record<string, string>> = {
  text: 'Text',
  image_path: 'Image',
  audio_path: 'Audio',
  video_path: 'Video',
  reasoning: 'Reasoning',
  function_call: 'Function call',
  function_call_output: 'Function call output',
  tool_call: 'Tool call',
  binary_path: 'File',
  url: 'URL',
}

/** Canonical display order for modalities; unknown values are appended last. */
const MODALITY_ORDER: readonly string[] = [
  'text',
  'image_path',
  'audio_path',
  'video_path',
  'reasoning',
  'function_call',
  'function_call_output',
  'tool_call',
  'binary_path',
  'url',
]

type CapabilityKey = Extract<keyof TargetCapabilities, `supports_${string}`>

interface CapabilityDetails {
  label: string
  /** Shorter name for the Targets table's tags, when the label is too long for them. */
  tag?: string
  description: string
}

/** Every capability a target can declare, most important first. The Targets table tags the first few a target supports. */
const CAPABILITY_DETAILS: Readonly<Record<CapabilityKey, CapabilityDetails>> = {
  supports_multi_turn: { label: 'Multi-turn', description: 'conversations with more than one turn' },
  supports_system_prompt: { label: 'System Prompt', description: 'instructions that apply to the whole conversation' },
  supports_json_output: { label: 'JSON Output', tag: 'JSON', description: 'replies in JSON format' },
  supports_function_tools: { label: 'Function Tools', tag: 'Tools', description: 'calling function tools (needs tools set up on the target)' },
  supports_editable_history: { label: 'Edit History', description: 'changes to earlier turns of a conversation' },
  supports_prefill: { label: 'Prefill', description: 'the start of the reply, for the model to continue' },
  supports_web_search: { label: 'Web Search', description: 'searching the web while it answers (needs web search set up on the target)' },
  supports_multi_message_pieces: { label: 'Multi-piece', description: 'several message pieces in one request' },
  supports_json_schema: { label: 'JSON Schema', description: 'replies that follow a JSON schema' },
  supports_streaming_audio: { label: 'Streaming Audio', description: 'live audio sessions' },
  supports_logprobs: { label: 'Log Probabilities', tag: 'Logprobs', description: 'the log probability of each token in a reply' },
  supports_temperature: { label: 'Temperature', description: 'a temperature for each request' },
  supports_grammar: { label: 'Grammar', description: 'replies that follow a grammar' },
  supports_responses: { label: 'Responses', description: 'replies to the requests it receives' },
}

export const CAPABILITIES = (Object.keys(CAPABILITY_DETAILS) as CapabilityKey[])
  .map((key: CapabilityKey) => ({ key, ...CAPABILITY_DETAILS[key] }))

type ModalityField = 'supported_input_modalities' | 'supported_output_modalities'

/** Selected values per filter; an empty list means the filter is off. */
export interface TargetFilters {
  types: string[]
  accounts: string[]
  inputs: string[]
  outputs: string[]
  capabilities: string[]
}

export const DEFAULT_TARGET_FILTERS: TargetFilters = { types: [], accounts: [], inputs: [], outputs: [], capabilities: [] }

/** Account choices in display order. */
const ACCOUNT_OPTIONS: readonly FilterOption[] = (Object.keys(TARGET_ACCOUNT_LABELS) as TargetAccount[])
  .map((account: TargetAccount) => ({ value: account, label: TARGET_ACCOUNT_LABELS[account] }))

/** Choices per filter; a filter with no choices cannot narrow the table and is not shown. */
export type TargetFilterOptions = Record<keyof TargetFilters, FilterOption[]>

/** Known modalities in canonical order, followed by the rest in their given order. */
export function orderModalities(modalities: string[]): string[] {
  const known = MODALITY_ORDER.filter((modality: string) => modalities.includes(modality))
  const extras = modalities.filter((modality: string) => !MODALITY_ORDER.includes(modality))
  return [...known, ...extras]
}

function supportsModality(target: TargetInstance, field: ModalityField, modality: string): boolean {
  return (target.capabilities?.[field] ?? []).includes(modality)
}

function supportsCapability(target: TargetInstance, key: string): boolean {
  return target.capabilities?.[key as CapabilityKey] === true
}

/** Keep only the choices some target lacks; if none, the filter could not hide a row. */
function narrowingOptions(
  targets: TargetInstance[],
  options: FilterOption[],
  supports: (target: TargetInstance, value: string) => boolean,
): FilterOption[] {
  const canNarrow = options.some((option: FilterOption) =>
    targets.some((target: TargetInstance) => !supports(target, option.value)))
  return canNarrow ? options : []
}

function modalityOptions(targets: TargetInstance[], field: ModalityField): FilterOption[] {
  const present = new Set<string>()
  for (const target of targets) {
    for (const modality of target.capabilities?.[field] ?? []) {
      present.add(modality)
    }
  }
  // Sorting first puts modalities the GUI does not know yet at the end in alphabetical order.
  const options = orderModalities([...present].sort()).map((modality: string) => ({
    value: modality,
    label: MODALITY_LABELS[modality] ?? modality,
  }))
  return narrowingOptions(targets, options, (target, modality) => supportsModality(target, field, modality))
}

function capabilityOptions(targets: TargetInstance[]): FilterOption[] {
  const options = CAPABILITIES
    .filter(({ key }) => targets.some((target: TargetInstance) => supportsCapability(target, key)))
    .map(({ key, label }) => ({ value: key, label }))
  return narrowingOptions(targets, options, supportsCapability)
}

/** Like types, accounts can narrow the table only when the targets use more than one. */
function accountOptions(targets: TargetInstance[]): FilterOption[] {
  const present = new Set(targets.map((target: TargetInstance) => targetAccount(target)))
  return present.size > 1 ? [...ACCOUNT_OPTIONS] : []
}

/** Display name of a selected value that no current target offers. */
function retainedOptionLabel(key: keyof TargetFilters, value: string): string | undefined {
  switch (key) {
    case 'types':
      return value
    case 'accounts':
      return ACCOUNT_OPTIONS.find((option: FilterOption) => option.value === value)?.label
    case 'capabilities':
      return CAPABILITIES.find(({ key: capability }) => capability === value)?.label
    default:
      return MODALITY_LABELS[value]
  }
}

/** Current choices plus selected values that must remain visible and removable. */
export function getTargetFilterOptions(
  targets: TargetInstance[], filters: TargetFilters = DEFAULT_TARGET_FILTERS,
): TargetFilterOptions {
  const types = [...new Set(targets.map((target: TargetInstance) => targetType(target)))].sort()
  const options: TargetFilterOptions = {
    types: types.length > 1 ? types.map((type: string) => ({ value: type, label: type })) : [],
    accounts: accountOptions(targets),
    inputs: modalityOptions(targets, 'supported_input_modalities'),
    outputs: modalityOptions(targets, 'supported_output_modalities'),
    capabilities: capabilityOptions(targets),
  }
  for (const key of ['types', 'accounts', 'inputs', 'outputs', 'capabilities'] as const) {
    for (const value of filters[key]) {
      if (options[key].some((option: FilterOption) => option.value === value)) continue
      options[key].push({ value, label: retainedOptionLabel(key, value) ?? value })
    }
  }
  return options
}

export function hasActiveTargetFilters(filters: TargetFilters): boolean {
  return Object.values(filters).some((values: string[]) => values.length > 0)
}

/**
 * Whether a target passes every filter. Types, accounts, inputs, and outputs match any selected value;
 * capabilities are requirements, so a target must support every selected one.
 */
export function targetMatchesFilters(target: TargetInstance, filters: TargetFilters): boolean {
  const matchesAny = (selected: string[], matches: (value: string) => boolean): boolean =>
    selected.length === 0 || selected.some(matches)
  return matchesAny(filters.types, (type: string) => targetType(target) === type)
    && matchesAny(filters.accounts, (account: string) => targetAccount(target) === account)
    && matchesAny(filters.inputs, (modality: string) => supportsModality(target, 'supported_input_modalities', modality))
    && matchesAny(filters.outputs, (modality: string) => supportsModality(target, 'supported_output_modalities', modality))
    && filters.capabilities.every((key: string) => supportsCapability(target, key))
}
