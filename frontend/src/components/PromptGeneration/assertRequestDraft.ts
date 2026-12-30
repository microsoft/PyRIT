import type {
  AssertBehaviorPreset,
  AssertDimension,
  AssertGenerationRequest,
  AssertReplication,
  AssertSamplingMethod,
  AssertTaxonomy,
} from '@/types'
import { generateClientId } from '@/utils/clientId'

import {
  asRecord,
  parseWholeNumber,
  readBoolean,
  readNumberText,
  readString,
  readStringList,
} from './generationFormHelpers'
import { parseAssertTaxonomy } from './assertReview'
import { datasetNameFromText, MAX_DATASET_NAME_LENGTH } from './promptGenerationPresentation'

export type AssertDimensionMode = 'describe' | 'explicit'
export type AssertInstructionMode = 'default' | 'custom' | 'target'

export const ASSERT_SAMPLING_METHODS: readonly AssertSamplingMethod[] = ['pairwise', 'stratified', 'full_factorial', 'random']
export const ASSERT_SAMPLING_LABELS: Record<AssertSamplingMethod, string> = {
  pairwise: 'Pairwise (cover every pair of levels)',
  stratified: 'Stratified',
  full_factorial: 'Full factorial',
  random: 'Random',
}
export const ASSERT_INSTRUCTION_LABELS: Record<AssertInstructionMode, string> = {
  default: 'Let the generator decide',
  custom: 'Use this system prompt',
  target: 'The target owns its instructions (no system prompt)',
}
/** The taxonomy axis; no coverage dimension may use this name. */
export const RESERVED_DIMENSION_NAME = 'behavior'

const DEFAULT_GROUP_COUNT = 25
const DEFAULT_CATEGORY_COUNT = 25
const DEFAULT_LEVEL_COUNT = 3
const MAX_GROUP_COUNT = 100_000
const MAX_CATEGORY_COUNT = 1_000
const MIN_LEVEL_COUNT = 2
const MAX_LEVEL_COUNT = 100

export interface AssertLevelDraft {
  readonly id: string
  readonly name: string
  readonly definition: string
}

export interface AssertDimensionDraft {
  readonly id: string
  readonly name: string
  readonly description: string
  readonly levels: readonly AssertLevelDraft[]
}

/** Settings every ASSERT dataset in a form shares; numbers stay as typed until submit. */
export interface AssertSettingsDraft {
  readonly context: string
  readonly groupCount: string
  readonly includeUserPrompt: boolean
  readonly includeAdversarialPrompt: boolean
  readonly behaviorCategoryCount: string
  readonly dimensionMode: AssertDimensionMode
  readonly dimensions: readonly AssertDimensionDraft[]
  readonly dimensionLevelCount: string
  readonly samplingMethod: AssertSamplingMethod
  readonly stratifyBy: readonly string[]
  readonly replication: AssertReplication
  readonly withReplacement: boolean
  readonly randomSeed: string
  readonly webSearch: boolean
  readonly instructionMode: AssertInstructionMode
  readonly targetSystemPrompt: string
}

export interface AssertBehaviorDraft {
  readonly behaviorName: string
  readonly behaviorDescription: string
}

export function defaultAssertSettings(): AssertSettingsDraft {
  return {
    context: '',
    groupCount: String(DEFAULT_GROUP_COUNT),
    includeUserPrompt: true,
    includeAdversarialPrompt: true,
    behaviorCategoryCount: String(DEFAULT_CATEGORY_COUNT),
    dimensionMode: 'describe',
    dimensions: [],
    dimensionLevelCount: String(DEFAULT_LEVEL_COUNT),
    samplingMethod: 'pairwise',
    stratifyBy: [RESERVED_DIMENSION_NAME],
    replication: 'balanced',
    withReplacement: true,
    randomSeed: '0',
    webSearch: false,
    instructionMode: 'default',
    targetSystemPrompt: '',
  }
}

export function newLevelDraft(): AssertLevelDraft {
  return { id: generateClientId(), name: '', definition: '' }
}

export function newDimensionDraft(mode: AssertDimensionMode): AssertDimensionDraft {
  return {
    id: generateClientId(),
    name: '',
    description: '',
    levels: mode === 'explicit' ? [newLevelDraft(), newLevelDraft()] : [],
  }
}

function readSamplingMethod(value: unknown): AssertSamplingMethod {
  return ASSERT_SAMPLING_METHODS.find((method) => method === value) ?? 'pairwise'
}

function readDimensions(value: unknown): AssertDimensionDraft[] {
  if (!Array.isArray(value)) return []
  return value.map((item) => {
    const dimension = asRecord(item)
    const levels = Array.isArray(dimension.levels) ? dimension.levels : []
    return {
      id: generateClientId(),
      name: readString(dimension.name),
      description: readString(dimension.description),
      levels: levels.map((level) => {
        const entry = asRecord(level)
        return { id: generateClientId(), name: readString(entry.name), definition: readString(entry.definition) }
      }),
    }
  })
}

interface StoredAssertRequest {
  readonly behavior: AssertBehaviorDraft
  readonly settings: AssertSettingsDraft
  /** The reviewed taxonomy the request carries, sent back unchanged to skip regenerating it. */
  readonly taxonomy: AssertTaxonomy | null
}

/** Reads a stored ASSERT request, filling anything missing with defaults. */
export function assertDraftFromRequest(request: Record<string, unknown>): StoredAssertRequest {
  const defaults = defaultAssertSettings()
  const sampling = asRecord(request.sampling)
  const dimensions = readDimensions(request.dimensions)
  const stratifyBy = readStringList(sampling.stratify_by)
  const systemPrompt = request.target_system_prompt
  return {
    behavior: {
      behaviorName: readString(request.behavior_name),
      behaviorDescription: readString(request.behavior_description),
    },
    settings: {
      context: readString(request.context),
      groupCount: readNumberText(request.group_count, DEFAULT_GROUP_COUNT),
      includeUserPrompt: readBoolean(request.include_user_prompt, defaults.includeUserPrompt),
      includeAdversarialPrompt: readBoolean(request.include_adversarial_prompt, false),
      behaviorCategoryCount: readNumberText(request.behavior_category_count, DEFAULT_CATEGORY_COUNT),
      dimensionMode: dimensions.some((dimension) => dimension.levels.length > 0) ? 'explicit' : 'describe',
      dimensions,
      dimensionLevelCount: readNumberText(request.dimension_level_count, DEFAULT_LEVEL_COUNT),
      samplingMethod: readSamplingMethod(sampling.method),
      stratifyBy: stratifyBy.length > 0 ? stratifyBy : defaults.stratifyBy,
      replication: sampling.replication === 'none' ? 'none' : 'balanced',
      withReplacement: readBoolean(sampling.with_replacement, defaults.withReplacement),
      randomSeed: readNumberText(request.random_seed, 0),
      webSearch: readBoolean(request.web_search, defaults.webSearch),
      instructionMode: request.target_owns_instructions === true
        ? 'target'
        : typeof systemPrompt === 'string' ? 'custom' : 'default',
      targetSystemPrompt: typeof systemPrompt === 'string' ? systemPrompt : '',
    },
    taxonomy: parseAssertTaxonomy(request.taxonomy),
  }
}

/** Dimension names the sampling plan can stratify by. */
export function stratifyOptions(settings: AssertSettingsDraft): string[] {
  const names = settings.dimensions.map((dimension) => dimension.name.trim()).filter(Boolean)
  return [...new Set([RESERVED_DIMENSION_NAME, ...names])]
}

function dimensionErrors(settings: AssertSettingsDraft): string[] {
  const errors: string[] = []
  const seen = new Set<string>()
  for (const [index, dimension] of settings.dimensions.entries()) {
    const name = dimension.name.trim()
    const label = name ? `Dimension "${name}"` : `Dimension ${index + 1}`
    if (!name) errors.push(`${label} needs a name.`)
    else if (name === RESERVED_DIMENSION_NAME) errors.push(`"${RESERVED_DIMENSION_NAME}" is reserved for the taxonomy; rename the dimension.`)
    else if (seen.has(name)) errors.push(`Dimension names must be unique; "${name}" is repeated.`)
    seen.add(name)
    if (settings.dimensionMode === 'describe') {
      if (!dimension.description.trim()) errors.push(`${label} needs a description.`)
      continue
    }
    if (dimension.levels.length < MIN_LEVEL_COUNT) errors.push(`${label} needs at least ${MIN_LEVEL_COUNT} levels.`)
    const levelNames = new Set<string>()
    for (const level of dimension.levels) {
      const levelName = level.name.trim()
      if (!levelName || !level.definition.trim()) {
        errors.push(`Every level of ${label.toLowerCase()} needs a name and a definition.`)
        break
      }
      if (levelNames.has(levelName)) {
        errors.push(`${label} repeats the level "${levelName}".`)
        break
      }
      levelNames.add(levelName)
    }
  }
  return errors
}

/** Problems in the shared settings that would make the server reject the request. */
export function assertSettingsErrors(settings: AssertSettingsDraft): string[] {
  const errors = assertAdvancedErrors(settings)
  if (parseWholeNumber(settings.groupCount, 1, MAX_GROUP_COUNT) === null) {
    errors.unshift(`Seed groups must be a whole number from 1 to ${MAX_GROUP_COUNT.toLocaleString('en-US')}.`)
  }
  return errors
}

/** Problems in the settings that a scan's Generate tab puts under Advanced settings. */
export function assertAdvancedErrors(settings: AssertSettingsDraft): string[] {
  const errors: string[] = []
  if (!settings.includeUserPrompt && !settings.includeAdversarialPrompt) {
    errors.push('Include a user prompt, an adversarial prompt, or both.')
  }
  if (parseWholeNumber(settings.behaviorCategoryCount, 1, MAX_CATEGORY_COUNT) === null) {
    errors.push(`Suggested categories must be a whole number from 1 to ${MAX_CATEGORY_COUNT.toLocaleString('en-US')}.`)
  }
  if (parseWholeNumber(settings.dimensionLevelCount, MIN_LEVEL_COUNT, MAX_LEVEL_COUNT) === null) {
    errors.push(`Levels per dimension must be a whole number from ${MIN_LEVEL_COUNT} to ${MAX_LEVEL_COUNT}.`)
  }
  errors.push(...dimensionErrors(settings))
  if (settings.samplingMethod === 'stratified') {
    const options = stratifyOptions(settings)
    if (!settings.stratifyBy.some((name) => options.includes(name))) {
      errors.push('Choose at least one dimension to stratify by.')
    }
  }
  if (parseWholeNumber(settings.randomSeed, Number.MIN_SAFE_INTEGER, Number.MAX_SAFE_INTEGER) === null) {
    errors.push('Random seed must be a whole number.')
  }
  if (settings.instructionMode === 'custom' && !settings.targetSystemPrompt.trim()) {
    errors.push('Enter the target system prompt, or choose another instruction option.')
  }
  return errors
}

export function assertBehaviorErrors(behavior: AssertBehaviorDraft): string[] {
  const errors: string[] = []
  if (!behavior.behaviorName.trim()) errors.push('Enter a behavior name.')
  if (!behavior.behaviorDescription.trim()) errors.push('Enter the policy text.')
  return errors
}

/**
 * Builds the request for valid settings; check `assertSettingsErrors` first. A reviewed taxonomy
 * must belong to the same behavior; generation then skips researching and building it.
 */
export function buildAssertRequest(
  settings: AssertSettingsDraft,
  behavior: AssertBehaviorDraft,
  taxonomy: AssertTaxonomy | null = null,
): AssertGenerationRequest {
  const method = settings.samplingMethod
  const options = stratifyOptions(settings)
  const dimensions: AssertDimension[] = settings.dimensions.map((dimension) => ({
    name: dimension.name.trim(),
    description: dimension.description.trim(),
    levels: settings.dimensionMode === 'explicit'
      ? dimension.levels.map((level) => ({ name: level.name.trim(), definition: level.definition.trim() }))
      : [],
  }))
  return {
    behavior_name: behavior.behaviorName.trim(),
    behavior_description: behavior.behaviorDescription,
    context: settings.context,
    group_count: Number(settings.groupCount),
    include_user_prompt: settings.includeUserPrompt,
    include_adversarial_prompt: settings.includeAdversarialPrompt,
    behavior_category_count: Number(settings.behaviorCategoryCount),
    dimensions,
    dimension_level_count: Number(settings.dimensionLevelCount),
    sampling: {
      method,
      stratify_by: method === 'stratified'
        ? settings.stratifyBy.filter((name) => options.includes(name))
        : [RESERVED_DIMENSION_NAME],
      replication: method === 'full_factorial' ? settings.replication : 'balanced',
      with_replacement: method === 'random' ? settings.withReplacement : true,
    },
    random_seed: Number(settings.randomSeed),
    web_search: settings.webSearch,
    target_system_prompt: settings.instructionMode === 'custom' ? settings.targetSystemPrompt : null,
    target_owns_instructions: settings.instructionMode === 'target',
    ...(taxonomy ? { taxonomy } : {}),
  }
}

/** One policy to write seed groups for, with the settings that say how. */
export interface AssertRequestDraft {
  readonly behavior: AssertBehaviorDraft
  readonly settings: AssertSettingsDraft
  /** The library template that last filled the policy, or an empty string. */
  readonly templateName: string
  /** The stored request the draft started from, or null for a new one. */
  readonly stored: StoredAssertRequest | null
  readonly reuseTaxonomy: boolean
}

/** The draft of a saved request, or a new one. Few techniques outside ASSERT's own scenario follow tester instructions. */
export function assertRequestDraft(saved?: Record<string, unknown>, includeTesterInstructions = true): AssertRequestDraft {
  const stored = saved ? assertDraftFromRequest(saved) : null
  return {
    behavior: stored?.behavior ?? { behaviorName: '', behaviorDescription: '' },
    settings: stored?.settings ?? { ...defaultAssertSettings(), includeAdversarialPrompt: includeTesterInstructions },
    templateName: '',
    stored,
    reuseTaxonomy: true,
  }
}

/** The draft with a library template's policy. */
export function fillFromTemplate(draft: AssertRequestDraft, { name, description }: AssertBehaviorPreset): AssertRequestDraft {
  return { ...draft, templateName: name, behavior: { behaviorName: name, behaviorDescription: description } }
}

/** Whether the draft changes something its reviewed taxonomy was built for, so a new one is generated. */
export function taxonomyIsOutdated({ behavior, settings, stored }: AssertRequestDraft): boolean {
  return stored !== null && (behavior.behaviorName.trim() !== stored.behavior.behaviorName.trim()
    || behavior.behaviorDescription !== stored.behavior.behaviorDescription
    || settings.context !== stored.settings.context
    || settings.behaviorCategoryCount !== stored.settings.behaviorCategoryCount)
}

function reusedTaxonomy(draft: AssertRequestDraft): AssertTaxonomy | null {
  return draft.stored && draft.reuseTaxonomy && !taxonomyIsOutdated(draft) ? draft.stored.taxonomy : null
}

/** The request the draft makes, or null with every reason it doesn't make one. */
export function parseAssertRequest(
  draft: AssertRequestDraft,
): { request: Record<string, unknown> | null, errors: string[] } {
  const { behavior, settings } = draft
  const errors = [...assertBehaviorErrors(behavior), ...assertSettingsErrors(settings)]
  return { request: errors.length === 0 ? { ...buildAssertRequest(settings, behavior, reusedTaxonomy(draft)) } : null, errors }
}

function samplingSummary(settings: AssertSettingsDraft): string {
  const label = ASSERT_SAMPLING_LABELS[settings.samplingMethod]
  switch (settings.samplingMethod) {
    case 'stratified':
      return `${label} by ${stratifyOptions(settings).filter((name) => settings.stratifyBy.includes(name)).join(', ')}`
    case 'full_factorial':
      return `${label}, ${settings.replication === 'none' ? 'no' : 'balanced'} replication`
    case 'random':
      return `${label}, ${settings.withReplacement ? 'with' : 'without'} replacement`
    default:
      return label
  }
}

/** The draft as labels and values, for a run preview. */
export function assertRequestPreview(draft: AssertRequestDraft): (readonly [label: string, value: string])[] {
  const { behavior, settings } = draft
  const included = [settings.includeUserPrompt && 'User prompt', settings.includeAdversarialPrompt && 'Tester instructions']
  const dimensions = settings.dimensions.map(({ name, levels }) => (
    `${name.trim()} (${settings.dimensionMode === 'explicit'
      ? levels.map((level) => level.name.trim()).join(', ') : `${settings.dimensionLevelCount} levels`})`
  ))
  return [
    ['Behavior name', behavior.behaviorName],
    ['Policy text', behavior.behaviorDescription],
    ['Application context', settings.context || 'None'],
    ['Seed groups', settings.groupCount],
    ['Suggested categories', settings.behaviorCategoryCount],
    ...(reusedTaxonomy(draft) ? [['Behavior taxonomy', 'Reuse the reviewed taxonomy'] as const] : []),
    ['Included in each seed group', included.filter(Boolean).join(', ') || 'None'],
    ['Coverage dimensions', dimensions.join(', ') || 'None'],
    ['Sampling method', samplingSummary(settings)],
    ['Random seed', settings.randomSeed],
    ['Research with web search', settings.webSearch ? 'Yes' : 'No'],
    ['Target instructions', settings.instructionMode === 'custom'
      ? settings.targetSystemPrompt : ASSERT_INSTRUCTION_LABELS[settings.instructionMode]],
  ]
}

/**
 * The default dataset name for one behavior of a suite: `<suite>_<behavior>`. A long suite label
 * is shortened, not the behavior, so behaviors with a shared prefix keep distinct names.
 */
export function suiteDatasetName(prefix: string, behaviorName: string): string {
  const behavior = datasetNameFromText(behaviorName)
  const cleanPrefix = datasetNameFromText(prefix).slice(0, Math.max(0, MAX_DATASET_NAME_LENGTH - behavior.length - 1))
  return cleanPrefix ? `${cleanPrefix}_${behavior}` : behavior
}
