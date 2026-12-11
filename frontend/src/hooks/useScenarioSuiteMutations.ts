import { useCallback, useRef, useState } from 'react'

import type { PresetSettings } from '@/components/ScenarioPresets/scenarioPresetForm'
import { scenarioPresetsApi, scenarioSuitesApi } from '@/services/api'
import { apiErrorMessage, scenarioPresetInUse, toApiError } from '@/services/errors'
import type { ScenarioPresetResponse, ScenarioSuite, ScenarioSuiteResponse } from '@/types'
import { generateClientId } from '@/utils/clientId'
import { suggestRegistryName } from '@/utils/registryName'

const SUITE_SCHEMA_VERSION = 1

/**
 * Where an added scenario comes from: a new scenario saved with the settings configured for
 * it, or a scenario already saved (stored or defined in code), which is added without a copy.
 * A new scenario without settings uses its scenario's defaults.
 */
export type SuiteScenarioSource =
  | { readonly kind: 'new'; readonly scenarioName: string; readonly settings?: PresetSettings }
  | { readonly kind: 'saved'; readonly presetName: string }

/**
 * Identifies one add so a retry finishes it instead of adding it twice. A write whose
 * response was lost may still have landed, so a retry first checks for `entryId`.
 */
export interface SuiteAttempt {
  readonly entryId: string
  /** The scenario the add references, so a retry does not save another copy. */
  readonly presetName: string
}

/**
 * How a change ended. `partial` means a new scenario was saved but is not in the preset
 * yet. Any outcome with `retry` may have reached the preset; pass it back to retry.
 */
export type SuiteMutationOutcome =
  | { readonly status: 'done' }
  | { readonly status: 'failed'; readonly error: string; readonly retry?: SuiteAttempt }
  | { readonly status: 'partial'; readonly error: string; readonly retry: SuiteAttempt }

export interface NewSuiteInput {
  readonly name: string
  readonly description: string
  readonly scenario: SuiteScenarioSource
}

export interface ScenarioSuiteMutations {
  readonly busy: boolean
  /** Saves the first scenario if it is new, then the preset that holds it. */
  readonly createSuite: (input: NewSuiteInput, retry?: SuiteAttempt) => Promise<SuiteMutationOutcome>
  /**
   * Saves the scenario if it is new, then appends it to the preset. A saved scenario, such
   * as one no preset uses, is appended as it is rather than copied.
   */
  readonly addScenario: (
    item: ScenarioSuiteResponse,
    scenario: SuiteScenarioSource,
    retry?: SuiteAttempt,
  ) => Promise<SuiteMutationOutcome>
  /** Takes a scenario out of the preset. The stored scenario itself is kept. */
  readonly removeEntry: (item: ScenarioSuiteResponse, entryId: string) => Promise<SuiteMutationOutcome>
  /** Sends the version of `item`, the preset as the operator saw it when they started editing. */
  readonly updateDescription: (item: ScenarioSuiteResponse, description: string) => Promise<SuiteMutationOutcome>
  /** Deletes the preset. The scenarios it referenced stay stored. */
  readonly deleteSuite: (item: ScenarioSuiteResponse) => Promise<SuiteMutationOutcome>
  /**
   * Deletes a stored scenario. The server refuses with a typed 409 naming the presets that
   * use it, or that can't be read to check; any other 409 means the scenario changed.
   */
  readonly deleteScenario: (item: ScenarioPresetResponse) => Promise<SuiteMutationOutcome>
}

/** A 409 on a write that sent an expected version means someone else changed the preset first. */
function errorMessage(err: unknown, name: string): string {
  const apiError = toApiError(err)
  return apiError.status === 409
    ? `'${name}' changed since it was loaded. Review it and try again.`
    : apiError.detail
}

function failure(err: unknown, name: string): SuiteMutationOutcome {
  return { status: 'failed', error: errorMessage(err, name) }
}

function takenMessage(name: string): string {
  return `A preset named '${name}' was just created by someone else. Choose another name.`
}

/** A preset write failed after the attempt had a scenario, so the dialog offers Retry. */
function retryable(scenario: SuiteScenarioSource, error: string, retry: SuiteAttempt): SuiteMutationOutcome {
  return scenario.kind === 'new' ? { status: 'partial', error, retry } : { status: 'failed', error, retry }
}

function withDescription(suite: ScenarioSuite, description: string): ScenarioSuite {
  const next: ScenarioSuite = { ...suite }
  const trimmed = description.trim()
  if (trimmed === '') {
    delete next.description
  } else {
    next.description = trimmed
  }
  return next
}

function appendEntry(suite: ScenarioSuite, attempt: SuiteAttempt): ScenarioSuite {
  return { ...suite, entries: [...suite.entries, { entry_id: attempt.entryId, preset_name: attempt.presetName }] }
}

function hasEntry(suite: ScenarioSuite, attempt: SuiteAttempt): boolean {
  return suite.entries.some((entry) => entry.entry_id === attempt.entryId)
}

async function findSuite(name: string): Promise<ScenarioSuiteResponse | null> {
  try {
    return await scenarioSuitesApi.get(name)
  } catch (err: unknown) {
    if (toApiError(err).status === 404) return null
    throw err
  }
}

/**
 * Creates and changes presets (backend scenario suites) through the existing suite and
 * preset endpoints. Adding a new scenario takes two writes, so a failure between them is
 * reported as `partial` rather than hidden. `onChanged` reloads the library after any
 * write, including a failed one, so the next attempt sees current versions.
 */
export function useScenarioSuiteMutations(
  presets: ReadonlyMap<string, ScenarioPresetResponse>,
  onChanged: () => void,
): ScenarioSuiteMutations {
  const [busy, setBusy] = useState(false)
  // Names the server refused as taken. A stored document this PyRIT can't read holds its name
  // without ever being listed, so the reload alone would suggest the same name again.
  const refusedNames = useRef(new Set<string>())

  const run = useCallback(async (
    write: () => Promise<SuiteMutationOutcome>,
  ): Promise<SuiteMutationOutcome> => {
    setBusy(true)
    try {
      return await write()
    } finally {
      setBusy(false)
      onChanged()
    }
  }, [onChanged])

  /** Returns the attempt to write, or the reason the scenario could not be saved. */
  const startAttempt = useCallback(async (
    suiteName: string,
    scenario: SuiteScenarioSource,
    retry: SuiteAttempt | undefined,
  ): Promise<SuiteAttempt | { readonly error: string }> => {
    if (retry) return retry
    if (scenario.kind === 'saved') return { entryId: generateClientId(), presetName: scenario.presetName }
    const taken = new Set([...presets.keys(), ...refusedNames.current])
    const name = suggestRegistryName(suiteName, taken, scenario.scenarioName)
    try {
      const saved = await scenarioPresetsApi.create({ ...scenario.settings, name, scenario_name: scenario.scenarioName })
      return { entryId: generateClientId(), presetName: saved.preset.name }
    } catch (err: unknown) {
      const apiError = toApiError(err)
      // A rejected configuration names each field the server refused, such as launch_defaults.objective_scorer.
      if (apiError.status !== 409) return { error: apiErrorMessage(apiError) }
      refusedNames.current.add(name)
      return {
        error: `Couldn't save the scenario because the name '${name}' is already taken. Try again to save it under another name.`,
      }
    }
  }, [presets])

  const createSuite = useCallback((
    input: NewSuiteInput,
    retry?: SuiteAttempt,
  ): Promise<SuiteMutationOutcome> => run(async () => {
    const attempt = await startAttempt(input.name, input.scenario, retry)
    if ('error' in attempt) return { status: 'failed', error: attempt.error }
    const suite = withDescription(
      { name: input.name, schema_version: SUITE_SCHEMA_VERSION, entries: [] },
      input.description,
    )
    try {
      if (retry) {
        const existing = await findSuite(input.name)
        if (existing) {
          return hasEntry(existing.suite, attempt)
            ? { status: 'done' }
            : retryable(input.scenario, takenMessage(input.name), attempt)
        }
      }
      await scenarioSuitesApi.create(appendEntry(suite, attempt))
      return { status: 'done' }
    } catch (err: unknown) {
      const apiError = toApiError(err)
      // The dialog rejects known names first, so a 409 here means another user just took it.
      const error = apiError.status === 409 ? takenMessage(input.name) : apiError.detail
      return retryable(input.scenario, error, attempt)
    }
  }), [run, startAttempt])

  const addScenario = useCallback((
    item: ScenarioSuiteResponse,
    scenario: SuiteScenarioSource,
    retry?: SuiteAttempt,
  ): Promise<SuiteMutationOutcome> => run(async () => {
    const { name } = item.suite
    if (item.version === null) {
      return { status: 'failed', error: `'${name}' is defined in code and cannot be changed here.` }
    }
    const attempt = await startAttempt(name, scenario, retry)
    if ('error' in attempt) return { status: 'failed', error: attempt.error }
    try {
      // A retry follows a failed write, often a 409, so it appends to the preset as it is now,
      // unless the earlier try already added the scenario.
      const current = retry ? await scenarioSuitesApi.get(name) : item
      if (retry && hasEntry(current.suite, attempt)) return { status: 'done' }
      if (current.version === null) {
        return { status: 'failed', error: `'${name}' is defined in code and cannot be changed here.` }
      }
      await scenarioSuitesApi.update(name, appendEntry(current.suite, attempt), current.version)
      return { status: 'done' }
    } catch (err: unknown) {
      return retryable(scenario, errorMessage(err, name), attempt)
    }
  }), [run, startAttempt])

  const update = useCallback((
    item: ScenarioSuiteResponse,
    next: ScenarioSuite,
  ): Promise<SuiteMutationOutcome> => run(async () => {
    if (item.version === null) {
      return { status: 'failed', error: `'${item.suite.name}' is defined in code and cannot be changed here.` }
    }
    try {
      await scenarioSuitesApi.update(item.suite.name, next, item.version)
      return { status: 'done' }
    } catch (err: unknown) {
      return failure(err, item.suite.name)
    }
  }), [run])

  const removeEntry = useCallback((item: ScenarioSuiteResponse, entryId: string) => update(item, {
    ...item.suite,
    entries: item.suite.entries.filter((entry) => entry.entry_id !== entryId),
  }), [update])

  const updateDescription = useCallback(
    (item: ScenarioSuiteResponse, description: string) => update(item, withDescription(item.suite, description)),
    [update],
  )

  const deleteSuite = useCallback((item: ScenarioSuiteResponse): Promise<SuiteMutationOutcome> => run(async () => {
    try {
      await scenarioSuitesApi.remove(item.suite.name, item.version ?? undefined)
      return { status: 'done' }
    } catch (err: unknown) {
      return failure(err, item.suite.name)
    }
  }), [run])

  const deleteScenario = useCallback((item: ScenarioPresetResponse): Promise<SuiteMutationOutcome> => run(async () => {
    const { name } = item.preset
    try {
      await scenarioPresetsApi.remove(name, item.version ?? undefined)
      return { status: 'done' }
    } catch (err: unknown) {
      const apiError = toApiError(err)
      // The server's in-use refusal names the presets, so they are not re-read to guess which.
      const inUse = scenarioPresetInUse(apiError)
      if (inUse !== null) {
        const unreadable = inUse.unreadableSuiteNames
        const reasons = [
          ...(inUse.suiteNames.length > 0 ? [`${inUse.suiteNames.join(', ')} now uses it`] : []),
          ...(unreadable.length > 0 ? [`saved preset(s) ${unreadable.join(', ')} can't be read to check`] : []),
        ]
        // An unreadable preset isn't listed on any page, so the message says where to fix it.
        // A preset a newer PyRIT saved is valid there, so that safe branch comes first.
        const remedy = unreadable.length > 0
          ? ` If a newer PyRIT version saved ${unreadable.length === 1 ? 'it' : 'one'}, delete '${name}' with that `
            + `version instead. Otherwise fix or remove ${unreadable.map((suiteName) => `${suiteName}.json`).join(', ')} `
            + 'in the scenario suite store (~/.pyrit/scenario_suites unless scenario_suites_source sets another), '
            + 'then delete again.'
          : ''
        return {
          status: 'failed',
          error: reasons.length > 0
            ? `'${name}' was not deleted because ${reasons.join(' and ')}.${remedy}`
            : apiError.detail,
        }
      }
      return failure(err, name)
    }
  }), [run])

  return { busy, createSuite, addScenario, removeEntry, updateDescription, deleteSuite, deleteScenario }
}
