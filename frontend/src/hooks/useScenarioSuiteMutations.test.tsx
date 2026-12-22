import { act, renderHook } from '@testing-library/react'

import { scenarioPresetsApi, scenarioSuitesApi } from '@/services/api'
import { makePresetResponse, makeSuite } from '@/test-utils/scenarioSuiteFixtures'
import type { ScenarioPresetResponse, ScenarioSuite } from '@/types'

import {
  type SuiteAttempt,
  type SuiteMutationOutcome,
  useScenarioSuiteMutations,
} from './useScenarioSuiteMutations'

jest.mock('@/services/api', () => ({
  scenarioPresetsApi: { create: jest.fn(), remove: jest.fn() },
  scenarioSuitesApi: { get: jest.fn(), list: jest.fn(), create: jest.fn(), update: jest.fn(), remove: jest.fn() },
}))

const mockCreatePreset = scenarioPresetsApi.create as jest.Mock
const mockRemovePreset = scenarioPresetsApi.remove as jest.Mock
const mockListSuites = scenarioSuitesApi.list as jest.Mock
const mockCreateSuite = scenarioSuitesApi.create as jest.Mock
const mockGetSuite = scenarioSuitesApi.get as jest.Mock
const mockUpdateSuite = scenarioSuitesApi.update as jest.Mock
const mockRemoveSuite = scenarioSuitesApi.remove as jest.Mock

const EXISTING = makePresetResponse({ name: 'release_gate_airt_jailbreak', scenario_name: 'airt.jailbreak' })
const PRESETS: ReadonlyMap<string, ScenarioPresetResponse> = new Map([[EXISTING.preset.name, EXISTING]])
const SUITE = makeSuite('release_gate', ['smoke'], { description: 'Before every release.' })

const NEW_JAILBREAK = { kind: 'new', scenarioName: 'airt.jailbreak' } as const

function apiError(status: number, detail: string): unknown {
  return { isAxiosError: true, response: { status, data: { detail } } }
}

function inUseError(suiteNames: string[], unreadableSuiteNames: string[] = []): unknown {
  return {
    isAxiosError: true,
    response: {
      status: 409,
      data: {
        type: '/errors/scenario-preset-in-use',
        detail: 'Scenario preset in use.',
        suite_names: suiteNames,
        unreadable_suite_names: unreadableSuiteNames,
      },
    },
  }
}

function renderMutations() {
  const onChanged = jest.fn()
  const view = renderHook(() => useScenarioSuiteMutations(PRESETS, onChanged))
  return { ...view, onChanged }
}

async function run(write: () => Promise<SuiteMutationOutcome>): Promise<SuiteMutationOutcome> {
  let outcome: SuiteMutationOutcome = { status: 'failed', error: 'not run' }
  await act(async () => { outcome = await write() })
  return outcome
}

function savedSuite(mock: jest.Mock, call = 0, argument = 0): ScenarioSuite {
  return mock.mock.calls[call][argument] as ScenarioSuite
}

function retryOf(outcome: SuiteMutationOutcome): SuiteAttempt {
  if (outcome.status === 'done' || outcome.retry === undefined) throw new Error('No retry offered.')
  return outcome.retry
}

describe('useScenarioSuiteMutations', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    mockCreatePreset.mockImplementation(async (preset) => makePresetResponse(preset))
    mockCreateSuite.mockResolvedValue(SUITE)
    mockUpdateSuite.mockResolvedValue(SUITE)
    mockRemoveSuite.mockResolvedValue(undefined)
  })

  it('creates the first scenario with scenario defaults, then the preset that holds it', async () => {
    const { result, onChanged } = renderMutations()

    const outcome = await run(() => result.current.createSuite({
      name: 'nightly', description: '  Every night.  ', scenario: { kind: 'new', scenarioName: 'garak.encoding' },
    }))

    expect(outcome).toEqual({ status: 'done' })
    expect(mockCreatePreset).toHaveBeenCalledWith({ name: 'nightly_garak_encoding', scenario_name: 'garak.encoding' })
    const suite = savedSuite(mockCreateSuite)
    expect(suite).toMatchObject({ name: 'nightly', schema_version: 1, description: 'Every night.' })
    expect(suite.entries).toEqual([{ entry_id: expect.any(String), preset_name: 'nightly_garak_encoding' }])
    expect(mockCreatePreset.mock.invocationCallOrder[0]).toBeLessThan(mockCreateSuite.mock.invocationCallOrder[0] ?? 0)
    expect(onChanged).toHaveBeenCalledTimes(1)
  })

  it('reports a saved scenario that the new preset could not hold, and retries without saving it twice', async () => {
    const { result } = renderMutations()
    mockCreateSuite.mockRejectedValueOnce(apiError(409, "Suite 'nightly' already exists."))
    mockGetSuite.mockRejectedValueOnce(apiError(404, 'Not found.'))
    const input = { name: 'nightly', description: '', scenario: { kind: 'new', scenarioName: 'garak.encoding' } } as const

    const outcome = await run(() => result.current.createSuite(input))

    expect(outcome).toEqual({
      status: 'partial',
      error: "A preset named 'nightly' was just created by someone else. Choose another name.",
      retry: { entryId: expect.any(String), presetName: 'nightly_garak_encoding' },
    })
    const retried = await run(() => result.current.createSuite({ ...input, name: 'nightly_two' }, retryOf(outcome)))
    expect(retried).toEqual({ status: 'done' })
    expect(mockGetSuite).toHaveBeenCalledWith('nightly_two')
    expect(mockCreatePreset).toHaveBeenCalledTimes(1)
    expect(savedSuite(mockCreateSuite, 1).entries[0]?.preset_name).toBe('nightly_garak_encoding')
  })

  it('stops before the preset when the scenario cannot be saved', async () => {
    const { result } = renderMutations()
    mockCreatePreset.mockRejectedValueOnce(apiError(403, 'Admin permission required.'))

    const outcome = await run(() => result.current.createSuite({
      name: 'nightly', description: '', scenario: { kind: 'new', scenarioName: 'x.y' },
    }))

    expect(outcome).toEqual({ status: 'failed', error: 'Admin permission required.' })
    expect(mockCreateSuite).not.toHaveBeenCalled()
  })

  it('adds a scenario under a unique internal name with the version it read', async () => {
    const { result } = renderMutations()

    const outcome = await run(() => result.current.addScenario(SUITE, NEW_JAILBREAK))

    expect(outcome).toEqual({ status: 'done' })
    expect(mockCreatePreset).toHaveBeenCalledWith({ name: 'release_gate_airt_jailbreak_2', scenario_name: 'airt.jailbreak' })
    expect(mockUpdateSuite).toHaveBeenCalledWith('release_gate', expect.anything(), 'release_gate-v1')
    expect(savedSuite(mockUpdateSuite, 0, 1).entries.map((entry) => entry.preset_name))
      .toEqual(['smoke', 'release_gate_airt_jailbreak_2'])
  })

  it('saves a new scenario with the settings configured for it under the name it chooses', async () => {
    const { result } = renderMutations()
    const settings = { techniques: ['crescendo'], include_baseline: false, scenario_params: { max_turns: 9 } }

    await run(() => result.current.addScenario(SUITE, { ...NEW_JAILBREAK, settings }))

    expect(mockCreatePreset).toHaveBeenCalledWith({
      ...settings, name: 'release_gate_airt_jailbreak_2', scenario_name: 'airt.jailbreak',
    })
  })

  it('says the scenario was saved but not added when the preset changed in between', async () => {
    const { result, onChanged } = renderMutations()
    mockUpdateSuite.mockRejectedValueOnce(apiError(409, 'Version mismatch.'))

    const outcome = await run(() => result.current.addScenario(SUITE, NEW_JAILBREAK))

    expect(outcome).toEqual({
      status: 'partial',
      error: "'release_gate' changed since it was loaded. Review it and try again.",
      retry: { entryId: expect.any(String), presetName: 'release_gate_airt_jailbreak_2' },
    })
    expect(onChanged).toHaveBeenCalledTimes(1)
  })

  it('retries adding to the preset as it is now, with its reloaded version and scenarios', async () => {
    const { result } = renderMutations()
    const reloaded = { ...makeSuite('release_gate', ['smoke', 'added_elsewhere']), version: 'release_gate-v2' }
    mockGetSuite.mockResolvedValueOnce(reloaded)

    // The stale snapshot the dialog opened with is what a retry is handed.
    const retry = { entryId: 'added-entry', presetName: 'release_gate_airt_jailbreak_2' }
    const outcome = await run(() => result.current.addScenario(SUITE, NEW_JAILBREAK, retry))

    expect(outcome).toEqual({ status: 'done' })
    expect(mockCreatePreset).not.toHaveBeenCalled()
    expect(mockGetSuite).toHaveBeenCalledWith('release_gate')
    expect(mockUpdateSuite).toHaveBeenCalledWith('release_gate', expect.anything(), 'release_gate-v2')
    expect(savedSuite(mockUpdateSuite, 0, 1).entries.map((entry) => entry.preset_name))
      .toEqual(['smoke', 'added_elsewhere', 'release_gate_airt_jailbreak_2'])
  })

  it('finishes a retry without adding twice when the lost write had already landed', async () => {
    const { result } = renderMutations()
    mockUpdateSuite.mockRejectedValueOnce(apiError(502, 'Bad gateway.'))

    const outcome = await run(() => result.current.addScenario(SUITE, NEW_JAILBREAK))
    const retry = retryOf(outcome)
    const landed = makeSuite('release_gate', ['smoke'])
    landed.suite.entries.push({ entry_id: retry.entryId, preset_name: retry.presetName })
    mockGetSuite.mockResolvedValueOnce({ ...landed, version: 'release_gate-v2' })

    expect(await run(() => result.current.addScenario(SUITE, NEW_JAILBREAK, retry))).toEqual({ status: 'done' })
    expect(mockCreatePreset).toHaveBeenCalledTimes(1)
    expect(mockUpdateSuite).toHaveBeenCalledTimes(1)
  })

  it('finishes a create retry without a second preset when the lost create had already landed', async () => {
    const { result } = renderMutations()
    mockCreateSuite.mockRejectedValueOnce(apiError(502, 'Bad gateway.'))
    const input = { name: 'nightly', description: '', scenario: { kind: 'new', scenarioName: 'garak.encoding' } } as const

    const outcome = await run(() => result.current.createSuite(input))
    const retry = retryOf(outcome)
    const landed = makeSuite('nightly', [])
    landed.suite.entries.push({ entry_id: retry.entryId, preset_name: retry.presetName })
    mockGetSuite.mockResolvedValueOnce(landed)

    expect(await run(() => result.current.createSuite(input, retry))).toEqual({ status: 'done' })
    expect(mockCreatePreset).toHaveBeenCalledTimes(1)
    expect(mockCreateSuite).toHaveBeenCalledTimes(1)
  })

  it('adds a saved scenario as is, without saving a copy', async () => {
    const { result } = renderMutations()

    const added = await run(() => result.current.addScenario(SUITE, { kind: 'saved', presetName: 'shared_smoke' }))
    const created = await run(() => result.current.createSuite({
      name: 'nightly', description: '', scenario: { kind: 'saved', presetName: 'shared_smoke' },
    }))

    expect(added).toEqual({ status: 'done' })
    expect(created).toEqual({ status: 'done' })
    expect(mockCreatePreset).not.toHaveBeenCalled()
    expect(savedSuite(mockUpdateSuite, 0, 1).entries.map((entry) => entry.preset_name)).toEqual(['smoke', 'shared_smoke'])
    expect(savedSuite(mockCreateSuite).entries.map((entry) => entry.preset_name)).toEqual(['shared_smoke'])
  })

  it('reports a taken scenario name as a name conflict, not a changed preset', async () => {
    const { result } = renderMutations()
    mockCreatePreset.mockRejectedValueOnce(apiError(409, "Preset 'release_gate_airt_jailbreak_2' already exists."))

    const outcome = await run(() => result.current.addScenario(SUITE, NEW_JAILBREAK))

    expect(outcome).toEqual({
      status: 'failed',
      error: "Couldn't save the scenario because the name 'release_gate_airt_jailbreak_2' is already taken. "
        + 'Try again to save it under another name.',
    })
    expect(mockUpdateSuite).not.toHaveBeenCalled()
  })

  it('saves under another name after a refused one, even when the reload does not list it', async () => {
    const { result } = renderMutations()
    // A stored document this PyRIT can't read holds the name, so the presets never list it.
    mockCreatePreset.mockRejectedValueOnce(apiError(409, "Preset 'release_gate_airt_jailbreak_2' already exists."))

    await run(() => result.current.addScenario(SUITE, NEW_JAILBREAK))
    const retried = await run(() => result.current.addScenario(SUITE, NEW_JAILBREAK))

    expect(retried).toEqual({ status: 'done' })
    expect(mockCreatePreset).toHaveBeenLastCalledWith({
      name: 'release_gate_airt_jailbreak_3',
      scenario_name: 'airt.jailbreak',
    })
  })

  it('refuses to change a preset defined in code', async () => {
    const { result } = renderMutations()
    const registered = makeSuite('builtin', ['smoke'], { origin: 'registered' })

    const outcome = await run(() => result.current.addScenario(registered, NEW_JAILBREAK))

    expect(outcome).toEqual({ status: 'failed', error: "'builtin' is defined in code and cannot be changed here." })
    expect(mockCreatePreset).not.toHaveBeenCalled()
    expect(await run(() => result.current.removeEntry(registered, 'builtin-entry-1'))).toMatchObject({ status: 'failed' })
    expect(mockUpdateSuite).not.toHaveBeenCalled()
  })

  it('removes one entry and keeps the rest in order', async () => {
    const { result } = renderMutations()
    const suite = makeSuite('release_gate', ['a', 'b', 'c'])

    await run(() => result.current.removeEntry(suite, 'release_gate-entry-2'))

    expect(savedSuite(mockUpdateSuite, 0, 1).entries.map((entry) => entry.preset_name)).toEqual(['a', 'c'])
    expect(mockCreatePreset).not.toHaveBeenCalled()
  })

  it('updates the description and drops it when cleared', async () => {
    const { result } = renderMutations()

    await run(() => result.current.updateDescription(SUITE, ' Weekly. '))
    await run(() => result.current.updateDescription(SUITE, '   '))

    expect(savedSuite(mockUpdateSuite, 0, 1).description).toBe('Weekly.')
    expect(savedSuite(mockUpdateSuite, 1, 1)).not.toHaveProperty('description')
    expect(savedSuite(mockUpdateSuite, 1, 1).entries).toEqual(SUITE.suite.entries)
  })

  it('deletes with the version it read and explains a conflict', async () => {
    const { result } = renderMutations()
    mockRemoveSuite.mockRejectedValueOnce(apiError(409, 'Version mismatch.'))

    const outcome = await run(() => result.current.deleteSuite(SUITE))

    expect(mockRemoveSuite).toHaveBeenCalledWith('release_gate', 'release_gate-v1')
    expect(outcome).toEqual({
      status: 'failed',
      error: "'release_gate' changed since it was loaded. Review it and try again.",
    })
    expect(await run(() => result.current.deleteSuite(SUITE))).toEqual({ status: 'done' })
  })

  it('names the presets the server says use a scenario it refused to delete, without re-reading them', async () => {
    const { result } = renderMutations()
    mockListSuites.mockRejectedValue(apiError(503, 'Busy.'))
    mockRemovePreset.mockRejectedValueOnce(inUseError(['nightly', 'release_gate']))

    const outcome = await run(() => result.current.deleteScenario(EXISTING))

    expect(mockRemovePreset).toHaveBeenCalledWith('release_gate_airt_jailbreak', 'v1')
    expect(mockListSuites).not.toHaveBeenCalled()
    expect(outcome).toEqual({
      status: 'failed',
      error: "'release_gate_airt_jailbreak' was not deleted because nightly, release_gate now uses it.",
    })
  })

  it('says which saved presets could not be read, and how to recover, when the server refuses a delete for them', async () => {
    const { result } = renderMutations()
    mockRemovePreset.mockRejectedValueOnce(inUseError([], ['broken', 'newer']))

    const outcome = await run(() => result.current.deleteScenario(EXISTING))

    expect(outcome).toEqual({
      status: 'failed',
      error: "'release_gate_airt_jailbreak' was not deleted because saved preset(s) broken, newer can't be read "
        + "to check. If a newer PyRIT version saved one, delete 'release_gate_airt_jailbreak' with that version "
        + 'instead. Otherwise fix or remove broken.json, newer.json in the scenario suite store '
        + '(~/.pyrit/scenario_suites unless scenario_suites_source sets another), then delete again.',
    })
  })

  it('reports a scenario delete with a stale version as changed', async () => {
    const { result } = renderMutations()
    mockRemovePreset.mockRejectedValueOnce(apiError(409, 'Version mismatch.'))

    const outcome = await run(() => result.current.deleteScenario(EXISTING))

    expect(outcome).toEqual({
      status: 'failed',
      error: "'release_gate_airt_jailbreak' changed since it was loaded. Review it and try again.",
    })
  })

  it('is busy while a write is in flight', async () => {
    const { result } = renderMutations()
    let release: () => void = () => {}
    mockRemoveSuite.mockReturnValueOnce(new Promise<void>((resolve) => { release = resolve }))

    let pending: Promise<SuiteMutationOutcome> = Promise.resolve({ status: 'done' })
    act(() => { pending = result.current.deleteSuite(SUITE) })
    expect(result.current.busy).toBe(true)
    await act(async () => {
      release()
      await pending
    })
    expect(result.current.busy).toBe(false)
  })
})
