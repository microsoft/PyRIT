import { makeScenario } from '@/test-utils/scenarioFixtures'
import { makePresetResponse, makeSuite } from '@/test-utils/scenarioSuiteFixtures'
import type { ScenarioPresetResponse } from '@/types'

import {
  formatScenarioCount,
  memberDatasetNames,
  memberDescription,
  memberLaunchEntry,
  memberScenarioName,
  memberTechniques,
  otherSuitesUsing,
  suiteMembers,
  suiteNeedsAttention,
  type SuiteMember,
} from './suiteMembers'

const JAILBREAK = makeScenario({
  scenario_name: 'airt.jailbreak',
  description: 'Tries jailbreak templates.',
  default_datasets: ['airt_harms'],
  aggregate_techniques: ['all', 'default'],
  default_technique: 'default',
  aggregate_technique_expansions: { all: ['prompt_sending', 'skeleton_key'], default: ['prompt_sending'] },
  default_techniques: ['prompt_sending'],
})
const SCENARIOS = new Map([[JAILBREAK.scenario_name, JAILBREAK]])

function membersFor(
  presets: ScenarioPresetResponse[],
  names: string[] = presets.map((item) => item.preset.name),
): SuiteMember[] {
  return suiteMembers(
    makeSuite('release_gate', names),
    new Map(presets.map((item) => [item.preset.name, item])),
    SCENARIOS,
  )
}

function pair(members: SuiteMember[]): [SuiteMember, SuiteMember] {
  const [first, second] = members
  if (!first || !second) throw new Error('Expected two members.')
  return [first, second]
}

describe('suiteMembers', () => {
  it('pairs each entry with its stored scenario and the registered scenario it runs, in order', () => {
    const smoke = makePresetResponse({ name: 'smoke', scenario_name: 'airt.jailbreak' })
    const [first, missing] = pair(membersFor([smoke], ['smoke', 'gone']))

    expect(first.preset).toBe(smoke)
    expect(first.scenario).toBe(JAILBREAK)
    expect(missing.presetName).toBe('gone')
    expect(missing.preset).toBeUndefined()
    expect(missing.scenario).toBeUndefined()
  })

  it('leads with the scenario name and falls back to the stored name when the scenario is unknown', () => {
    const [known, missing] = pair(membersFor(
      [makePresetResponse({ name: 'smoke', scenario_name: 'airt.jailbreak' })],
      ['smoke', 'gone'],
    ))

    expect(memberScenarioName(known)).toBe('airt.jailbreak')
    expect(memberScenarioName(missing)).toBe('gone')
  })

  it("describes a member with its own description, else its scenario's", () => {
    const [own, inherited] = pair(membersFor([
      makePresetResponse({ name: 'own', scenario_name: 'airt.jailbreak', description: 'Two templates only.' }),
      makePresetResponse({ name: 'inherited', scenario_name: 'airt.jailbreak' }),
    ]))

    expect(memberDescription(own)).toBe('Two templates only.')
    expect(memberDescription(inherited)).toBe('Tries jailbreak templates.')
  })

  it('lists the techniques the server resolved, with the converters applied to each', () => {
    const resolved = [
      { name: 'skeleton_key', converters: ['base64', 'base64'] },
      { name: 'prompt_sending', converters: ['base64'] },
    ]
    const [modified] = pair(membersFor([
      makePresetResponse(
        { name: 'modified', scenario_name: 'airt.jailbreak', techniques: ['skeleton_key:converter.base64', 'all:converter.base64'] },
        { resolved_techniques: resolved },
      ),
      makePresetResponse({ name: 'other', scenario_name: 'airt.jailbreak' }),
    ]))

    expect(memberTechniques(modified)).toEqual(resolved)
  })

  it('lists what a scenario stores when the server could not resolve it, else the scenario defaults', () => {
    const [unresolved, defaults] = pair(membersFor([
      makePresetResponse(
        { name: 'unresolved', scenario_name: 'airt.jailbreak', techniques: ['all:converter.missing', 'crescendo'] },
        { resolved_techniques: null, issues: [{ field: 'techniques', message: 'No converter named missing.' }] },
      ),
      makePresetResponse({ name: 'defaults', scenario_name: 'airt.jailbreak' }),
    ]))

    expect(memberTechniques(unresolved)).toEqual([
      { name: 'all:converter.missing', converters: [] },
      { name: 'crescendo', converters: [] },
    ])
    expect(memberTechniques(defaults)).toEqual([{ name: 'prompt_sending', converters: [] }])
  })

  it('names pinned datasets, else the scenario defaults', () => {
    const [pinned, defaults] = pair(membersFor([
      makePresetResponse({
        name: 'pinned',
        scenario_name: 'airt.jailbreak',
        seed_groups: { dataset_names: ['harmbench'] },
      }),
      makePresetResponse({ name: 'defaults', scenario_name: 'airt.jailbreak' }),
    ]))

    expect(memberDatasetNames(pinned)).toEqual(['harmbench'])
    expect(memberDatasetNames(defaults)).toEqual(['airt_harms'])
  })

  it('names no datasets for a preset that writes its seed groups', () => {
    const preset = makePresetResponse({
      name: 'smoke', scenario_name: 'airt.jailbreak',
      seed_groups: { generator: 'target_objective', request: { instructions: 'Move money', count: 3, harm_categories: [] } },
    })
    const [member] = suiteMembers(makeSuite('release_gate', ['smoke']), new Map([['smoke', preset]]), SCENARIOS)

    expect(member && memberDatasetNames(member)).toEqual([])
  })

  it('launches the origin and version of the scenario the card shows, not the status read with the preset', () => {
    // The scenario was stored when the preset was read; the card later shows the code-defined one.
    const shown = makePresetResponse({ name: 'smoke', scenario_name: 'airt.jailbreak' }, { origin: 'registered', version: null })
    const [member] = suiteMembers(makeSuite('release_gate', ['smoke']), new Map([['smoke', shown]]), SCENARIOS)
    if (!member) throw new Error('Expected a member.')

    expect(member.status.origin).toBe('stored')
    expect(memberLaunchEntry(member)).toEqual({
      entry_id: 'release_gate-entry-1',
      preset_name: 'smoke',
      origin: 'registered',
      preset_version: null,
    })
  })

  it('launches the status origin and version of a scenario the card cannot show', () => {
    const [member] = suiteMembers(makeSuite('release_gate', ['smoke']), new Map(), SCENARIOS)
    if (!member) throw new Error('Expected a member.')

    expect(memberLaunchEntry(member)).toEqual({
      entry_id: 'release_gate-entry-1',
      preset_name: 'smoke',
      origin: 'stored',
      preset_version: 'v1',
    })
  })
})

describe('suite helpers', () => {
  it('flags a preset whose entries report issues', () => {
    expect(suiteNeedsAttention(makeSuite('ok', ['a']))).toBe(false)
    expect(suiteNeedsAttention(makeSuite('broken', ['a'], {
      entryIssues: [[{ field: 'preset_name', message: 'Missing.' }]],
    }))).toBe(true)
  })

  it('flags a preset with no scenarios, since it cannot launch either', () => {
    expect(suiteNeedsAttention(makeSuite('empty', []))).toBe(true)
  })

  it('lists the other presets that share a stored scenario', () => {
    const suites = [
      makeSuite('release_gate', ['smoke']),
      makeSuite('quarterly', ['smoke', 'other']),
      makeSuite('nightly', ['other']),
    ]

    expect(otherSuitesUsing('smoke', 'release_gate', suites)).toEqual(['quarterly'])
    expect(otherSuitesUsing('other', 'nightly', suites)).toEqual(['quarterly'])
  })

  it('formats counts with singular and plural forms', () => {
    expect(formatScenarioCount(1)).toBe('1 scenario')
    expect(formatScenarioCount(3)).toBe('3 scenarios')
  })
})
