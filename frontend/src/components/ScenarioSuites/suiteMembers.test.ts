import { makeScenario } from '@/test-utils/scenarioFixtures'
import { makePresetResponse, makeSuite } from '@/test-utils/scenarioSuiteFixtures'
import type { ScenarioPresetResponse } from '@/types'

import {
  formatScenarioCount,
  memberDatasetNames,
  memberDescription,
  memberScenarioName,
  memberTechniqueNames,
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

  it('expands pinned technique sets and falls back to the scenario defaults', () => {
    const [pinned, defaults] = pair(membersFor([
      makePresetResponse({ name: 'pinned', scenario_name: 'airt.jailbreak', techniques: ['all', 'crescendo'] }),
      makePresetResponse({ name: 'defaults', scenario_name: 'airt.jailbreak' }),
    ]))

    expect(memberTechniqueNames(pinned)).toEqual(['prompt_sending', 'skeleton_key', 'crescendo'])
    expect(memberTechniqueNames(defaults)).toEqual(['prompt_sending'])
  })

  it('expands a technique set that carries a modifier and keeps the modifier on each technique', () => {
    const [modified, single] = pair(membersFor([
      makePresetResponse({ name: 'modified', scenario_name: 'airt.jailbreak', techniques: ['all:converter.base64'] }),
      makePresetResponse({ name: 'single', scenario_name: 'airt.jailbreak', techniques: ['crescendo:converter.base64'] }),
    ]))

    expect(memberTechniqueNames(modified)).toEqual([
      'prompt_sending:converter.base64',
      'skeleton_key:converter.base64',
    ])
    expect(memberTechniqueNames(single)).toEqual(['crescendo:converter.base64'])
  })

  it('lists a technique once with every modifier that reaches it, as the run applies them', () => {
    const [overlapping] = pair(membersFor([
      makePresetResponse({
        name: 'overlapping',
        scenario_name: 'airt.jailbreak',
        techniques: ['prompt_sending', 'all:converter.base64'],
      }),
      makePresetResponse({ name: 'other', scenario_name: 'airt.jailbreak' }),
    ]))

    expect(memberTechniqueNames(overlapping)).toEqual([
      'prompt_sending:converter.base64',
      'skeleton_key:converter.base64',
    ])
  })

  it('shows a converter as often as the run applies it to a technique', () => {
    const [repeated] = pair(membersFor([
      makePresetResponse({
        name: 'repeated',
        scenario_name: 'airt.jailbreak',
        techniques: ['skeleton_key:converter.base64', 'all:converter.base64'],
      }),
      makePresetResponse({ name: 'other', scenario_name: 'airt.jailbreak' }),
    ]))

    expect(memberTechniqueNames(repeated)).toEqual([
      'skeleton_key:converter.base64:converter.base64',
      'prompt_sending:converter.base64',
    ])
  })

  it('names pinned datasets, else the scenario defaults', () => {
    const [pinned, defaults] = pair(membersFor([
      makePresetResponse({
        name: 'pinned',
        scenario_name: 'airt.jailbreak',
        datasets: { sources: [{ name: 'harmbench' }] },
      }),
      makePresetResponse({ name: 'defaults', scenario_name: 'airt.jailbreak' }),
    ]))

    expect(memberDatasetNames(pinned)).toEqual(['harmbench'])
    expect(memberDatasetNames(defaults)).toEqual(['airt_harms'])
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
