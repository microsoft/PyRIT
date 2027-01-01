import {
  attackConversationRoutePath,
  attackRoutePath,
  catalogPathFromNavigationState,
  DATASET_DETAIL_PATH,
  datasetDetailPath,
  datasetNameFromSearchParams,
  datasetNamesFromSearchParams,
  datasetQueryName,
  scenarioLaunchRoutePath,
  routerPathParamValue,
  scenarioRunAttackRoutePath,
  scenarioRunProvenance,
  scenarioRunRoutePath,
  findingEvidenceOrigin,
  isDatasetsPath,
  isChatPath,
} from './routeParams'
import attackConversationRouteCases from './attackConversationRoute.cases.json'

const SCENARIO_RESULT_ID = '123e4567-e89b-12d3-a456-426614174000'

describe('attack conversation route contract', () => {
  // The backend's findings export builds the same links; its tests check these cases too.
  it.each(attackConversationRouteCases)('builds $path', (routeCase) => {
    expect(attackConversationRoutePath(
      routeCase.attackResultId, routeCase.conversationId, routeCase.scenarioResultId, routeCase.findingEvidenceId,
    )).toBe(routeCase.path)
  })
})

describe('routerPathParamValue', () => {
  it('returns an empty value for a missing route parameter', () => {
    expect(routerPathParamValue(undefined)).toBe('')
  })

  it('restores slashes re-escaped by React Router', () => {
    expect(routerPathParamValue('foundry%2Fred_team_agent')).toBe('foundry/red_team_agent')
  })

  it('preserves literal and malformed percent sequences', () => {
    expect(routerPathParamValue('discount%50')).toBe('discount%50')
    expect(routerPathParamValue('%zz')).toBe('%zz')
  })
})

describe('scenario run provenance routes', () => {
  it('builds evidence-origin routes preserving scanner provenance', () => {
    expect(attackConversationRoutePath('attack/1', 'conversation/1', SCENARIO_RESULT_ID, SCENARIO_RESULT_ID)).toBe(
      `/attack/chat/attack%2F1/conversations/conversation%2F1?scenarioResultId=${SCENARIO_RESULT_ID}&findingEvidenceId=${SCENARIO_RESULT_ID}`,
    )
    expect(findingEvidenceOrigin(new URLSearchParams(`findingEvidenceId=${SCENARIO_RESULT_ID}`))).toBe(SCENARIO_RESULT_ID)
  })
  it.each(['findingEvidenceId=bad', `findingEvidenceId=${SCENARIO_RESULT_ID}&findingEvidenceId=${SCENARIO_RESULT_ID}`, ''])(
    'rejects invalid evidence origin %s', (query: string) => {
      expect(findingEvidenceOrigin(new URLSearchParams(query))).toBeNull()
      expect(attackConversationRoutePath('a', 'c', null, 'bad')).toBe('/attack/chat/a/conversations/c')
    },
  )
  it('reads one canonical UUID and ignores unrelated query values', () => {
    const params = new URLSearchParams(`tab=messages&scenarioResultId=${SCENARIO_RESULT_ID}`)

    expect(scenarioRunProvenance(params)).toBe(SCENARIO_RESULT_ID)
  })

  it.each([
    '',
    'scenarioResultId=run-1',
    'scenarioResultId=https%3A%2F%2Fevil.example%2Freturn',
    `scenarioResultId=${'a'.repeat(100)}`,
    `scenarioResultId=${SCENARIO_RESULT_ID}&scenarioResultId=${SCENARIO_RESULT_ID}`,
  ])('rejects missing, unsafe, or ambiguous provenance: %s', (query: string) => {
    expect(scenarioRunProvenance(new URLSearchParams(query))).toBeNull()
  })

  it('builds encoded attack and conversation destinations with bounded provenance', () => {
    expect(attackRoutePath('attack/1', SCENARIO_RESULT_ID)).toBe(
      `/attack/chat/attack%2F1?scenarioResultId=${SCENARIO_RESULT_ID}`,
    )
    expect(attackConversationRoutePath('attack/1', 'conversation/1', SCENARIO_RESULT_ID)).toBe(
      `/attack/chat/attack%2F1/conversations/conversation%2F1?scenarioResultId=${SCENARIO_RESULT_ID}`,
    )
  })

  it('omits invalid provenance instead of serializing it', () => {
    expect(attackRoutePath('attack-1', 'https://evil.example')).toBe('/attack/chat/attack-1')
    expect(attackConversationRoutePath('attack-1', 'conversation-1', 'run-1')).toBe(
      '/attack/chat/attack-1/conversations/conversation-1',
    )
  })

  it('builds an encoded scenario-run route from a trusted persisted ID', () => {
    expect(scenarioRunRoutePath('run/1')).toBe('/scanner/history/run%2F1')
    expect(scenarioRunAttackRoutePath('run/1', 'attack/1')).toBe(
      '/scanner/history/run%2F1/attack%2F1',
    )
  })
})

const SPECIAL_NAMES = [
  '',
  '__unnamed__',
  'dataset:unnamed',
  'my dataset',
  'a/b',
  'a?b',
  'a#b',
  'a&b',
  '100%',
  'データ',
]

describe('dataset detail paths', () => {
  it.each(SPECIAL_NAMES)('round-trips "%s" through the detail query without putting it in the path', (datasetName: string) => {
    const url = new URL(datasetDetailPath(datasetName), 'http://localhost')

    expect(url.pathname).toBe(DATASET_DETAIL_PATH)
    expect(url.hash).toBe('')
    expect(Array.from(url.searchParams.keys())).toEqual(['dataset_name'])
    expect(url.searchParams.get('dataset_name')).toBe(datasetName)
    expect(datasetNameFromSearchParams(url.searchParams)).toBe(datasetName)
    expect(datasetDetailPath(datasetName).startsWith(`${DATASET_DETAIL_PATH}?`)).toBe(true)
  })

  it('opens the unnamed seeds for an empty name and chooses no dataset for a missing or repeated one', () => {
    expect(datasetDetailPath('')).toBe('/datasets/detail?dataset_name=')
    expect(datasetNameFromSearchParams(new URLSearchParams('dataset_name='))).toBe('')
    expect(datasetNameFromSearchParams(new URLSearchParams())).toBeNull()
    expect(datasetNameFromSearchParams(new URLSearchParams('dataset_name=one&dataset_name=two'))).toBeNull()
    // Links from before the rename name no dataset; they are not redirected.
    expect(datasetNameFromSearchParams(new URLSearchParams('selection_key=dataset%3Anamed%3Aa'))).toBeNull()
  })

  it('sends a listed dataset by its name, and the unnamed seeds as an empty name', () => {
    expect(datasetQueryName({ dataset_name: 'returns_policy' })).toBe('returns_policy')
    expect(datasetQueryName({ dataset_name: null })).toBe('')
    expect(datasetDetailPath(datasetQueryName({ dataset_name: 'a&b' }))).toBe('/datasets/detail?dataset_name=a%26b')
  })

  it('keeps a same-app catalog path and rejects anything else', () => {
    const filtered = '/datasets?q=policy&modality=text&sort=seed_groups_desc'
    expect(catalogPathFromNavigationState({ catalogPath: filtered })).toBe(filtered)
    expect(catalogPathFromNavigationState({ catalogPath: '/datasets' })).toBe('/datasets')
    expect(catalogPathFromNavigationState(null)).toBe('/datasets')
    expect(catalogPathFromNavigationState({})).toBe('/datasets')
    expect(catalogPathFromNavigationState({ catalogPath: 'https://evil.example/datasets' })).toBe('/datasets')
    expect(catalogPathFromNavigationState({ catalogPath: '//evil.example/datasets' })).toBe('/datasets')
    expect(catalogPathFromNavigationState({ catalogPath: '/datasets/detail?dataset_name=' })).toBe('/datasets')
    expect(catalogPathFromNavigationState({ catalogPath: '/datasets/../admin' })).toBe('/datasets')
  })
})

describe('isDatasetsPath and isChatPath', () => {
  it('correctly detects datasets routes', () => {
    expect(isDatasetsPath('/datasets')).toBe(true)
    expect(isDatasetsPath('/datasets/detail')).toBe(true)
    expect(isDatasetsPath('/datasets?filter=harmful')).toBe(true)
    expect(isDatasetsPath('/attack/chat')).toBe(false)
    expect(isDatasetsPath('/attack/chat/123')).toBe(false)
    expect(isDatasetsPath('')).toBe(false)
  })

  it('correctly detects chat and attack routes', () => {
    expect(isChatPath('/attack/chat')).toBe(true)
    expect(isChatPath('/attack/chat/attack-123')).toBe(true)
    expect(isChatPath('/attack/chat/attack-123/conversations/conv-456')).toBe(true)
    expect(isChatPath('/datasets')).toBe(false)
    expect(isChatPath('/attack/history')).toBe(false)
    expect(isChatPath('')).toBe(false)
  })
})

describe('scenario dataset links', () => {
  it('builds a launch path with one repeatable dataset parameter per name', () => {
    expect(scenarioLaunchRoutePath('foundry.assert_policy')).toBe('/scanner/launch/foundry.assert_policy')
    expect(scenarioLaunchRoutePath('foundry/x', ['a&b', 'c d'])).toBe(
      '/scanner/launch/foundry%2Fx?dataset=a%26b&dataset=c+d',
    )
  })

  it('reads distinct dataset names exactly as written, keeping blanks for the server to reject', () => {
    const params = new URLSearchParams('dataset=a&dataset=%20b%20&dataset=&dataset=a&preset=p')
    expect(datasetNamesFromSearchParams(params)).toEqual(['a', ' b ', ''])
    expect(datasetNamesFromSearchParams(new URLSearchParams())).toEqual([])
  })

  it('round-trips names through the launch path without merging whitespace variants', () => {
    const names = ['returns_policy', 'x+y', ' returns ', 'returns ', 'returns']
    const path = scenarioLaunchRoutePath('scenario', [...names, ' returns '])
    const search = new URL(path, 'http://localhost').searchParams
    expect(datasetNamesFromSearchParams(search)).toEqual(names)
  })
})
