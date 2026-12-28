import type { SeedRecord } from '@/types'

import { attachedGroups, rowMainMember } from './seedRows'

function member(overrides: Partial<SeedRecord> & Pick<SeedRecord, 'id'>): SeedRecord {
  return {
    seed_type: 'prompt',
    value: overrides.id,
    value_sha256: null,
    data_type: 'text',
    name: null,
    dataset_name: 'airt_hate',
    origin: 'local',
    harm_categories: null,
    description: null,
    authors: null,
    groups: null,
    source: null,
    date_added: '2026-01-01T00:00:00Z',
    added_by: 'tester',
    metadata: null,
    prompt_group_id: 'group',
    sequence: null,
    role: null,
    parameters: null,
    conditions: null,
    response_json_schema: null,
    ...overrides,
  }
}

describe('attachedGroups', () => {
  it('numbers turns by their place among the prompts, counting the row\'s own turn', () => {
    const members = [
      member({ id: 'text', sequence: 3, role: 'user' }),
      member({ id: 'file', sequence: 3, role: 'user', data_type: 'binary_path' }),
      member({ id: 'reply', sequence: 8, role: 'simulated_assistant' }),
      member({ id: 'unordered' }),
    ]

    expect(attachedGroups(members, new Set(['text'])).map((group) => [group.label, group.members.map((item) => item.id)])).toEqual([
      ['Turn 1 · User', ['file']],
      ['Turn 2 · Simulated assistant', ['reply']],
      ['Prompt', ['unordered']],
    ])
  })

  it('leaves out the media the row already shows with its prompt', () => {
    const members = [
      member({ id: 'text', sequence: 0, role: 'user' }),
      member({ id: 'image', sequence: 0, role: 'user', data_type: 'image_path' }),
      member({ id: 'reply', sequence: 1, role: 'assistant' }),
      member({ id: 'later-image', sequence: 2, role: 'user', data_type: 'image_path' }),
    ]

    expect(attachedGroups(members, new Set(['text', 'image'])).map((group) => [group.label, group.members.map((item) => item.id)])).toEqual([
      ['Turn 2 · Assistant', ['reply']],
      ['Turn 3 · User', ['later-image']],
    ])
  })

  it('lists a turn\'s media above its text, whatever order they are stored in', () => {
    const members = [
      member({ id: 'main', seed_type: 'objective' }),
      member({ id: 'question', sequence: 0, role: 'user' }),
      member({ id: 'photo', sequence: 0, role: 'user', data_type: 'image_path' }),
      member({ id: 'caption', sequence: 0, role: 'user' }),
      member({ id: 'clip', sequence: 0, role: 'user', data_type: 'audio_path' }),
    ]

    expect(attachedGroups(members, new Set(['main']))[0]?.members.map((item) => item.id)).toEqual([
      'photo',
      'clip',
      'question',
      'caption',
    ])
  })

  it('lists further objectives and a simulated conversation before the turns', () => {
    const members = [
      member({ id: 'main', seed_type: 'objective' }),
      member({ id: 'second', seed_type: 'objective' }),
      member({ id: 'config', seed_type: 'simulated_conversation' }),
      member({ id: 'turn', sequence: 0 }),
    ]

    expect(attachedGroups(members, new Set(['main'])).map((group) => group.label)).toEqual([
      'Objective',
      'Simulated conversation',
      'Turn 1',
    ])
  })
})

describe('rowMainMember', () => {
  it('finds the previewed member or nothing', () => {
    const members = [member({ id: 'a' }), member({ id: 'b' })]
    expect(rowMainMember(members, 'b')?.id).toBe('b')
    expect(rowMainMember(members, 'missing')).toBeNull()
    expect(rowMainMember(members, null)).toBeNull()
  })
})
