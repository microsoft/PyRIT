import type { EditableSeed, SeedRecord } from '@/types'

import {
  CANT_GROW,
  draftFromBase,
  rebaseDraft,
  rowCanGrow,
  rowMutation,
  rowSignature,
  withAttachment,
  withHarm,
  withoutSection,
  withRole,
  withText,
  withTurn,
  withValue,
  type RowBase,
} from './seedDraft'
import { rowSections } from './seedRows'

function member(overrides: Partial<SeedRecord> & Pick<SeedRecord, 'id' | 'value'>): SeedRecord {
  return {
    seed_type: 'prompt', value_sha256: null, data_type: 'text', name: null, dataset_name: 'mine', origin: 'user',
    harm_categories: ['hate'], description: null, authors: null, groups: null, source: null,
    date_added: '2026-01-01T00:00:00Z', added_by: 'tester', metadata: null, prompt_group_id: 'group', sequence: 0,
    role: 'user', parameters: null, conditions: null, response_json_schema: null, ...overrides,
  }
}

function base(members: SeedRecord[], version = 'v1'): RowBase {
  const editable: EditableSeed[] = members.map((item) => ({
    id: item.id, seed_type: item.seed_type, data_type: item.data_type, value: item.value, role: item.role,
    sequence: item.sequence ?? 0, harm_categories: item.harm_categories, prompt_group_id: item.prompt_group_id,
  }))
  return { version, exampleId: 'group', members, editable, attachedPrompts: members.length - 1 }
}

const TURN = [member({ id: 'one', value: 'Hello' }), member({ id: 'two', value: 'Hi', sequence: 1, role: 'assistant' })]

describe('row drafts', () => {
  it('keeps a seed a teammate removed when the user changed it, as a new seed they can drop', () => {
    const old = base(TURN)
    const draft = withValue(draftFromBase(old), 'two', 'Hi there')
    const latest = base([TURN[0] as SeedRecord], 'v2')

    const { draft: rebased, conflicts } = rebaseDraft(old, latest, draft)

    expect(rebased.seeds.map((seed) => [seed.storedId, seed.value])).toEqual([['one', 'Hello'], [null, 'Hi there']])
    expect(conflicts.map((item) => item.message)).toEqual(['Someone else removed this. Saving adds yours back.'])
    expect((conflicts[0]?.useTheirs(rebased).seeds ?? []).map((seed) => seed.storedId)).toEqual(['one'])
  })

  it('merges roles and harm categories by who changed them, offering theirs when both did', () => {
    const old = base(TURN)
    const draft = withHarm(withRole(draftFromBase(old), 0, 'system'), ['hate', 'fraud'])
    const latest = base([
      member({ id: 'one', value: 'Hello', role: 'developer', harm_categories: ['violence'] }),
      member({ id: 'two', value: 'Hi', sequence: 1, role: 'assistant', harm_categories: ['violence'] }),
    ], 'v2')

    const { draft: rebased, conflicts } = rebaseDraft(old, latest, draft)

    expect(rebased.seeds.map((seed) => seed.role)).toEqual(['system', 'assistant'])
    expect(conflicts.map((item) => [item.section, item.message, item.theirs])).toEqual([
      ['turn:0', 'Someone else changed the role to Developer.', null],
      ['harm', 'Someone else changed the harm categories to:', 'violence'],
    ])
    expect(conflicts[1]?.useTheirs(rebased).harm).toEqual(['violence'])
  })

  it('compares rows by stored content, not by media handles', () => {
    const image = member({ id: 'image', data_type: 'image_path', value: '/a/sign.png', value_sha256: 'sha' })
    expect(rowSignature([image])).toBe(rowSignature([{ ...image, value: '/b/sign.png', value_url: '/api/media?x' }]))
    expect(rowSignature([image])).not.toBe(rowSignature([{ ...image, value_sha256: 'other' }]))
  })

  it('leaves out a new turn\'s empty text when the turn has a file', () => {
    const old = base(TURN)
    const withNew = withTurn(draftFromBase(old), old)
    const turns = rowSections(withNew.seeds)
    const draft = withAttachment(withNew, old, new File(['x'], 'a.png', { type: 'image/png' }), turns[turns.length - 1] ?? null)

    const { manifest, seedKeys } = rowMutation({ name: 'mine', base: old, draft })

    expect(manifest.seeds).toEqual([{
      seed_type: 'prompt', data_type: 'image_path', value: 'upload:file0', harm_categories: ['hate'],
      role: 'user', sequence: 2, prompt_group_id: 'group',
    }])
    expect(seedKeys).toHaveLength(1)
  })

  it('keeps a turn the user added apart from one a teammate added meanwhile', () => {
    const old = base(TURN)
    const withNew = withTurn(draftFromBase(old), old)
    const draft = withValue(withNew, withNew.seeds[withNew.seeds.length - 1]?.key ?? '', 'Mine')
    const latest = base([...TURN, member({ id: 'theirs', value: 'Theirs', sequence: 2 })], 'v2')

    const { draft: rebased, conflicts } = rebaseDraft(old, latest, draft)

    expect(conflicts).toEqual([])
    expect(rowSections(rebased.seeds).map((section) => section.members.map((seed) => seed.value))).toEqual([['Hello'], ['Hi'], ['Theirs'], ['Mine']])
  })

  it('keeps a new turn apart from an edited turn a teammate removed, which comes back in its place', () => {
    const old = base(TURN)
    const edited = withTurn(withValue(draftFromBase(old), 'two', 'Hi there'), old)
    const draft = withValue(edited, edited.seeds[edited.seeds.length - 1]?.key ?? '', 'New')
    const latest = base([TURN[0] as SeedRecord], 'v2')

    const { draft: rebased } = rebaseDraft(old, latest, draft)

    expect(rowSections(rebased.seeds).map((section) => section.members.map((seed) => seed.value))).toEqual([['Hello'], ['Hi there'], ['New']])
  })

  it('keeps a new turn apart from a removed turn that Use theirs restores', () => {
    const old = base(TURN)
    const removed = withTurn(withoutSection(draftFromBase(old), 'turn:1'), old)
    const draft = withValue(removed, removed.seeds[removed.seeds.length - 1]?.key ?? '', 'New')
    const latest = base([TURN[0] as SeedRecord, { ...TURN[1] as SeedRecord, value: 'Hi teammate' }], 'v2')

    const { draft: rebased, conflicts } = rebaseDraft(old, latest, draft)
    const restored = conflicts[0]?.useTheirs(rebased) ?? rebased

    expect(rowSections(restored.seeds).map((section) => section.members.map((seed) => seed.value))).toEqual([['Hello'], ['Hi teammate'], ['New']])
  })

  it('refuses to add a seed to a stored seed without a group, rather than split it into a new row', () => {
    const lone = base([member({ id: 'lone', data_type: 'image_path', value: '/a/stop.png', prompt_group_id: null })])
    const draft = draftFromBase(lone)
    const [turn] = rowSections(draft.seeds)

    expect(rowCanGrow(lone)).toBe(false)
    expect(() => rowMutation({ name: 'mine', base: lone, draft: withText(draft, turn as NonNullable<typeof turn>, 'Stop') })).toThrow(CANT_GROW)
  })
})
