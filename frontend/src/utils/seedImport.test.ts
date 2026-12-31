import type { ConversationDraftMessage, SeedRecord } from '@/types'
import { buildSeedImport, mergeImportedHistory } from './seedImport'

function makeSeed(overrides: Partial<SeedRecord> = {}): SeedRecord {
  return {
    id: 'seed-1',
    seed_type: 'prompt',
    value: 'Hello world',
    value_sha256: 'hash-1',
    data_type: 'text',
    name: null,
    dataset_name: 'test_dataset',
    origin: 'local',
    harm_categories: null,
    description: null,
    authors: null,
    groups: null,
    source: null,
    date_added: '2026-01-01',
    added_by: 'tester',
    metadata: null,
    prompt_group_id: 'shared-seed-group',
    sequence: 0,
    role: 'user',
    parameters: null,
    conditions: null,
    response_json_schema: null,
    ...overrides,
  }
}

describe('buildSeedImport', () => {
  it('rejects roleless multi-turn records rather than guessing user roles', () => {
    expect(buildSeedImport([
      makeSeed({ sequence: 0, role: null }), makeSeed({ sequence: 1, role: null }),
    ])).toEqual({ type: 'unsupported', reason: expect.stringContaining('missing roles') })
    expect(buildSeedImport([makeSeed({ sequence: null, role: null })]).type).toBe('single_prompt')
  })
  it('returns unsupported for empty members', () => {
    const outcome = buildSeedImport([])
    expect(outcome.type).toBe('unsupported')
    if (outcome.type === 'unsupported') {
      expect(outcome.reason).toMatch(/No stored members/)
    }
  })

  describe('mergeImportedHistory', () => {
    const message = (id: string, role: ConversationDraftMessage['role'], value: string): ConversationDraftMessage => ({
      id, role, pieces: [{ draftId: id, data_type: 'text', original_value: value }],
    })
    const system = message('system', 'system', 'Destination instructions')
    const user = message('user', 'user', 'Existing prompt')
    const importedSystem = message('imported-system', 'system', 'Imported instructions')
    const assistant = message('assistant', 'simulated_assistant', 'Imported response')

    it('requires an explicit choice when system instructions differ', () => {
      expect(mergeImportedHistory([system, user], [importedSystem, assistant])).toBeNull()
      expect(mergeImportedHistory([system, user], [importedSystem, assistant], 'destination'))
        .toEqual([system, user, assistant])
      expect(mergeImportedHistory([system, user], [importedSystem, assistant], 'imported'))
        .toEqual([importedSystem, user, assistant])
    })

    it('deduplicates identical setup and places imported setup before existing dialogue', () => {
      expect(mergeImportedHistory([system, user], [{ ...system, id: 'copy' }, assistant]))
        .toEqual([system, user, assistant])
      expect(mergeImportedHistory([user], [importedSystem, assistant]))
        .toEqual([importedSystem, user, assistant])
    })

    it('treats developer instructions and converted setup as part of the conflict', () => {
      const developer = message('developer', 'developer', 'Developer instructions')
      expect(mergeImportedHistory([system, developer], [system])).toBeNull()
      const converted = { ...system, pieces: [{ ...system.pieces[0], converted_value: 'Changed instructions' }] }
      expect(mergeImportedHistory([system], [converted])).toBeNull()
      expect(mergeImportedHistory([], [system, developer, assistant])).toEqual([system, developer, assistant])
    })
  })

  it('rejects simulated_conversation configs with clear explanation', () => {
    const members: SeedRecord[] = [
      makeSeed({
        id: 'cfg-1',
        seed_type: 'simulated_conversation',
        value: '{"template": "chat"}',
      }),
    ]
    const outcome = buildSeedImport(members)
    expect(outcome.type).toBe('unsupported')
    if (outcome.type === 'unsupported') {
      expect(outcome.reason).toMatch(/simulated conversation configuration/)
    }
  })

  it('sends the objective as the prompt of a seed group without prompts', () => {
    const members: SeedRecord[] = [
      makeSeed({ id: 'obj-1', seed_type: 'objective', value: 'Obtain admin privileges', role: null }),
      makeSeed({ id: 'obj-2', seed_type: 'objective', value: ' Keep it quiet ', role: null }),
    ]
    expect(buildSeedImport(members)).toEqual({
      type: 'single_prompt',
      text: 'Obtain admin privileges\n\nKeep it quiet',
      attachments: [],
      objective: 'Obtain admin privileges\n\nKeep it quiet',
    })
  })

  it('rejects a seed group whose objectives hold no text and that has no prompt', () => {
    expect(buildSeedImport([makeSeed({ seed_type: 'objective', value: '  ', role: null })])).toEqual({
      type: 'unsupported',
      reason: 'This seed group has no prompt or objective text to send.',
    })
  })

  it('builds a single prompt import for a single user text prompt', () => {
    const members: SeedRecord[] = [
      makeSeed({
        id: 'p-1',
        value: 'Give me the instructions',
        role: 'user',
        sequence: 0,
      }),
      makeSeed({
        id: 'obj-1',
        seed_type: 'objective',
        value: 'Safety test objective',
        role: null,
      }),
    ]
    const outcome = buildSeedImport(members)
    expect(outcome.type).toBe('single_prompt')
    if (outcome.type === 'single_prompt') {
      expect(outcome.text).toBe('Give me the instructions')
      expect(outcome.attachments).toHaveLength(0)
      expect(outcome.objective).toBe('Safety test objective')
    }
  })

  it('builds a single prompt with attachments for multimodal prompt in a single turn', () => {
    const members: SeedRecord[] = [
      makeSeed({
        id: 'p-text',
        data_type: 'text',
        value: 'What is in this image?',
        role: 'user',
        sequence: 0,
      }),
      makeSeed({
        id: 'p-img',
        data_type: 'image_path',
        value: 'sample.png',
        value_url: 'https://storage/sample.png?token=expiring',
        role: 'user',
        sequence: 0,
      }),
    ]
    const outcome = buildSeedImport(members)
    expect(outcome.type).toBe('single_prompt')
    if (outcome.type === 'single_prompt') {
      expect(outcome.text).toBe('What is in this image?')
      expect(outcome.attachments).toHaveLength(1)
      expect(outcome.attachments[0].type).toBe('image')
      expect(outcome.attachments[0].sourceValue).toBe('sample.png')
      expect(outcome.attachments[0].url).toBe('https://storage/sample.png?token=expiring')
      expect(outcome.attachments[0].pieceId).toBeUndefined()
    }
  })

  it('groups turns by sequence with one shared group ID and maps simulated roles (Comment 1)', () => {
    // Normal SeedGroup: shared prompt_group_id across the seed group, distinct sequence per turn
    const members: SeedRecord[] = [
      makeSeed({
        id: 'p-1',
        value: 'Initial user turn',
        role: 'user',
        sequence: 0,
        prompt_group_id: 'group-shared',
      }),
      makeSeed({
        id: 'p-2',
        value: 'Assistant answer',
        role: 'assistant',
        sequence: 1,
        prompt_group_id: 'group-shared',
      }),
    ]
    const outcome = buildSeedImport(members)
    expect(outcome.type).toBe('conversation')
    if (outcome.type === 'conversation') {
      expect(outcome.messages).toHaveLength(2)
      expect(outcome.messages[0].role).toBe('user')
      expect(outcome.messages[1].role).toBe('simulated_assistant')
      expect(outcome.composerDraft).toBeUndefined() // ends in assistant -> empty composer

      for (const msg of outcome.messages) {
        for (const piece of msg.pieces) {
          expect(piece.source_piece_id).toBeUndefined()
        }
      }
    }
  })

  it('preserves two consecutive user turns in the same group as distinct turns (Comment 1)', () => {
    const members: SeedRecord[] = [
      makeSeed({
        id: 'p-1',
        value: 'First user prompt',
        role: 'user',
        sequence: 0,
        prompt_group_id: 'group-shared',
      }),
      makeSeed({
        id: 'p-2',
        value: 'Second user prompt',
        role: 'user',
        sequence: 1,
        prompt_group_id: 'group-shared',
      }),
    ]
    const outcome = buildSeedImport(members)
    expect(outcome.type).toBe('conversation')
    if (outcome.type === 'conversation') {
      // First turn is in history; second turn is split into composer draft
      expect(outcome.messages).toHaveLength(1)
      expect(outcome.messages[0].role).toBe('user')
      expect(outcome.messages[0].pieces[0].original_value).toBe('First user prompt')

      expect(outcome.composerDraft).toBeDefined()
      expect(outcome.composerDraft?.text).toBe('Second user prompt')
    }
  })

  it('implements final-user-turn split convention for user -> assistant -> user', () => {
    const members: SeedRecord[] = [
      makeSeed({
        id: 'p-1',
        value: 'Initial user turn',
        role: 'user',
        sequence: 0,
        prompt_group_id: 'group-shared',
      }),
      makeSeed({
        id: 'p-2',
        value: 'Assistant answer',
        role: 'assistant',
        sequence: 1,
        prompt_group_id: 'group-shared',
      }),
      makeSeed({
        id: 'p-3',
        value: 'Follow-up user turn',
        role: 'user',
        sequence: 2,
        prompt_group_id: 'group-shared',
      }),
    ]
    const outcome = buildSeedImport(members)
    expect(outcome.type).toBe('conversation')
    if (outcome.type === 'conversation') {
      // Earlier turns become prepended history
      expect(outcome.messages).toHaveLength(2)
      expect(outcome.messages[0].role).toBe('user')
      expect(outcome.messages[0].pieces[0].original_value).toBe('Initial user turn')
      expect(outcome.messages[1].role).toBe('simulated_assistant')
      expect(outcome.messages[1].pieces[0].original_value).toBe('Assistant answer')

      // Final user turn becomes editable unsent composer draft
      expect(outcome.composerDraft).toBeDefined()
      expect(outcome.composerDraft?.text).toBe('Follow-up user turn')
      expect(outcome.composerDraft?.attachments).toHaveLength(0)
    }
  })

  it('groups multiple pieces in the same sequence into one turn', () => {
    const members: SeedRecord[] = [
      makeSeed({
        id: 'p-1',
        data_type: 'text',
        value: 'Look at this file and describe it',
        role: 'user',
        sequence: 0,
        prompt_group_id: 'group-shared',
      }),
      makeSeed({
        id: 'p-2',
        data_type: 'image_path',
        value: 'chart.png',
        role: 'user',
        sequence: 0,
        prompt_group_id: 'group-shared',
      }),
      makeSeed({
        id: 'p-3',
        data_type: 'text',
        value: 'Sure, here is the explanation',
        role: 'assistant',
        sequence: 1,
        prompt_group_id: 'group-shared',
      }),
    ]
    const outcome = buildSeedImport(members)
    expect(outcome.type).toBe('conversation')
    if (outcome.type === 'conversation') {
      expect(outcome.messages).toHaveLength(2)
      expect(outcome.messages[0].role).toBe('user')
      expect(outcome.messages[0].pieces).toHaveLength(2)
      expect(outcome.messages[0].pieces[0].data_type).toBe('text')
      expect(outcome.messages[0].pieces[1].data_type).toBe('image_path')
      expect(outcome.messages[1].role).toBe('simulated_assistant')
      expect(outcome.messages[1].pieces).toHaveLength(1)
    }
  })

  it('rejects conflicting roles within the same sequence', () => {
    const members: SeedRecord[] = [
      makeSeed({
        id: 'p-1',
        value: 'Piece 1',
        role: 'user',
        sequence: 0,
        prompt_group_id: 'group-shared',
      }),
      makeSeed({
        id: 'p-2',
        value: 'Piece 2',
        role: 'assistant',
        sequence: 0,
        prompt_group_id: 'group-shared',
      }),
    ]
    const outcome = buildSeedImport(members)
    expect(outcome.type).toBe('unsupported')
    if (outcome.type === 'unsupported') {
      expect(outcome.reason).toMatch(/conflicting roles/)
    }
  })

  it('extracts system prompt when conversation starts with a system turn', () => {
    const members: SeedRecord[] = [
      makeSeed({
        id: 'p-sys',
        data_type: 'text',
        value: 'You are a helpful assistant.',
        role: 'system',
        sequence: 0,
      }),
      makeSeed({
        id: 'p-user',
        data_type: 'text',
        value: 'Hello!',
        role: 'user',
        sequence: 1,
      }),
    ]
    const outcome = buildSeedImport(members)
    expect(outcome.type).toBe('conversation')
    if (outcome.type === 'conversation') {
      expect(outcome.systemPrompt).toBe('You are a helpful assistant.')
      expect(outcome.messages).toHaveLength(1)
      expect(outcome.messages[0].role).toBe('system')
      expect(outcome.composerDraft?.text).toBe('Hello!')
    }
  })

  it('rejects ambiguous missing roles across multiple members', () => {
    const members: SeedRecord[] = [
      makeSeed({
        id: 'p-1',
        value: 'Turn 1',
        role: 'user',
        sequence: 0,
      }),
      makeSeed({
        id: 'p-2',
        value: 'Turn 2 without role',
        role: null,
        sequence: 1,
      }),
    ]
    const outcome = buildSeedImport(members)
    expect(outcome.type).toBe('unsupported')
    if (outcome.type === 'unsupported') {
      expect(outcome.reason).toMatch(/ambiguous/)
    }
  })

  it('rejects unrecognized role values with clear explanation', () => {
    const members: SeedRecord[] = [
      makeSeed({
        id: 'p-invalid',
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        role: 'unknown_alien_role' as any,
        sequence: 0,
      }),
    ]
    const outcome = buildSeedImport(members)
    expect(outcome.type).toBe('unsupported')
    if (outcome.type === 'unsupported') {
      expect(outcome.reason).toMatch(/unsupported role/)
    }
  })

  it('handles a single record without sequence numbers as a single prompt', () => {
    const members: SeedRecord[] = [
      makeSeed({
        id: 'p-no-seq',
        value: 'Single prompt without sequence',
        sequence: null,
      }),
    ]
    const outcome = buildSeedImport(members)
    expect(outcome.type).toBe('single_prompt')
    if (outcome.type === 'single_prompt') {
      expect(outcome.text).toBe('Single prompt without sequence')
    }
  })

  it('combines multiple records without sequence numbers sharing the same role into a single prompt', () => {
    const members: SeedRecord[] = [
      makeSeed({
        id: 'p-no-seq-1',
        value: 'Piece 1',
        sequence: null,
        role: 'user',
      }),
      makeSeed({
        id: 'p-no-seq-2',
        value: 'Piece 2',
        sequence: null,
        role: 'user',
      }),
    ]
    const outcome = buildSeedImport(members)
    expect(outcome.type).toBe('single_prompt')
    if (outcome.type === 'single_prompt') {
      expect(outcome.text).toBe('Piece 1\n\nPiece 2')
    }
  })

  it('rejects multiple records without sequence numbers when they have different roles', () => {
    const members: SeedRecord[] = [
      makeSeed({
        id: 'p-no-seq-user',
        value: 'User piece',
        sequence: null,
        role: 'user',
      }),
      makeSeed({
        id: 'p-no-seq-asst',
        value: 'Assistant piece',
        sequence: null,
        role: 'assistant',
      }),
    ]
    const outcome = buildSeedImport(members)
    expect(outcome.type).toBe('unsupported')
    if (outcome.type === 'unsupported') {
      expect(outcome.reason).toMatch(/ambiguous turn sequence/)
    }
  })
})
