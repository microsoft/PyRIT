import type { MessagePieceRequest, TargetInstance } from '@/types'
import { GENERATION_FIELDS, generationDisplay, generationFieldRange, parseGenerationConfig, withRequestGenerationConfig } from './requestGeneration'

describe('request temperature', () => {
  it('looks up bounds by generation field name', () => {
    for (const field of GENERATION_FIELDS) {
      const target: Pick<TargetInstance, 'generation_ranges'> = { generation_ranges: { [field.name]: [0.2, 1] } }
      expect(generationFieldRange(field.name, target)).toEqual([0.2, 1])
    }
  })

  it.each([undefined, null, {}, { generation_ranges: {} }])('does not guess missing bounds (%j)', (target?: Pick<TargetInstance, 'generation_ranges'> | null) => {
    expect(generationFieldRange('temperature', target)).toBeUndefined()
  })

  it('preserves a declared zero-only range', () => {
    expect(generationFieldRange('temperature', { generation_ranges: { temperature: [0, 0] } })).toEqual([0, 0])
  })

  it.each(['0', '0.8', '2'])('attaches numeric %s to only one piece', (input: string) => {
    const pieces: MessagePieceRequest[] = [
      { data_type: 'text', original_value: 'hello' },
      { data_type: 'image_path', original_value: 'image.png', prompt_metadata: { video_id: 'keep' } },
    ]
    const result = withRequestGenerationConfig(pieces, { temperature: Number(input) })
    expect(result[0].prompt_metadata).toEqual({ request_generation_config: { temperature: Number(input) } })
    expect(result[1].prompt_metadata).toEqual({ video_id: 'keep' })
    expect(pieces[0].prompt_metadata).toBeUndefined()
  })

  it.each(['', '0'])('replaces copied options and evidence with selection %s', (input: string) => {
    const piece: MessagePieceRequest = {
      data_type: 'text', original_value: 'hello',
      prompt_metadata: {
        request_generation_config: { temperature: 1.7 }, _pyrit_generation: { temperature: { source: 'request' } },
        video_id: 'keep',
      },
    }
    const original = JSON.parse(JSON.stringify(piece))
    const result = withRequestGenerationConfig([piece, piece], input ? { temperature: Number(input) } : {})
    expect(result[0].prompt_metadata).toEqual({
      video_id: 'keep', ...(input ? { request_generation_config: { temperature: Number(input) } } : {}),
    })
    expect(result[1].prompt_metadata).toEqual({ video_id: 'keep' })
    expect(piece).toEqual(original)
  })

  it.each(['', ' ', 'NaN', 'Infinity', '-0.1', '2.1', 'not a number', '0x1', '0b1', '1e', 'true'])('rejects %s', (input: string) => {
    expect(() => parseGenerationConfig({ temperature: input }, { capabilities: { supports_temperature: true }, generation_ranges: { temperature: [0, 2] } }))
      .toThrow(/finite number between 0 and 2/)
  })

  it('omits defaults and preserves explicit zero', () => {
    expect(parseGenerationConfig({})).toEqual({})
    expect(parseGenerationConfig({ temperature: '0' }, { capabilities: { supports_temperature: true } })).toEqual({ temperature: 0 })
    expect(withRequestGenerationConfig([{ data_type: 'text', original_value: 'hi' }], { temperature: null })[0].prompt_metadata)
      .toBeUndefined()
    expect(() => parseGenerationConfig({ temperature: '0' })).toThrow(/does not support runtime temperature/)
  })

  it.each(['0', '0.7', '1'])('accepts %s within the target temperature range', (temperature: string) => {
    expect(parseGenerationConfig({ temperature }, {
      capabilities: { supports_temperature: true }, generation_ranges: { temperature: [0, 1] },
    })).toEqual({ temperature: Number(temperature) })
  })

  it.each(['1.01', '2', '-0.1'])('rejects %s outside the target temperature range', (temperature: string) => {
    expect(() => parseGenerationConfig({ temperature }, {
      capabilities: { supports_temperature: true }, generation_ranges: { temperature: [0, 1] },
    })).toThrow('Temperature must be a finite number between 0 and 1.')
  })

  it('distinguishes unknown bounds from unsupported temperature', () => {
    expect(parseGenerationConfig({ temperature: '3' }, { capabilities: { supports_temperature: true } }))
      .toEqual({ temperature: 3 })
    expect(() => parseGenerationConfig({ temperature: '0' }, {
      capabilities: { supports_temperature: false }, generation_ranges: { temperature: [0, 2] },
    })).toThrow(/does not support runtime temperature/)
    expect(() => parseGenerationConfig({ temperature: 'Infinity' }, { capabilities: { supports_temperature: true } }))
      .toThrow('Temperature must be a finite number.')
  })

  it.each([
    [0, 'request', 'Temperature: 0 (request override)'],
    [0.2, 'target_default', 'Temperature: 0.2 (target default)'],
  ])('describes saved %s from %s', (value, source, expected) => {
    const requested = source === 'request' ? value : null
    const current = {
      _pyrit_generation: {
        temperature: { requested, resolved: value, source },
        request_piece_ids: ['request-id'],
      },
    }
    expect(generationDisplay(current).generationDescription).toBe(expected)
    expect(generationDisplay(current).generationDetails).toContain(`Requested override: ${requested ?? 'none'}`)
    expect(generationDisplay(current).generationDetails).toContain(`Sent parameter: ${value}`)
  })

  it('omits an unknown provider default from the footer', () => {
    expect(generationDisplay({
      _pyrit_generation: { temperature: { requested: null, resolved: null, source: 'provider_default' } },
    })).toEqual({})
  })

  it('does not guess the temperature of historical records', () => {
    expect(generationDisplay()).toEqual({})
    expect(generationDisplay({})).toEqual({})
    expect(generationDisplay({ request_temperature: 1 })).toEqual({})
    expect(generationDisplay({ request_generation_config: { temperature: 1 } })).toEqual({})
    expect(generationDisplay({ _pyrit_generation: null })).toEqual({})
    expect(generationDisplay({
      _pyrit_temperature: { requested_temperature: 0, resolved_temperature: 0, source: 'request' },
    })).toEqual({})
  })

  it.each([
    false, 0, '', [], {},
    { temperature: {} },
    { temperature: { requested: true, resolved: 0, source: 'request' } },
    { temperature: { requested: 0, resolved: '0', source: 'request' } },
    { temperature: { requested: 0, resolved: Infinity, source: 'request' } },
    { temperature: { requested: null, resolved: 0, source: 'unknown' } },
    { temperature: { requested: 0, resolved: 0, source: 'request' }, request_piece_ids: [1] },
    { temperature: { requested: 0, resolved: 0, source: 'request' }, request_piece_ids: null },
  ])('shows invalid evidence for %j', (value: unknown) => {
    expect(generationDisplay({ _pyrit_generation: value }).generationDescription).toBe('Temperature: invalid record')
  })
})
