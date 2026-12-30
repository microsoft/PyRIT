import type { Parameter } from '@/types'

import {
  buildEachParameter,
  buildParametersFromForm,
  getInitialFormValues,
  getParameterControlKind,
  nonNullableTypeName,
  UnsendableValue,
  unsendableReason,
  UNSET_BOOLEAN_VALUE,
} from './parameterForm'

function makeParameter(overrides: Partial<Parameter> & { name: string }): Parameter {
  return {
    type_name: 'str',
    required: false,
    default: null,
    choices: null,
    is_list: false,
    description: null,
    ...overrides,
  }
}

describe('getParameterControlKind', () => {
  it.each([
    ['bool | None', 'boolean'],
    ['int | None', 'number'],
    ['float | None', 'number'],
    ['str | None', 'text'],
    ['dict[str, typing.Any] | None', 'json'],
  ])('keeps the existing control for %s', (typeName, kind) => {
    expect(getParameterControlKind(makeParameter({ name: 'setting', type_name: typeName }))).toBe(kind)
  })

  it('keeps nullable prompt fields multiline', () => {
    expect(getParameterControlKind(
      makeParameter({ name: 'prompt', type_name: 'str | None', multiline: true }),
    )).toBe('multiline')
  })

  it('does not strip nullability from list elements when unwrapping the list', () => {
    expect(nonNullableTypeName('list[int | None] | None')).toBe('list[int | None]')
    expect(nonNullableTypeName('list[int | None]')).toBe('list[int | None]')
  })

  it('returns boolean for bool parameters', () => {
    expect(getParameterControlKind(makeParameter({ name: 'flag', type_name: 'bool' }))).toBe('boolean')
  })

  it('returns multiselect for a constrained list', () => {
    const param = makeParameter({ name: 'tags', type_name: 'list[str]', is_list: true, choices: ['a', 'b'] })
    expect(getParameterControlKind(param)).toBe('multiselect')
  })

  it('returns select for a constrained scalar', () => {
    const param = makeParameter({ name: 'mode', choices: ['fast', 'slow'] })
    expect(getParameterControlKind(param)).toBe('select')
  })

  it('returns list for an unconstrained list', () => {
    const param = makeParameter({ name: 'names', type_name: 'list[str]', is_list: true })
    expect(getParameterControlKind(param)).toBe('list')
  })

  it('returns number for int and float parameters', () => {
    expect(getParameterControlKind(makeParameter({ name: 'days', type_name: 'int' }))).toBe('number')
    expect(getParameterControlKind(makeParameter({ name: 'ratio', type_name: 'float' }))).toBe('number')
  })

  it('returns text as the default', () => {
    expect(getParameterControlKind(makeParameter({ name: 'label' }))).toBe('text')
  })

  it('returns multiline for a raw HTTP request template', () => {
    expect(getParameterControlKind(makeParameter({ name: 'request_template', multiline: true }))).toBe('multiline')
  })

  it('does not infer multiline behavior from a parameter name', () => {
    expect(getParameterControlKind(makeParameter({ name: 'http_request' }))).toBe('text')
  })

  it('returns json for dictionary parameters', () => {
    expect(getParameterControlKind(
      makeParameter({ name: 'extra', type_name: 'dict[str, typing.Any]' }),
    )).toBe('json')
  })

  it('returns structured for parameters with declared variants', () => {
    const param = makeParameter({
      name: 'strategy',
      variants: { counted: [makeParameter({ name: 'count', type_name: 'int', required: true })] },
    })
    expect(getParameterControlKind(param)).toBe('structured')
  })
})

describe('getInitialFormValues', () => {
  it('derives boolean strings from the provided value, honoring an explicit false', () => {
    const params = [
      makeParameter({ name: 'a', type_name: 'bool' }),
      makeParameter({ name: 'b', type_name: 'bool', default: 'true' }),
      makeParameter({ name: 'c', type_name: 'bool' }),
      makeParameter({ name: 'd', type_name: 'bool' }),
    ]
    const values = getInitialFormValues(params, { a: true, d: false })
    expect(values).toEqual({ a: 'true', b: 'true', c: UNSET_BOOLEAN_VALUE, d: 'false' })
  })

  it('reads the text the backend takes for a boolean as the backend does', () => {
    const params = ['Yes', '1', 'no', '0'].map((name) => makeParameter({ name, type_name: 'bool' }))
    const values = getInitialFormValues(params, { Yes: 'Yes', 1: '1', no: 'no', 0: '0' })
    expect(values).toEqual({ Yes: 'true', 1: 'true', no: 'false', 0: 'false' })
  })

  it('leaves an optional boolean with no initial value or default unset', () => {
    const params = [makeParameter({ name: 'flag', type_name: 'bool' })]
    expect(getInitialFormValues(params)).toEqual({ flag: UNSET_BOOLEAN_VALUE })
  })

  it('derives multiselect arrays and list strings from initial values', () => {
    const params = [
      makeParameter({ name: 'tags', type_name: 'list[str]', is_list: true, choices: ['x', 'y'] }),
      makeParameter({ name: 'names', type_name: 'list[str]', is_list: true }),
    ]
    const values = getInitialFormValues(params, { tags: ['x'], names: ['one', 'two'] })
    expect(values).toEqual({ tags: ['x'], names: 'one, two' })
  })

  it('honors a declared list default when no initial value is provided', () => {
    const params = [
      makeParameter({ name: 'tags', type_name: 'list[str]', is_list: true, choices: ['x', 'y'], default: ['y'] }),
      makeParameter({ name: 'names', type_name: 'list[str]', is_list: true, default: ['a', 'b'] }),
    ]
    expect(getInitialFormValues(params)).toEqual({ tags: ['y'], names: 'a, b' })
  })

  it('stringifies scalar values, honors a declared scalar default, and defaults to empty strings', () => {
    const params = [
      makeParameter({ name: 'days', type_name: 'int' }),
      makeParameter({ name: 'label' }),
      makeParameter({ name: 'ratio', type_name: 'float', default: '1.5' }),
    ]
    expect(getInitialFormValues(params, { days: 7 })).toEqual({ days: '7', label: '', ratio: '1.5' })
  })

  it('preserves explicit null values instead of replacing them with defaults', () => {
    const params = [
      makeParameter({ name: 'flag', type_name: 'bool', default: 'true' }),
      makeParameter({ name: 'days', type_name: 'int', default: '7' }),
    ]
    expect(getInitialFormValues(params, { flag: null, days: null })).toEqual({
      flag: UNSET_BOOLEAN_VALUE,
      days: '',
    })
  })

  it('can leave absent values unset when editing persisted parameters', () => {
    const params = [
      makeParameter({ name: 'flag', type_name: 'bool', default: 'true' }),
      makeParameter({ name: 'days', type_name: 'int', default: '7' }),
    ]
    expect(getInitialFormValues(params, {}, { prefillDefaults: false })).toEqual({
      flag: UNSET_BOOLEAN_VALUE,
      days: '',
    })
  })

  it('restores a structured variant and its nested values', () => {
    const params = [
      makeParameter({
        name: 'strategy',
        variants: { counted: [makeParameter({ name: 'count', type_name: 'int', required: true })] },
      }),
    ]
    expect(getInitialFormValues(params, {
      strategy: { type: 'counted', parameters: { count: 3 } },
    })).toEqual({
      strategy: { type: 'counted', values: { count: '3' } },
    })
  })

  it.each([
    ['list[str]', ['a', 'b\tc'], 'a, b\tc'],
    ['list[int]', [1, 2], '1, 2'],
    ['list[bool]', [true, false], 'true, false'],
    // The text would give back another list, or none.
    ['list[str]', ['kill, maim', 'bomb'], ['kill, maim', 'bomb']],
    ['list[str]', [' a', 'b'], [' a', 'b']],
    ['list[str]', ['a', ''], ['a', '']],
    ['list[str]', ['a\nb'], ['a\nb']],
    ['list[int]', [2 ** 60, 4], ['1152921504606847000', '4']],
    ['list[str]', [], []],
  ])('can keep a %s of %j as a list when its text would change it', (typeName, saved, expected) => {
    const params = [makeParameter({ name: 'words', type_name: typeName, is_list: true })]
    const structured = makeParameter({ name: 'selection', type_name: 'Selection', variants: { words: params } })

    expect(getInitialFormValues(params, { words: saved }, { keepLists: true })).toEqual({ words: expected })
    expect(getInitialFormValues([structured], { selection: { type: 'words', parameters: { words: saved } } }, { keepLists: true }))
      .toEqual({ selection: { type: 'words', values: { words: expected } } })
  })

  it('can keep a list that was saved for a text setting', () => {
    const params = [makeParameter({ name: 'replace' })]
    expect(getInitialFormValues(params, { replace: ['x', 'y'] }, { keepLists: true })).toEqual({ replace: ['x', 'y'] })
  })

  it('formats an initial JSON object for editing', () => {
    const params = [makeParameter({ name: 'extra', type_name: 'dict[str, typing.Any]' })]
    expect(getInitialFormValues(params, {
      extra: { reasoning: { effort: 'high' } },
    })).toEqual({
      extra: '{\n  "reasoning": {\n    "effort": "high"\n  }\n}',
    })
  })
})

describe('buildParametersFromForm', () => {
  it.each(['int', 'int | None', 'float | None'])('coerces %s values as numbers', (typeName) => {
    expect(buildParametersFromForm(
      [makeParameter({ name: 'amount', type_name: typeName })], { amount: '7' },
    )).toEqual({ ok: true, parameters: { amount: 7 } })
  })

  it.each(['list[int]', 'list[int] | None', 'list[int | None] | None'])(
    'coerces numeric elements in %s',
    (typeName) => {
      expect(buildParametersFromForm(
        [makeParameter({ name: 'counts', type_name: typeName, is_list: true })], { counts: '1, 2' },
      )).toEqual({ ok: true, parameters: { counts: [1, 2] } })
    },
  )

  it('preserves nullable boolean and numeric choice values', () => {
    const params = [
      makeParameter({ name: 'flag', type_name: 'bool | None' }),
      makeParameter({ name: 'count', type_name: 'int | None', choices: ['1', '2'] }),
      makeParameter({ name: 'counts', type_name: 'list[int] | None', is_list: true, choices: ['1', '2'] }),
    ]
    expect(buildParametersFromForm(params, { flag: 'false', count: '2', counts: ['1', '2'] })).toEqual({
      ok: true, parameters: { flag: false, count: 2, counts: [1, 2] },
    })
  })

  it('keeps omitted nullable values separate from required inputs', () => {
    const param = makeParameter({ name: 'count', type_name: 'int | None' })
    expect(buildParametersFromForm([param], { count: '' })).toEqual({ ok: true, parameters: null })
    expect(buildParametersFromForm([{ ...param, required: true }], { count: '' })).toEqual({
      ok: false, error: 'count is required.',
    })
  })

  it('returns null when nothing is provided', () => {
    const params = [makeParameter({ name: 'label' })]
    const result = buildParametersFromForm(params, { label: '  ' })
    expect(result).toEqual({ ok: true, parameters: null })
  })

  it('coerces a valid integer', () => {
    const params = [makeParameter({ name: 'days', type_name: 'int' })]
    const result = buildParametersFromForm(params, { days: '7' })
    expect(result).toEqual({ ok: true, parameters: { days: 7 } })
  })

  it('preserves a multiline value verbatim, including a significant trailing blank line', () => {
    const params = [makeParameter({ name: 'http_request', multiline: true })]
    // The trailing "\n\n" is the CRLF-CRLF boundary that ends the headers
    // section of a bodyless raw HTTP request; it must not be trimmed away.
    const template = 'GET /health HTTP/1.1\nHost: example.com\n\n'
    const result = buildParametersFromForm(params, { http_request: template })
    expect(result).toEqual({ ok: true, parameters: { http_request: template } })
  })

  it('preserves text with a line break verbatim', () => {
    const result = buildParametersFromForm([makeParameter({ name: 'template' })], { template: ' one\ntwo\n' })
    expect(result).toEqual({ ok: true, parameters: { template: ' one\ntwo\n' } })
  })

  it('omits an optional multiline value left blank', () => {
    const params = [makeParameter({ name: 'http_request', multiline: true })]
    const result = buildParametersFromForm(params, { http_request: '   \n  ' })
    expect(result).toEqual({ ok: true, parameters: null })
  })

  it('reports a required multiline value left blank', () => {
    const params = [makeParameter({ name: 'http_request', required: true, multiline: true })]
    const result = buildParametersFromForm(params, { http_request: '' })
    expect(result).toEqual({ ok: false, error: 'http_request is required.' })
  })

  it('builds a structured variant recursively', () => {
    const params = [
      makeParameter({
        name: 'strategy',
        variants: { counted: [makeParameter({ name: 'count', type_name: 'int', required: true })] },
      }),
    ]
    const result = buildParametersFromForm(params, {
      strategy: { type: 'counted', values: { count: '3' } },
    })
    expect(result).toEqual({
      ok: true,
      parameters: { strategy: { type: 'counted', parameters: { count: 3 } } },
    })
  })

  it('rejects a non-numeric value', () => {
    const params = [makeParameter({ name: 'days', type_name: 'int' })]
    const result = buildParametersFromForm(params, { days: 'seven' })
    expect(result).toEqual({ ok: false, error: 'days must be a number.' })
  })

  it('rejects a non-integer for an int parameter', () => {
    const params = [makeParameter({ name: 'days', type_name: 'int' })]
    const result = buildParametersFromForm(params, { days: '1.5' })
    expect(result).toEqual({ ok: false, error: 'days must be an integer.' })
  })

  it('rejects an unsafe integer for an int parameter', () => {
    const params = [makeParameter({ name: 'seed', type_name: 'int' })]
    expect(buildParametersFromForm(params, { seed: '9007199254740993' })).toEqual({
      ok: false,
      error: 'seed must be a safe integer.',
    })
    expect(buildParametersFromForm(params, { seed: '-9007199254740993' })).toEqual({
      ok: false,
      error: 'seed must be a safe integer.',
    })
  })

  it('accepts safe integer boundary values for an int parameter', () => {
    const params = [makeParameter({ name: 'seed', type_name: 'int' })]
    expect(buildParametersFromForm(params, { seed: '9007199254740991' })).toEqual({
      ok: true,
      parameters: { seed: 9007199254740991 },
    })
    expect(buildParametersFromForm(params, { seed: '-9007199254740991' })).toEqual({
      ok: true,
      parameters: { seed: -9007199254740991 },
    })
  })

  it('coerces a valid float', () => {
    const params = [makeParameter({ name: 'ratio', type_name: 'float' })]
    const result = buildParametersFromForm(params, { ratio: '1.5' })
    expect(result).toEqual({ ok: true, parameters: { ratio: 1.5 } })
  })

  it('parses a valid JSON object', () => {
    const params = [makeParameter({ name: 'extra', type_name: 'dict[str, typing.Any]' })]
    const result = buildParametersFromForm(params, {
      extra: '{"reasoning":{"effort":"high"},"include":["usage"]}',
    })
    expect(result).toEqual({
      ok: true,
      parameters: {
        extra: {
          reasoning: { effort: 'high' },
          include: ['usage'],
        },
      },
    })
  })

  it('omits an optional JSON object left empty', () => {
    const params = [makeParameter({ name: 'extra', type_name: 'dict[str, typing.Any]' })]
    expect(buildParametersFromForm(params, { extra: '' })).toEqual({
      ok: true,
      parameters: null,
    })
  })

  it('rejects malformed JSON', () => {
    const params = [makeParameter({ name: 'extra', type_name: 'dict[str, typing.Any]' })]
    expect(buildParametersFromForm(params, { extra: '{"reasoning":' })).toEqual({
      ok: false,
      error: 'extra must contain valid JSON.',
    })
  })

  it.each(['null', '[]', '"text"', '42'])('rejects non-object JSON: %s', (value) => {
    const params = [makeParameter({ name: 'extra', type_name: 'dict[str, typing.Any]' })]
    expect(buildParametersFromForm(params, { extra: value })).toEqual({
      ok: false,
      error: 'extra must be a JSON object.',
    })
  })

  it('splits a comma-separated list', () => {
    const params = [makeParameter({ name: 'names', type_name: 'list[str]', is_list: true })]
    const result = buildParametersFromForm(params, { names: 'a, b ,, c' })
    expect(result).toEqual({ ok: true, parameters: { names: ['a', 'b', 'c'] } })
  })

  it('coerces list elements to the declared element type', () => {
    const params = [makeParameter({ name: 'days', type_name: 'list[int]', is_list: true })]
    const result = buildParametersFromForm(params, { days: '1, 2, 3' })
    expect(result).toEqual({ ok: true, parameters: { days: [1, 2, 3] } })
  })

  it('coerces accepted list[bool] spellings', () => {
    const params = [makeParameter({ name: 'flags', type_name: 'list[bool]', is_list: true })]
    const result = buildParametersFromForm(params, { flags: 'true, 0, yes, no' })
    expect(result).toEqual({ ok: true, parameters: { flags: [true, false, true, false] } })
  })

  it('rejects an invalid list[bool] token', () => {
    const params = [makeParameter({ name: 'flags', type_name: 'list[bool]', is_list: true })]
    const result = buildParametersFromForm(params, { flags: 'true, maybe' })
    expect(result).toEqual({ ok: false, error: 'flags must be true or false.' })
  })

  it('rejects a non-integer list element for a list[int] parameter', () => {
    const params = [makeParameter({ name: 'days', type_name: 'list[int]', is_list: true })]
    const result = buildParametersFromForm(params, { days: '1, x' })
    expect(result).toEqual({ ok: false, error: 'days must be a number.' })
  })

  it('rejects an unsafe integer list element for a list[int] parameter', () => {
    const params = [makeParameter({ name: 'days', type_name: 'list[int]', is_list: true })]
    const result = buildParametersFromForm(params, { days: '1, 9007199254740993' })
    expect(result).toEqual({ ok: false, error: 'days must be a safe integer.' })
  })

  it('keeps selected multiselect choices', () => {
    const params = [
      makeParameter({ name: 'tags', type_name: 'list[str]', is_list: true, choices: ['a', 'b'] }),
    ]
    const result = buildParametersFromForm(params, { tags: ['a', 'b'] })
    expect(result).toEqual({ ok: true, parameters: { tags: ['a', 'b'] } })
  })

  it('coerces constrained multiselect choices declared as list[int]', () => {
    const params = [
      makeParameter({ name: 'levels', type_name: 'list[int]', is_list: true, choices: ['1', '2', '3'] }),
    ]
    const result = buildParametersFromForm(params, { levels: ['1', '3'] })
    expect(result).toEqual({ ok: true, parameters: { levels: [1, 3] } })
  })

  it('rejects a multiselect value outside the allowed set', () => {
    const params = [
      makeParameter({ name: 'tags', type_name: 'list[str]', is_list: true, choices: ['a', 'b'] }),
    ]
    const result = buildParametersFromForm(params, { tags: ['a', 'c'] })
    expect(result).toEqual({ ok: false, error: 'tags: "c" is not an allowed value.' })
  })

  it('rejects a select value outside the allowed set', () => {
    const params = [makeParameter({ name: 'mode', choices: ['fast', 'slow'] })]
    const result = buildParametersFromForm(params, { mode: 'medium' })
    expect(result).toEqual({ ok: false, error: 'mode: "medium" is not an allowed value.' })
  })

  it('coerces a constrained scalar declared as int (Literal[int]/Enum-of-int)', () => {
    const params = [makeParameter({ name: 'level', type_name: 'int', choices: ['1', '2'] })]
    const result = buildParametersFromForm(params, { level: '2' })
    expect(result).toEqual({ ok: true, parameters: { level: 2 } })
  })

  it('coerces booleans', () => {
    const params = [
      makeParameter({ name: 'on', type_name: 'bool' }),
      makeParameter({ name: 'off', type_name: 'bool' }),
    ]
    const result = buildParametersFromForm(params, { on: 'true', off: 'false' })
    expect(result).toEqual({ ok: true, parameters: { on: true, off: false } })
  })

  it('omits an optional boolean left unset', () => {
    const params = [makeParameter({ name: 'flag', type_name: 'bool' })]
    const result = buildParametersFromForm(params, { flag: UNSET_BOOLEAN_VALUE })
    expect(result).toEqual({ ok: true, parameters: null })
  })

  it('reports a required boolean left unset', () => {
    const params = [makeParameter({ name: 'flag', type_name: 'bool', required: true })]
    const result = buildParametersFromForm(params, { flag: UNSET_BOOLEAN_VALUE })
    expect(result).toEqual({ ok: false, error: 'flag is required.' })
  })

  it('reports a required parameter with no value', () => {
    const params = [makeParameter({ name: 'label', required: true })]
    const result = buildParametersFromForm(params, { label: '' })
    expect(result).toEqual({ ok: false, error: 'label is required.' })
  })

  it('reports a required list with no entries', () => {
    const params = [makeParameter({ name: 'names', type_name: 'list[str]', is_list: true, required: true })]
    const result = buildParametersFromForm(params, { names: '' })
    expect(result).toEqual({ ok: false, error: 'names is required.' })
  })

  it.each([false, true])('preserves an explicit empty list (required: %s)', (required) => {
    const params = [makeParameter({ name: 'names', type_name: 'list[str]', is_list: true, required })]
    expect(buildParametersFromForm(params, { names: [] })).toEqual({
      ok: true, parameters: { names: [] },
    })
  })

  it('still omits an unset optional list', () => {
    const params = [makeParameter({ name: 'names', type_name: 'list[str]', is_list: true })]
    expect(buildParametersFromForm(params, { names: '' })).toEqual({ ok: true, parameters: null })
  })

  it('reports a required multiselect with no selection', () => {
    const params = [
      makeParameter({ name: 'tags', type_name: 'list[str]', is_list: true, choices: ['a'], required: true }),
    ]
    const result = buildParametersFromForm(params, { tags: [] })
    expect(result).toEqual({ ok: false, error: 'tags is required.' })
  })
})

describe('buildEachParameter', () => {
  const params = [
    makeParameter({ name: 'limit', type_name: 'int' }),
    makeParameter({ name: 'label' }),
    makeParameter({ name: 'selection', type_name: 'Selection', variants: { words: [
      makeParameter({ name: 'count', type_name: 'int' }), makeParameter({ name: 'joined', type_name: 'bool' }),
    ] } }),
  ]
  const values = {
    limit: 'many', label: 'x', selection: { type: 'words', values: { count: 'few', joined: 'true' } },
  }

  it('gives every value it can when others are invalid, inside a structured one too', () => {
    const built = buildEachParameter(params, values)

    expect(built).toEqual({
      limit: new UnsendableValue('many', 'limit must be a number.'),
      label: 'x',
      selection: { type: 'words', parameters: {
        count: new UnsendableValue('few', 'count must be a number.'), joined: true,
      } },
    })
    expect(unsendableReason(built)).toBe('limit must be a number.')
    expect(unsendableReason({ selection: built.selection })).toBe('count must be a number.')
  })

  it('gives what the whole form does when every value can be sent', () => {
    const valid = { limit: '3', label: '', selection: { type: 'words', values: { count: '2', joined: '' } } }

    expect(buildParametersFromForm(params, valid)).toEqual({ ok: true, parameters: buildEachParameter(params, valid) })
    // A saved setting can have these names itself.
    expect(unsendableReason({ options: { reason: 'any', value: null }, words: ['a'], none: null })).toBeNull()
  })
})
