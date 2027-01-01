import {
  apiErrorMessage,
  decodeBlobErrorAsync,
  isNotSaveableError,
  notSaveableReason,
  retryAfterMilliseconds,
  seedGroupSelectionProblems,
  toApiError,
} from './errors'
import type { ApiError } from './errors'

// ---------------------------------------------------------------------------
// Helper: build a fake AxiosError-like object
// ---------------------------------------------------------------------------
function makeAxiosError(opts: {
  status?: number
  data?: unknown
  code?: string
  message?: string
  hasResponse?: boolean
  contentType?: string
}): unknown {
  const { status, data, code, message = 'Request failed', hasResponse = true, contentType } = opts

  const err: Record<string, unknown> = {
    isAxiosError: true,
    message,
    code,
    config: {},
    toJSON: () => ({}),
  }

  if (hasResponse && status !== undefined) {
    const headers = contentType === undefined ? {} : { 'Content-Type': contentType }
    err.response = { status, data, headers, config: {} }
  }

  return err
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

describe('retryAfterMilliseconds', () => {
  it('should honor the busy response cooldown and HTTP-date form', () => {
    jest.useFakeTimers().setSystemTime(new Date('2026-01-01T00:00:00Z'))
    try {
      const error = { isAxiosError: true, response: { status: 503, headers: { 'retry-after': '1' } } }
      expect(retryAfterMilliseconds(error)).toBe(1000)
      expect(retryAfterMilliseconds({ ...error, response: { status: 503, headers: {
        'retry-after': 'Thu, 01 Jan 2026 00:00:02 GMT',
      } } })).toBe(2000)
      expect(retryAfterMilliseconds(new Error('Unavailable'))).toBe(0)
      expect(retryAfterMilliseconds({ ...error, response: { status: 504, headers: { 'retry-after': '1' } } })).toBe(0)
      expect(retryAfterMilliseconds({ ...error, response: { status: 503, headers: { 'retry-after': 'invalid' } } })).toBe(0)
    } finally {
      jest.useRealTimers()
    }
  })
})

describe('toApiError', () => {
  // 1. Axios error with RFC 7807 JSON body
  it('extracts detail and type from RFC 7807 JSON body', () => {
    const err = makeAxiosError({
      status: 400,
      data: {
        type: 'https://tools.ietf.org/html/rfc7807',
        title: 'Bad Request',
        status: 400,
        detail: 'Conversation ID is required.',
      },
    })

    const result: ApiError = toApiError(err)

    expect(result.status).toBe(400)
    expect(result.detail).toBe('Conversation ID is required.')
    expect(result.type).toBe('https://tools.ietf.org/html/rfc7807')
    expect(result.isNetworkError).toBe(false)
    expect(result.isTimeout).toBe(false)
    expect(result.raw).toBe(err)
  })

  // 2. Axios error with plain-text body
  it('uses a plain-text response body as detail', () => {
    const err = makeAxiosError({ status: 500, data: 'Internal Server Error' })

    const result = toApiError(err)

    expect(result.status).toBe(500)
    expect(result.detail).toBe('Internal Server Error')
    expect(result.type).toBeUndefined()
    expect(result.isNetworkError).toBe(false)
  })

  it.each([
    ['a text/html page that starts with a comment', 503, 'text/html; charset=utf-8',
      '<!-- App Service -->\n<p>Service unavailable</p>'],
    ['an untyped nginx page', 502, undefined, '<html><body>Bad Gateway</body></html>'],
    [
      'an untyped page with a comment before its doctype',
      503,
      'application/octet-stream',
      "<!-- proxy -->\n<!DOCTYPE html PUBLIC '-//W3C//DTD XHTML 1.0 Transitional//EN'><html><head>"
        + '<title>Service unavailable</title></head><body></body></html>',
    ],
  ])('falls back to the status message instead of showing %s', (_name, status, contentType, data) => {
    const result = toApiError(makeAxiosError({ status, data, contentType }))

    expect(result.status).toBe(status)
    expect(result.detail).toBe(`Server error (${status})`)
    expect(result.isNetworkError).toBe(false)
  })

  it('keeps explicit text/plain diagnostics that start with a tag', () => {
    const diagnostic = '<body> element missing from template'
    const result = toApiError(makeAxiosError({ status: 500, data: diagnostic, contentType: 'text/plain' }))

    expect(result.detail).toBe(diagnostic)
  })

  it('recognizes an untyped page after an XML declaration and repeated comments', () => {
    const page = `<?xml version="1.0"?>\n${'<!-- a --> '.repeat(1_000)}<html></html>`

    expect(toApiError(makeAxiosError({ status: 503, data: page })).detail).toBe('Server error (503)')
  })

  it('does not treat a non-boolean isAxiosError property as an Axios error', () => {
    const err = Object.assign(new Error('Original error message'), { isAxiosError: 'false' })

    const result = toApiError(err)

    expect(result.detail).toBe('Original error message')
    expect(result.isNetworkError).toBe(false)
  })

  it('keeps an untyped body of unterminated comment-like text without slow backtracking', () => {
    const body = `<!--${'--><!--'.repeat(50_000)}`

    expect(toApiError(makeAxiosError({ status: 500, data: body })).detail).toBe(body)
  })

  // 3. Axios error with a JSON body that lacks detail
  it('falls back to status text when JSON body lacks detail', () => {
    const err = makeAxiosError({
      status: 500,
      data: { error: 'internal' }, // no 'detail' field
    })

    const result = toApiError(err)

    expect(result.status).toBe(500)
    expect(result.detail).toBe('Server error (500)')
    expect(result.type).toBeUndefined()
  })

  // 4. Axios error with no response (network / CORS)
  it('returns isNetworkError for Axios errors without response', () => {
    const err = makeAxiosError({
      hasResponse: false,
      message: 'Network Error',
    })

    const result = toApiError(err)

    expect(result.status).toBeNull()
    expect(result.detail).toBe('Network error — check that the backend is running and reachable.')
    expect(result.isNetworkError).toBe(true)
    expect(result.isTimeout).toBe(false)
  })

  // 5. Axios timeout error
  it('returns isTimeout for ECONNABORTED', () => {
    const err = makeAxiosError({
      hasResponse: false,
      code: 'ECONNABORTED',
      message: 'timeout of 5000ms exceeded',
    })

    const result = toApiError(err)

    expect(result.status).toBeNull()
    expect(result.detail).toContain('timed out')
    expect(result.isTimeout).toBe(true)
    expect(result.isNetworkError).toBe(false)
  })

  // 6. Non-Axios Error instance
  it('uses Error.message for non-Axios Error instances', () => {
    const err = new Error('Something broke')

    const result = toApiError(err)

    expect(result.status).toBeNull()
    expect(result.detail).toBe('Something broke')
    expect(result.isNetworkError).toBe(false)
    expect(result.isTimeout).toBe(false)
    expect(result.raw).toBe(err)
  })

  // 7. String throw
  it('uses the string directly for string throws', () => {
    const result = toApiError('unexpected failure')

    expect(result.status).toBeNull()
    expect(result.detail).toBe('unexpected failure')
    expect(result.isNetworkError).toBe(false)
  })

  // 8. Unknown throw (null)
  it('returns generic message for null throw', () => {
    const result = toApiError(null)

    expect(result.detail).toBe('An unexpected error occurred.')
    expect(result.raw).toBeNull()
  })

  // 9. Unknown throw (undefined)
  it('returns generic message for undefined throw', () => {
    const result = toApiError(undefined)

    expect(result.detail).toBe('An unexpected error occurred.')
    expect(result.raw).toBeUndefined()
  })

  // 10. Axios error with null data
  it('falls back to status text when response data is null', () => {
    const err = makeAxiosError({ status: 403, data: null })

    const result = toApiError(err)

    expect(result.status).toBe(403)
    expect(result.detail).toBe('Server error (403)')
  })

  // 11. Error with empty message
  it('falls back to generic message for Error with empty message', () => {
    const err = new Error('')

    const result = toApiError(err)

    expect(result.detail).toBe('An unexpected error occurred.')
  })

  // 12. Axios 422 with RFC 7807 (validation error)
  it('handles 422 validation errors with detail field', () => {
    const err = makeAxiosError({
      status: 422,
      data: {
        type: 'validation_error',
        detail: 'Field "name" is required.',
        errors: [{ field: 'name', message: 'required' }],
      },
    })

    const result = toApiError(err)

    expect(result.status).toBe(422)
    expect(result.detail).toBe('Field "name" is required.')
    expect(result.type).toBe('validation_error')
  })

  it('preserves per-field validation errors from the RFC 7807 body', () => {
    const err = makeAxiosError({
      status: 422,
      data: {
        detail: 'Request validation failed',
        errors: [
          { field: 'body.attack_result_id', message: 'Input should be a valid UUID', code: 'uuid_parsing' },
          { field: 'body.title', message: 42 },
          'not-an-object',
        ],
      },
    })

    expect(toApiError(err).fieldErrors).toEqual([
      { field: 'body.attack_result_id', message: 'Input should be a valid UUID', code: 'uuid_parsing' },
    ])
  })

  it('leaves fieldErrors empty when the body has no errors array', () => {
    const err = makeAxiosError({ status: 500, data: { detail: 'boom' } })
    expect(toApiError(err).fieldErrors).toEqual([])
  })
})

describe('decodeBlobErrorAsync', () => {
  it('replaces a JSON Blob body with the parsed problem and keeps the status', async () => {
    const problem = { detail: 'Operation not found' }
    const err = makeAxiosError({
      status: 404,
      data: new Blob([JSON.stringify(problem)], { type: 'application/json' }),
    })

    await decodeBlobErrorAsync(err)

    expect(err).toMatchObject({ response: { status: 404, data: problem } })
    expect(toApiError(err)).toMatchObject({ status: 404, detail: 'Operation not found' })
  })

  it('keeps a non-JSON Blob body, such as a proxy page, as text without showing its markup', async () => {
    const page = '<html><body>Bad Gateway</body></html>'
    const err = makeAxiosError({
      status: 502, data: new Blob([page], { type: 'text/html' }), contentType: 'text/html',
    })

    await decodeBlobErrorAsync(err)

    expect(err).toMatchObject({ response: { status: 502, data: page } })
    expect(toApiError(err)).toMatchObject({ status: 502, detail: 'Server error (502)' })
  })

  it('leaves the error failing with its status when the Blob cannot be read', async () => {
    const read = jest.spyOn(FileReader.prototype, 'readAsText').mockImplementation(() => undefined)
    try {
      const body = new Blob(['{"detail":"Unreadable"}'], { type: 'application/json' })
      const err = makeAxiosError({ status: 500, data: body })

      const decoding = decodeBlobErrorAsync(err)
      const reader = read.mock.contexts[0]
      if (!(reader instanceof FileReader)) throw new Error('Blob read did not start')
      reader.dispatchEvent(new ProgressEvent('error'))

      await expect(decoding).resolves.toBeUndefined()
      expect(err).toMatchObject({ response: { status: 500 } })
      expect((err as { response: { data: unknown } }).response.data).toBe(body)
      expect(toApiError(err)).toMatchObject({ status: 500, detail: 'Server error (500)' })
    } finally {
      read.mockRestore()
    }
  })

  it.each([
    ['a JSON body', { detail: 'Finding not found' }],
    ['a text body', '<html>Bad Gateway</html>'],
    ['no body', null],
  ])('leaves an Axios error with %s unchanged', async (_name, data) => {
    const err = makeAxiosError({ status: 404, data })

    await decodeBlobErrorAsync(err)

    expect((err as { response: { data: unknown } }).response.data).toBe(data)
  })

  it('ignores a Blob that is not an Axios response body', async () => {
    const body = new Blob(['{"detail":"Not from Axios"}'], { type: 'application/json' })
    const notAxios = { response: { status: 404, data: body } }

    await decodeBlobErrorAsync(notAxios)
    await decodeBlobErrorAsync(new Error('Something broke'))
    await decodeBlobErrorAsync(makeAxiosError({ hasResponse: false }))

    expect(notAxios.response.data).toBe(body)
  })
})

describe('isNotSaveableError', () => {
  it('should recognize the typed refusal to save', () => {
    const refused = toApiError(makeAxiosError({ status: 400, data: { type: '/errors/not-saveable', detail: 'No.' } }))

    expect(isNotSaveableError(refused)).toBe(true)
  })

  it.each([
    ['an untyped bad request', 400, { detail: 'Bad endpoint.' }],
    ['another problem type', 400, { type: '/errors/validation-error', detail: 'Bad name.' }],
    ['the problem type on another status', 409, { type: '/errors/not-saveable', detail: 'Taken.' }],
  ])('should not treat %s as a refusal to save', (_, status, data) => {
    expect(isNotSaveableError(toApiError(makeAxiosError({ status, data })))).toBe(false)
  })
})

describe('notSaveableReason', () => {
  it('should give the cause of a refusal to save without the rest of its detail', () => {
    const refused = toApiError(makeAxiosError({
      status: 400,
      data: { type: '/errors/not-saveable', detail: 'No. It can still be created without saving it.', not_saveable_reason: 'No.' },
    }))

    expect(notSaveableReason(refused)).toBe('No.')
  })

  it.each([
    ['a refusal without a cause', 400, { type: '/errors/not-saveable', detail: 'No.' }],
    ['another bad request with a cause', 400, { detail: 'Bad endpoint.', not_saveable_reason: 'No.' }],
  ])('should give no cause for %s', (_, status, data) => {
    expect(notSaveableReason(toApiError(makeAxiosError({ status, data })))).toBeNull()
  })
})

describe('seedGroupSelectionProblems', () => {
  const type = '/errors/seed-group-selection'

  it.each([
    [409, 'stale'],
    [400, 'media_unavailable'],
  ])('reads the entries a %i refusal names', (status, code) => {
    const problems = [{ index: 1, code, dataset_name: 'ds', group_id: 'group-1', detail: 'It changed.' }]
    const error = toApiError(makeAxiosError({ status, data: { type, detail: `${code}: It changed.`, code, problems } }))

    expect(seedGroupSelectionProblems(error)).toEqual(problems)
  })

  it('keeps a refusal that names no entry, or a malformed one, as a refusal', () => {
    const unsupported = { type, detail: 'unsupported: Not here.', code: 'unsupported' }

    expect(seedGroupSelectionProblems(toApiError(makeAxiosError({ status: 400, data: unsupported })))).toEqual([])
    expect(seedGroupSelectionProblems(toApiError(makeAxiosError({
      status: 400, data: { ...unsupported, problems: [null, { index: '0', detail: 'x' }, { index: 0 }] },
    })))).toEqual([])
  })

  it.each([
    ['another conflict', 409, { detail: 'Conflict.', code: 'stale' }],
    ['an oversized list, which pydantic rejects', 422, { type: '/errors/validation', detail: 'Request validation failed' }],
  ])('gives null for %s', (_, status, data) => {
    expect(seedGroupSelectionProblems(toApiError(makeAxiosError({ status, data })))).toBeNull()
  })
})

describe('apiErrorMessage', () => {
  it('adds each distinct field message with its field to the detail, without the pydantic prefixes', () => {
    const error = toApiError(makeAxiosError({
      status: 422,
      data: {
        detail: 'Request validation failed',
        errors: [
          { field: 'body.datasets.sources.0.name', message: 'String should have at least 1 character' },
          { field: 'body.datasets.sources.0.name', message: 'String should have at least 1 character' },
          { field: 'body.datasets.sources.1.name', message: 'Value error, Dataset names must be non-empty.' },
        ],
      },
    }))
    expect(apiErrorMessage(error)).toBe('Request validation failed: '
      + 'datasets.sources.0.name: String should have at least 1 character; '
      + 'datasets.sources.1.name: Dataset names must be non-empty.')
    expect(apiErrorMessage(toApiError(new Error('Plain failure.')))).toBe('Plain failure.')
  })
})
