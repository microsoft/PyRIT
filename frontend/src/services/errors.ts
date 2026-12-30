import type { AxiosError } from 'axios'

import type { Operation, SeedGroupSelectionProblem } from '@/types'

export function conflictingOperation(cause: unknown): Operation | null {
  if (!isAxiosError(cause) || cause.response?.status !== 409) return null
  const data: unknown = cause.response.data
  if (typeof data !== 'object' || data === null || !('detail' in data)) return null
  const detail = data.detail
  if (typeof detail !== 'object' || detail === null || !('operation' in detail)) return null
  const operation = detail.operation
  if (typeof operation !== 'object' || operation === null
    || !('id' in operation) || typeof operation.id !== 'string'
    || !('name' in operation) || typeof operation.name !== 'string'
    || !('created_at' in operation) || typeof operation.created_at !== 'string') return null
  return { id: operation.id, name: operation.name, created_at: operation.created_at }
}

export interface FieldError {
  /** Location of the invalid input, e.g. `body.attack_result_id`. */
  field: string
  message: string
  code?: string
}

/**
 * Normalized error from any API call.
 *
 * Callers get a consistent shape regardless of whether the failure was a
 * network timeout, an Axios HTTP error with RFC 7807 JSON body, a proxy
 * returning HTML, or a non-Axios throw.
 */
export interface ApiError {
  /** HTTP status code, or null when the request never reached the server. */
  status: number | null
  /** Human-readable error message extracted from the response or synthesized. */
  detail: string
  /** RFC 7807 `type` URI, if the backend included one. */
  type?: string | undefined
  /** Per-field validation errors from the RFC 7807 `errors` array; empty when the body has none. */
  fieldErrors: FieldError[]
  /** True when no HTTP response was received (DNS failure, CORS block, etc.). */
  isNetworkError: boolean
  /** True when the request exceeded the configured timeout. */
  isTimeout: boolean
  /** The original thrown value, for advanced callers or logging. */
  raw: unknown
}

/**
 * Convert any caught value into a normalized {@link ApiError}.
 *
 * Handles:
 * - Axios errors with an RFC 7807 JSON body (`response.data.detail`)
 * - Axios errors with a plain-text body
 * - Axios errors with an HTML error page (e.g. a proxy 502/503), identified by
 *   `Content-Type` (or by content when the type is missing or generic), which
 *   falls back to a status message instead of showing markup
 * - Axios errors with no response at all (network / CORS)
 * - Axios timeout errors (`code === 'ECONNABORTED'`)
 * - Plain `Error` instances
 * - String throws
 * - Anything else (`unknown`)
 */
export function toApiError(err: unknown): ApiError {
  // Axios errors carry an `isAxiosError` flag.
  if (isAxiosError(err)) {
    // Timeout
    if (err.code === 'ECONNABORTED') {
      return {
        status: null,
        detail: 'Request timed out. The server may be busy — please try again.',
        fieldErrors: [],
        isNetworkError: false,
        isTimeout: true,
        raw: err,
      }
    }

    // No response at all (network error, DNS, CORS, etc.)
    if (!err.response) {
      return {
        status: null,
        detail: 'Network error — check that the backend is running and reachable.',
        fieldErrors: [],
        isNetworkError: true,
        isTimeout: false,
        raw: err,
      }
    }

    // We have an HTTP response — try to extract RFC 7807 detail
    const { status, data, headers } = err.response
    const { detail, type, fieldErrors } = extractDetail(data, responseMediaType(headers))

    return {
      status,
      detail: detail || `Server error (${status})`,
      type,
      fieldErrors,
      isNetworkError: false,
      isTimeout: false,
      raw: err,
    }
  }

  // Plain Error
  if (err instanceof Error) {
    return {
      status: null,
      detail: err.message || 'An unexpected error occurred.',
      fieldErrors: [],
      isNetworkError: false,
      isTimeout: false,
      raw: err,
    }
  }

  // String throw
  if (typeof err === 'string') {
    return {
      status: null,
      detail: err,
      fieldErrors: [],
      isNetworkError: false,
      isTimeout: false,
      raw: err,
    }
  }

  // Unknown throw (null, undefined, number, object, etc.)
  return {
    status: null,
    detail: 'An unexpected error occurred.',
    fieldErrors: [],
    isNetworkError: false,
    isTimeout: false,
    raw: err,
  }
}

/** Pydantic's prefixes on validator messages and request body fields, which say nothing to the user. */
const VALUE_ERROR_PREFIX = /^Value error, /
const BODY_FIELD_PREFIX = /^body\./

/**
 * The error's detail followed by its distinct field messages, each with its field, so a 422's
 * generic "Request validation failed" says what failed and where.
 */
export function apiErrorMessage(error: ApiError): string {
  const messages = [...new Set(error.fieldErrors.map((item) =>
    `${item.field.replace(BODY_FIELD_PREFIX, '')}: ${item.message.replace(VALUE_ERROR_PREFIX, '')}`))]
  return messages.length > 0 ? `${error.detail}: ${messages.join('; ')}` : error.detail
}

/** Problem type the backend gives a target it refused to save, which can still be created without saving it. */
const NOT_SAVEABLE_ERROR_TYPE = '/errors/not-saveable'

/** Whether the backend refused to save an entry that it would still create without saving it. */
export function isNotSaveableError(error: ApiError): boolean {
  return error.status === 400 && error.type === NOT_SAVEABLE_ERROR_TYPE
}

/** Problem type the backend gives a write to a registry entry that changed since it was read. */
const ENTRY_CHANGED_ERROR_TYPE = '/errors/entry-changed'

/** Whether the backend refused a write because the entry changed since it was read, so it should be read again. */
export function isEntryChangedError(error: ApiError): boolean {
  return error.status === 409 && error.type === ENTRY_CHANGED_ERROR_TYPE
}

/** Problem type the backend gives an edit that would change the identity of the target it was asked to keep. */
const IDENTITY_CHANGE_ERROR_TYPE = '/errors/identity-change'

/** Whether the backend refused an edit because it would change the target's identity, which chats are tied to. */
export function isIdentityChangeError(error: ApiError): boolean {
  return error.status === 409 && error.type === IDENTITY_CHANGE_ERROR_TYPE
}

/** Why the backend refused to save an entry, without its note that the entry can still be created unsaved. */
export function notSaveableReason(error: ApiError): string | null {
  if (!isNotSaveableError(error) || !isAxiosError(error.raw)) return null
  const data: unknown = error.raw.response?.data
  if (typeof data !== 'object' || data === null || !('not_saveable_reason' in data)) return null
  return typeof data.not_saveable_reason === 'string' ? data.not_saveable_reason : null
}

/** Problem type the backend gives an exact seed-group selection it can't use. */
const SEED_GROUP_SELECTION_ERROR_TYPE = '/errors/seed-group-selection'

function isSeedGroupSelectionProblem(value: unknown): value is SeedGroupSelectionProblem {
  return typeof value === 'object' && value !== null
    && 'index' in value && typeof value.index === 'number' && 'detail' in value && typeof value.detail === 'string'
}

/**
 * The entries the backend named when it refused an exact seed-group selection: 409 for a changed or missing seed
 * group, 400 for the rest. Empty when the refusal names no entry, and null for any other error.
 */
export function seedGroupSelectionProblems(error: ApiError): SeedGroupSelectionProblem[] | null {
  if (error.type !== SEED_GROUP_SELECTION_ERROR_TYPE || !isAxiosError(error.raw)) return null
  const data: unknown = error.raw.response?.data
  if (typeof data !== 'object' || data === null || !('problems' in data) || !Array.isArray(data.problems)) return []
  return data.problems.filter(isSeedGroupSelectionProblem)
}

/**
 * What a refused selection says, each reason once and without the positions and IDs the error's detail names its
 * entries by, since the form marks their rows. Null when the refusal names no entry.
 */
export function selectionProblemsMessage(problems: readonly SeedGroupSelectionProblem[]): string | null {
  return [...new Set(problems.map(({ detail }) => detail))].join(' ') || null
}

/** Problem type the backend gives a scenario delete it refused because presets use the scenario. */
const SCENARIO_PRESET_IN_USE_ERROR_TYPE = '/errors/scenario-preset-in-use'

export interface ScenarioPresetInUse {
  /** Presets (backend scenario suites) that use the scenario. */
  readonly suiteNames: string[]
  /** Saved presets that can't be read, so they may use the scenario. */
  readonly unreadableSuiteNames: string[]
}

function stringList(data: object, key: string): string[] {
  const value: unknown = Reflect.get(data, key)
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : []
}

/** Which presets the backend named when it refused to delete a scenario they use, or null for any other error. */
export function scenarioPresetInUse(error: ApiError): ScenarioPresetInUse | null {
  if (error.status !== 409 || error.type !== SCENARIO_PRESET_IN_USE_ERROR_TYPE || !isAxiosError(error.raw)) return null
  const data: unknown = error.raw.response?.data
  if (typeof data !== 'object' || data === null) return null
  return { suiteNames: stringList(data, 'suite_names'), unreadableSuiteNames: stringList(data, 'unreadable_suite_names') }
}

/** Respect a server-directed cooldown before a user retries a busy read. */
export function retryAfterMilliseconds(error: unknown): number {
  if (!isAxiosError(error) || error.response?.status !== 503) return 0
  const header: unknown = error.response.headers['retry-after']
  if (typeof header !== 'string' && typeof header !== 'number') return 0
  const seconds = Number(header)
  if (Number.isFinite(seconds) && seconds >= 0) return seconds * 1000
  const date = typeof header === 'string' ? Date.parse(header) : NaN
  return Number.isFinite(date) ? Math.max(0, date - Date.now()) : 0
}

/**
 * Replace a file download's Blob error body with its JSON, or its text when it
 * isn't JSON, so compatibility checks, token refresh and {@link toApiError} can
 * read it. An unreadable body is left as is; other errors are unchanged.
 */
export async function decodeBlobErrorAsync(error: unknown): Promise<void> {
  const response = isAxiosError(error) ? error.response : undefined
  const body: unknown = response?.data
  if (!response || !(body instanceof Blob)) return
  let text: string
  try {
    text = await readBlobText(body)
  } catch {
    return
  }
  try {
    response.data = JSON.parse(text)
  } catch {
    response.data = text
  }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

const HTML_MEDIA_TYPES = new Set(['text/html', 'application/xhtml+xml'])
/** Media types that say nothing about the body, so its content decides. */
const UNSPECIFIED_MEDIA_TYPES = new Set(['', 'application/octet-stream'])
const WHITESPACE_PATTERN = /\s/
const XML_DECLARATION = { start: '<?xml', end: '?>' }
const HTML_COMMENT = { start: '<!--', end: '-->' }
const HTML_ROOT_PATTERN = /^<(?:!doctype\s+html|html|head|body)\b/i

/** Type-guard for Axios errors. */
function isAxiosError(err: unknown): err is AxiosError {
  return typeof err === 'object' && err !== null && (err as { isAxiosError?: unknown }).isAxiosError === true
}

function readBlobText(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result as string)
    reader.onerror = () => reject(reader.error ?? new Error('Failed to read blob text'))
    reader.readAsText(blob)
  })
}

/**
 * Extract `detail` and `type` from an Axios response body.
 *
 * The body may be:
 * - An RFC 7807 JSON object with `.detail` and optionally `.type`
 * - A plain-text string
 * - An HTML error page from a proxy or host, which yields no detail
 * - Something else entirely (null, number, etc.)
 */
function extractDetail(data: unknown, mediaType: string): {
  detail: string | undefined; type: string | undefined; fieldErrors: FieldError[]
} {
  if (typeof data === 'string') {
    const detail = isHtmlBody(data, mediaType) ? undefined : data
    return { detail, type: undefined, fieldErrors: [] }
  }
  if (typeof data === 'object' && data !== null) {
    const obj = data as Record<string, unknown>
    const detail = typeof obj.detail === 'string' ? obj.detail : undefined
    const type = typeof obj.type === 'string' ? obj.type : undefined
    return { detail, type, fieldErrors: extractFieldErrors(obj.errors) }
  }
  return { detail: undefined, type: undefined, fieldErrors: [] }
}

/** Lowercase media type from the response `Content-Type`, without parameters; empty when absent. */
function responseMediaType(headers: unknown): string {
  if (typeof headers !== 'object' || headers === null) return ''
  const header = Object.entries(headers).find(([name]) => name.toLowerCase() === 'content-type')
  const value: unknown = header?.[1]
  return typeof value === 'string' ? (value.split(';')[0] ?? '').trim().toLowerCase() : ''
}

/** Trust an explicit media type; inspect the body only when the type is missing or generic. */
function isHtmlBody(body: string, mediaType: string): boolean {
  if (HTML_MEDIA_TYPES.has(mediaType)) return true
  return UNSPECIFIED_MEDIA_TYPES.has(mediaType) && startsWithHtmlDocument(body)
}

/**
 * Whether the body opens with an HTML document root, after an optional XML
 * declaration and any comments. Scans by index so untrusted bodies stay linear.
 */
function startsWithHtmlDocument(body: string): boolean {
  let position = skipWhitespace(body, 0)
  if (body.startsWith(XML_DECLARATION.start, position)) {
    position = skipPast(body, position, XML_DECLARATION)
  }
  while (position >= 0 && body.startsWith(HTML_COMMENT.start, position)) {
    position = skipPast(body, position, HTML_COMMENT)
  }
  return position >= 0 && HTML_ROOT_PATTERN.test(body.slice(position))
}

/** Index after the construct opening at `position` and any following whitespace; -1 when unterminated. */
function skipPast(text: string, position: number, construct: { start: string; end: string }): number {
  const end = text.indexOf(construct.end, position + construct.start.length)
  return end < 0 ? -1 : skipWhitespace(text, end + construct.end.length)
}

function skipWhitespace(text: string, position: number): number {
  let next = position
  while (next < text.length && WHITESPACE_PATTERN.test(text.charAt(next))) next++
  return next
}

function extractFieldErrors(errors: unknown): FieldError[] {
  if (!Array.isArray(errors)) return []
  const result: FieldError[] = []
  for (const item of errors) {
    if (typeof item !== 'object' || item === null) continue
    const { field, message, code } = item as Record<string, unknown>
    if (typeof field !== 'string' || typeof message !== 'string') continue
    result.push(typeof code === 'string' ? { field, message, code } : { field, message })
  }
  return result
}
