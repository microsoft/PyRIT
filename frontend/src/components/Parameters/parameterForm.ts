import type { Parameter } from '@/types'
import { formatUnknownValue } from '@/utils/targetParams'

/**
 * Shared parameter-form logic reused by every dynamic parameter form in the
 * app (initializer parameters, scenario-specific parameters, ...). The
 * control kind, form-value shape, default-initialization, and coercion/
 * validation rules all live here so every consumer behaves identically.
 */

/** The control rendered for a parameter, derived from its declared metadata. */
export type ParameterControlKind =
  | 'structured'
  | 'json'
  | 'boolean'
  | 'select'
  | 'multiselect'
  | 'list'
  | 'number'
  | 'multiline'
  | 'text'

/**
 * Form state value for a single parameter.
 *
 * A boolean parameter's value is one of `''` (unset — distinct from a
 * chosen `false`), `'true'`, or `'false'`. Everything else is a raw string
 * (scalar / unconstrained list, comma-joined) or a string array
 * (multiselect selections, or an explicit list including an empty list), or a
 * recursively nested structured variant.
 */
export interface StructuredParameterFormValue {
  type: string
  values: Record<string, ParameterFormValue>
}

export type ParameterFormValue = string | string[] | StructuredParameterFormValue

/** Sentinel form value meaning "the user has not chosen true or false yet". */
export const UNSET_BOOLEAN_VALUE = ''

export function isStructuredParameterFormValue(value: unknown): value is StructuredParameterFormValue {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const candidate = value as { type?: unknown; values?: unknown }
  return typeof candidate.type === 'string'
    && Boolean(candidate.values)
    && typeof candidate.values === 'object'
    && !Array.isArray(candidate.values)
}

/** Whether a value is text that a one-line field can't show, since it drops line breaks. */
export function hasLineBreak(value: unknown): value is string {
  return typeof value === 'string' && /[\r\n]/.test(value)
}

/** Says that a saved setting's field only shows it, since it couldn't give the rest back when a part is changed. */
export const KEPT_SETTING_HINT = "This setting can't be changed here, so it stays as saved."

export interface InitialFormValueOptions {
  /** Populate absent values from the parameter declaration. Defaults to true. */
  prefillDefaults?: boolean
  /**
   * Keep a list that its field's text wouldn't give back, such as one with a comma in an entry, as a list, which
   * `ParameterField` only shows. Defaults to false.
   */
  keepLists?: boolean
}

/** Removes only outer nullability, leaving nullable list elements intact. */
export function nonNullableTypeName(typeName: string): string {
  return typeName.replace(/ \| None$/, '')
}

export function isJsonObjectParameter(param: Parameter): boolean {
  return /^dict(?:\[|$)/.test(nonNullableTypeName(param.type_name))
}

export function getParameterControlKind(param: Parameter): ParameterControlKind {
  const typeName = nonNullableTypeName(param.type_name)
  if (param.variants) {
    return 'structured'
  }
  if (isJsonObjectParameter(param)) {
    return 'json'
  }
  if (typeName === 'bool') {
    return 'boolean'
  }
  const hasChoices = (param.choices?.length ?? 0) > 0
  if (param.is_list && hasChoices) {
    return 'multiselect'
  }
  if (hasChoices) {
    return 'select'
  }
  if (param.is_list) {
    return 'list'
  }
  if (typeName === 'int' || typeName === 'float') {
    return 'number'
  }
  if (param.multiline && typeName === 'str') {
    return 'multiline'
  }
  return 'text'
}

/**
 * The element type name for a list parameter's declared type (e.g. `'int'`
 * for `'list[int]'`), or the parameter's own `type_name` when it isn't a
 * list. Drives per-element coercion for list/multiselect parameters.
 */
function elementTypeName(param: Parameter): string {
  const typeName = nonNullableTypeName(param.type_name)
  if (!param.is_list) {
    return typeName
  }
  const match = /^list\[(.+)\]$/.exec(typeName)
  return nonNullableTypeName(match?.[1] ?? 'str')
}

function parseListValue(raw: string): string[] {
  return raw
    .split(',')
    .map((entry) => entry.trim())
    .filter((entry) => entry.length > 0)
}

/** The text the backend takes as true for a boolean parameter. */
const TRUE_TEXT: ReadonlySet<string> = new Set(['true', '1', 'yes'])

/** Derives the initial tri-state boolean form value: `''` (unset), `'true'`, or `'false'`. */
function initialBooleanValue(source: unknown): string {
  if (source == null) {
    return UNSET_BOOLEAN_VALUE
  }
  return TRUE_TEXT.has(formatUnknownValue(source).trim().toLowerCase()) ? 'true' : 'false'
}

/** Whether a list's field, which splits its one line of text at commas, gives the list back. */
function givesBackList(param: Parameter, list: unknown[]): boolean {
  const values = getInitialFormValues([param], { [param.name]: list })
  const built = buildParametersFromForm([param], values)
  return !hasLineBreak(values[param.name])
    && built.ok && JSON.stringify(built.parameters?.[param.name]) === JSON.stringify(list)
}

export function getInitialFormValues(
  params: Parameter[],
  initialParameters?: Record<string, unknown> | null,
  options: InitialFormValueOptions = {},
): Record<string, ParameterFormValue> {
  const values: Record<string, ParameterFormValue> = {}
  const { prefillDefaults = true, keepLists = false } = options
  for (const param of params) {
    const hasInitialValue =
      initialParameters !== null
      && initialParameters !== undefined
      && Object.prototype.hasOwnProperty.call(initialParameters, param.name)
    const source = hasInitialValue
      ? initialParameters[param.name]
      : prefillDefaults
        ? param.default
        : undefined
    if (keepLists && Array.isArray(source) && !givesBackList(param, source)) {
      values[param.name] = source.map((entry: unknown) => formatUnknownValue(entry))
      continue
    }
    switch (getParameterControlKind(param)) {
      case 'structured': {
        const structured = source && typeof source === 'object' && !Array.isArray(source)
          ? source as { type?: unknown; parameters?: unknown }
          : null
        const type = typeof structured?.type === 'string' && param.variants?.[structured.type]
          ? structured.type
          : ''
        const parameters = structured?.parameters && typeof structured.parameters === 'object'
          ? structured.parameters as Record<string, unknown>
          : null
        values[param.name] = {
          type,
          values: type ? getInitialFormValues(param.variants?.[type] ?? [], parameters, { keepLists }) : {},
        }
        break
      }
      case 'json': {
        if (source == null) {
          values[param.name] = ''
        } else if (typeof source === 'string') {
          values[param.name] = source
        } else {
          values[param.name] = JSON.stringify(source, null, 2)
        }
        break
      }
      case 'boolean':
        values[param.name] = initialBooleanValue(source)
        break
      case 'multiselect': {
        values[param.name] = Array.isArray(source) ? source.map((entry) => String(entry)) : []
        break
      }
      case 'list': {
        values[param.name] = Array.isArray(source)
          ? source.map((entry: unknown) => formatUnknownValue(entry)).join(', ')
          : source != null
            ? formatUnknownValue(source)
            : ''
        break
      }
      default: {
        values[param.name] = source != null ? formatUnknownValue(source) : ''
        break
      }
    }
  }
  return values
}

export type BuildParametersResult =
  | { ok: true; parameters: Record<string, unknown> | null }
  | { ok: false; error: string }

type CoerceResult = { ok: true; value: unknown } | { ok: false; error: string }

export type JsonObjectParseResult =
  | { ok: true; value: Record<string, unknown> }
  | { ok: false; error: string }

export function parseJsonObjectFormValue(raw: string, parameterName: string): JsonObjectParseResult {
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return { ok: false, error: `${parameterName} must contain valid JSON.` }
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return { ok: false, error: `${parameterName} must be a JSON object.` }
  }
  return { ok: true, value: parsed as Record<string, unknown> }
}

/** Coerces a single string token to the declared scalar type (`int` / `float` / `bool` / anything else passes through as a string). */
function coerceToken(raw: string, typeName: string, paramName: string): CoerceResult {
  if (typeName === 'int') {
    const parsed = Number(raw)
    if (!Number.isFinite(parsed)) {
      return { ok: false, error: `${paramName} must be a number.` }
    }
    if (!Number.isInteger(parsed)) {
      return { ok: false, error: `${paramName} must be an integer.` }
    }
    if (!Number.isSafeInteger(parsed)) {
      return { ok: false, error: `${paramName} must be a safe integer.` }
    }
    return { ok: true, value: parsed }
  }
  if (typeName === 'float') {
    const parsed = Number(raw)
    if (!Number.isFinite(parsed)) {
      return { ok: false, error: `${paramName} must be a number.` }
    }
    return { ok: true, value: parsed }
  }
  if (typeName === 'bool') {
    const normalized = raw.toLowerCase()
    if (normalized === 'true' || normalized === '1' || normalized === 'yes') {
      return { ok: true, value: true }
    }
    if (normalized === 'false' || normalized === '0' || normalized === 'no') {
      return { ok: true, value: false }
    }
    return { ok: false, error: `${paramName} must be true or false.` }
  }
  return { ok: true, value: raw }
}

export function buildParametersFromForm(
  params: Parameter[],
  values: Record<string, ParameterFormValue>,
): BuildParametersResult {
  const parameters: Record<string, unknown> = {}

  for (const param of params) {
    const value = values[param.name]
    const kind = getParameterControlKind(param)

    if (kind === 'structured') {
      if (!value || !isStructuredParameterFormValue(value) || !value.type) {
        if (param.required) {
          return { ok: false, error: `${param.name} is required.` }
        }
        continue
      }
      const nested = param.variants?.[value.type]
      if (!nested) {
        return { ok: false, error: `${param.name}: "${value.type}" is not an allowed type.` }
      }
      const result = buildParametersFromForm(nested, value.values)
      if (!result.ok) {
        return result
      }
      parameters[param.name] = { type: value.type, parameters: result.parameters ?? {} }
      continue
    }

    if (kind === 'json') {
      const raw = typeof value === 'string' ? value.trim() : ''
      if (!raw) {
        if (param.required) {
          return { ok: false, error: `${param.name} is required.` }
        }
        continue
      }
      const parsed = parseJsonObjectFormValue(raw, param.name)
      if (!parsed.ok) {
        return parsed
      }
      parameters[param.name] = parsed.value
      continue
    }

    if (kind === 'boolean') {
      if (value !== 'true' && value !== 'false') {
        if (param.required) {
          return { ok: false, error: `${param.name} is required.` }
        }
        continue
      }
      parameters[param.name] = value === 'true'
      continue
    }

    if (kind === 'multiselect') {
      const selected = Array.isArray(value) ? value : []
      const invalid = selected.find((entry) => !(param.choices ?? []).includes(entry))
      if (invalid != null) {
        return { ok: false, error: `${param.name}: "${invalid}" is not an allowed value.` }
      }
      if (selected.length === 0) {
        if (param.required) {
          return { ok: false, error: `${param.name} is required.` }
        }
        continue
      }
      const coercedList: unknown[] = []
      for (const entry of selected) {
        const coerced = coerceToken(entry, elementTypeName(param), param.name)
        if (!coerced.ok) {
          return coerced
        }
        coercedList.push(coerced.value)
      }
      parameters[param.name] = coercedList
      continue
    }

    const raw = typeof value === 'string' ? value.trim() : ''

    if (kind === 'multiline' || (kind === 'text' && hasLineBreak(value))) {
      // Preserve the original string verbatim (including leading/trailing
      // newlines) once we know it isn't blank — for an HTTP request template,
      // a trailing blank line is the significant CRLF-CRLF boundary that ends
      // the headers section, and trimming it would corrupt the request.
      if (raw.length === 0) {
        if (param.required) {
          return { ok: false, error: `${param.name} is required.` }
        }
        continue
      }
      parameters[param.name] = typeof value === 'string' ? value : raw
      continue
    }

    if (kind === 'list') {
      const entries = Array.isArray(value) ? value : parseListValue(raw)
      if (entries.length === 0 && !Array.isArray(value)) {
        if (param.required) {
          return { ok: false, error: `${param.name} is required.` }
        }
        continue
      }
      const coercedList: unknown[] = []
      for (const entry of entries) {
        const coerced = coerceToken(entry, elementTypeName(param), param.name)
        if (!coerced.ok) {
          return coerced
        }
        coercedList.push(coerced.value)
      }
      parameters[param.name] = coercedList
      continue
    }

    if (raw.length === 0) {
      if (param.required) {
        return { ok: false, error: `${param.name} is required.` }
      }
      continue
    }

    if (kind === 'select') {
      if (!(param.choices ?? []).includes(raw)) {
        return { ok: false, error: `${param.name}: "${raw}" is not an allowed value.` }
      }
      const coerced = coerceToken(raw, elementTypeName(param), param.name)
      if (!coerced.ok) {
        return coerced
      }
      parameters[param.name] = coerced.value
      continue
    }

    if (kind === 'number') {
      const coerced = coerceToken(raw, elementTypeName(param), param.name)
      if (!coerced.ok) {
        return coerced
      }
      parameters[param.name] = coerced.value
      continue
    }

    parameters[param.name] = raw
  }

  return { ok: true, parameters: Object.keys(parameters).length > 0 ? parameters : null }
}

/** Stands for a form value that can't be sent, so settings can still be compared before and after a change. */
export class UnsendableValue {
  constructor(readonly value: ParameterFormValue | undefined, readonly reason: string) {}
}

/** What each parameter sends on its own, each part of a structured one too, so one that can't be sent hides no other. */
export function buildEachParameter(
  params: Parameter[],
  values: Record<string, ParameterFormValue>,
): Record<string, unknown> {
  const parameters: Record<string, unknown> = {}
  for (const param of params) {
    const value = values[param.name]
    const nested = isStructuredParameterFormValue(value) ? param.variants?.[value.type] : undefined
    if (nested && isStructuredParameterFormValue(value)) {
      parameters[param.name] = { type: value.type, parameters: buildEachParameter(nested, value.values) }
      continue
    }
    const built = buildParametersFromForm([param], values)
    if (built.ok) Object.assign(parameters, built.parameters)
    else parameters[param.name] = new UnsendableValue(value, built.error)
  }
  return parameters
}

/** Why the first setting that can't be sent can't be, also inside a structured one; null if all of them can. */
export function unsendableReason(settings: unknown): string | null {
  if (settings instanceof UnsendableValue) return settings.reason
  if (typeof settings !== 'object' || settings === null) return null
  return Object.values(settings).map(unsendableReason).find((reason) => reason !== null) ?? null
}
