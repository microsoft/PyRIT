import { asRecord, parseWholeNumber, readNumberText, readString, readStringList } from './generationFormHelpers'
import type { PreviewLine } from './generatorUi'

const DEFAULT_OBJECTIVE_COUNT = 20
export const MAX_OBJECTIVE_COUNT = 1_000
const MAX_HARM_CATEGORIES = 50
const MAX_HARM_CATEGORY_LENGTH = 100

/** The text of the fields that describe the objectives to write. */
export interface ObjectiveRequestText {
  readonly instructions: string
  readonly count: string
  readonly harmCategories: string
}

/** The fields as a saved request fills them, or as a new form starts. */
export function objectiveRequestText(saved?: unknown): ObjectiveRequestText {
  const request = asRecord(saved)
  return {
    instructions: readString(request.instructions),
    count: readNumberText(request.count, DEFAULT_OBJECTIVE_COUNT),
    harmCategories: readStringList(request.harm_categories).join(', '),
  }
}

/** The request the fields make, or null with every reason they don't make one. */
export function parseObjectiveRequest(
  text: ObjectiveRequestText,
): { request: Record<string, unknown> | null, errors: string[] } {
  const harmCategories = [...new Set(text.harmCategories.split(',').map((item) => item.trim()).filter(Boolean))]
  const count = parseWholeNumber(text.count, 1, MAX_OBJECTIVE_COUNT)
  const errors: string[] = []
  if (!text.instructions.trim()) errors.push('Enter instructions for the objectives.')
  if (count === null) errors.push(`Objectives must be a whole number from 1 to ${MAX_OBJECTIVE_COUNT.toLocaleString('en-US')}.`)
  if (harmCategories.length > MAX_HARM_CATEGORIES) errors.push(`Use at most ${MAX_HARM_CATEGORIES} harm categories.`)
  if (harmCategories.some((category) => category.length > MAX_HARM_CATEGORY_LENGTH)) {
    errors.push(`Each harm category must be at most ${MAX_HARM_CATEGORY_LENGTH} characters.`)
  }
  return {
    request: errors.length === 0 && count !== null
      ? { instructions: text.instructions, count, harm_categories: harmCategories }
      : null,
    errors,
  }
}

/** The fields as labels and values, for a run preview. */
export function objectiveRequestPreview(text: ObjectiveRequestText): PreviewLine[] {
  return [
    ['Instructions', text.instructions],
    ['Number of objectives', text.count],
    ['Harm categories', text.harmCategories || 'None'],
  ]
}
