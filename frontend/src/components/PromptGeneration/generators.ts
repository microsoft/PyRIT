import type { ComponentType } from 'react'

import AssertGenerationForm from './AssertGenerationForm'
import AssertGenerationSummary from './AssertGenerationSummary'
import AssertRequestFields from './AssertRequestFields'
import { assertRequestDraft, assertRequestPreview, parseAssertRequest } from './assertRequestDraft'
import AssertReviewEditor from './AssertReviewEditor'
import {
  type GeneratorFields, generatorFields, type PromptGenerationFormProps, type PromptGenerationReviewProps,
  type PromptGenerationSummaryProps,
} from './generatorUi'
import { objectiveRequestPreview, objectiveRequestText, parseObjectiveRequest } from './objectiveRequest'
import ObjectiveRequestFields from './ObjectiveRequestFields'

interface GeneratorViews {
  /** The generator's own settings, which the Datasets page and a scan's Generate tab both show. */
  readonly fields?: GeneratorFields
  /** The Datasets page's whole form, for a generator that needs more there than its own settings. */
  readonly Form?: ComponentType<PromptGenerationFormProps>
  /** The review step, for a generator that can pause for one. */
  readonly Review?: ComponentType<PromptGenerationReviewProps>
  /** What a completed generation adds to the counts that its progress already shows. */
  readonly Summary?: ComponentType<PromptGenerationSummaryProps>
}

/** The generators this GUI has views for, by name. A new generator's views go here, and nowhere else. */
const GENERATORS: ReadonlyMap<string, GeneratorViews> = new Map<string, GeneratorViews>([
  ['assert', {
    fields: generatorFields({
      title: 'Policy',
      draft: assertRequestDraft,
      parse: parseAssertRequest,
      preview: assertRequestPreview,
      Fields: AssertRequestFields,
    }),
    Form: AssertGenerationForm,
    Review: AssertReviewEditor,
    Summary: AssertGenerationSummary,
  }],
  ['target_objective', {
    fields: generatorFields({
      title: 'Objectives',
      draft: objectiveRequestText,
      parse: parseObjectiveRequest,
      preview: objectiveRequestPreview,
      Fields: ObjectiveRequestFields,
    }),
  }],
])

export function generatorViews(generator: string): GeneratorViews | undefined {
  return GENERATORS.get(generator)
}
