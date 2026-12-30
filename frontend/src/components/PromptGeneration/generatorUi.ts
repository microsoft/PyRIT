import type { ComponentType } from 'react'

import type { PromptGenerationDetail, PromptGeneratorDescriptor, TargetInstance } from '@/types'

/** Initial values for a generator form, from a template, an earlier generation, or a stored dataset. */
export interface PromptGenerationFormSeed {
  readonly request?: Record<string, unknown>
  readonly datasetName?: string
  readonly targets?: Record<string, string>
  readonly pauseForReview?: boolean
  /** A generator-defined template name, such as an ASSERT library behavior. */
  readonly template?: string
  /** A generator-defined template for several datasets, such as an ASSERT suite. */
  readonly suite?: string
}

export interface PromptGenerationFormProps {
  readonly descriptor: PromptGeneratorDescriptor
  readonly targets: TargetInstance[]
  readonly targetsLoading: boolean
  readonly targetsError: string | null
  /** The default adversarial target, pre-selected for every target role of a new generation. */
  readonly defaultTarget: TargetInstance | null
  readonly seed: PromptGenerationFormSeed
  /** True while generator metadata reloads; the form keeps its input but can't submit. */
  readonly metadataRefreshing?: boolean
}

export interface GeneratorFieldsProps<Draft> {
  readonly value: Draft
  readonly disabled: boolean
  /** How each field puts its label, as Fluent means it. A scenario's tray puts labels to the left. */
  readonly orientation?: 'horizontal' | 'vertical'
  readonly onChange: (value: Draft) => void
}

/** One line of a preview: what a setting is, and what it says. */
export type PreviewLine = readonly [label: string, value: string]

/** A generator's own settings, written once for every page that shows them. */
export interface GeneratorFields<Draft = unknown> {
  /** The heading over the fields on the Datasets page. */
  readonly title: string
  /**
   * The fields as a saved request fills them, or as a new form starts. A new form can start differently for a
   * scenario other than the generator's `follow_up_scenario`.
   */
  readonly draft: (saved?: Record<string, unknown>, forFollowUpScenario?: boolean) => Draft
  /** The request the fields make, or null with every reason they don't make one. */
  readonly parse: (draft: Draft) => { request: Record<string, unknown> | null, errors: string[] }
  /** The settings as labels and values, for a run preview. */
  readonly preview: (draft: Draft) => PreviewLine[]
  readonly Fields: ComponentType<GeneratorFieldsProps<Draft>>
}

/** Pages keep a draft without knowing what is in it, and pass it back only to the generator that made it. */
export function generatorFields<Draft>(fields: GeneratorFields<Draft>): GeneratorFields {
  return fields as unknown as GeneratorFields
}

export interface PromptGenerationReviewProps {
  readonly generation: PromptGenerationDetail
  readonly descriptor: PromptGeneratorDescriptor | undefined
  /** Reports a generation returned by an action, such as continuing after review. */
  readonly onGenerationChange: (generation: PromptGenerationDetail) => void
  /** Reloads the generation, such as when an action finds it is no longer awaiting review. */
  readonly onReload: () => void
}

export interface PromptGenerationSummaryProps {
  readonly summary: Record<string, unknown>
}
