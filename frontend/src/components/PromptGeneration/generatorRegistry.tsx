import type { ReactElement } from 'react'

import { MessageBar, MessageBarBody } from '@fluentui/react-components'

import DatasetGenerationForm from './DatasetGenerationForm'
import { generatorViews } from './generators'
import type { PromptGenerationFormProps, PromptGenerationReviewProps, PromptGenerationSummaryProps } from './generatorUi'

function UnsupportedGenerator({ generator }: { readonly generator: string }) {
  return (
    <MessageBar intent="warning" data-testid="unsupported-generator">
      <MessageBarBody>
        This GUI doesn&apos;t support the &quot;{generator}&quot; generator. The frontend and backend may be out of
        date with each other.
      </MessageBarBody>
    </MessageBar>
  )
}

/** The Datasets page's form: the generator's own whole form, or its shared fields in the page's frame. */
export function GeneratorFormView(props: PromptGenerationFormProps): ReactElement {
  const { Form, fields } = generatorViews(props.descriptor.name) ?? {}
  if (Form) return <Form {...props} />
  if (fields) return <DatasetGenerationForm {...props} fields={fields} />
  return <UnsupportedGenerator generator={props.descriptor.name} />
}

interface GeneratorFieldsViewProps {
  readonly generator: string
  /** What was typed so far, or undefined for the generator's defaults. */
  readonly value: unknown
  readonly disabled: boolean
  /** How each field puts its label; a scenario's tray puts them to the left. */
  readonly orientation?: 'horizontal' | 'vertical'
  /** Whether the seed groups are for the generator's `follow_up_scenario`, which decides how a new form starts. */
  readonly forFollowUpScenario?: boolean
  readonly onChange: (value: unknown) => void
}

/** A generator's own settings, without the page around them. */
export function GeneratorFieldsView({
  generator, value, disabled, orientation = 'vertical', forFollowUpScenario = true, onChange,
}: GeneratorFieldsViewProps): ReactElement {
  const fields = generatorViews(generator)?.fields
  if (!fields) return <UnsupportedGenerator generator={generator} />
  return <fields.Fields value={value ?? fields.draft(undefined, forFollowUpScenario)} disabled={disabled}
    orientation={orientation} onChange={onChange} />
}

/** The review step, or nothing for a generator that never pauses for one. */
export function GeneratorReviewView(props: PromptGenerationReviewProps): ReactElement | null {
  const views = generatorViews(props.generation.generator)
  if (!views) return <UnsupportedGenerator generator={props.generation.generator} />
  return views.Review ? <views.Review {...props} /> : null
}

interface GeneratorSummaryViewProps extends PromptGenerationSummaryProps {
  readonly generator: string
}

/** A completed generation's summary, or nothing for a generator whose progress already counts everything. */
export function GeneratorSummaryView({ generator, summary }: GeneratorSummaryViewProps): ReactElement | null {
  const views = generatorViews(generator)
  if (!views) return <UnsupportedGenerator generator={generator} />
  return views.Summary ? <views.Summary summary={summary} /> : null
}
