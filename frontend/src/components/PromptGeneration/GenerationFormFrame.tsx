import { type ReactNode, useState } from 'react'

import { Checkbox, Field, Input, Text } from '@fluentui/react-components'

import { useGenerationTargetSelection } from '@/hooks/useGenerationTargetSelection'
import { usePromptGenerationPreflight } from '@/hooks/usePromptGenerationPreflight'
import { type PromptGenerationSubmission, usePromptGenerationSubmit } from '@/hooks/usePromptGenerationSubmit'

import GenerationFormFooter from './GenerationFormFooter'
import GenerationTargetFields from './GenerationTargetFields'
import { hasReviewableStage, preflightProblems } from './generationFormHelpers'
import type { PromptGenerationFormProps } from './generatorUi'
import { datasetNameError } from './promptGenerationPresentation'
import { usePromptGenerationStyles } from './PromptGeneration.styles'

interface GenerationFormFrameProps extends PromptGenerationFormProps {
  /** What to generate, or null while `clientErrors` says what is missing. */
  readonly submission: PromptGenerationSubmission | null
  readonly clientErrors: readonly string[]
  /** Omit when the generator names its datasets itself, such as per behavior in a suite. */
  readonly datasetName?: { readonly value: string, readonly onChange: (value: string) => void }
  /** How many datasets the form is for, which it can say before they are all valid. */
  readonly datasetCount?: number
  readonly testId: string
  /** The generator's own content, whose fields are disabled while the form submits. */
  readonly children: (submitting: boolean) => ReactNode
}

/** The Datasets page's form around any generator's content: the output, targets, estimate, and generate action. */
export default function GenerationFormFrame({
  descriptor, targets, targetsLoading, targetsError, defaultTarget, seed, metadataRefreshing = false,
  submission, clientErrors, datasetName, datasetCount = 1, testId, children,
}: GenerationFormFrameProps) {
  const styles = usePromptGenerationStyles()
  const { selection: selectedTargets, choose: setSelectedTargets } = useGenerationTargetSelection(
    descriptor, seed.targets, defaultTarget,
  )
  // The server rejects a pause for generators without a review step, so it's only sent when one exists.
  const reviewable = hasReviewableStage(descriptor)
  const [pauseForReview, setPauseForReview] = useState(reviewable && (seed.pauseForReview ?? false))
  const { submitting, error: submitError, submit } = usePromptGenerationSubmit()

  const datasets = submission === null ? []
    : submission.kind === 'batch' ? submission.items
      : [{ dataset_name: submission.datasetName, request: submission.request }]
  const preflight = usePromptGenerationPreflight(submission && datasets.map((dataset) => ({
    ...dataset, generator: descriptor.name, targets: selectedTargets, pause_for_review: pauseForReview,
  })))
  const nameError = datasetName?.value ? datasetNameError(datasetName.value) : null

  const handleGenerate = (): void => {
    if (submission) void submit({ generator: descriptor.name, submission, targets: selectedTargets, pauseForReview })
  }

  return (
    <form
      className={styles.form}
      aria-label={`${descriptor.display_name} settings`}
      noValidate
      onSubmit={(event) => { event.preventDefault() }}
      data-testid={testId}
    >
      {children(submitting)}

      <section className={styles.section} aria-labelledby="generation-output-title">
        <Text id="generation-output-title" as="h2" size={400} weight="semibold">Output and targets</Text>
        {datasetName && (
          <Field
            label="Dataset name"
            required
            hint="The name of the new stored dataset. It must not exist yet."
            validationMessage={nameError}
            validationState={nameError ? 'error' : 'none'}
          >
            <Input
              className={styles.control}
              value={datasetName.value}
              disabled={submitting}
              onChange={(_, data) => datasetName.onChange(data.value)}
              data-testid="generation-dataset-name"
            />
          </Field>
        )}
        <GenerationTargetFields
          roles={descriptor.target_roles}
          targets={targets}
          loading={targetsLoading}
          error={targetsError}
          value={selectedTargets}
          onChange={setSelectedTargets}
          disabled={submitting}
        />
        {reviewable && (
          <Checkbox
            checked={pauseForReview}
            disabled={submitting}
            onChange={(_, data) => setPauseForReview(data.checked === true)}
            label={`Pause for review after: ${
              descriptor.stages.filter((stage) => stage.reviewable).map((stage) => stage.label).join(', ')}`}
            data-testid="generation-pause-for-review"
          />
        )}
      </section>

      <GenerationFormFooter
        descriptor={descriptor}
        clientErrors={clientErrors}
        preflight={preflight}
        problems={preflightProblems(preflight.results, datasets.map((dataset) => dataset.dataset_name))}
        datasetCount={datasetCount}
        submitting={submitting}
        submitError={submitError}
        metadataRefreshing={metadataRefreshing}
        onGenerate={handleGenerate}
      />
    </form>
  )
}
