import { useId, useState } from 'react'

import { Text } from '@fluentui/react-components'

import { useGenerationTargetSelection } from '@/hooks/useGenerationTargetSelection'
import { usePromptGenerationPreflight } from '@/hooks/usePromptGenerationPreflight'
import { usePromptGenerationSubmit } from '@/hooks/usePromptGenerationSubmit'
import type { PromptGenerationCreateRequest } from '@/types'

import GenerationCommonFields from './GenerationCommonFields'
import GenerationFormFooter from './GenerationFormFooter'
import { hasReviewableStage, preflightProblems } from './generationFormHelpers'
import type { GeneratorFields, PromptGenerationFormProps } from './generatorUi'
import { datasetNameError } from './promptGenerationPresentation'
import { usePromptGenerationStyles } from './PromptGeneration.styles'

interface DatasetGenerationFormProps extends PromptGenerationFormProps {
  readonly fields: GeneratorFields
}

/** Writes one dataset: the generator's own fields, then the output, estimate, and action that the page adds. */
export default function DatasetGenerationForm({
  fields,
  descriptor,
  targets,
  targetsLoading,
  targetsError,
  defaultTarget,
  seed,
  metadataRefreshing = false,
}: DatasetGenerationFormProps) {
  const styles = usePromptGenerationStyles()
  const titleId = useId()
  const [settings, setSettings] = useState(() => fields.draft(seed.request))
  const [datasetName, setDatasetName] = useState(seed.datasetName ?? '')
  const { selection: selectedTargets, choose: setSelectedTargets } = useGenerationTargetSelection(
    descriptor, seed.targets, defaultTarget,
  )
  // The server rejects a pause for generators without a review step, so it's only sent when one exists.
  const [pauseForReview, setPauseForReview] = useState(hasReviewableStage(descriptor) && (seed.pauseForReview ?? false))
  const { submitting, error: submitError, submit } = usePromptGenerationSubmit()

  const nameError = datasetNameError(datasetName)
  const parsed = fields.parse(settings)
  const clientErrors = nameError ? [...parsed.errors, nameError] : parsed.errors
  const request = nameError ? null : parsed.request
  const createRequest: PromptGenerationCreateRequest | null = request && {
    generator: descriptor.name,
    dataset_name: datasetName,
    request,
    targets: selectedTargets,
    pause_for_review: pauseForReview,
  }
  const preflight = usePromptGenerationPreflight(createRequest ? [createRequest] : null)
  const problems = preflightProblems(preflight.results, [datasetName])

  const handleSubmit = (): void => {
    if (!request) return
    void submit({
      generator: descriptor.name,
      submission: { kind: 'single', datasetName, request },
      targets: selectedTargets,
      pauseForReview,
    })
  }

  return (
    <form
      className={styles.form}
      aria-label={`${descriptor.display_name} settings`}
      noValidate
      onSubmit={(event) => { event.preventDefault() }}
      data-testid="dataset-generation-form"
    >
      <section className={styles.section} aria-labelledby={titleId}>
        <Text id={titleId} as="h2" size={400} weight="semibold">{fields.title}</Text>
        <fields.Fields value={settings} disabled={submitting} onChange={setSettings} />
      </section>

      <GenerationCommonFields
        descriptor={descriptor}
        datasetName={{ value: datasetName, onChange: setDatasetName, error: datasetName ? nameError : null }}
        targets={targets}
        targetsLoading={targetsLoading}
        targetsError={targetsError}
        selectedTargets={selectedTargets}
        onTargetsChange={setSelectedTargets}
        pauseForReview={pauseForReview}
        onPauseForReviewChange={setPauseForReview}
        disabled={submitting}
      />

      <GenerationFormFooter
        descriptor={descriptor}
        clientErrors={clientErrors}
        preflight={preflight}
        problems={problems}
        datasetCount={1}
        submitting={submitting}
        submitError={submitError}
        metadataRefreshing={metadataRefreshing}
        onGenerate={handleSubmit}
      />
    </form>
  )
}
