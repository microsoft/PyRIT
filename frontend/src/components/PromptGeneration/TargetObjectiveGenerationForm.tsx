import { useState } from 'react'

import { Text } from '@fluentui/react-components'

import { useGenerationTargetSelection } from '@/hooks/useGenerationTargetSelection'
import { usePromptGenerationPreflight } from '@/hooks/usePromptGenerationPreflight'
import { usePromptGenerationSubmit } from '@/hooks/usePromptGenerationSubmit'
import type { PromptGenerationCreateRequest } from '@/types'

import GenerationCommonFields from './GenerationCommonFields'
import GenerationFormFooter from './GenerationFormFooter'
import { hasReviewableStage, preflightProblems } from './generationFormHelpers'
import type { PromptGenerationFormProps } from './generatorUi'
import { objectiveRequestText, parseObjectiveRequest } from './objectiveRequest'
import ObjectiveRequestFields from './ObjectiveRequestFields'
import { datasetNameError } from './promptGenerationPresentation'
import { usePromptGenerationStyles } from './PromptGeneration.styles'

/** Writes a list of distinct objectives from instructions. */
export default function TargetObjectiveGenerationForm({
  descriptor,
  targets,
  targetsLoading,
  targetsError,
  defaultTarget,
  seed,
  metadataRefreshing = false,
}: PromptGenerationFormProps) {
  const styles = usePromptGenerationStyles()
  const [objectives, setObjectives] = useState(() => objectiveRequestText(seed.request))
  const [datasetName, setDatasetName] = useState(seed.datasetName ?? '')
  const { selection: selectedTargets, choose: setSelectedTargets } = useGenerationTargetSelection(
    descriptor, seed.targets, defaultTarget,
  )
  // The server rejects a pause for generators without a review step, so it's only sent when one exists.
  const [pauseForReview, setPauseForReview] = useState(hasReviewableStage(descriptor) && (seed.pauseForReview ?? false))
  const { submitting, error: submitError, submit } = usePromptGenerationSubmit()

  const nameError = datasetNameError(datasetName)
  const { request: objectiveRequest, errors: clientErrors } = parseObjectiveRequest(objectives)
  if (nameError) clientErrors.push(nameError)
  const request = nameError ? null : objectiveRequest
  const createRequest: PromptGenerationCreateRequest | null = request && {
    generator: descriptor.name,
    dataset_name: datasetName,
    request: { ...request },
    targets: selectedTargets,
    pause_for_review: pauseForReview,
  }
  const preflight = usePromptGenerationPreflight(createRequest ? [createRequest] : null)
  const problems = preflightProblems(preflight.results, [datasetName])

  const handleSubmit = (): void => {
    if (!request) return
    void submit({
      generator: descriptor.name,
      submission: { kind: 'single', datasetName, request: { ...request } },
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
      data-testid="target-objective-generation-form"
    >
      <section className={styles.section} aria-labelledby="objective-request-title">
        <Text id="objective-request-title" as="h2" size={400} weight="semibold">Objectives</Text>
        <ObjectiveRequestFields value={objectives} disabled={submitting} onChange={setObjectives} />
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
