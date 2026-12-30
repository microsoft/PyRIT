import { useId, useState } from 'react'

import { Text } from '@fluentui/react-components'

import GenerationFormFrame from './GenerationFormFrame'
import type { GeneratorFields, PromptGenerationFormProps } from './generatorUi'
import { datasetNameError } from './promptGenerationPresentation'
import { usePromptGenerationStyles } from './PromptGeneration.styles'

interface DatasetGenerationFormProps extends PromptGenerationFormProps {
  readonly fields: GeneratorFields
}

/** Writes one dataset from the generator's own fields. */
export default function DatasetGenerationForm({ fields, ...page }: DatasetGenerationFormProps) {
  const styles = usePromptGenerationStyles()
  const titleId = useId()
  const [settings, setSettings] = useState(() => fields.draft(page.seed.request))
  const [datasetName, setDatasetName] = useState(page.seed.datasetName ?? '')
  const nameError = datasetNameError(datasetName)
  const { request, errors } = fields.parse(settings)

  return (
    <GenerationFormFrame
      {...page}
      submission={request && !nameError ? { kind: 'single', datasetName, request } : null}
      clientErrors={nameError ? [...errors, nameError] : errors}
      datasetName={{ value: datasetName, onChange: setDatasetName }}
      testId="dataset-generation-form"
    >
      {(submitting) => (
        <section className={styles.section} aria-labelledby={titleId}>
          <Text id={titleId} as="h2" size={400} weight="semibold">{fields.title}</Text>
          <fields.Fields value={settings} disabled={submitting} onChange={setSettings} />
        </section>
      )}
    </GenerationFormFrame>
  )
}
