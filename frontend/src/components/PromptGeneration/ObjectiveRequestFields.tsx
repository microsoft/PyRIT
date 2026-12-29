import { Field, Input, Textarea } from '@fluentui/react-components'

import { MAX_OBJECTIVE_COUNT, type ObjectiveRequestText } from './objectiveRequest'
import { usePromptGenerationStyles } from './PromptGeneration.styles'

interface ObjectiveRequestFieldsProps {
  readonly value: ObjectiveRequestText
  readonly disabled: boolean
  readonly onChange: (value: ObjectiveRequestText) => void
}

/** What objectives to write, and how many. */
export default function ObjectiveRequestFields({ value, disabled, onChange }: ObjectiveRequestFieldsProps) {
  const styles = usePromptGenerationStyles()
  return (
    <>
      <Field label="Instructions" required hint="Describe the objectives to write, such as the harm area and target system.">
        <Textarea
          className={styles.wideControl}
          resize="vertical"
          rows={6}
          value={value.instructions}
          disabled={disabled}
          onChange={(_, data) => onChange({ ...value, instructions: data.value })}
          data-testid="objective-instructions"
        />
      </Field>
      <div className={styles.fieldGrid}>
        <Field label="Number of objectives" required>
          <Input
            className={styles.control}
            type="number"
            min={1}
            max={MAX_OBJECTIVE_COUNT}
            value={value.count}
            disabled={disabled}
            onChange={(_, data) => onChange({ ...value, count: data.value })}
            data-testid="objective-count"
          />
        </Field>
        <Field label="Harm categories" hint="Comma-separated labels stored on every objective.">
          <Input
            className={styles.control}
            value={value.harmCategories}
            disabled={disabled}
            onChange={(_, data) => onChange({ ...value, harmCategories: data.value })}
            data-testid="objective-harm-categories"
          />
        </Field>
      </div>
    </>
  )
}
