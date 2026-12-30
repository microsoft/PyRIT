import { Field, Input, Textarea, mergeClasses } from '@fluentui/react-components'

import type { GeneratorFieldsProps } from './generatorUi'
import { MAX_OBJECTIVE_COUNT, type ObjectiveRequestText } from './objectiveRequest'
import { usePromptGenerationStyles } from './PromptGeneration.styles'

/** What objectives to write, and how many. */
export default function ObjectiveRequestFields(
  { value, disabled, orientation = 'vertical', onChange }: GeneratorFieldsProps<ObjectiveRequestText>,
) {
  const styles = usePromptGenerationStyles()
  // Labels to the left mean the fields sit in a scenario's tray, where they stay small.
  const inTray = orientation === 'horizontal'
  return (
    <>
      <Field label="Instructions" required orientation={orientation}
        hint="Describe the objectives to write, such as the harm area and target system.">
        <Textarea
          className={styles.wideControl}
          resize="vertical"
          rows={inTray ? 3 : 6}
          value={value.instructions}
          disabled={disabled}
          onChange={(_, data) => onChange({ ...value, instructions: data.value })}
          data-testid="objective-instructions"
        />
      </Field>
      <div className={mergeClasses(styles.fieldGrid, inTray && styles.trayFieldRow)}>
        <Field label="Number of objectives" required orientation={orientation}>
          <Input
            className={mergeClasses(styles.control, inTray && styles.countControl)}
            type="number"
            min={1}
            max={MAX_OBJECTIVE_COUNT}
            value={value.count}
            disabled={disabled}
            onChange={(_, data) => onChange({ ...value, count: data.value })}
            data-testid="objective-count"
          />
        </Field>
        {/* In a tray the count box is narrow, so the next name sits beside its own box instead of a wide column. */}
        <Field label="Harm categories" orientation={orientation} className={inTray ? styles.labelBesideBox : undefined}
          hint="Comma-separated labels stored on every objective.">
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
