import { useId } from 'react'

import { Button, Field, makeStyles, MessageBar, MessageBarBody, Select, Spinner, Text, tokens } from '@fluentui/react-components'
import { ArrowSyncRegular } from '@fluentui/react-icons'

import { GeneratorFieldsView } from '@/components/PromptGeneration/generatorRegistry'
import GenerationTargetFields from '@/components/PromptGeneration/GenerationTargetFields'
import type { PromptGeneratorsState } from '@/hooks/usePromptGenerators'
import { mobileTouchTarget, mobileTouchTargetHeight } from '@/styles/touchTargets'
import type { TargetInstance } from '@/types'

import type { SeedGroupGenerationDraft } from './seedGroupGeneration'

const useStyles = makeStyles({
  generator: { display: 'flex', flexWrap: 'wrap', alignItems: 'flex-end', columnGap: tokens.spacingHorizontalM },
  field: { width: '20rem', maxWidth: '100%' },
  select: { ...mobileTouchTargetHeight, minWidth: 0 },
  // Centered on the dropdown while they share a row.
  description: { flex: '1 1 16rem', paddingBlock: tokens.spacingVerticalSNudge, color: tokens.colorNeutralForeground3 },
  retry: { ...mobileTouchTarget },
})

interface GenerateSeedGroupsTabProps {
  readonly value: SeedGroupGenerationDraft
  /** The names of the generators that the scenario can use. */
  readonly generatorNames: readonly string[]
  readonly generators: PromptGeneratorsState
  /** The targets to choose from. A preset has none, since it leaves them to the launch. */
  readonly targets?: readonly TargetInstance[]
  readonly disabled: boolean
  readonly onChange: (value: SeedGroupGenerationDraft) => void
}

/** The generator that writes a scan's seed groups when it starts, with the fields it has on the Datasets page. */
export default function GenerateSeedGroupsTab({
  value, generatorNames, generators, targets, disabled, onChange,
}: GenerateSeedGroupsTabProps) {
  const styles = useStyles()
  const descriptionId = useId()
  if (generators.loading) return <Spinner size="tiny" label="Loading generators..." />
  if (generators.error) {
    return (
      <MessageBar intent="error">
        <MessageBarBody>
          Generators could not be loaded: {generators.error}
          <Button className={styles.retry} icon={<ArrowSyncRegular />} onClick={generators.retry}>Retry</Button>
        </MessageBarBody>
      </MessageBar>
    )
  }
  const { generator } = value
  const options = generators.generators.filter((item) => generatorNames.includes(item.name))
  const chosen = options.find((item) => item.name === generator)
  return (
    <>
      <div className={styles.generator}>
        <Field className={styles.field} label="Generator" required validationState={chosen ? 'none' : 'error'}
          validationMessage={chosen ? null : `No generator is named "${generator}".`}>
          <Select className={styles.select} value={generator} disabled={disabled} aria-describedby={descriptionId}
            onChange={(_, data) => onChange({ ...value, generator: data.value })}>
            {!chosen && <option value={generator} disabled>{generator}</option>}
            {options.map((item) => <option key={item.name} value={item.name}>{item.display_name}</option>)}
          </Select>
        </Field>
        {chosen && <Text id={descriptionId} size={200} className={styles.description}>{chosen.description}</Text>}
      </div>
      {chosen && <GeneratorFieldsView key={generator} generator={generator} value={value.settings[generator]} disabled={disabled}
        onChange={(settings) => onChange({ ...value, settings: { ...value.settings, [generator]: settings } })} />}
      {chosen && targets && <GenerationTargetFields roles={chosen.target_roles} targets={targets} loading={false}
        error={null} value={value.targets[generator] ?? {}} disabled={disabled}
        onChange={(roles) => onChange({ ...value, targets: { ...value.targets, [generator]: roles } })} />}
    </>
  )
}
