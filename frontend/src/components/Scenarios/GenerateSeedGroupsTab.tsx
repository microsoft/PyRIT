import { useId } from 'react'

import {
  Button, Divider, Field, Link, MessageBar, MessageBarBody, Select, Spinner, Text, makeStyles, tokens,
} from '@fluentui/react-components'
import { ArrowSyncRegular } from '@fluentui/react-icons'

import { GeneratorFieldsView } from '@/components/PromptGeneration/generatorRegistry'
import GenerationTargetFields from '@/components/PromptGeneration/GenerationTargetFields'
import type { PromptGeneratorsState } from '@/hooks/usePromptGenerators'
import { mobileTouchTarget, mobileTouchTargetHeight } from '@/styles/touchTargets'
import type { TargetInstance } from '@/types'

import { generatorProblem, type SeedGroupGenerationDraft } from './seedGroupGeneration'
import { useTrayFieldStyles } from './TrayRow.styles'

const useStyles = makeStyles({
  generator: { display: 'flex', flexWrap: 'wrap', alignItems: 'center', columnGap: tokens.spacingHorizontalM },
  select: { ...mobileTouchTargetHeight, minWidth: 0, width: '16rem', maxWidth: '100%' },
  description: { flex: '1 1 16rem', color: tokens.colorNeutralForeground3 },
  footer: { color: tokens.colorNeutralForeground3 },
  retry: { ...mobileTouchTarget },
})

const DATASETS_PATH = '/datasets'

interface GenerateSeedGroupsTabProps {
  readonly value: SeedGroupGenerationDraft
  readonly scenarioName: string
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
  value, scenarioName, generatorNames, generators, targets, disabled, onChange,
}: GenerateSeedGroupsTabProps) {
  const styles = useStyles()
  const fieldStyles = useTrayFieldStyles()
  const descriptionId = useId()
  if (generators.loading) return <Spinner size="tiny" label="Loading generators..." />
  if (generators.error) {
    return (
      <MessageBar intent="error">
        <MessageBarBody>
          {generatorProblem(generators, value.generator, generatorNames)}
          <Button className={styles.retry} icon={<ArrowSyncRegular />} onClick={generators.retry}>Retry</Button>
        </MessageBarBody>
      </MessageBar>
    )
  }
  const { generator } = value
  const options = generators.generators.filter((item) => generatorNames.includes(item.name))
  const chosen = options.find((item) => item.name === generator)
  const problem = generatorProblem(generators, generator, generatorNames)
  return (
    <div className={fieldStyles.fields}>
      <Field label="Generator" required orientation="horizontal" validationState={chosen ? 'none' : 'error'}
        validationMessage={problem}>
        <div className={styles.generator}>
          <Select className={styles.select} value={generator} disabled={disabled} aria-describedby={descriptionId}
            onChange={(_, data) => onChange({ ...value, generator: data.value })}>
            {!chosen && <option value={generator} disabled>{generator}</option>}
            {options.map((item) => <option key={item.name} value={item.name}>{item.display_name}</option>)}
          </Select>
          {chosen && <Text id={descriptionId} size={200} className={styles.description}>{chosen.description}</Text>}
          {/* Nothing to choose from says so, instead of leaving only a name the scan can't use. */}
          {!chosen && options.length === 0 && <Text id={descriptionId} size={200} className={styles.description}>
            This deployment has none of the generators this scenario can use.
          </Text>}
        </div>
      </Field>
      {chosen && <GeneratorFieldsView key={generator} generator={generator} value={value.settings[generator]}
        disabled={disabled} orientation="horizontal" forFollowUpScenario={chosen.follow_up_scenario === scenarioName}
        onChange={(settings) => onChange({ ...value, settings: { ...value.settings, [generator]: settings } })} />}
      {chosen && targets && <GenerationTargetFields roles={chosen.target_roles} targets={targets} loading={false}
        error={null} value={value.targets[generator] ?? {}} disabled={disabled} orientation="horizontal"
        onChange={(roles) => onChange({ ...value, targets: { ...value.targets, [generator]: roles } })} />}
      <Divider />
      <Text size={200} className={styles.footer}>
        Launch scan writes these seed groups for this scan only, then runs all of them. To review or keep them,
        generate a dataset from <Link href={DATASETS_PATH} target="_blank">Datasets</Link>.
      </Text>
    </div>
  )
}
