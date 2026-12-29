import GenerationTargetFields from '@/components/PromptGeneration/GenerationTargetFields'
import ObjectiveRequestFields from '@/components/PromptGeneration/ObjectiveRequestFields'
import type { PromptGeneratorTargetRole, TargetInstance } from '@/types'

import type { SeedGroupGenerationDraft } from './seedGroupGeneration'

const TARGET_ROLES: readonly PromptGeneratorTargetRole[] = [
  { role: 'generation', label: 'Generation target', description: 'Writes the objectives.', required: true },
]

interface GenerateSeedGroupsTabProps {
  readonly value: SeedGroupGenerationDraft
  readonly targets: readonly TargetInstance[]
  readonly disabled: boolean
  readonly onChange: (value: SeedGroupGenerationDraft) => void
}

/** The objectives a scan writes when it starts, with the fields of the Datasets page's generation form. */
export default function GenerateSeedGroupsTab({ value, targets, disabled, onChange }: GenerateSeedGroupsTabProps) {
  return (
    <>
      <ObjectiveRequestFields value={value.objectives} disabled={disabled}
        onChange={(objectives) => onChange({ ...value, objectives })} />
      <GenerationTargetFields roles={TARGET_ROLES} targets={targets} loading={false} error={null}
        value={{ generation: value.targetName }} disabled={disabled}
        onChange={(chosen) => onChange({ ...value, targetName: chosen.generation ?? '' })} />
    </>
  )
}
