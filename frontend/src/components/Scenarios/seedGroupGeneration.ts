import {
  objectiveRequestText, parseObjectiveRequest, type ObjectiveRequestText,
} from '@/components/PromptGeneration/objectiveRequest'
import type { ScenarioSeedGroups, SeedGroupGenerationRequest } from '@/types'

/** What the Generate tab holds: the objectives to write when a scan starts, and the target that writes them. */
export interface SeedGroupGenerationDraft {
  objectives: ObjectiveRequestText
  /** Empty in a preset, which leaves the target to the launch. */
  targetName: string
}

export function savedGeneration(saved: ScenarioSeedGroups | null | undefined): SeedGroupGenerationRequest | null {
  return saved && 'generator' in saved ? saved : null
}

export function generationDraft(saved: SeedGroupGenerationRequest | null, defaultTargetName = ''): SeedGroupGenerationDraft {
  return {
    objectives: objectiveRequestText(saved?.request),
    targetName: saved?.targets?.generation ?? defaultTargetName,
  }
}

/** The request a draft makes, or null with every reason it doesn't make one. */
export function parseGenerationDraft(
  { objectives, targetName }: SeedGroupGenerationDraft,
): { generation: SeedGroupGenerationRequest | null, errors: string[] } {
  const { request, errors } = parseObjectiveRequest(objectives)
  return {
    generation: request && {
      generator: 'target_objective',
      request,
      ...(targetName ? { targets: { generation: targetName } } : {}),
    },
    errors,
  }
}
