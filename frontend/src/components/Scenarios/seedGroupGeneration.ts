import { generatorViews } from '@/components/PromptGeneration/generators'
import type { PreviewLine } from '@/components/PromptGeneration/generatorUi'
import type { PromptGeneratorDescriptor, ScenarioSeedGroups, SeedGroupGenerationRequest } from '@/types'

/** What the Generate tab holds. Each generator keeps what was typed for it, so changing the generator loses nothing. */
export interface SeedGroupGenerationDraft {
  readonly generator: string
  /** The typed settings by generator name. A generator without an entry starts with its defaults. */
  readonly settings: Readonly<Record<string, unknown>>
  /** The chosen targets by generator name, then role. A launch fills in its default target for a missing entry. */
  readonly targets: Readonly<Record<string, Readonly<Record<string, string>>>>
}

/**
 * What keeps a draft's generator from writing this scan's seed groups, or null.
 *
 * The Generate tab and the launch say the same thing, and a generator this deployment has is told
 * apart from one the scenario can't use.
 */
export function generatorProblem(
  generators: { loading: boolean, error: string | null, generators: readonly { name: string }[] },
  name: string,
  usableNames: readonly string[],
): string | null {
  if (generators.loading) return 'Loading generators...'
  if (generators.error) return `Generators could not be loaded: ${generators.error}`
  if (!generators.generators.some((item) => item.name === name)) return `No generator is named "${name}".`
  return usableNames.includes(name) ? null : `This scenario can't use the "${name}" generator.`
}

export function savedGeneration(saved: ScenarioSeedGroups | null | undefined): SeedGroupGenerationRequest | null {
  return saved && 'generator' in saved ? saved : null
}

export interface ParsedGeneration {
  readonly generation: SeedGroupGenerationRequest | null
  /** Every reason there is no request. */
  readonly errors: readonly string[]
}

/** The draft of a saved generation, or a new one for the first of the generators a scenario can use. */
export function generationDraft(
  saved: SeedGroupGenerationRequest | null, generators: readonly string[],
): SeedGroupGenerationDraft {
  if (!saved) return { generator: generators[0] ?? '', settings: {}, targets: {} }
  const { generator, request, targets } = saved
  const fields = generatorViews(generator)?.fields
  return {
    generator,
    settings: fields ? { [generator]: fields.draft(request) } : {},
    targets: targets && Object.keys(targets).length > 0 ? { [generator]: targets } : {},
  }
}

/** The request a draft makes, or null with every reason it doesn't make one. A preset leaves targets to the launch. */
export function parseGenerationDraft({ generator, settings, targets }: SeedGroupGenerationDraft): ParsedGeneration {
  const fields = generatorViews(generator)?.fields
  if (!fields) return { generation: null, errors: [`This GUI doesn't support the "${generator}" generator.`] }
  const { request, errors } = fields.parse(settings[generator] ?? fields.draft())
  const chosen = targets[generator] ?? {}
  return {
    generation: request && { generator, request, ...(Object.keys(chosen).length > 0 ? { targets: chosen } : {}) },
    errors,
  }
}

/** The request a launch sends, which names a target for each role that the generator requires. */
export function parseLaunchGeneration(
  draft: SeedGroupGenerationDraft, { target_roles: roles }: PromptGeneratorDescriptor,
): ParsedGeneration {
  const { generation, errors } = parseGenerationDraft(draft)
  const missing = roles.filter((role) => role.required && !draft.targets[draft.generator]?.[role.role])
    .map((role) => `Select a ${role.label.toLowerCase()}.`)
  return { generation: missing.length > 0 ? null : generation, errors: [...errors, ...missing] }
}

/** What a draft writes, as the labels and values that a run preview shows. */
export function generationPreview(
  { generator, settings, targets }: SeedGroupGenerationDraft, descriptor: PromptGeneratorDescriptor,
): PreviewLine[] {
  const fields = generatorViews(generator)?.fields
  return [
    ['Generator', descriptor.display_name],
    ...(fields?.preview(settings[generator] ?? fields.draft()) ?? []),
    ...descriptor.target_roles.map((role) => (
      [role.label, targets[generator]?.[role.role] ?? 'Use the generator default'] as const
    )),
  ]
}
