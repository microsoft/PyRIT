import type { ChatMessageRole, PromptDataType, SeedRecord, SeedType } from '@/types'

/** One labeled group of a row's attached prompts, such as "Turn 2 · Assistant". */
export interface AttachedGroup {
  readonly key: string
  readonly label: string
  readonly members: readonly SeedRecord[]
}

/** What `rowSections` needs of a seed, so stored members and the editor's drafts group alike. */
export interface SectionSeed {
  readonly seed_type: SeedType
  readonly data_type: PromptDataType
  readonly sequence: number | null
  readonly role: ChatMessageRole | null
}

/** A row's objectives, its simulated conversation, one turn, or its prompts without a sequence. */
export interface RowSection<T extends SectionSeed> {
  readonly key: string
  readonly kind: 'objective' | 'simulated' | 'turn' | 'prompt'
  /** 1-based place among the row's prompt turns; null for other kinds. */
  readonly turn: number | null
  readonly members: readonly T[]
}

export function roleLabel(role: ChatMessageRole): string {
  const words = role.replace(/_/g, ' ')
  return `${words.charAt(0).toUpperCase()}${words.slice(1)}`
}

export function attachedLabel(count: number): string {
  return count === 1 ? '1 attached prompt' : `${count.toLocaleString('en-US')} attached prompts`
}

/** The stored seed a row previews: its objective, or else its first prompt. */
export function rowMainMember(members: readonly SeedRecord[], previewSeedId: string | null): SeedRecord | null {
  if (previewSeedId == null) return null
  return members.find((member) => member.id === previewSeedId) ?? null
}

/**
 * Split a row's seeds into objectives, then any simulated conversation, then each turn numbered by
 * its place among the row's prompt sequences, then prompts without a sequence. Media go above a
 * turn's text, as in the row itself; stored order within a turn follows random IDs.
 */
export function rowSections<T extends SectionSeed>(members: readonly T[]): RowSection<T>[] {
  const prompts = members.filter((member) => member.seed_type === 'prompt')
  const turns = [...new Set(
    prompts.filter((member) => member.sequence != null).map((member) => member.sequence as number),
  )].sort((left, right) => left - right)
  const sections: RowSection<T>[] = [
    { key: 'objective', kind: 'objective', turn: null, members: members.filter((member) => member.seed_type === 'objective') },
    { key: 'simulated', kind: 'simulated', turn: null, members: members.filter((member) => member.seed_type === 'simulated_conversation') },
    ...turns.map((sequence, index): RowSection<T> => ({
      key: `turn:${sequence}`,
      kind: 'turn',
      turn: index + 1,
      members: prompts
        .filter((member) => member.sequence === sequence)
        .sort((left, right) => Number(left.data_type === 'text') - Number(right.data_type === 'text')),
    })),
    { key: 'prompt', kind: 'prompt', turn: null, members: prompts.filter((member) => member.sequence == null) },
  ]
  return sections.filter((section) => section.members.length > 0)
}

/**
 * Group a row's attached prompts for display. Turns keep their place among all of the row's turns,
 * so the row's own prompt keeps "Turn 1" even though it is not listed. The seeds the row already
 * shows, its main seed and inline media, are left out.
 */
export function attachedGroups(members: readonly SeedRecord[], shownIds: ReadonlySet<string>): AttachedGroup[] {
  const groups: AttachedGroup[] = []
  for (const section of rowSections(members)) {
    const attached = section.members.filter((member) => !shownIds.has(member.id))
    if (attached.length === 0) continue
    const role = attached.find((member) => member.role != null)?.role
    let label = section.kind === 'objective' ? 'Objective' : section.kind === 'simulated' ? 'Simulated conversation' : 'Prompt'
    if (section.turn != null) label = role ? `Turn ${section.turn} · ${roleLabel(role)}` : `Turn ${section.turn}`
    groups.push({ key: section.key, label, members: attached })
  }
  return groups
}

/** Media sent with a row's own prompt is part of the row, so it is named by kind; other media are attached. */
export const MEDIA_LABELS: Partial<Record<string, string>> = {
  image_path: 'Image',
  audio_path: 'Audio',
  video_path: 'Video',
}

/** A row's details 404 when the dataset was deleted or its rows replaced since the page loaded. */
export const ROW_GONE = 'This row is no longer in the dataset.'
