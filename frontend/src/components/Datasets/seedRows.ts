import type { ChatMessageRole, SeedRecord } from '@/types'

/** One labeled group of a row's attached prompts, such as "Turn 2 · Assistant". */
export interface AttachedGroup {
  readonly key: string
  readonly label: string
  readonly members: readonly SeedRecord[]
}

function roleLabel(role: ChatMessageRole): string {
  const words = role.replace(/_/g, ' ')
  return `${words.charAt(0).toUpperCase()}${words.slice(1)}`
}

/** The stored seed a row previews: its objective, or else its first prompt. */
export function rowMainMember(members: readonly SeedRecord[], previewSeedId: string | null): SeedRecord | null {
  if (previewSeedId == null) return null
  return members.find((member) => member.id === previewSeedId) ?? null
}

/**
 * Group a row's attached prompts for display: further objectives, then any
 * simulated conversation, then each turn numbered by its place among the row's
 * prompt turns, so the row's own prompt keeps "Turn 1" even though it is not listed.
 * The seeds the row already shows, its main seed and inline media, are left out.
 */
export function attachedGroups(members: readonly SeedRecord[], shownIds: ReadonlySet<string>): AttachedGroup[] {
  const turns = [...new Set(
    members.filter((member) => member.seed_type === 'prompt' && member.sequence != null).map((member) => member.sequence as number),
  )].sort((left, right) => left - right)
  const attached = members.filter((member) => !shownIds.has(member.id))
  const groups: AttachedGroup[] = []
  const objectives = attached.filter((member) => member.seed_type === 'objective')
  if (objectives.length > 0) groups.push({ key: 'objective', label: 'Objective', members: objectives })
  const simulated = attached.filter((member) => member.seed_type === 'simulated_conversation')
  if (simulated.length > 0) groups.push({ key: 'simulated', label: 'Simulated conversation', members: simulated })
  for (const [index, sequence] of turns.entries()) {
    // Media go above the turn's text, as in the row itself; stored order within a turn follows random IDs.
    const turn = attached
      .filter((member) => member.seed_type === 'prompt' && member.sequence === sequence)
      .sort((left, right) => Number(left.data_type === 'text') - Number(right.data_type === 'text'))
    if (turn.length === 0) continue
    const role = turn.find((member) => member.role != null)?.role
    groups.push({
      key: `turn:${sequence}`,
      label: role ? `Turn ${index + 1} · ${roleLabel(role)}` : `Turn ${index + 1}`,
      members: turn,
    })
  }
  const unordered = attached.filter((member) => member.seed_type === 'prompt' && member.sequence == null)
  if (unordered.length > 0) groups.push({ key: 'prompt', label: 'Prompt', members: unordered })
  return groups
}
