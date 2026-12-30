import type { SeedGroupIssue, SeedGroupSelectionEntry, SeedGroupSelectionProblem, SeedGroupSummary } from '@/types'

/** One row of an exact list: the entry the scan sends, and what names it in the form. */
export interface ExactSeedGroup {
  /** Stays the same when the row takes its seed group's latest version. */
  readonly key: string
  readonly entry: SeedGroupSelectionEntry
  /** A stored seed group as the server last described it; null until it is read, as after a rerun. */
  readonly stored: SeedGroupSummary | null
  /**
   * A typed seed group's own files, by the staged value its turns name. Only the staged value is sent, so
   * these URLs live in this browser alone: a list read back from a saved run has none.
   */
  readonly previews?: ReadonlyMap<string, string>
}

/** Why a row can't run as it is, or what a technique does with it instead. */
export interface ExactSeedGroupProblem {
  readonly message: string
  /** Keeps the scan from starting. Without it, only the named technique leaves the seed group out or changes it. */
  readonly blocksLaunch: boolean
  /** The stored seed group changed, so its latest version can be used instead. */
  readonly changed: boolean
}

/** What a technique does with a seed group it adapts: SeedGroupOutcome.ADAPTED. */
const ADAPTED = 'Sends only the objective.'

let typedCount = 0

export function exactSeedGroup(
  entry: SeedGroupSelectionEntry, previews?: ReadonlyMap<string, string>,
): ExactSeedGroup {
  if ('objective' in entry) {
    return { key: `typed:${++typedCount}`, entry, stored: null, ...(previews ? { previews } : {}) }
  }
  return { key: storedSeedGroupKey(entry), entry, stored: null }
}

/** Lets go of the file URLs a typed seed group kept, which nothing else can free. */
export function releaseSeedGroupPreviews(seedGroup: ExactSeedGroup): void {
  for (const url of seedGroup.previews?.values() ?? []) URL.revokeObjectURL(url)
}

export function storedSeedGroupKey({ dataset_name, group_id }: Pick<SeedGroupSummary, 'dataset_name' | 'group_id'>): string {
  return JSON.stringify([dataset_name, group_id])
}

/** A stored seed group in the version the server just returned. */
export function storedSeedGroup(summary: SeedGroupSummary): ExactSeedGroup {
  const { dataset_name, group_id, fingerprint } = summary
  return { key: storedSeedGroupKey(summary), entry: { dataset_name, group_id, fingerprint }, stored: summary }
}

/** What names a row: its objective, or a stored seed group's ID until it is read. */
export function exactSeedGroupName({ entry, stored }: ExactSeedGroup): string {
  return 'objective' in entry ? entry.objective : stored?.preview ?? entry.group_id
}

/**
 * What techniques do with one row, each reason once after the techniques it applies to.
 * What keeps the scan from starting comes first. A technique that adapts the seed group says what it sends
 * instead of why, because the reason reads like a refusal.
 *
 * @param index - The row's position in the list or page the issues are about.
 */
export function rowIssueProblems(issues: readonly SeedGroupIssue[], index: number): ExactSeedGroupProblem[] {
  const groups = new Map<string, { blocksLaunch: boolean, text: string, techniques: string[] }>()
  for (const { index: issueIndex, technique, outcome, reason } of issues) {
    if (issueIndex !== index) continue
    const blocksLaunch = outcome === 'rejected'
    const text = outcome === 'adapted' ? ADAPTED : reason
    const key = JSON.stringify([blocksLaunch, text])
    const group = groups.get(key) ?? { blocksLaunch, text, techniques: [] }
    if (technique !== null) group.techniques.push(technique)
    groups.set(key, group)
  }
  const problems = [...groups.values()].map(({ blocksLaunch, text, techniques }) => ({
    message: techniques.length > 0 ? `${techniques.join(', ')}: ${text}` : text,
    blocksLaunch,
    changed: false,
  }))
  return [...problems.filter((problem) => problem.blocksLaunch), ...problems.filter((problem) => !problem.blocksLaunch)]
}

export function selectionProblem({ code, detail }: SeedGroupSelectionProblem): ExactSeedGroupProblem {
  return { message: detail, blocksLaunch: true, changed: code === 'stale' }
}

/**
 * What each technique won't run of an exact list, by technique name. A technique that adapts a seed group
 * still runs it, so only the seed groups it skips or refuses are counted.
 *
 * @param total - How many seed groups the list holds.
 */
export function techniqueSeedGroupNotes(issues: readonly SeedGroupIssue[], total: number): Map<string, string> {
  const unrunnable = new Map<string, Set<number>>()
  for (const { technique, outcome, index } of issues) {
    if (technique === null || outcome === 'adapted') continue
    unrunnable.set(technique, (unrunnable.get(technique) ?? new Set<number>()).add(index))
  }
  return new Map([...unrunnable].map(([technique, indexes]) => [
    technique, `Can't run ${indexes.size} (of ${total}) seed group${total === 1 ? '' : 's'}.`,
  ]))
}
