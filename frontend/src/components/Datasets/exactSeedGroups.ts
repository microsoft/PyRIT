import type { SeedGroupIssue, SeedGroupSelectionEntry, SeedGroupSelectionProblem, SeedGroupSummary } from '@/types'

/** One row of an exact list: the entry the scan sends, and what names it in the form. */
export interface ExactSeedGroup {
  /** Stays the same when the row takes its seed group's latest version. */
  readonly key: string
  readonly entry: SeedGroupSelectionEntry
  /** A stored seed group's text; null until it is read, as after a rerun. */
  readonly text: string | null
}

/** Why a row can't run as it is, or what a technique does with it instead. */
export interface ExactSeedGroupProblem {
  readonly message: string
  /** Keeps the scan from starting. Without it, only the named technique leaves the seed group out or changes it. */
  readonly blocksLaunch: boolean
  /** The stored seed group changed, so its latest version can be used instead. */
  readonly changed: boolean
}

let typedCount = 0

export function exactSeedGroup(entry: SeedGroupSelectionEntry): ExactSeedGroup {
  if ('objective' in entry) return { key: `typed:${++typedCount}`, entry, text: null }
  return { key: storedSeedGroupKey(entry), entry, text: null }
}

export function storedSeedGroupKey({ dataset_name, group_id }: Pick<SeedGroupSummary, 'dataset_name' | 'group_id'>): string {
  return JSON.stringify([dataset_name, group_id])
}

/** A stored seed group in the version the server just returned. */
export function storedSeedGroup(summary: SeedGroupSummary): ExactSeedGroup {
  const { dataset_name, group_id, fingerprint, preview } = summary
  return { key: storedSeedGroupKey(summary), entry: { dataset_name, group_id, fingerprint }, text: preview }
}

/** What names a row: its objective, or a stored seed group's ID until its text is read. */
export function exactSeedGroupName({ entry, text }: ExactSeedGroup): string {
  return 'objective' in entry ? entry.objective : text ?? entry.group_id
}

/**
 * What techniques do with one row, each reason once after the techniques it applies to.
 * What keeps the scan from starting comes first.
 *
 * @param index - The row's position in the list or page the issues are about.
 */
export function rowIssueProblems(issues: readonly SeedGroupIssue[], index: number): ExactSeedGroupProblem[] {
  const groups = new Map<string, { issue: SeedGroupIssue, techniques: string[] }>()
  for (const issue of issues) {
    if (issue.index !== index) continue
    const key = JSON.stringify([issue.outcome, issue.reason])
    const group = groups.get(key) ?? { issue, techniques: [] }
    if (issue.technique !== null) group.techniques.push(issue.technique)
    groups.set(key, group)
  }
  const problems = [...groups.values()].map(({ issue: { outcome, reason }, techniques }) => ({
    message: techniques.length > 0 ? `${techniques.join(', ')}: ${reason}` : reason,
    blocksLaunch: outcome === 'rejected',
    changed: false,
  }))
  return [...problems.filter((problem) => problem.blocksLaunch), ...problems.filter((problem) => !problem.blocksLaunch)]
}

export function selectionProblem({ code, detail }: SeedGroupSelectionProblem): ExactSeedGroupProblem {
  return { message: detail, blocksLaunch: true, changed: code === 'stale' }
}
