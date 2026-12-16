import type { DatasetInfo, DatasetLicenseKind } from '@/types'

/** "1 objective", "400 objectives". */
export function counted(count: number, noun: string): string {
  return `${count.toLocaleString('en-US')} ${noun}${count === 1 ? '' : 's'}`
}

/**
 * A loaded dataset's size in the words the dataset page uses: its rows as "12 objectives, 3 prompts",
 * and its attached prompts when it has any.
 */
export function storedSize(dataset: DatasetInfo): { rows: string; attached: string | null } {
  const objectives = dataset.objective_rows ?? 0
  const prompts = dataset.prompt_rows ?? 0
  const rows = [
    ...(objectives > 0 ? [counted(objectives, 'objective')] : []),
    ...(prompts > 0 || objectives === 0 ? [counted(prompts, 'prompt')] : []),
  ]
  const attached = dataset.attached_prompts ?? 0
  return { rows: rows.join(', '), attached: attached > 0 ? counted(attached, 'attached prompt') : null }
}

/** Only https links open; anything else is not offered as a link. */
export function httpsUrl(url: string | null | undefined): string | null {
  return url != null && /^https:\/\//.test(url) ? url : null
}

/**
 * A source URL shortened to its host and first two path segments, such as
 * "raw.githubusercontent.com/centerforaisafety/HarmBench" for a file deep in that repository.
 * Hugging Face dataset URLs skip their "datasets" segment so the label keeps the dataset's name.
 */
export function shortUrl(url: string): string {
  try {
    const parsed = new URL(url)
    const host = parsed.hostname.replace(/^www\./, '')
    let segments = parsed.pathname.split('/').filter((segment) => segment !== '')
    if (host === 'huggingface.co' && segments[0] === 'datasets') segments = segments.slice(1)
    return [host, ...segments.slice(0, 2)].join('/')
  } catch {
    return url
  }
}

/** Stored modality names; a dataset not loaded yet maps its provider's names back to them. */
export function storedModalities(dataset: DatasetInfo): string[] {
  if (dataset.loaded) return dataset.modalities
  const storedName = Object.fromEntries(
    Object.entries(dataset.modality_aliases ?? {}).map(([stored, declared]) => [declared, stored]),
  )
  return [...new Set((dataset.provider?.modalities ?? []).map((modality) => storedName[modality] ?? modality))]
}

/** What a license kind lets a reader do, in a few words; an unclassified license has no label. */
export const LICENSE_KIND_LABELS: Readonly<Record<DatasetLicenseKind, string | null>> = {
  permissive: 'Permissive',
  attribution: 'Attribution required',
  share_alike: 'Share-alike',
  non_commercial: 'Non-commercial',
  restricted: 'Use restrictions',
  unknown: null,
}

/** "Mazeika et al." for several authors, the full name for one; names keep their stored order. */
export function authorsLabel(authors: readonly string[]): string {
  const [first = ''] = authors
  if (authors.length <= 1) return first
  return `${first.trim().split(/\s+/).pop() ?? first} et al.`
}

/** "Center for AI Safety and 4 more" for several groups, the name for one. */
export function groupsLabel(groups: readonly string[]): string {
  if (groups.length <= 1) return groups[0] ?? ''
  return `${groups[0]} and ${groups.length - 1} more`
}

/** "Nov 30, 2026" in the reader's locale, or null for a missing or malformed time. */
export function addedDate(timestamp: string | null | undefined): string | null {
  if (!timestamp) return null
  const date = new Date(timestamp)
  if (Number.isNaN(date.getTime())) return null
  return date.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' })
}
