import type { DatasetInfo } from '@/types'

/** "1 objective", "400 objectives". */
export function counted(count: number, noun: string): string {
  return `${count.toLocaleString('en-US')} ${noun}${count === 1 ? '' : 's'}`
}

/** Only https links open; anything else is not offered as a link. */
export function httpsUrl(url: string | null | undefined): string | null {
  return url != null && /^https:\/\//.test(url) ? url : null
}

/** A source URL shortened to its host and path, such as "github.com/centerforaisafety/HarmBench". */
export function shortUrl(url: string): string {
  try {
    const parsed = new URL(url)
    return `${parsed.hostname.replace(/^www\./, '')}${parsed.pathname.replace(/\/$/, '')}`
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
