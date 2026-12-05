import MediaPreview, { MediaAccessLink } from '@/components/Media/MediaPreview'
import type { PromptDataType } from '@/types'
import { basenameFromValue, mapMediaUrl } from '@/utils/media'

import { useSeedExampleDetailStyles } from './SeedExampleDetail.styles'

const FILE_MISSING_MESSAGE = 'File is missing.'
const UNSUPPORTED_MESSAGE = 'This format cannot be previewed.'

interface SeedMediaProps {
  readonly dataType: PromptDataType
  /** The stored reference; empty when only a display URL is known. */
  readonly value: string
  readonly valueUrl: string | null | undefined
  /** Names the media for screen readers; defaults to its kind. */
  readonly label?: string | null | undefined
  /** Mount the media only when the user asks. */
  readonly lazy?: boolean
  readonly className?: string | undefined
  /** Refetch a signed display URL after the current one expires. The stored value stays unchanged. */
  readonly onRefreshUrl?: (() => Promise<string | null | undefined>) | undefined
}

/** A stored seed's image, audio, or video, with recovery for an expired link. Text seeds render nothing. */
export default function SeedMedia({ dataType, value, valueUrl, label, lazy = false, className, onRefreshUrl }: SeedMediaProps) {
  const styles = useSeedExampleDetailStyles()
  const mapped = mapMediaUrl({ dataType, value, valueUrl })
  if (mapped.status === 'none') return null
  if (mapped.status === 'missing') {
    return <p className={styles.note} role="status">{FILE_MISSING_MESSAGE}</p>
  }
  if (mapped.status === 'unsupported') {
    return (
      <p className={styles.note}>
        {UNSUPPORTED_MESSAGE}
        {mapped.url ? (
          <>
            {' '}
            <MediaAccessLink url={mapped.url} filename={basenameFromValue(value || mapped.url, 'download')} />
          </>
        ) : null}
      </p>
    )
  }
  const refreshUrl = onRefreshUrl == null
    ? undefined
    : async (): Promise<string | undefined> => {
      const next = await onRefreshUrl()
      if (next == null || next.trim() === '') return undefined
      // Same allowlist as the first paint. A refreshed data: or active URL must not become the download.
      const remapped = mapMediaUrl({ dataType, value, valueUrl: next })
      return remapped.status === 'preview' ? remapped.url : undefined
    }
  return (
    <MediaPreview
      type={mapped.kind}
      src={mapped.url}
      alt={label ?? `${mapped.kind} seed`}
      lazy={lazy}
      recovery
      onRetry={refreshUrl}
      {...(className ? { className } : {})}
    />
  )
}
