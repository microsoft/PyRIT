import { useId, useState } from 'react'

import { Button, Label, Select } from '@fluentui/react-components'
import { ChevronLeftRegular, ChevronRightRegular } from '@fluentui/react-icons'

import type { SeedGroupListResponse } from '@/types'

import { useSeedGroupBrowserStyles } from './SeedGroupBrowser.styles'
import { SEED_PAGE_SIZE_OPTIONS } from './seedGroupQuery'

interface SeedGroupPagesProps {
  /** The page on screen, which stays while another one loads. */
  readonly page: SeedGroupListResponse
  readonly limit: number
  /** The asked page's number, from 1; null when it isn't known. */
  readonly pageNumber: number | null
  readonly loading: boolean
  /** Whether rows are left out of the pages, which leaves the range nothing exact to count. */
  readonly rowsLeftOut?: boolean
  readonly onLimitChange: (limit: number) => void
  readonly onPrevious: () => void
  readonly onNext: () => void
}

function pageRange(page: number | null, limit: number, shown: number, total: number, leftOut: boolean): string {
  const shownText = shown.toLocaleString('en-US')
  if (leftOut) return shown === 1 ? '1 row' : `${shownText} rows`
  const totalText = total.toLocaleString('en-US')
  if (page == null || shown === 0) return `${shownText} of ${totalText}`
  const first = (page - 1) * limit + 1
  return `${first.toLocaleString('en-US')}–${(first + shown - 1).toLocaleString('en-US')} of ${totalText}`
}

/** The page size, range, and page buttons below a table of seed groups. */
export default function SeedGroupPages({
  page, limit, pageNumber, loading, rowsLeftOut = false, onLimitChange, onPrevious, onNext,
}: SeedGroupPagesProps) {
  const styles = useSeedGroupBrowserStyles()
  const pageSizeId = useId()
  // The range counts the rows on screen, which stay while another page loads, so it follows them.
  const [shown, setShown] = useState({ page, number: pageNumber, limit })
  if (shown.page !== page) setShown({ page, number: pageNumber, limit })
  const choices = [...new Set([...SEED_PAGE_SIZE_OPTIONS, limit])].sort((left, right) => left - right)
  return (
    <nav className={styles.pagination} aria-label="Pages">
      <div className={styles.pageSize}>
        <Label htmlFor={pageSizeId} size="small">Rows per page</Label>
        <Select
          id={pageSizeId}
          className={styles.pageSizeSelect}
          size="small"
          value={String(limit)}
          onChange={(_event, data) => { onLimitChange(Number(data.value)) }}
        >
          {choices.map((choice) => <option key={choice} value={choice}>{choice}</option>)}
        </Select>
      </div>
      <div className={styles.pageNav}>
        <span>{pageRange(shown.number, shown.limit, page.items.length, page.total, rowsLeftOut)}</span>
        <Button
          className={styles.touchTarget}
          appearance="subtle"
          icon={<ChevronLeftRegular />}
          aria-label="Previous page"
          disabled={pageNumber === null || pageNumber === 1 || loading}
          onClick={onPrevious}
        />
        <Button
          className={styles.touchTarget}
          appearance="subtle"
          icon={<ChevronRightRegular />}
          aria-label="Next page"
          disabled={loading || !page.pagination.has_more || !page.pagination.next_cursor}
          onClick={onNext}
        />
      </div>
    </nav>
  )
}
