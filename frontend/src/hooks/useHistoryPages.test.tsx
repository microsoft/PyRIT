import { act, renderHook, waitFor } from '@testing-library/react'

import { useRuntime } from '@/hooks/useRuntime'
import { advanceAutoRefresh, installAutoRefreshTimers } from '@/test-utils/autoRefresh'
import { deferred } from '@/test-utils/deferred'
import type { CursorPage } from '@/utils/fetchAllPages'

import { useHistoryPages } from './useHistoryPages'

jest.mock('@/hooks/useRuntime', () => ({ useRuntime: jest.fn() }))

interface Row {
  readonly id: string
  readonly version: number
}

type ReadPage = (limit: number, cursor: string | undefined) => Promise<CursorPage<Row>>

const row = (id: string, version = 1): Row => ({ id, version })
const ids = (rows: readonly Row[]): string => rows.map(({ id, version }: Row) => `${id}${version}`).join(' ')

/** Serves `rows` two at a time. The cursor is the index of the page's first row. */
function serve(readPage: jest.Mock<ReturnType<ReadPage>, Parameters<ReadPage>>, rows: readonly Row[]): void {
  readPage.mockImplementation(async (_: number, cursor: string | undefined) => {
    const start = Number(cursor ?? 0)
    const end = start + 2
    return {
      items: rows.slice(start, end),
      pagination: { has_more: end < rows.length, next_cursor: end < rows.length ? String(end) : null },
    }
  })
}

function renderPages(readPage: ReadPage, options: { changesFirst?: boolean } = {}) {
  return renderHook(() => useHistoryPages<Row>({
    filterKey: 'filters', readPage, getKey: ({ id }: Row) => id, showAll: true, ...options,
  }))
}

describe('useHistoryPages reading every page', () => {
  installAutoRefreshTimers()
  const readPage = jest.fn<ReturnType<ReadPage>, Parameters<ReadPage>>()

  beforeEach(() => {
    readPage.mockReset()
    jest.mocked(useRuntime).mockReturnValue({ ready: true, state: 'ready', generation: 'one' })
  })

  it('does not start a refresh while the rest of the rows are still being read', async () => {
    const rest = deferred<CursorPage<Row>>()
    readPage
      .mockResolvedValueOnce({ items: [row('a')], pagination: { has_more: true, next_cursor: '1' } })
      .mockReturnValueOnce(rest.promise)
    const { result } = renderPages(readPage)
    await waitFor(() => { expect(ids(result.current.rows)).toBe('a1') })
    expect(result.current.incomplete).toBe(true)

    await advanceAutoRefresh()
    expect(readPage).toHaveBeenCalledTimes(2)

    await act(async () => { rest.resolve({ items: [row('b')], pagination: { has_more: false } }) })
    expect(ids(result.current.rows)).toBe('a1 b1')
    expect(result.current.incomplete).toBe(false)
    serve(readPage, [row('a'), row('b')])
    await advanceAutoRefresh()
    expect(readPage).toHaveBeenCalledTimes(3)
  })

  it('stays incomplete after a later page fails, and reads every page again on the next refresh', async () => {
    readPage
      .mockResolvedValueOnce({ items: [row('a')], pagination: { has_more: true, next_cursor: '1' } })
      .mockRejectedValueOnce(new Error('Page unavailable'))
    const { result } = renderPages(readPage, { changesFirst: true })
    await waitFor(() => { expect(result.current.error).toBe('Page unavailable') })
    expect(ids(result.current.rows)).toBe('a1')
    expect(result.current.incomplete).toBe(true)

    serve(readPage, [row('a'), row('b'), row('c')])
    await advanceAutoRefresh()
    expect(ids(result.current.rows)).toBe('a1 b1 c1')
    expect(result.current.error).toBeNull()
    expect(result.current.incomplete).toBe(false)
  })

  it('stops a refresh at the first page without changes and keeps the rows after it', async () => {
    serve(readPage, [row('a'), row('b'), row('c'), row('d'), row('e'), row('f')])
    const { result } = renderPages(readPage, { changesFirst: true })
    await waitFor(() => { expect(ids(result.current.rows)).toBe('a1 b1 c1 d1 e1 f1') })
    expect(readPage).toHaveBeenCalledTimes(3)

    // Nothing changed: one page tells, and the same array keeps the table from drawing again.
    const before = result.current.rows
    await advanceAutoRefresh()
    expect(readPage).toHaveBeenCalledTimes(4)
    expect(result.current.rows).toBe(before)

    // A new row and an edited one come first, so the second page is the first without changes.
    serve(readPage, [row('g'), row('f', 2), row('a'), row('b'), row('c'), row('d'), row('e')])
    await advanceAutoRefresh()
    expect(readPage).toHaveBeenCalledTimes(6)
    expect(ids(result.current.rows)).toBe('g1 f2 a1 b1 c1 d1 e1')
  })

  it('reads every page again where changes can be on any page', async () => {
    serve(readPage, [row('a'), row('b'), row('c')])
    const { result } = renderPages(readPage)
    await waitFor(() => { expect(ids(result.current.rows)).toBe('a1 b1 c1') })
    serve(readPage, [row('a'), row('b'), row('c', 2)])
    await advanceAutoRefresh()
    expect(ids(result.current.rows)).toBe('a1 b1 c2')
  })

  it('does not bring back rows that left the list while it fit on one page', async () => {
    serve(readPage, [row('a'), row('b'), row('c')])
    const { result } = renderPages(readPage, { changesFirst: true })
    await waitFor(() => { expect(ids(result.current.rows)).toBe('a1 b1 c1') })
    serve(readPage, [row('a'), row('b')])
    await advanceAutoRefresh()
    expect(ids(result.current.rows)).toBe('a1 b1')
    serve(readPage, [row('d'), row('a'), row('b')])
    await advanceAutoRefresh()
    expect(ids(result.current.rows)).toBe('d1 a1 b1')
  })

  it.each(['the backend restarts', 'the list is gone'])('reads no further page once %s', async (change: string) => {
    const first = deferred<CursorPage<Row>>()
    readPage.mockReturnValueOnce(first.promise)
    const { result, rerender, unmount } = renderPages(readPage)
    if (change === 'the list is gone') {
      unmount()
    } else {
      serve(readPage, [row('new')])
      jest.mocked(useRuntime).mockReturnValue({ ready: true, state: 'ready', generation: 'two' })
      rerender()
      await waitFor(() => { expect(ids(result.current.rows)).toBe('new1') })
    }
    const reads = readPage.mock.calls.length

    await act(async () => {
      first.resolve({ items: [row('old')], pagination: { has_more: true, next_cursor: '1' } })
    })
    expect(readPage).toHaveBeenCalledTimes(reads)
    expect(ids(result.current.rows)).toBe(change === 'the list is gone' ? '' : 'new1')
  })
})
