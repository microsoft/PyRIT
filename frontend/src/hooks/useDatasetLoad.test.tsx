import { act, renderHook } from '@testing-library/react'

import { datasetsApi } from '@/services/api'
import { deferred } from '@/test-utils/deferred'
import type { DatasetInfo } from '@/types'

import { useDatasetLoad } from './useDatasetLoad'

jest.mock('@/services/api', () => ({
  datasetsApi: { loadDataset: jest.fn() },
}))

const mockLoad = datasetsApi.loadDataset as jest.Mock

function dataset(name: string): DatasetInfo {
  return {
    name,
    selection_key: `dataset:named:${name}`,
    loaded: true,
    provider_available: true,
    logical_examples: 1,
    seed_pieces: 1,
    objectives: 1,
    objective_rows: 1,
    prompt_rows: 0,
    attached_prompts: 0,
    seed_types: ['objective'],
    modalities: ['text'],
    harm_categories: [],
    has_unlabeled_harm_categories: false,
  }
}

describe('useDatasetLoad', () => {
  beforeEach(() => {
    mockLoad.mockReset()
  })

  it('loads the dataset and reports it once loaded', async () => {
    const pending = deferred<DatasetInfo>()
    mockLoad.mockReturnValue(pending.promise)
    const onLoaded = jest.fn()
    const { result } = renderHook(() => useDatasetLoad('dataset:named:beaver', onLoaded))

    act(() => { result.current.load() })
    expect(result.current.loading).toBe(true)
    expect(mockLoad).toHaveBeenCalledWith('dataset:named:beaver')

    await act(async () => { pending.resolve(dataset('beaver')) })
    expect(result.current.loading).toBe(false)
    expect(result.current.error).toBeNull()
    expect(onLoaded).toHaveBeenCalledWith(dataset('beaver'))
  })

  it('reports a failure and clears it on the next try', async () => {
    mockLoad.mockRejectedValueOnce({ isAxiosError: true, response: { status: 400, data: { detail: 'No provider' } } })
    const { result } = renderHook(() => useDatasetLoad('dataset:named:beaver', jest.fn()))

    await act(async () => { result.current.load() })
    expect(result.current.error?.detail).toBe('No provider')
    expect(result.current.loading).toBe(false)

    mockLoad.mockReturnValueOnce(new Promise(() => {}))
    act(() => { result.current.load() })
    expect(result.current.error).toBeNull()
    expect(result.current.loading).toBe(true)
  })

  it('ignores a load that finishes after the page moved to another dataset', async () => {
    const pending = deferred<DatasetInfo>()
    mockLoad.mockReturnValue(pending.promise)
    const onLoaded = jest.fn()
    const { result, rerender } = renderHook(
      ({ selectionKey }: { selectionKey: string }) => useDatasetLoad(selectionKey, onLoaded),
      { initialProps: { selectionKey: 'dataset:named:beaver' } },
    )
    act(() => { result.current.load() })

    rerender({ selectionKey: 'dataset:named:other' })
    expect(result.current.loading).toBe(false)
    await act(async () => { pending.resolve(dataset('beaver')) })

    expect(onLoaded).not.toHaveBeenCalled()
    expect(result.current.error).toBeNull()
  })

  it('does not report a load that finishes after unmount', async () => {
    const pending = deferred<DatasetInfo>()
    mockLoad.mockReturnValue(pending.promise)
    const onLoaded = jest.fn()
    const { result, unmount } = renderHook(() => useDatasetLoad('dataset:named:beaver', onLoaded))

    act(() => { result.current.load() })
    expect(result.current.loading).toBe(true)
    unmount()
    await act(async () => { pending.resolve(dataset('beaver')) })

    expect(onLoaded).not.toHaveBeenCalled()
  })
})
