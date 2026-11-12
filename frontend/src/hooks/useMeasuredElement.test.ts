import { act, renderHook } from '@testing-library/react'

import { useMeasuredElement } from './useMeasuredElement'

describe('useMeasuredElement', () => {
  type ResizeCallback = (entries: ResizeObserverEntry[], observer: ResizeObserver) => void
  let report: ResizeCallback | null
  const observe = jest.fn()
  const disconnect = jest.fn()

  beforeEach(() => {
    jest.clearAllMocks()
    report = null
    jest.spyOn(globalThis, 'ResizeObserver').mockImplementation((callback: ResizeCallback) => {
      report = callback
      return { observe, unobserve: jest.fn(), disconnect }
    })
  })

  afterEach(() => {
    jest.restoreAllMocks()
  })

  it('should return null without an element', () => {
    const { result } = renderHook(() => useMeasuredElement({ current: null }))

    expect(result.current).toBeNull()
    expect(observe).not.toHaveBeenCalled()
  })

  it('should measure after mount, follow resizes, and stop observing on unmount', () => {
    const element = document.createElement('div')
    jest.spyOn(element, 'getBoundingClientRect').mockReturnValue({ width: 480 } as DOMRect)
    const ref = { current: element }

    const { result, unmount } = renderHook(() => useMeasuredElement(ref))
    expect(result.current).toEqual({ element, width: 480 })
    expect(observe).toHaveBeenCalledWith(element)

    act(() => {
      report?.([{ target: element, contentRect: { width: 640 } } as unknown as ResizeObserverEntry], {} as ResizeObserver)
    })
    expect(result.current).toEqual({ element, width: 640 })

    unmount()
    expect(disconnect).toHaveBeenCalledTimes(1)
  })
})
