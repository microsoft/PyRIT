import { act, renderHook } from '@testing-library/react'

import { useVerticalOverflow } from './useVerticalOverflow'

type ResizeCallback = ConstructorParameters<typeof ResizeObserver>[0]

describe('useVerticalOverflow', () => {
  let containerRef: { current: HTMLDivElement }
  let contentRef: { current: HTMLDivElement }
  let scrollHeight: number
  let onResize: ResizeCallback
  const observer: ResizeObserver = {
    observe: jest.fn(),
    unobserve: jest.fn(),
    disconnect: jest.fn(),
  }

  beforeEach(() => {
    jest.clearAllMocks()
    containerRef = { current: document.createElement('div') }
    contentRef = { current: document.createElement('div') }
    containerRef.current.append(contentRef.current)
    scrollHeight = 160
    Object.defineProperties(containerRef.current, {
      scrollHeight: { get: () => scrollHeight },
      clientHeight: { value: 160 },
    })
    jest.spyOn(globalThis, 'ResizeObserver').mockImplementation((callback: ResizeCallback): ResizeObserver => {
      onResize = callback
      return observer
    })
  })

  afterEach(() => jest.restoreAllMocks())

  it('updates height overflow when either observed element changes size and disconnects on unmount', () => {
    const { result, unmount } = renderHook(() => useVerticalOverflow({
      containerRef, contentRef, enabled: true,
    }))
    expect(result.current).toBe(false)
    expect(observer.observe).toHaveBeenCalledWith(containerRef.current)
    expect(observer.observe).toHaveBeenCalledWith(contentRef.current)

    act(() => {
      scrollHeight = 400
      onResize([], observer)
    })
    expect(result.current).toBe(true)
    act(() => {
      scrollHeight = 80
      onResize([], observer)
    })
    expect(result.current).toBe(false)

    unmount()
    expect(observer.disconnect).toHaveBeenCalledTimes(1)
  })

  it('retains the last measurement while disabled and measures again when re-enabled', () => {
    scrollHeight = 400
    const { result, rerender } = renderHook(({ enabled }: { enabled: boolean }) => useVerticalOverflow({
      containerRef, contentRef, enabled,
    }), { initialProps: { enabled: true } })
    expect(result.current).toBe(true)

    rerender({ enabled: false })
    scrollHeight = 160
    rerender({ enabled: false })
    expect(result.current).toBe(true)
    expect(observer.disconnect).toHaveBeenCalledTimes(1)
    expect(ResizeObserver).toHaveBeenCalledTimes(1)

    rerender({ enabled: true })
    expect(result.current).toBe(false)
  })
})
