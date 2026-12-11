import { act, renderHook } from '@testing-library/react'

import { useOverflow } from './useOverflow'

type ResizeCallback = ConstructorParameters<typeof ResizeObserver>[0]

describe('useOverflow', () => {
  let containerRef: { current: HTMLDivElement }
  let contentRef: { current: HTMLDivElement }
  let scrollHeight: number
  let scrollWidth: number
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
    scrollWidth = 200
    Object.defineProperties(containerRef.current, {
      scrollHeight: { get: () => scrollHeight },
      clientHeight: { value: 160 },
      scrollWidth: { get: () => scrollWidth },
      clientWidth: { value: 200 },
    })
    jest.spyOn(globalThis, 'ResizeObserver').mockImplementation((callback: ResizeCallback): ResizeObserver => {
      onResize = callback
      return observer
    })
  })

  afterEach(() => jest.restoreAllMocks())

  it('updates height overflow when either observed element changes size and disconnects on unmount', () => {
    const { result, unmount } = renderHook(() => useOverflow({
      axis: 'vertical', contentRef, enabled: true,
    }))
    act(() => { result.current.containerRef(containerRef.current) })
    expect(result.current.overflowing).toBe(false)
    expect(observer.observe).toHaveBeenCalledWith(containerRef.current)
    expect(observer.observe).toHaveBeenCalledWith(contentRef.current)

    act(() => {
      scrollHeight = 400
      onResize([], observer)
    })
    expect(result.current.overflowing).toBe(true)
    act(() => {
      scrollHeight = 80
      onResize([], observer)
    })
    expect(result.current.overflowing).toBe(false)

    unmount()
    expect(observer.disconnect).toHaveBeenCalledTimes(1)
  })

  it('retains the last measurement while disabled and measures again when re-enabled', () => {
    scrollHeight = 400
    const { result, rerender } = renderHook(({ enabled }: { enabled: boolean }) => useOverflow({
      axis: 'vertical', contentRef, enabled,
    }), { initialProps: { enabled: true } })
    act(() => { result.current.containerRef(containerRef.current) })
    expect(result.current.overflowing).toBe(true)

    rerender({ enabled: false })
    scrollHeight = 160
    rerender({ enabled: false })
    expect(result.current.overflowing).toBe(true)
    expect(observer.disconnect).toHaveBeenCalledTimes(1)
    expect(ResizeObserver).toHaveBeenCalledTimes(1)

    rerender({ enabled: true })
    expect(result.current.overflowing).toBe(false)
  })

  it('measures horizontal overflow independently of height without requiring inner content', () => {
    scrollHeight = 400
    const { result } = renderHook(() => useOverflow({ axis: 'horizontal', enabled: true }))
    act(() => { result.current.containerRef(containerRef.current) })
    expect(result.current.overflowing).toBe(false)

    act(() => {
      scrollWidth = 400
      onResize([], observer)
    })
    expect(result.current.overflowing).toBe(true)
    act(() => {
      scrollWidth = 200
      onResize([], observer)
    })
    expect(result.current.overflowing).toBe(false)
  })

  it('disconnects and measures again when the observed container is replaced', () => {
    const { result } = renderHook(() => useOverflow({ axis: 'horizontal', enabled: true }))
    act(() => { result.current.containerRef(containerRef.current) })
    const replacement = document.createElement('button')
    Object.defineProperties(replacement, {
      scrollWidth: { value: 400 },
      clientWidth: { value: 200 },
    })

    act(() => {
      result.current.containerRef(null)
      result.current.containerRef(replacement)
    })

    expect(observer.disconnect).toHaveBeenCalledTimes(1)
    expect(observer.observe).toHaveBeenLastCalledWith(replacement)
    expect(result.current.overflowing).toBe(true)
  })
})
