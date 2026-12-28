import { renderHook } from '@testing-library/react'

import { useOverflowing } from './useOverflowing'

function measured(scrollHeight: number, clientHeight: number): { current: HTMLElement } {
  const element = document.createElement('p')
  Object.defineProperty(element, 'scrollHeight', { configurable: true, value: scrollHeight })
  Object.defineProperty(element, 'clientHeight', { configurable: true, value: clientHeight })
  return { current: element }
}

describe('useOverflowing', () => {
  it('reports whether any element hides content, and measures only while active', () => {
    const fits = [measured(40, 40)]
    const clipped = [measured(40, 40), measured(80, 40)]

    expect(renderHook(() => useOverflowing(fits, true, 'text')).result.current).toBe(false)
    expect(renderHook(() => useOverflowing(clipped, true, 'text')).result.current).toBe(true)
    expect(renderHook(() => useOverflowing(clipped, false, 'text')).result.current).toBe(false)
  })
})
