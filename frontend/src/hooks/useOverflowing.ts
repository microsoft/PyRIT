import { useLayoutEffect, useState } from 'react'
import type { RefObject } from 'react'

/**
 * Measures whether any of the elements hides content, such as clamped text that has more
 * lines than it shows. It measures while `active` and again when `content` or an element's
 * size changes; while inactive it keeps its last answer.
 */
export function useOverflowing(refs: readonly RefObject<HTMLElement | null>[], active: boolean, content: string): boolean {
  const [overflowing, setOverflowing] = useState(false)
  useLayoutEffect(() => {
    if (!active) return
    const elements = refs.map((ref) => ref.current).filter((element): element is HTMLElement => element != null)
    const measure = (): void => {
      setOverflowing(elements.some((element) => element.scrollHeight > element.clientHeight + 1))
    }
    measure()
    const observer = new ResizeObserver(measure)
    for (const element of elements) observer.observe(element)
    return () => { observer.disconnect() }
  }, [active, content, refs])
  return overflowing
}
