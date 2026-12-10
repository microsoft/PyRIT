import { useLayoutEffect, useState, type RefObject } from 'react'

interface UseVerticalOverflowOptions {
  readonly containerRef: RefObject<HTMLElement | null>
  readonly contentRef: RefObject<HTMLElement | null>
  readonly enabled: boolean
}

/** Observe both elements for size changes, retaining the last measurement while disabled. */
export function useVerticalOverflow({
  containerRef,
  contentRef,
  enabled,
}: UseVerticalOverflowOptions): boolean {
  const [overflowing, setOverflowing] = useState(false)

  useLayoutEffect(() => {
    if (!enabled) return
    const container = containerRef.current
    const content = contentRef.current
    if (!container || !content) return

    const measure = (): void => {
      setOverflowing(container.scrollHeight > container.clientHeight)
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(container)
    observer.observe(content)
    return () => observer.disconnect()
  }, [containerRef, contentRef, enabled])

  return overflowing
}
