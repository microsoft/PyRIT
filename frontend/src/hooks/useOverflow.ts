import { useLayoutEffect, useState, type RefCallback, type RefObject } from 'react'

interface UseOverflowOptions {
  readonly axis: 'horizontal' | 'vertical'
  readonly contentRef?: RefObject<HTMLElement | null>
  /** Remeasure text changes even when the container keeps the same size. */
  readonly content?: string
  readonly enabled: boolean
}

interface UseOverflowResult {
  readonly containerRef: RefCallback<HTMLElement>
  readonly overflowing: boolean
}

/** Observe the container and optional inner content, retaining the last measurement while disabled. */
export function useOverflow({
  axis,
  contentRef,
  content,
  enabled,
}: UseOverflowOptions): UseOverflowResult {
  const [container, setContainer] = useState<HTMLElement | null>(null)
  const [overflowing, setOverflowing] = useState(false)

  useLayoutEffect(() => {
    if (!enabled || !container) return

    const measure = (): void => {
      setOverflowing(axis === 'vertical'
        ? container.scrollHeight > container.clientHeight
        : container.scrollWidth > container.clientWidth)
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(container)
    if (contentRef?.current) observer.observe(contentRef.current)
    return () => observer.disconnect()
  }, [container, contentRef, content, enabled, axis])

  return { containerRef: setContainer, overflowing }
}
