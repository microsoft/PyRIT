import { useEffect, useState } from 'react'
import type { RefObject } from 'react'

interface MeasuredElement {
  readonly element: HTMLElement
  readonly width: number
}

/**
 * The referenced element and its rendered width, kept current with a ResizeObserver.
 * Null until the first measurement after mount. Measuring after paint keeps the
 * mount commit free of extra renders.
 */
export function useMeasuredElement(ref: RefObject<HTMLElement | null>): MeasuredElement | null {
  const [measurement, setMeasurement] = useState<MeasuredElement | null>(null)

  useEffect(() => {
    const element = ref.current
    if (!element) return
    const measure = (entries?: ResizeObserverEntry[]): void => {
      const entry = entries?.[entries.length - 1]
      const width = entry ? entry.contentRect.width : element.getBoundingClientRect().width
      setMeasurement((current: MeasuredElement | null) => (
        current?.element === element && current.width === width ? current : { element, width }
      ))
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => { observer.disconnect() }
  }, [ref])

  return measurement
}
