import { type RefObject, useCallback, useLayoutEffect, useRef } from 'react'

/**
 * Gives `fallback` the keyboard if the next load of `list` takes away the element that has it, such as the Edit button
 * of a row that a change took out of the filters. Returns what to call before the list is loaded.
 */
export function useFocusFallback(list: unknown, fallback: RefObject<HTMLElement | null>): () => void {
  const watching = useRef(false)
  // A layout effect, so the keyboard moves in the same update that takes the row away.
  useLayoutEffect(() => {
    if (!watching.current) return
    watching.current = false
    if (document.activeElement === document.body) fallback.current?.focus()
  }, [list, fallback])
  return useCallback(() => { watching.current = true }, [])
}
