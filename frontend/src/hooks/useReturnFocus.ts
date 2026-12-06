import { useLayoutEffect, useRef } from 'react'

/**
 * Focus the control that was focused when a surface opened once it closes, for a Fluent dialog or
 * drawer opened from its `open` prop, which has no trigger to send focus back to. When that control
 * left the page, `onOpenerGone` decides where focus goes.
 */
export function useReturnFocus(open: boolean, onOpenerGone?: () => void): void {
  const returnFocusTo = useRef<HTMLElement | null>(null)
  // Read on close, so the latest callback is kept without re-running the effect below.
  const openerGone = useRef(onOpenerGone)
  useLayoutEffect(() => {
    openerGone.current = onOpenerGone
  })
  useLayoutEffect(() => {
    if (open) {
      returnFocusTo.current = document.activeElement instanceof HTMLElement ? document.activeElement : null
      return
    }
    const opener = returnFocusTo.current
    returnFocusTo.current = null
    if (opener?.isConnected) {
      opener.focus()
    } else if (opener) {
      openerGone.current?.()
    }
  }, [open])
}
