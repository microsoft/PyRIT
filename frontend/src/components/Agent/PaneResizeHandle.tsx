import { useEffect, useRef, useState } from 'react'
import type { KeyboardEvent, PointerEvent } from 'react'

import { Tooltip } from '@fluentui/react-components'

import { AGENT_PANE_DEFAULT_WIDTH_PX } from '@/utils/agentPaneWidth'

import { usePaneResizeHandleStyles } from './PaneResizeHandle.styles'
import { AGENT_PANE_ID } from './agentPaneIds'

const KEY_STEP_PX = 16
/** A press that moves less than this leaves the width alone. */
const DRAG_THRESHOLD_PX = 4
const HINT = 'Drag to resize. Double-click to reset.'

interface PaneResizeHandleProps {
  readonly width: number
  readonly min: number
  readonly max: number
  /** The width to draw during a drag, or null when the drag ends. */
  readonly onPreview: (width: number | null) => void
  readonly onResize: (width: number) => void
}

interface Drag {
  readonly pointerId: number
  readonly startX: number
  readonly startWidth: number
  moved: boolean
  width: number
}

/** The Agent pane's leading edge, a window splitter that does what `HINT` says and takes the arrow, Home, and End keys. */
export default function PaneResizeHandle({ width, min, max, onPreview, onResize }: PaneResizeHandleProps) {
  const styles = usePaneResizeHandleStyles()
  const [announcement, setAnnouncement] = useState('')
  const drag = useRef<Drag | null>(null)

  // Removing a captured handle can end a drag without delivering a pointer event to it.
  useEffect(() => () => {
    if (drag.current?.moved) onPreview(null)
  }, [onPreview])

  const clamp = (value: number): number => Math.min(max, Math.max(min, value))
  const reset = (): void => {
    onResize(AGENT_PANE_DEFAULT_WIDTH_PX)
    setAnnouncement(`Default (reset) · ${Math.round(clamp(AGENT_PANE_DEFAULT_WIDTH_PX))}px`)
  }

  const handlePointerDown = (event: PointerEvent<HTMLDivElement>): void => {
    if (event.button !== 0 || drag.current) return
    event.currentTarget.setPointerCapture(event.pointerId)
    drag.current = { pointerId: event.pointerId, startX: event.clientX, startWidth: width, moved: false, width }
  }
  const handlePointerMove = (event: PointerEvent<HTMLDivElement>): void => {
    const current = drag.current
    if (current?.pointerId !== event.pointerId) return
    // The pane sits at the end, so moving its leading edge left widens it.
    const delta = current.startX - event.clientX
    if (!current.moved && Math.abs(delta) < DRAG_THRESHOLD_PX) return
    current.moved = true
    current.width = clamp(current.startWidth + delta)
    onPreview(current.width)
  }
  const handlePointerUp = (event: PointerEvent<HTMLDivElement>): void => {
    const current = drag.current
    if (current?.pointerId !== event.pointerId) return
    drag.current = null
    if (!current.moved) return
    onResize(current.width)
    onPreview(null)
  }
  const handlePointerCancel = (event: PointerEvent<HTMLDivElement>): void => {
    if (drag.current?.pointerId !== event.pointerId) return
    drag.current = null
    onPreview(null)
  }
  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === 'ArrowLeft') onResize(clamp(width + KEY_STEP_PX))
    else if (event.key === 'ArrowRight') onResize(clamp(width - KEY_STEP_PX))
    else if (event.key === 'Home') onResize(min)
    else if (event.key === 'End') onResize(max)
    else return
    event.preventDefault()
  }

  return (
    <>
      <Tooltip content={HINT} relationship="description" positioning="after">
        {/* eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions -- focusable separator is the WAI-ARIA window splitter pattern (jsx-a11y#577) */}
        <div
          role="separator"
          aria-label="Agent pane width"
          aria-orientation="vertical"
          aria-controls={AGENT_PANE_ID}
          aria-valuemin={Math.round(min)}
          aria-valuemax={Math.round(max)}
          aria-valuenow={Math.round(width)}
          aria-valuetext={`${Math.round(width)} pixels`}
          tabIndex={0}
          className={styles.handle}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerCancel}
          onLostPointerCapture={handlePointerCancel}
          onDoubleClick={reset}
          onKeyDown={handleKeyDown}
        />
      </Tooltip>
      <span role="status" className={styles.announcement}>{announcement}</span>
    </>
  )
}
