import { useEffect, useRef, useState } from 'react'
import type { KeyboardEvent, MouseEvent, PointerEvent } from 'react'

import { Tooltip } from '@fluentui/react-components'

import { AGENT_PANE_DEFAULT_WIDTH_PX } from '@/utils/agentPaneWidth'

import { usePaneResizeHandleStyles } from './PaneResizeHandle.styles'
import { AGENT_PANE_ID } from './agentPaneIds'

const WIDTH_STEPS = [
  ['Narrow', 300],
  ['Default', AGENT_PANE_DEFAULT_WIDTH_PX],
  ['Wide', 520],
] as const
const KEY_STEP_PX = 16
/** A press that moves less than this is a click. */
const DRAG_THRESHOLD_PX = 4
/** A click waits this long for a second click, which resets instead of stepping. */
const DOUBLE_CLICK_WAIT_MS = 300
const HINT = 'Drag to resize · Click: next width · Double-click: reset · Enter steps, arrows fine-tune'

interface PaneResizeHandleProps {
  /** The width the pane is drawn at. */
  readonly width: number
  readonly min: number
  readonly max: number
  /** The width to draw during a drag, or null when the drag ends. */
  readonly onPreview: (width: number | null) => void
  /** Saves a new width. */
  readonly onResize: (width: number) => void
}

interface Drag {
  readonly pointerId: number
  readonly startX: number
  readonly startWidth: number
  moved: boolean
  width: number
}

/**
 * The Agent pane's leading edge. Drag it to resize; click to step through Narrow, Default, and
 * Wide; double-click to reset; Enter or Space steps and the arrow keys move 16px.
 */
export default function PaneResizeHandle({ width, min, max, onPreview, onResize }: PaneResizeHandleProps) {
  const styles = usePaneResizeHandleStyles()
  const [announcement, setAnnouncement] = useState('')
  const drag = useRef<Drag | null>(null)
  const dragEnded = useRef(false)
  const pendingStep = useRef<number | undefined>(undefined)

  useEffect(() => () => { window.clearTimeout(pendingStep.current) }, [])

  const clamp = (value: number): number => Math.min(max, Math.max(min, value))
  const applyStep = (label: string, stepWidth: number): void => {
    onResize(stepWidth)
    setAnnouncement(`${label} · ${Math.round(clamp(stepWidth))}px`)
  }
  const step = (): void => {
    const [label, stepWidth] = WIDTH_STEPS.find(([, candidate]) => Math.min(candidate, max) > width + 1) ?? WIDTH_STEPS[0]
    applyStep(label, stepWidth)
  }

  const handlePointerDown = (event: PointerEvent<HTMLDivElement>): void => {
    if (event.button !== 0) return
    event.currentTarget.setPointerCapture(event.pointerId)
    dragEnded.current = false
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
    dragEnded.current = true
    onResize(current.width)
    onPreview(null)
  }
  const handlePointerCancel = (): void => {
    drag.current = null
    onPreview(null)
  }
  const handleClick = (event: MouseEvent<HTMLDivElement>): void => {
    if (dragEnded.current) {
      dragEnded.current = false
      return
    }
    window.clearTimeout(pendingStep.current)
    if (event.detail >= 2) {
      applyStep('Default (reset)', AGENT_PANE_DEFAULT_WIDTH_PX)
      return
    }
    pendingStep.current = window.setTimeout(step, DOUBLE_CLICK_WAIT_MS)
  }
  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === 'Enter' || event.key === ' ') step()
    else if (event.key === 'ArrowLeft') onResize(clamp(width + KEY_STEP_PX))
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
          onClick={handleClick}
          onKeyDown={handleKeyDown}
        />
      </Tooltip>
      <span role="status" className={styles.announcement}>{announcement}</span>
    </>
  )
}
