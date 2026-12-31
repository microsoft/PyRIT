import { useState } from 'react'

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { act, fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import PaneResizeHandle from './PaneResizeHandle'

const HINT = 'Drag to resize. Double-click to reset.'

interface HarnessProps {
  readonly initialWidth?: number
  readonly max?: number
  readonly onPreview?: (width: number | null) => void
  readonly onResize?: (width: number) => void
}

/** Saves what the handle asks for and draws it within the bounds, as the drawer does. */
function Harness({ initialWidth = 390, max = 600, onPreview = jest.fn(), onResize = jest.fn() }: HarnessProps) {
  const [saved, setSaved] = useState(initialWidth)
  return (
    <FluentProvider theme={webLightTheme}>
      <PaneResizeHandle width={Math.min(max, Math.max(300, saved))} min={300} max={max} onPreview={onPreview}
        onResize={(width: number) => { onResize(width); setSaved(width) }} />
    </FluentProvider>
  )
}

function handle(): HTMLElement {
  return screen.getByRole('separator', { name: 'Agent pane width' })
}

describe('PaneResizeHandle', () => {
  const setPointerCapture = Element.prototype.setPointerCapture

  beforeAll(() => {
    // jsdom doesn't implement pointer capture.
    Element.prototype.setPointerCapture = jest.fn()
  })

  afterAll(() => {
    Element.prototype.setPointerCapture = setPointerCapture
  })

  beforeEach(() => {
    jest.useFakeTimers()
  })

  afterEach(() => {
    jest.runOnlyPendingTimers()
    jest.useRealTimers()
  })

  it('should describe the width and how to change it', () => {
    render(<Harness />)

    for (const [name, value] of Object.entries({
      'aria-orientation': 'vertical', 'aria-controls': 'agent-pane', 'aria-valuemin': '300', 'aria-valuemax': '600',
      'aria-valuenow': '390', 'aria-valuetext': '390 pixels', tabindex: '0',
    })) expect(handle()).toHaveAttribute(name, value)
    expect(handle()).toHaveAccessibleDescription(HINT)
  })

  it('should preview a drag within the bounds and save it on release', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    const onPreview = jest.fn()
    const onResize = jest.fn()
    render(<Harness onPreview={onPreview} onResize={onResize} />)

    await user.pointer([
      { keys: '[MouseLeft>]', target: handle(), coords: { clientX: 500 } },
      { target: handle(), coords: { clientX: 420 } },
    ])
    expect(onPreview).toHaveBeenLastCalledWith(470)
    expect(onResize).not.toHaveBeenCalled()

    await user.pointer([
      { target: handle(), coords: { clientX: 100 } },
      { keys: '[/MouseLeft]', target: handle() },
    ])

    expect(onResize.mock.calls).toEqual([[600]])
    expect(onPreview).toHaveBeenLastCalledWith(null)
    expect(handle()).toHaveAttribute('aria-valuenow', '600')
  })

  it.each(['unmount', 'lostpointercapture', 'pointercancel'])('discards the preview on %s', async (end: string) => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    const onPreview = jest.fn()
    const onResize = jest.fn()
    const { unmount } = render(<Harness onPreview={onPreview} onResize={onResize} />)
    await user.pointer([
      { keys: '[MouseLeft>]', target: handle(), coords: { clientX: 500 } },
      { target: handle(), coords: { clientX: 450 } },
    ])
    expect(onPreview).toHaveBeenLastCalledWith(440)

    if (end === 'unmount') {
      unmount()
    } else {
      // jsdom's Event constructor ignores pointerId. user-event uses 1 for the mouse.
      fireEvent(handle(), Object.assign(new Event(end, { bubbles: true }), { pointerId: 1 }))
      await user.pointer({ keys: '[/MouseLeft]', target: handle() })
    }

    expect(onPreview).toHaveBeenLastCalledWith(null)
    expect(onResize).not.toHaveBeenCalled()
  })

  it('should leave the width alone after a click that moves less than 4px', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    const onPreview = jest.fn()
    const onResize = jest.fn()
    render(<Harness onPreview={onPreview} onResize={onResize} />)

    await user.pointer([
      { keys: '[MouseLeft>]', target: handle(), coords: { clientX: 500 } },
      { target: handle(), coords: { clientX: 497 } },
      { keys: '[/MouseLeft]', target: handle() },
    ])
    await act(async () => { jest.advanceTimersByTime(1000) })

    expect(onPreview).not.toHaveBeenCalledWith(expect.any(Number))
    expect(onResize).not.toHaveBeenCalled()
    expect(handle()).toHaveAttribute('aria-valuenow', '390')
  })

  it('should reset to Default on a double-click', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    const onResize = jest.fn()
    render(<Harness initialWidth={520} onResize={onResize} />)

    await user.dblClick(handle())

    expect(onResize.mock.calls).toEqual([[390]])
    expect(handle()).toHaveAttribute('aria-valuenow', '390')
    expect(screen.getByRole('status')).toHaveTextContent('Default (reset) · 390px')
  })

  it('should fine-tune with the arrow keys, go to the bounds with Home and End, and ignore Enter and Space', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    render(<Harness initialWidth={590} />)
    handle().focus()

    await user.keyboard('{ArrowLeft}')
    expect(handle()).toHaveAttribute('aria-valuenow', '600')
    await user.keyboard('{ArrowRight}')
    expect(handle()).toHaveAttribute('aria-valuenow', '584')
    await user.keyboard('{Home}')
    expect(handle()).toHaveAttribute('aria-valuenow', '300')
    await user.keyboard('{End}')
    expect(handle()).toHaveAttribute('aria-valuenow', '600')

    await user.keyboard('{Enter} ')
    expect(handle()).toHaveAttribute('aria-valuenow', '600')
  })
})
