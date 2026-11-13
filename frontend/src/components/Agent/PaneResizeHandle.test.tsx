import { useState } from 'react'

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import PaneResizeHandle from './PaneResizeHandle'

const HINT = 'Drag to resize · Click: next width · Double-click: reset · Enter steps, arrows fine-tune'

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

async function finishClick(): Promise<void> {
  await act(async () => { jest.advanceTimersByTime(300) })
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

    expect(handle()).toHaveAttribute('aria-orientation', 'vertical')
    expect(handle()).toHaveAttribute('aria-controls', 'agent-pane')
    expect(handle()).toHaveAttribute('aria-valuemin', '300')
    expect(handle()).toHaveAttribute('aria-valuemax', '600')
    expect(handle()).toHaveAttribute('aria-valuenow', '390')
    expect(handle()).toHaveAttribute('aria-valuetext', '390 pixels')
    expect(handle()).toHaveAttribute('tabindex', '0')
    expect(handle()).toHaveAccessibleDescription(HINT)
  })

  it('should preview a drag within the bounds and save it on release without stepping', async () => {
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
    await finishClick()

    expect(onResize.mock.calls).toEqual([[600]])
    expect(onPreview).toHaveBeenLastCalledWith(null)
    expect(handle()).toHaveAttribute('aria-valuenow', '600')
  })

  it('should treat a press that moves less than 4px as a click', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    const onPreview = jest.fn()
    render(<Harness onPreview={onPreview} />)

    await user.pointer([
      { keys: '[MouseLeft>]', target: handle(), coords: { clientX: 500 } },
      { target: handle(), coords: { clientX: 497 } },
      { keys: '[/MouseLeft]', target: handle() },
    ])
    await finishClick()

    expect(onPreview).not.toHaveBeenCalledWith(expect.any(Number))
    expect(handle()).toHaveAttribute('aria-valuenow', '520')
  })

  it('should step through Narrow, Default, and Wide on each click, then wrap', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    render(<Harness />)

    await user.click(handle())
    expect(handle()).toHaveAttribute('aria-valuenow', '390')
    await finishClick()
    expect(handle()).toHaveAttribute('aria-valuenow', '520')
    expect(screen.getByRole('status')).toHaveTextContent('Wide · 520px')

    await user.click(handle())
    await finishClick()
    expect(handle()).toHaveAttribute('aria-valuenow', '300')
    expect(screen.getByRole('status')).toHaveTextContent('Narrow · 300px')

    await user.click(handle())
    await finishClick()
    expect(handle()).toHaveAttribute('aria-valuenow', '390')
    expect(screen.getByRole('status')).toHaveTextContent('Default · 390px')
  })

  it('should announce the width a step can reach when space is short', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    const onResize = jest.fn()
    render(<Harness max={450} onResize={onResize} />)

    await user.click(handle())
    await finishClick()
    expect(onResize).toHaveBeenLastCalledWith(520)
    expect(handle()).toHaveAttribute('aria-valuenow', '450')
    expect(screen.getByRole('status')).toHaveTextContent('Wide · 450px')

    await user.click(handle())
    await finishClick()
    expect(screen.getByRole('status')).toHaveTextContent('Narrow · 300px')
  })

  it('should reset to Default on a double-click without stepping first', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    const onResize = jest.fn()
    render(<Harness initialWidth={520} onResize={onResize} />)

    await user.dblClick(handle())
    await finishClick()

    expect(onResize.mock.calls).toEqual([[390]])
    expect(handle()).toHaveAttribute('aria-valuenow', '390')
    expect(screen.getByRole('status')).toHaveTextContent('Default (reset) · 390px')
  })

  it('should fine-tune with the arrow keys and step with Enter or Space', async () => {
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

    await user.keyboard('{Enter}')
    expect(handle()).toHaveAttribute('aria-valuenow', '300')
    expect(screen.getByRole('status')).toHaveTextContent('Narrow · 300px')
    await user.keyboard(' ')
    expect(handle()).toHaveAttribute('aria-valuenow', '390')
  })
})
