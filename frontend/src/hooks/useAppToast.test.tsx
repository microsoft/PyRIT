import { createRef, useRef } from 'react'

import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Button } from '@fluentui/react-components'
import { MemoryRouter } from 'react-router'

import AgentPaneDrawer from '@/components/Agent/AgentPaneDrawer'
import AppToaster from '@/components/Layout/AppToaster'
import { saveAgentPane } from '@/test-utils/agentFixtures'
import { AgentPaneProviders } from '@/test-utils/agentPane'
import { mockAppWidth, mockElementWidth } from '@/test-utils/layout'
import type { AgentPanePreferences } from '@/types'

import { useAgentPane } from './useAgentPane'
import { useAppToast } from './useAppToast'
import { useElementWidthObserver } from './useMeasuredElement'

function CopyButton() {
  const showToast = useAppToast()
  const workspaceRef = useRef<HTMLDivElement>(null)
  const { setWorkspace } = useAgentPane()
  useElementWidthObserver(workspaceRef, setWorkspace)
  return (
    <div ref={workspaceRef}>
      <Button onClick={() => { showToast('Copied') }}>Copy</Button>
      <Button onClick={() => { showToast("Couldn't copy", 'error') }}>Fail</Button>
    </div>
  )
}

function renderWithToaster() {
  render(
    <AgentPaneProviders>
      <CopyButton />
      <AppToaster />
    </AgentPaneProviders>,
  )
  return (politeness: 'polite' | 'assertive') => document.querySelector(`[aria-live="${politeness}"]`)
}

describe('useAppToast', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    window.localStorage.clear()
  })

  afterEach(() => {
    jest.restoreAllMocks()
  })

  it('shows the title in the app toaster', async () => {
    const user = userEvent.setup()
    renderWithToaster()

    expect(screen.queryByText('Copied')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Copy' }))

    expect(await screen.findByText('Copied')).toBeInTheDocument()
  })

  it('announces a confirmation politely', async () => {
    const user = userEvent.setup()
    const liveRegion = renderWithToaster()

    await user.click(screen.getByRole('button', { name: 'Copy' }))

    await waitFor(() => { expect(liveRegion('polite')).toHaveTextContent('Copied') })
    expect(liveRegion('assertive')).toBeEmptyDOMElement()
  })

  it('announces an error assertively', async () => {
    const user = userEvent.setup()
    const liveRegion = renderWithToaster()

    await user.click(screen.getByRole('button', { name: 'Fail' }))

    await waitFor(() => { expect(liveRegion('assertive')).toHaveTextContent("Couldn't copy") })
    expect(liveRegion('polite')).toBeEmptyDOMElement()
  })

  it.each<[string, Partial<AgentPanePreferences>, number, string]>([
    ['docked open', { open: true, width: 400 }, 1280, '416px'],
    ['wider than the saved width', { open: true, width: 240 }, 1440, '316px'],
    ['closed', { open: false, width: 400 }, 1280, '20px'],
    ['open over the page', { open: true, width: 400 }, 750, '20px'],
  ])('keeps toasts clear of the Agent pane when it is %s', async (
    _state: string, agentPane: Partial<AgentPanePreferences>, appWidth: number, right: string,
  ) => {
    const user = userEvent.setup()
    mockAppWidth(appWidth)
    saveAgentPane(agentPane)
    renderWithToaster()

    await user.click(screen.getByRole('button', { name: 'Copy' }))

    expect(await screen.findByText('Copied')).toBeInTheDocument()
    expect(screen.getByRole('list')).toHaveStyle({ right })
  })

  it('keeps an existing toast beside the pane as the workspace narrows', async () => {
    const user = userEvent.setup()
    mockAppWidth(900)
    const resize = mockElementWidth(1000)
    saveAgentPane({ open: true, width: 600 })
    renderWithToaster()
    await user.click(screen.getByRole('button', { name: 'Copy' }))
    await screen.findByText('Copied')
    expect(screen.getByRole('list')).toHaveStyle({ right: '616px' })

    resize(676)

    expect(screen.getByRole('list')).toHaveStyle({ right: '372px' })
  })

  it('measures the replacement workspace after the layout remounts', async () => {
    const user = userEvent.setup()
    mockAppWidth(1280)
    mockElementWidth(1100)
    saveAgentPane({ open: true, width: 600 })
    const layout = (key: string) => (
      <AgentPaneProviders>
        <CopyButton key={key} />
        <AppToaster />
      </AgentPaneProviders>
    )
    const { rerender } = render(layout('initial'))
    mockElementWidth(676)
    rerender(layout('replacement'))
    await user.click(screen.getByRole('button', { name: 'Copy' }))
    await screen.findByText('Copied')
    expect(screen.getByRole('list')).toHaveStyle({ right: '372px' })
  })

  it('moves the toast with the docked pane before a drag is released', async () => {
    const user = userEvent.setup()
    mockAppWidth(1280)
    saveAgentPane({ open: true, width: 400 })
    render(
      <AgentPaneProviders>
        <MemoryRouter>
          <CopyButton />
          <AppToaster />
          <AgentPaneDrawer returnFocusRef={createRef<HTMLButtonElement>()}>Agent</AgentPaneDrawer>
        </MemoryRouter>
      </AgentPaneProviders>,
    )
    await user.click(screen.getByRole('button', { name: 'Copy' }))
    await screen.findByText('Copied')
    const handle = screen.getByRole('separator', { name: 'Agent pane width' })
    handle.setPointerCapture = jest.fn()
    await user.pointer([
      { keys: '[MouseLeft>]', target: handle, coords: { clientX: 500 } },
      { target: handle, coords: { clientX: 420 } },
    ])

    expect(handle).toHaveAttribute('aria-valuenow', '480')
    expect(screen.getByRole('list')).toHaveStyle({ right: '496px' })
    await user.pointer({ keys: '[/MouseLeft]', target: handle })
  })
})
