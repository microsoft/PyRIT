import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Button } from '@fluentui/react-components'

import AppToaster from '@/components/Layout/AppToaster'
import { saveAgentPane } from '@/test-utils/agentFixtures'
import { AgentPaneProviders } from '@/test-utils/agentPane'
import { mockAppWidth } from '@/test-utils/layout'
import type { AgentPanePreferences } from '@/types'

import { useAppToast } from './useAppToast'

function CopyButton() {
  const showToast = useAppToast()
  return (
    <>
      <Button onClick={() => { showToast('Copied') }}>Copy</Button>
      <Button onClick={() => { showToast("Couldn't copy", 'error') }}>Fail</Button>
    </>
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
})
