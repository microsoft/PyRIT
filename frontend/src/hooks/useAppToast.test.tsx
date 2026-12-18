import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Button, FluentProvider, webLightTheme } from '@fluentui/react-components'

import AppToaster from '@/components/Layout/AppToaster'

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
    <FluentProvider theme={webLightTheme}>
      <CopyButton />
      <AppToaster />
    </FluentProvider>,
  )
  return (politeness: 'polite' | 'assertive') => document.querySelector(`[aria-live="${politeness}"]`)
}

describe('useAppToast', () => {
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
})
