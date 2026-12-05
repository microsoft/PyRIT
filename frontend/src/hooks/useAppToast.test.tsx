import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Button, FluentProvider, webLightTheme } from '@fluentui/react-components'

import AppToaster from '@/components/Layout/AppToaster'

import { useAppToast } from './useAppToast'

function CopyButton() {
  const showToast = useAppToast()
  return <Button onClick={() => { showToast('Copied') }}>Copy</Button>
}

describe('useAppToast', () => {
  it('shows the title in the app toaster', async () => {
    const user = userEvent.setup()
    render(
      <FluentProvider theme={webLightTheme}>
        <CopyButton />
        <AppToaster />
      </FluentProvider>,
    )

    expect(screen.queryByText('Copied')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Copy' }))

    expect(await screen.findByText('Copied')).toBeInTheDocument()
  })
})
