import type { ReactNode } from 'react'

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import { AgentPaneProvider } from '@/hooks/useAgentPane'
import { UserPreferencesProvider } from '@/hooks/useUserPreferences'

import AgentComposer from './AgentComposer'

function wrapper({ children }: { children: ReactNode }) {
  return (
    <UserPreferencesProvider accountKey="local">
      <AgentPaneProvider>
        <FluentProvider theme={webLightTheme}>{children}</FluentProvider>
      </AgentPaneProvider>
    </UserPreferencesProvider>
  )
}

describe('AgentComposer', () => {
  it('should disable Send to agent with a one-line reason that describes both controls', async () => {
    const user = userEvent.setup()
    const onSend = jest.fn()
    render(<AgentComposer sendBlockedReason="The agent is unavailable. Your draft is kept." onSend={onSend} />, { wrapper })
    const messageBox = screen.getByRole('textbox', { name: 'Message the agent' })
    const send = screen.getByRole('button', { name: 'Send to agent' })

    await user.type(messageBox, 'Find datasets')
    await user.click(send)
    await user.type(messageBox, '{Enter}')

    expect(send).toHaveAttribute('aria-disabled', 'true')
    expect(send).toHaveAccessibleDescription('The agent is unavailable. Your draft is kept.')
    expect(messageBox).toHaveAccessibleDescription('The agent is unavailable. Your draft is kept.')
    expect(messageBox).toHaveValue('Find datasets')
    expect(onSend).not.toHaveBeenCalled()
  })

  it('should send with Enter or the button, and add a line with Shift+Enter', async () => {
    const user = userEvent.setup()
    const onSend = jest.fn()
    render(<AgentComposer sendBlockedReason={null} onSend={onSend} />, { wrapper })
    const messageBox = screen.getByRole('textbox', { name: 'Message the agent' })
    const send = screen.getByRole('button', { name: 'Send to agent' })
    expect(send).toHaveAttribute('aria-disabled', 'true')
    expect(messageBox).toHaveAccessibleDescription('Type a message to send.')

    await user.type(messageBox, '   {Enter}')
    expect(messageBox).toHaveAccessibleDescription('Type a message to send.')
    expect(onSend).not.toHaveBeenCalled()
    await user.clear(messageBox)

    await user.type(messageBox, 'First line{Shift>}{Enter}{/Shift}Second line')
    expect(messageBox).toHaveValue('First line\nSecond line')
    expect(messageBox).toHaveAccessibleDescription('Enter sends; Shift+Enter adds a line.')
    expect(send).not.toHaveAttribute('aria-disabled')
    expect(onSend).not.toHaveBeenCalled()

    await user.type(messageBox, '{Enter}')
    expect(onSend).toHaveBeenCalledTimes(1)
    expect(messageBox).toHaveValue('First line\nSecond line')

    await user.click(send)
    expect(onSend).toHaveBeenCalledTimes(2)
  })

  it('should replace Send with Stop while the agent replies, and not send on Enter', async () => {
    const user = userEvent.setup()
    const onSend = jest.fn()
    const onStop = jest.fn()
    render(<AgentComposer sendBlockedReason={null} onSend={onSend} responding onStop={onStop} />, { wrapper })
    const messageBox = screen.getByRole('textbox', { name: 'Message the agent' })

    await user.type(messageBox, 'Next question{Enter}')
    await user.click(screen.getByRole('button', { name: 'Stop' }))

    expect(screen.queryByRole('button', { name: 'Send to agent' })).not.toBeInTheDocument()
    expect(messageBox).toHaveAccessibleDescription('Stop ends only this reply.')
    expect(messageBox).toHaveValue('Next question')
    expect(onSend).not.toHaveBeenCalled()
    expect(onStop).toHaveBeenCalledTimes(1)
  })
})
