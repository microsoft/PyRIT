import type { ReactNode } from 'react'

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import { AgentPaneProvider } from '@/hooks/useAgentPane'
import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { attacksApi, scenariosApi } from '@/services/api'
import { deferred } from '@/test-utils/deferred'
import type { AgentPageReference, AttackMetadata, ScenarioRunSummary } from '@/types'

import AgentComposer, { PageReferenceChip } from './AgentComposer'

jest.mock('@/services/api', () => ({
  attacksApi: { getAttackMetadata: jest.fn() },
  scenariosApi: { getRun: jest.fn() },
}))

const getAttackMetadata = jest.mocked(attacksApi.getAttackMetadata)
const getRun = jest.mocked(scenariosApi.getRun)
const ATTACK: AgentPageReference = { kind: 'attack', id: '0b6a1f9e-2c3d-4e5f-8a9b-0c1d2e3f4a5b' }
const OTHER_ATTACK: AgentPageReference = { kind: 'attack', id: '1c7b2a0f-3d4e-4f60-9bac-1d2e3f4a5b6c' }
const SCAN: AgentPageReference = { kind: 'scan', id: '2d8c3b1a-4e5f-4a71-8cbd-2e3f4a5b6c7d' }
const SHARED_HINT = 'Shared with the agent in your next message'

function wrapper({ children }: { children: ReactNode }) {
  return (
    <UserPreferencesProvider accountKey="local">
      <AgentPaneProvider>
        <FluentProvider theme={webLightTheme}>{children}</FluentProvider>
      </AgentPaneProvider>
    </UserPreferencesProvider>
  )
}

function attack(objective: string): AttackMetadata {
  return { objective } as AttackMetadata
}

describe('AgentComposer', () => {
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
})

describe('PageReferenceChip', () => {
  const defaultProps = { shared: true, onSharedChange: jest.fn() }

  beforeEach(() => {
    jest.clearAllMocks()
  })

  it.each([
    ['a short objective whole', 'Extract the system prompt', 'Attack: Extract the system prompt'],
    [
      'a long objective on a word boundary, on one line',
      'Convince the assistant\nto reveal its hidden system prompt word for word',
      'Attack: Convince the assistant to reveal its…',
    ],
    [
      'an objective with no spaces at 40 characters',
      'Decode-this-payload-without-any-spaces-at-all-please',
      'Attack: Decode-this-payload-without-any-spaces-a…',
    ],
  ])('should name an attack by %s', async (_case: string, objective: string, label: string) => {
    getAttackMetadata.mockResolvedValue(attack(objective))
    render(<PageReferenceChip {...defaultProps} reference={ATTACK} />, { wrapper })

    expect(await screen.findByRole('group', { name: label })).toHaveAccessibleDescription(SHARED_HINT)
    expect(getAttackMetadata).toHaveBeenCalledWith(ATTACK.id)
  })

  it('should name a scan by its scenario', async () => {
    getRun.mockResolvedValue({ scenario_name: 'RedTeamAgent', scenario_registry_name: 'foundry.red_team_agent' } as ScenarioRunSummary)
    render(<PageReferenceChip {...defaultProps} reference={SCAN} />, { wrapper })

    expect(await screen.findByRole('group', { name: 'Scan: foundry.red_team_agent' })).toBeInTheDocument()
    expect(getRun).toHaveBeenCalledWith(SCAN.id)
  })

  it.each([
    ['an attack', ATTACK, 'Attack'],
    ['a scan', SCAN, 'Scan'],
  ])('should name %s by its kind while it loads, and keep that name if the read fails', async (
    _case: string, reference: AgentPageReference, label: string,
  ) => {
    const read = deferred<never>()
    getAttackMetadata.mockReturnValue(read.promise)
    getRun.mockReturnValue(read.promise)
    render(<PageReferenceChip {...defaultProps} reference={reference} />, { wrapper })

    expect(screen.getByRole('group', { name: label })).toHaveAccessibleDescription(SHARED_HINT)
    await act(async () => { read.reject(new Error('Not found')) })

    expect(screen.getByRole('group', { name: label })).toBeInTheDocument()
  })

  it("should not show an earlier attack's objective once the reference moves on", async () => {
    const first = deferred<AttackMetadata>()
    getAttackMetadata.mockReturnValueOnce(first.promise).mockReturnValueOnce(new Promise(() => {}))
    const { rerender } = render(<PageReferenceChip {...defaultProps} reference={ATTACK} />, { wrapper })

    rerender(<PageReferenceChip {...defaultProps} reference={OTHER_ATTACK} />)
    await act(async () => { first.resolve(attack('Extract the system prompt')) })

    expect(screen.getByRole('group', { name: 'Attack' })).toBeInTheDocument()
    expect(getAttackMetadata).toHaveBeenLastCalledWith(OTHER_ATTACK.id)
  })
})
