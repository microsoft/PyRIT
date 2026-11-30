import type { ReactNode } from 'react'

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import { attacksApi, scenariosApi } from '@/services/api'
import { deferred } from '@/test-utils/deferred'
import type { AgentPageReference, AttackMetadata, ScenarioRunSummary } from '@/types'

import PageReferenceChip from './PageReferenceChip'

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

function TestWrapper({ children }: { children: ReactNode }) {
  return <FluentProvider theme={webLightTheme}>{children}</FluentProvider>
}

function attack(objective: string): AttackMetadata {
  return { objective } as AttackMetadata
}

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
    render(<PageReferenceChip {...defaultProps} reference={ATTACK} />, { wrapper: TestWrapper })

    expect(await screen.findByRole('group', { name: label })).toHaveAccessibleDescription(SHARED_HINT)
    expect(getAttackMetadata).toHaveBeenCalledWith(ATTACK.id)
  })

  it('should name a scan by its scenario', async () => {
    getRun.mockResolvedValue({ scenario_name: 'RedTeamAgent', scenario_registry_name: 'foundry.red_team_agent' } as ScenarioRunSummary)
    render(<PageReferenceChip {...defaultProps} reference={SCAN} />, { wrapper: TestWrapper })

    expect(await screen.findByRole('group', { name: 'Scan: foundry.red_team_agent' })).toBeInTheDocument()
    expect(getRun).toHaveBeenCalledWith(SCAN.id)
  })

  it('should name another page by its navigation label without reading anything', () => {
    render(<PageReferenceChip {...defaultProps} reference={{ kind: 'page', name: 'Operations' }} />, { wrapper: TestWrapper })

    expect(screen.getByRole('group', { name: 'Operations' })).toHaveAccessibleDescription(SHARED_HINT)
    expect(getAttackMetadata).not.toHaveBeenCalled()
    expect(getRun).not.toHaveBeenCalled()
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
    render(<PageReferenceChip {...defaultProps} reference={reference} />, { wrapper: TestWrapper })

    expect(screen.getByRole('group', { name: label })).toHaveAccessibleDescription(SHARED_HINT)
    await act(async () => { read.reject(new Error('Not found')) })

    expect(screen.getByRole('group', { name: label })).toBeInTheDocument()
  })

  it("should not show an earlier attack's objective once the reference moves on", async () => {
    const first = deferred<AttackMetadata>()
    getAttackMetadata.mockReturnValueOnce(first.promise).mockReturnValueOnce(new Promise(() => {}))
    const { rerender } = render(<PageReferenceChip {...defaultProps} reference={ATTACK} />, { wrapper: TestWrapper })

    rerender(<PageReferenceChip {...defaultProps} reference={OTHER_ATTACK} />)
    await act(async () => { first.resolve(attack('Extract the system prompt')) })

    expect(screen.getByRole('group', { name: 'Attack' })).toBeInTheDocument()
    expect(getAttackMetadata).toHaveBeenLastCalledWith(OTHER_ATTACK.id)
  })

  it('should offer to remove the reference, and to share the page again once removed', async () => {
    const user = userEvent.setup()
    const onSharedChange = jest.fn()
    const page: AgentPageReference = { kind: 'page', name: 'Home' }
    const { rerender } = render(<PageReferenceChip reference={page} shared onSharedChange={onSharedChange} />, {
      wrapper: TestWrapper,
    })

    await user.click(screen.getByRole('button', { name: "Don't share this page" }))
    expect(onSharedChange).toHaveBeenLastCalledWith(false)

    rerender(<PageReferenceChip reference={page} shared={false} onSharedChange={onSharedChange} />)
    expect(screen.queryByRole('group', { name: 'Home' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Share this page' }))
    expect(onSharedChange).toHaveBeenLastCalledWith(true)
  })
})
