import type { ComponentProps, ReactNode } from 'react'

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import { AgentPaneProvider } from '@/hooks/useAgentPane'
import { useAgentStatus } from '@/hooks/useAgentStatus'
import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { agentApi } from '@/services/api'
import { makeTarget } from '@/test-utils/targetFixtures'
import type { AgentStatus, TargetInstance } from '@/types'
import { readUserPreferences } from '@/utils/userPreferences'

import AgentPane from './AgentPane'

jest.mock('@/services/api', () => ({
  agentApi: { getStatus: jest.fn() },
}))

const getStatus = jest.mocked(agentApi.getStatus)
const COPILOT = makeTarget({ target_registry_name: 'copilot', target_type: 'GitHubCopilotTarget', model_name: 'gpt-5-mini' })
const CHAT = makeTarget({ target_registry_name: 'chat', model_name: 'gpt-4o' })
const IMAGE = makeTarget({ target_registry_name: 'image', target_type: 'OpenAIImageTarget' })
const PRINTER = makeTarget({ target_registry_name: 'printer', target_type: 'TextTarget' })
const NOT_READY = "This Co-PyRIT server can't run agent conversations yet."
const UNAVAILABLE_HINT = 'The agent is unavailable. Your draft is kept.'
const STATUS: AgentStatus = {
  available: false,
  unavailable_reason: NOT_READY,
  eligible_target_names: ['chat', 'copilot'],
  excluded_targets: [{ name: 'image', reason: 'Only GitHub Copilot, OpenAI chat, and OpenAI Responses targets can act as the agent.' }],
}

function wrapper({ children }: { children: ReactNode }) {
  return (
    <UserPreferencesProvider accountKey="local">
      <AgentPaneProvider>
        <FluentProvider theme={webLightTheme}>{children}</FluentProvider>
      </AgentPaneProvider>
    </UserPreferencesProvider>
  )
}

interface PaneOptions {
  targets?: TargetInstance[]
  targetsLoading?: boolean
  targetsError?: string | null
}

type PaneProps = Omit<ComponentProps<typeof AgentPane>, 'agent'>

/** Reads the agent status as App does and passes it to the pane. */
function PaneWithStatus(props: PaneProps) {
  const agent = useAgentStatus(props.targets)
  return <AgentPane {...props} agent={agent} />
}

function renderPane({ targets = [COPILOT, CHAT, IMAGE], targetsLoading = false, targetsError = null }: PaneOptions = {}) {
  const onRetryTargets = jest.fn()
  const onOpenTargetSetup = jest.fn()
  const view = render(
    <PaneWithStatus targets={targets} targetsLoading={targetsLoading} targetsError={targetsError}
      onRetryTargets={onRetryTargets} onOpenTargetSetup={onOpenTargetSetup} />,
    { wrapper },
  )
  return { ...view, onRetryTargets, onOpenTargetSetup }
}

function header(): HTMLElement {
  const title = screen.getByRole('heading', { name: 'Agent' }).parentElement
  if (!title) throw new Error('The pane has no header')
  return title
}

async function waitForTargets(): Promise<HTMLElement> {
  const picker = screen.getByRole('combobox', { name: 'Agent target' })
  await waitFor(() => expect(picker).toBeEnabled())
  return picker
}

function placeholder(): string | null {
  return within(screen.getByRole('combobox', { name: 'Agent target' })).getAllByRole('option')[0].textContent
}

describe('AgentPane', () => {
  beforeEach(() => {
    localStorage.clear()
    jest.clearAllMocks()
    getStatus.mockResolvedValue(STATUS)
  })

  describe('Agent target', () => {
    it('should list only targets that can act as the agent, with help on the label', async () => {
      const user = userEvent.setup()
      renderPane()
      const picker = await waitForTargets()

      expect(within(picker).getAllByRole('option').map((option) => option.textContent)).toEqual([
        'Select a target', 'copilot (gpt-5-mini)', 'chat (gpt-4o)',
      ])
      expect(document.querySelector('[data-tour="chat-prerequisite"]')).toBeNull()
      await user.click(screen.getByRole('button', { name: /Agent target.*information/i }))
      expect(await screen.findByRole('note')).toHaveTextContent(HELP_DEFINITIONS.agentTarget)
    })

    it('should keep the target picker in the header before and after choosing', async () => {
      const user = userEvent.setup()
      renderPane()
      const picker = await waitForTargets()
      expect(within(header()).getByRole('combobox', { name: 'Agent target' })).toBe(picker)
      expect(within(header()).getByRole('button', { name: /Agent target.*information/i })).toBeInTheDocument()

      await user.selectOptions(picker, 'chat')

      expect(screen.getAllByRole('combobox', { name: 'Agent target' })).toEqual([picker])
      expect(within(within(header()).getByTestId('target-badge')).getByText('chat')).toBeInTheDocument()
      expect(picker).toHaveFocus()
      await waitFor(() => {
        expect(readUserPreferences('local').agentPane?.target).toEqual({ registryName: 'chat', identifierHash: 'chat-hash' })
      })

      await user.selectOptions(picker, 'copilot')
      expect(within(within(header()).getByTestId('target-badge')).getByText('copilot')).toBeInTheDocument()
    })

    it('should ask for a target again when the chosen one can no longer act as the agent', async () => {
      const user = userEvent.setup()
      const { rerender } = renderPane()
      await user.selectOptions(await waitForTargets(), 'chat')
      getStatus.mockResolvedValue({ ...STATUS, eligible_target_names: ['copilot'] })

      rerender(<PaneWithStatus targets={[COPILOT, CHAT]} targetsLoading={false} targetsError={null}
        onRetryTargets={jest.fn()} onOpenTargetSetup={jest.fn()} />)

      await waitFor(() => expect(within(header()).getByRole('combobox', { name: 'Agent target' })).toHaveValue(''))
      expect(within(header()).queryByTestId('target-badge')).not.toBeInTheDocument()
    })

    it('should show loading targets until both the registry and the status are read', async () => {
      getStatus.mockReturnValue(new Promise(() => {}))
      renderPane()

      expect(screen.getByRole('combobox', { name: 'Agent target' })).toBeDisabled()
      expect(placeholder()).toBe('Loading targets...')
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toBeEnabled()
    })

    it('should offer Retry targets when the target list fails, and keep the draft', async () => {
      const user = userEvent.setup()
      const { onRetryTargets } = renderPane({ targets: [], targetsError: 'Registry unavailable' })
      await user.type(screen.getByRole('textbox', { name: 'Message the agent' }), 'Unsent')

      await user.click(await screen.findByRole('button', { name: 'Retry targets' }))

      expect(screen.getByRole('combobox', { name: 'Agent target' })).toBeDisabled()
      expect(placeholder()).toBe('Targets unavailable')
      expect(onRetryTargets).toHaveBeenCalledTimes(1)
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveValue('Unsent')
    })

    it('should link to target setup when no targets are registered', async () => {
      const user = userEvent.setup()
      getStatus.mockResolvedValue({ ...STATUS, eligible_target_names: [], excluded_targets: [] })
      const { onOpenTargetSetup } = renderPane({ targets: [] })

      await user.click(await screen.findByRole('button', { name: 'Register a target' }))

      expect(placeholder()).toBe('No targets registered')
      expect(screen.queryByText(/can't act as the agent\./)).not.toBeInTheDocument()
      expect(onOpenTargetSetup).toHaveBeenCalledTimes(1)
    })

    it.each([
      [[IMAGE], "1 target can't act as the agent."],
      [[IMAGE, PRINTER], "2 targets can't act as the agent."],
    ])('should count the listed targets when none can act as the agent', async (
      targets: TargetInstance[], count: string,
    ) => {
      const user = userEvent.setup()
      getStatus.mockResolvedValue({
        ...STATUS,
        eligible_target_names: [],
        excluded_targets: [
          { name: 'image', reason: "Its target type can't run tools, so it can't act as the agent." },
          { name: 'printer', reason: "Its target type can't run tools, so it can't act as the agent." },
          { name: 'hidden', reason: 'Not listed in Co-PyRIT.' },
        ],
      })
      const { onOpenTargetSetup } = renderPane({ targets })

      expect(await screen.findByText(count)).toBeInTheDocument()
      await user.click(screen.getByRole('button', { name: 'Register a target' }))

      expect(placeholder()).toBe('No agent targets')
      expect(onOpenTargetSetup).toHaveBeenCalledTimes(1)
    })
  })

  describe('Agent unavailable', () => {
    it('should keep the draft, disable Send with a reason, and re-read only the status on Retry', async () => {
      const user = userEvent.setup()
      const { onRetryTargets } = renderPane()
      await user.type(screen.getByRole('textbox', { name: 'Message the agent' }), 'Unsent question')

      const banner = await screen.findByText(NOT_READY)
      expect(screen.getByText('Agent unavailable')).toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'Send to agent' })).toHaveAttribute('aria-disabled', 'true')
      expect(screen.getByText(UNAVAILABLE_HINT)).toBeInTheDocument()

      getStatus.mockResolvedValue({ ...STATUS, available: true, unavailable_reason: null })
      await user.click(screen.getByRole('button', { name: 'Retry' }))

      await waitFor(() => expect(banner).not.toBeInTheDocument())
      expect(getStatus).toHaveBeenCalledTimes(2)
      expect(onRetryTargets).not.toHaveBeenCalled()
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveValue('Unsent question')
      expect(screen.getByText('Choose an agent target to send.')).toBeInTheDocument()
    })

    it('should report a failed status read without offering Retry targets', async () => {
      getStatus.mockRejectedValue(new Error('Network down'))
      renderPane()

      expect(await screen.findByText('Network down')).toBeInTheDocument()
      expect(screen.getByText('Agent unavailable')).toBeInTheDocument()
      expect(placeholder()).toBe('Targets unavailable')
      expect(screen.queryByRole('button', { name: 'Retry targets' })).not.toBeInTheDocument()
      expect(screen.getByText(UNAVAILABLE_HINT)).toBeInTheDocument()
    })
  })
})
