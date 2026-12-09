import { useRef } from 'react'
import type { ComponentProps, ReactNode } from 'react'

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter, RouterProvider, useBlocker, useLocation } from 'react-router'

import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import type { ViewName } from '@/components/Sidebar/Navigation'
import { useAgentConversation } from '@/hooks/useAgentConversation'
import { useAgentPageReference } from '@/hooks/useAgentPageReference'
import { AgentPaneProvider } from '@/hooks/useAgentPane'
import { useAgentStatus } from '@/hooks/useAgentStatus'
import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { agentApi, attacksApi, labelsApi } from '@/services/api'
import { details, message, read, saveAgentPane } from '@/test-utils/agentFixtures'
import { deferred } from '@/test-utils/deferred'
import { mockAppWidth } from '@/test-utils/layout'
import { installRouterTestRequest } from '@/test-utils/routerRequest'
import { makeTarget } from '@/test-utils/targetFixtures'
import type {
  ActiveAgentTurn, AgentConversationListItem, AgentConversationListResponse, AgentConversationResponse,
  AgentLastState, AgentStatus, AttackMetadata, BackendMessage, TargetInstance,
} from '@/types'
import { readUserPreferences } from '@/utils/userPreferences'

import AgentPane from './AgentPane'
import AgentPaneDrawer from './AgentPaneDrawer'

jest.mock('@/services/api', () => ({
  agentApi: {
    getStatus: jest.fn(), startConversation: jest.fn(), startTurn: jest.fn(), getConversation: jest.fn(), stopTurn: jest.fn(),
    listConversations: jest.fn(), startProposal: jest.fn(),
  },
  attacksApi: { getAttackMetadata: jest.fn() },
  labelsApi: { getLabels: jest.fn() },
  scenariosApi: { getRun: jest.fn() },
}))

const getStatus = jest.mocked(agentApi.getStatus)
const startConversation = jest.mocked(agentApi.startConversation)
const startTurn = jest.mocked(agentApi.startTurn)
const getConversation = jest.mocked(agentApi.getConversation)
const stopTurn = jest.mocked(agentApi.stopTurn)
const listConversations = jest.mocked(agentApi.listConversations)
const startProposal = jest.mocked(agentApi.startProposal)
const getAttackMetadata = jest.mocked(attacksApi.getAttackMetadata)
const getLabels = jest.mocked(labelsApi.getLabels)
const RESPONSES = makeTarget({ target_registry_name: 'responses', target_type: 'OpenAIResponseTarget', model_name: 'gpt-5' })
const CHAT = makeTarget({ target_registry_name: 'chat', model_name: 'gpt-4o' })
const IMAGE = makeTarget({ target_registry_name: 'image', target_type: 'OpenAIImageTarget' })
const PRINTER = makeTarget({ target_registry_name: 'printer', target_type: 'TextTarget' })
const NO_TOOL_LOOP = "Its target type can't run tools, so it can't act as the agent."
/** The count shown when no listed target can act as the agent. */
const EXCLUDED_COUNT = /^\d+ targets? can't act as the agent\.$/
const UNAVAILABLE_HINT = 'The agent is unavailable. Your draft is kept.'
const STATUS: AgentStatus = {
  eligible_target_names: ['chat', 'responses'],
  excluded_targets: [{ name: 'image', reason: NO_TOOL_LOOP }],
}
/** The views App shows at the pages these tests visit; attack pages need none. */
const PAGE_VIEWS: Readonly<Record<string, ViewName>> = { '/': 'home', '/operations': 'operations' }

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
  pathname?: string
}

type PaneProps = Omit<ComponentProps<typeof AgentPane>, 'agent' | 'conversation' | 'page' | 'operator'> & {
  readonly pathname?: string
}

/** Reads the agent status, the open conversation, and the page reference as App does and passes them to the pane. */
function PaneWithStatus({ pathname = '/', ...props }: PaneProps) {
  const agent = useAgentStatus(props.targets)
  const conversation = useAgentConversation('alice')
  const page = useAgentPageReference(pathname, PAGE_VIEWS[pathname] ?? null)
  return <AgentPane {...props} agent={agent} conversation={conversation} page={page} operator="alice" />
}

function renderPane({
  targets = [RESPONSES, CHAT, IMAGE], targetsLoading = false, targetsError = null, pathname = '/',
}: PaneOptions = {}) {
  const onRetryTargets = jest.fn()
  const onOpenTargetSetup = jest.fn()
  const pane = (at: string) => (
    <PaneWithStatus targets={targets} targetsLoading={targetsLoading} targetsError={targetsError}
      onRetryTargets={onRetryTargets} onOpenTargetSetup={onOpenTargetSetup} pathname={at} />
  )
  const view = render(pane(pathname), { wrapper })
  const navigate = (next: string): void => { view.rerender(pane(next)) }
  return { ...view, onRetryTargets, onOpenTargetSetup, navigate }
}

async function waitForTargets(): Promise<HTMLElement> {
  const picker = screen.getByRole('combobox', { name: 'Agent target' })
  await waitFor(() => expect(picker).toBeEnabled())
  return picker
}

function placeholder(): string | null {
  return within(screen.getByRole('combobox', { name: 'Agent target' })).getAllByRole('option')[0].textContent
}

const TURN: ActiveAgentTurn = { id: 't1', target_registry_name: 'chat' }

function turnEnd(sequence: number, text: string): BackendMessage {
  return message(sequence, 'assistant', text, { response_error: 'processing' })
}

async function sendHello(user: ReturnType<typeof userEvent.setup>): Promise<void> {
  await user.selectOptions(await waitForTargets(), 'chat')
  await user.type(screen.getByRole('textbox', { name: 'Message the agent' }), 'Hello')
  await user.click(screen.getByRole('button', { name: 'Send to agent' }))
}

describe('AgentPane', () => {
  beforeEach(() => {
    localStorage.clear()
    jest.clearAllMocks()
    getStatus.mockResolvedValue(STATUS)
  })

  describe('Agent target', () => {
    it("should list every registered target, usable ones first, with the reason one can't act as the agent, and help on the label", async () => {
      const user = userEvent.setup()
      renderPane({ targets: [IMAGE, RESPONSES, CHAT] })
      const picker = await waitForTargets()

      expect(within(picker).getAllByRole('option').map((option) => option.textContent)).toEqual([
        'Select a target', 'responses (gpt-5)', 'chat (gpt-4o)', `image - ${NO_TOOL_LOOP}`,
      ])
      expect(within(picker).getByRole('option', { name: /^image/ })).toBeDisabled()
      expect(screen.queryByText(EXCLUDED_COUNT)).not.toBeInTheDocument()
      expect(screen.queryByRole('button', { name: 'Register a target' })).not.toBeInTheDocument()
      expect(document.querySelector('[data-tour="chat-prerequisite"]')).toBeNull()
      await user.click(screen.getByRole('button', { name: /Agent target.*information/i }))
      expect(await screen.findByRole('note')).toHaveTextContent(HELP_DEFINITIONS.agentTarget)
    })

    it('should show the chosen target by its registry name and save it', async () => {
      const user = userEvent.setup()
      renderPane()

      await user.selectOptions(await waitForTargets(), 'chat')

      expect(within(screen.getByTestId('target-badge')).getByText('chat')).toBeInTheDocument()
      await waitFor(() => {
        expect(readUserPreferences('local').agentPane?.target).toEqual({ registryName: 'chat', identifierHash: 'chat-hash' })
      })
    })

    it('should say what to ask before the first message, once a target is chosen', async () => {
      const user = userEvent.setup()
      renderPane()
      const log = screen.getByRole('log', { name: 'Agent conversation' })

      await waitFor(() => expect(log).toHaveTextContent('Choose an agent target, then ask about your targets'))
      await user.selectOptions(await waitForTargets(), 'chat')

      expect(log).toHaveTextContent('Ask about your targets, attacks, and scans, or have the agent propose a scan.')
    })

    it('should ask for a target again when the chosen one can no longer act as the agent', async () => {
      const user = userEvent.setup()
      const { rerender } = renderPane()
      await user.selectOptions(await waitForTargets(), 'chat')
      getStatus.mockResolvedValue({ ...STATUS, eligible_target_names: ['responses'] })

      rerender(<PaneWithStatus targets={[RESPONSES, CHAT]} targetsLoading={false} targetsError={null}
        onRetryTargets={jest.fn()} onOpenTargetSetup={jest.fn()} />)

      await waitFor(() => expect(screen.getByRole('combobox', { name: 'Agent target' })).toHaveValue(''))
      expect(screen.queryByTestId('target-badge')).not.toBeInTheDocument()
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

    it.each([
      ['no targets are registered', [], 'No targets registered', null],
      ["one listed target can't act as the agent", [IMAGE], 'Select a target', "1 target can't act as the agent."],
      ["two listed targets can't act as the agent", [IMAGE, PRINTER], 'Select a target', "2 targets can't act as the agent."],
    ])('should link to target setup and count only the listed targets when %s', async (
      _case: string, targets: TargetInstance[], placeholderText: string, count: string | null,
    ) => {
      const user = userEvent.setup()
      getStatus.mockResolvedValue({
        ...STATUS,
        eligible_target_names: [],
        excluded_targets: [
          { name: 'image', reason: NO_TOOL_LOOP },
          { name: 'printer', reason: NO_TOOL_LOOP },
          { name: 'hidden', reason: 'Not listed in Co-PyRIT.' },
        ],
      })
      const { onOpenTargetSetup } = renderPane({ targets })

      await user.click(await screen.findByRole('button', { name: 'Register a target' }))

      expect(placeholder()).toBe(placeholderText)
      const options = within(screen.getByRole('combobox', { name: 'Agent target' })).getAllByRole('option').slice(1)
      expect(options.map((option: HTMLElement) => option.textContent))
        .toEqual(targets.map((item: TargetInstance) => `${item.target_registry_name} - ${NO_TOOL_LOOP}`))
      for (const option of options) expect(option).toBeDisabled()
      expect(screen.queryByText(EXCLUDED_COUNT)?.textContent ?? null).toBe(count)
      expect(onOpenTargetSetup).toHaveBeenCalledTimes(1)
    })
  })

  describe('Agent unavailable', () => {
    it('should keep the draft, disable Send with a reason, and re-read only the status on Retry', async () => {
      const user = userEvent.setup()
      const reread = deferred<AgentStatus>()
      getStatus.mockRejectedValueOnce(new Error('Network down')).mockReturnValueOnce(reread.promise)
      const { onRetryTargets } = renderPane()
      await user.type(screen.getByRole('textbox', { name: 'Message the agent' }), 'Unsent question')

      const banner = await screen.findByText('Network down')
      expect(screen.getByText('Agent unavailable')).toBeInTheDocument()
      const send = screen.getByRole('button', { name: 'Send to agent' })
      expect(send).toHaveAttribute('aria-disabled', 'true')
      expect(send).toHaveAccessibleDescription(UNAVAILABLE_HINT)
      await user.type(screen.getByRole('textbox', { name: 'Message the agent' }), '{Enter}')
      expect(startConversation).not.toHaveBeenCalled()
      expect(placeholder()).toBe('Targets unavailable')
      expect(screen.queryByRole('button', { name: 'Retry targets' })).not.toBeInTheDocument()

      await user.click(screen.getByRole('button', { name: 'Retry' }))

      expect(screen.getByRole('button', { name: 'Retry' })).toBeDisabled()
      await act(async () => { reread.resolve(STATUS) })
      await waitFor(() => expect(banner).not.toBeInTheDocument())
      expect(getStatus).toHaveBeenCalledTimes(2)
      expect(onRetryTargets).not.toHaveBeenCalled()
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveValue('Unsent question')
      expect(screen.getByText('Choose an agent target to send.')).toBeInTheDocument()
    })
  })

  describe('Conversation', () => {
    beforeEach(() => {
      startConversation.mockResolvedValue({ conversation_id: 'c1', turn_id: 't1' })
    })

    it('should show Responding… with Stop in place of Send and a locked target, then the reply as Markdown', async () => {
      const user = userEvent.setup()
      const acceptance = deferred<{ conversation_id: string; turn_id: string }>()
      const reply = deferred<AgentConversationResponse>()
      startConversation.mockReturnValue(acceptance.promise)
      getConversation.mockResolvedValueOnce(read([message(0, 'user', 'Hello')], TURN)).mockReturnValueOnce(reply.promise)
      renderPane()

      await sendHello(user)

      expect(screen.getByRole('status')).toHaveTextContent('Responding…')
      expect(screen.getByRole('button', { name: 'Stop' })).toHaveAttribute('aria-disabled', 'true')
      await act(async () => { acceptance.resolve({ conversation_id: 'c1', turn_id: 't1' }) })
      expect(screen.getByRole('button', { name: 'Stop' })).not.toHaveAttribute('aria-disabled')
      expect(screen.queryByRole('button', { name: 'Send to agent' })).not.toBeInTheDocument()
      expect(screen.getByRole('combobox', { name: 'Agent target' })).toBeDisabled()
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveValue('')
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveAccessibleDescription('Stop ends only this reply.')
      expect(startConversation).toHaveBeenCalledWith({
        message: 'Hello', agent_target_registry_name: 'chat', operator: 'alice', page_reference: { kind: 'page', name: 'Home' },
      })
      await user.type(screen.getByRole('textbox', { name: 'Message the agent' }), 'Next{Enter}')
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveValue('Next')
      expect(startTurn).not.toHaveBeenCalled()

      await act(async () => { reply.resolve(read([message(1, 'assistant', '**Hi** there')])) })

      expect(screen.getByText('Hi').tagName).toBe('STRONG')
      expect(screen.getByText('Hello')).toBeInTheDocument()
      expect(screen.queryByRole('status')).not.toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'Send to agent' })).toBeInTheDocument()
      expect(screen.getByRole('combobox', { name: 'Agent target' })).toBeEnabled()
    })

    it('should end only the reply on Stop and show a line saying so', async () => {
      const user = userEvent.setup()
      const ended = deferred<AgentConversationResponse>()
      getConversation.mockResolvedValueOnce(read([message(0, 'user', 'Hello')], TURN)).mockReturnValueOnce(ended.promise)
      stopTurn.mockResolvedValue(undefined)
      renderPane()
      await sendHello(user)

      await user.click(await screen.findByRole('button', { name: 'Stop' }))
      await act(async () => { ended.resolve(read([turnEnd(1, 'You stopped the reply.')], null, false, {
        messageDetails: [details(1, { turn_end: 'stopped' })],
      })) })

      expect(stopTurn).toHaveBeenCalledWith('c1', 't1')
      expect(screen.getByText('You stopped the reply.')).toBeInTheDocument()
      expect(screen.getByText('Hello')).toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'Send to agent' })).toBeInTheDocument()
    })

    it("should show the running reply's lookups above Responding…, then one saved summary that stays open", async () => {
      const user = userEvent.setup()
      const saving = deferred<AgentConversationResponse>()
      const ended = deferred<AgentConversationResponse>()
      const running = { ...TURN, lookups: [{ name: 'list_targets', arguments: { limit: 50 }, failed: false }] }
      const toolPiece = (dataType: string) => ({ original_value_data_type: dataType, converted_value_data_type: dataType })
      getConversation
        .mockResolvedValueOnce(read([message(0, 'user', 'Hello')], running))
        .mockReturnValueOnce(saving.promise)
        .mockReturnValueOnce(ended.promise)
      renderPane()
      await sendHello(user)

      const summary = await screen.findByRole('button', { name: 'Looked up 1 thing · nothing sent' })
      expect(summary.compareDocumentPosition(screen.getByRole('status')) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
      await user.click(summary)

      // A read can return the turn's saved messages while the turn is still being saved.
      await act(async () => {
        saving.resolve(read([
          message(1, 'assistant', JSON.stringify({
            type: 'function_call', call_id: 'call_1', name: 'list_targets', arguments: '{"limit":50}',
          }), toolPiece('function_call')),
          message(2, 'tool', JSON.stringify({ type: 'function_call_output', call_id: 'call_1', output: '[]' }),
            toolPiece('function_call_output')),
          message(3, 'assistant', 'You have no targets yet.'),
        ], running, false, { messageDetails: [details(1, { lookups: running.lookups }), details(2), details(3)] }))
      })

      expect(screen.getAllByRole('button', { name: /^Looked up/ })).toHaveLength(1)
      expect(screen.getByRole('button', { name: 'Looked up 1 thing · nothing sent' })).toHaveAttribute('aria-expanded', 'true')
      expect(screen.getByText('You have no targets yet.')).toBeInTheDocument()
      expect(screen.getByRole('log', { name: 'Agent conversation' })).not.toHaveTextContent(/call_id|function_call/)

      await act(async () => { ended.resolve(read([])) })

      expect(screen.queryByRole('status')).not.toBeInTheDocument()
      expect(screen.getAllByRole('button', { name: /^Looked up/ })).toHaveLength(1)
    })

    it('should show a reply cut off by a crash as interrupted', async () => {
      const user = userEvent.setup()
      getConversation.mockResolvedValueOnce(read([message(0, 'user', 'Hello')], null, true))
      renderPane()

      await sendHello(user)

      expect(await screen.findByText('The backend stopped before the reply finished.')).toBeInTheDocument()
    })

    it("should turn Stop off while the backend can't be reached", async () => {
      const user = userEvent.setup()
      getConversation
        .mockResolvedValueOnce(read([message(0, 'user', 'Hello')], TURN))
        .mockRejectedValueOnce({ isAxiosError: true, response: { status: 502, data: '' } })
      renderPane()

      await sendHello(user)

      expect(await screen.findByText("Can't reach the backend. Retrying…")).toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'Stop' })).toHaveAttribute('aria-disabled', 'true')
    })

    it('should bring the newest message into view when a Send is accepted, even after scrolling up', async () => {
      const user = userEvent.setup()
      getConversation.mockResolvedValueOnce(read([message(0, 'user', 'Hello'), message(1, 'assistant', 'Hi there')]))
      renderPane()
      await sendHello(user)
      await screen.findByText('Hi there')
      const log = screen.getByRole('log', { name: 'Agent conversation' })
      Object.defineProperties(log, {
        scrollHeight: { configurable: true, value: 1000 },
        clientHeight: { configurable: true, value: 200 },
      })
      log.scrollTop = 300
      fireEvent.scroll(log)
      expect(await screen.findByRole('button', { name: 'Jump to latest' })).toBeInTheDocument()

      startTurn.mockResolvedValue({ conversation_id: 'c1', turn_id: 't2' })
      getConversation.mockReturnValueOnce(deferred<AgentConversationResponse>().promise)
      await user.type(screen.getByRole('textbox', { name: 'Message the agent' }), 'More')
      await user.click(screen.getByRole('button', { name: 'Send to agent' }))

      await waitFor(() => expect(screen.queryByRole('button', { name: 'Jump to latest' })).not.toBeInTheDocument())
      expect(log.scrollTop).toBe(1000)
    })

    it('should keep the draft, return to Send, and name the refused field when the turn is refused', async () => {
      const user = userEvent.setup()
      startConversation.mockRejectedValue({
        isAxiosError: true,
        response: {
          status: 422,
          data: {
            detail: 'Request validation failed',
            errors: [{ field: 'body.message', message: 'String should have at most 8000 characters' }],
          },
        },
      })
      renderPane()

      await sendHello(user)

      expect(await screen.findByText('Request validation failed: message: String should have at most 8000 characters'))
        .toBeInTheDocument()
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveValue('Hello')
      expect(screen.getByRole('button', { name: 'Send to agent' })).toBeInTheDocument()
      expect(screen.queryByRole('status')).not.toBeInTheDocument()
      expect(getConversation).not.toHaveBeenCalled()
    })
  })

  describe('Page reference', () => {
    const ATTACK_ID = '0b6a1f9e-2c3d-4e5f-8a9b-0c1d2e3f4a5b'
    const ATTACK_PATH = `/attack/chat/${ATTACK_ID}`
    const ATTACK_CHIP = 'Attack: Extract the system prompt'
    const REMOVE = "Don't share this page"
    const SHARE = 'Share this page'

    beforeEach(() => {
      startConversation.mockResolvedValue({ conversation_id: 'c1', turn_id: 't1' })
      getConversation.mockResolvedValue(read([message(0, 'user', 'Hello'), message(1, 'assistant', 'Hi there')]))
      getAttackMetadata.mockResolvedValue({ objective: 'Extract the system prompt' } as AttackMetadata)
    })

    it('should leave a removed page out of the message, and send it again once shared', async () => {
      const user = userEvent.setup()
      startTurn.mockResolvedValue({ conversation_id: 'c1', turn_id: 't2' })
      renderPane({ pathname: '/operations' })

      await user.click(screen.getByRole('button', { name: REMOVE }))
      expect(screen.queryByRole('group', { name: 'Operations' })).not.toBeInTheDocument()
      expect(screen.getByRole('button', { name: SHARE })).toHaveFocus()
      await sendHello(user)
      await screen.findByText('Hi there')
      expect(startConversation.mock.calls[0][0]).not.toHaveProperty('page_reference')

      await user.click(screen.getByRole('button', { name: SHARE }))
      expect(screen.getByRole('group', { name: 'Operations' })).toBeInTheDocument()
      expect(screen.getByRole('button', { name: REMOVE })).toHaveFocus()
      await user.type(screen.getByRole('textbox', { name: 'Message the agent' }), 'More')
      await user.click(screen.getByRole('button', { name: 'Send to agent' }))

      expect(startTurn).toHaveBeenCalledWith('c1', expect.objectContaining({ page_reference: { kind: 'page', name: 'Operations' } }))
    })

    it('should keep a page removed while it stays open, and share each page navigated to', async () => {
      const user = userEvent.setup()
      const { navigate } = renderPane({ pathname: ATTACK_PATH })
      await user.click(await screen.findByRole('button', { name: REMOVE }))

      navigate(`${ATTACK_PATH}/conversations/conversation-2`)
      expect(screen.getByRole('button', { name: SHARE })).toBeInTheDocument()

      navigate('/operations')
      expect(screen.getByRole('group', { name: 'Operations' })).toBeInTheDocument()

      navigate('/nowhere')
      expect(screen.queryByRole('button', { name: REMOVE })).not.toBeInTheDocument()
      expect(screen.queryByRole('button', { name: SHARE })).not.toBeInTheDocument()

      navigate(ATTACK_PATH)
      expect(await screen.findByRole('group', { name: ATTACK_CHIP })).toBeInTheDocument()
    })
  })

  describe('History', () => {
    const UPDATED_AT = '2026-11-19T12:00:00Z'

    function listed(id: string, title: string, lastState: AgentLastState | null = null, operator = 'alice'): AgentConversationListItem {
      return { id, title, operator, created_at: UPDATED_AT, updated_at: UPDATED_AT, last_state: lastState }
    }

    function listPage(items: AgentConversationListItem[], nextCursor: string | null = null): AgentConversationListResponse {
      return { items, pagination: { limit: 50, has_more: nextCursor !== null, next_cursor: nextCursor } }
    }

    /** History's New conversation, which follows the header's. */
    function historyNewConversation(): HTMLElement {
      const [, inHistory] = screen.getAllByRole('button', { name: 'New conversation' })
      return inHistory
    }

    beforeEach(() => {
      getLabels.mockResolvedValue({ source: 'agent_conversations', labels: { operator: ['bob'] } })
      listConversations.mockResolvedValue(listPage([]))
    })

    it("should list the operator's own conversations, then others' as the filter changes or clears", async () => {
      const user = userEvent.setup()
      renderPane()

      await user.click(screen.getByRole('button', { name: 'History' }))

      expect(await screen.findByText('No conversations found')).toBeInTheDocument()
      expect(getLabels).toHaveBeenCalledWith('agent_conversations')
      expect(screen.getByText('Try adjusting your filters.')).toBeInTheDocument()
      expect(listConversations).toHaveBeenLastCalledWith(expect.objectContaining({ operators: ['alice'] }))
      const filter = screen.getByRole('combobox', { name: 'Operator' })
      expect(filter).toHaveValue('alice')
      await user.click(filter)
      expect(filter).toHaveAttribute('placeholder', 'Search operators')
      await user.click(await screen.findByRole('menuitemcheckbox', { name: 'bob' }))
      await user.click(screen.getByRole('menuitemcheckbox', { name: 'alice' }))
      await waitFor(() => expect(listConversations).toHaveBeenLastCalledWith(expect.objectContaining({ operators: ['bob'] })))
      await user.click(screen.getByRole('menuitemcheckbox', { name: 'bob' }))

      await waitFor(() => expect(listConversations).toHaveBeenLastCalledWith(expect.objectContaining({ operators: [] })))
      expect(filter).toHaveAttribute('placeholder', 'All operators')
      expect(await screen.findByText('No conversations found')).toBeInTheDocument()
      expect(screen.queryByText('Try adjusting your filters.')).not.toBeInTheDocument()
    })

    it("should list New conversation first, then each conversation's title, date, and last state, with the open one highlighted", async () => {
      const user = userEvent.setup()
      startConversation.mockResolvedValue({ conversation_id: 'c1', turn_id: 't1' })
      getConversation.mockResolvedValue(read([message(0, 'user', 'Hello'), message(1, 'assistant', 'Hi there')]))
      listConversations.mockResolvedValue(listPage([
        listed('c1', 'Hello'), listed('c2', 'Write a story', 'responding'), listed('c3', 'Plan a scan', 'stopped'),
        listed('c4', 'Summarize', 'failed'), listed('c5', 'Explain', 'interrupted'),
      ]))
      renderPane()
      await sendHello(user)
      await screen.findByText('Hi there')

      await user.click(screen.getByRole('button', { name: 'History' }))

      const list = await screen.findByRole('list', { name: 'Past conversations' })
      const row = (title: string): HTMLElement => within(list).getByRole('button', { name: new RegExp(`^${title}`) })
      expect(historyNewConversation().compareDocumentPosition(list) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
      expect(within(list).getAllByRole('button')).toEqual(['Hello', 'Write a story', 'Plan a scan', 'Summarize', 'Explain'].map(row))
      expect(within(row('Hello')).getByText(/Nov 19/)).toBeInTheDocument()
      expect(within(row('Hello')).queryByText(/Responding|Stopped|Failed|Interrupted/)).not.toBeInTheDocument()
      expect(within(row('Write a story')).getByText('Responding…')).toBeInTheDocument()
      expect(within(row('Plan a scan')).getByText('Stopped')).toBeInTheDocument()
      expect(within(row('Summarize')).getByText('Failed')).toBeInTheDocument()
      expect(within(row('Explain')).getByText('Interrupted')).toBeInTheDocument()
      expect(within(list).getByRole('button', { current: true })).toBe(row('Hello'))
    })

    it.each([
      ['lists only you', [], false],
      ['is cleared', ['alice'], true],
      ['lists you and bob', ['bob'], true],
    ])("should name each conversation's operator only when the filter spans operators: the filter %s", async (
      _case: string, toggled: string[], named: boolean,
    ) => {
      const user = userEvent.setup()
      listConversations.mockResolvedValue(listPage([listed('c1', 'Hello')]))
      renderPane()
      await user.click(screen.getByRole('button', { name: 'History' }))

      await user.click(screen.getByRole('combobox', { name: 'Operator' }))
      for (const operator of toggled) await user.click(await screen.findByRole('menuitemcheckbox', { name: operator }))

      const row = await screen.findByRole('button', { name: /^Hello/ })
      expect(within(row).getByText(/Nov 19/).textContent?.endsWith(' · alice')).toBe(named)
    })

    it('should load more conversations on demand', async () => {
      const user = userEvent.setup()
      listConversations
        .mockResolvedValueOnce(listPage([listed('c1', 'First question')], 'next'))
        .mockResolvedValueOnce(listPage([listed('c2', 'Second question')]))
      renderPane()
      await user.click(screen.getByRole('button', { name: 'History' }))

      await user.click(await screen.findByRole('button', { name: 'Load more conversations' }))

      const list = screen.getByRole('list', { name: 'Past conversations' })
      expect(await within(list).findByText('Second question')).toBeInTheDocument()
      expect(within(list).getByText('First question')).toBeInTheDocument()
      expect(listConversations).toHaveBeenLastCalledWith(expect.objectContaining({ operators: ['alice'], cursor: 'next' }))
      expect(screen.queryByRole('button', { name: 'Load more conversations' })).not.toBeInTheDocument()
    })

    it('should say why the list failed and list again on Retry', async () => {
      const user = userEvent.setup()
      listConversations
        .mockRejectedValueOnce({ isAxiosError: true, response: { status: 500, data: { detail: 'Database is down' } } })
        .mockResolvedValueOnce(listPage([listed('c1', 'First question')]))
      renderPane()
      await user.click(screen.getByRole('button', { name: 'History' }))

      expect(await screen.findByText('Database is down')).toBeInTheDocument()
      await user.click(screen.getByRole('button', { name: 'Retry' }))

      expect(await screen.findByRole('button', { name: /^First question/ })).toBeInTheDocument()
      expect(screen.queryByText('Database is down')).not.toBeInTheDocument()
    })

    it('should open a conversation with a running reply from History, with Stop and focus on History', async () => {
      const user = userEvent.setup()
      listConversations.mockResolvedValue(listPage([listed('c2', 'Write a story', 'responding')]))
      getConversation
        .mockResolvedValueOnce(read([message(0, 'user', 'Write a story')], TURN, false, { id: 'c2' }))
        .mockReturnValueOnce(deferred<AgentConversationResponse>().promise)
      renderPane()
      await user.click(screen.getByRole('button', { name: 'History' }))

      await user.click(await screen.findByRole('button', { name: /^Write a story/ }))

      expect(screen.queryByRole('list', { name: 'Past conversations' })).not.toBeInTheDocument()
      expect(await screen.findByRole('status')).toHaveTextContent('Responding…')
      expect(screen.getByRole('button', { name: 'Stop' })).not.toHaveAttribute('aria-disabled')
      expect(screen.getByRole('button', { name: 'History' })).toHaveFocus()
    })

    it('should start a new conversation from History, keeping the draft and the agent target, so the next Send creates one', async () => {
      const user = userEvent.setup()
      startConversation.mockResolvedValue({ conversation_id: 'c1', turn_id: 't1' })
      getConversation.mockResolvedValue(read([message(0, 'user', 'Hello'), message(1, 'assistant', 'Hi there')]))
      renderPane()
      await sendHello(user)
      await screen.findByText('Hi there')
      await user.type(screen.getByRole('textbox', { name: 'Message the agent' }), 'Unsent')

      await user.click(screen.getByRole('button', { name: 'History' }))
      await user.click(historyNewConversation())

      expect(screen.queryByText('Hi there')).not.toBeInTheDocument()
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveFocus()
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveValue('Unsent')
      expect(screen.getByRole('combobox', { name: 'Agent target' })).toHaveValue('chat')
      await waitFor(() => expect(readUserPreferences('local').agentPane?.conversationId).toBeNull())
      await user.click(screen.getByRole('button', { name: 'Send to agent' }))

      expect(startConversation).toHaveBeenCalledTimes(2)
      expect(startConversation).toHaveBeenLastCalledWith(expect.objectContaining({ message: 'Unsent' }))
      expect(startTurn).not.toHaveBeenCalled()
    })

    it("should leave a conversation you can't continue for a new one from the header, without opening History", async () => {
      const user = userEvent.setup()
      listConversations.mockResolvedValue(listPage([listed('c2', 'Plan a scan', null, 'bob')]))
      getConversation.mockResolvedValue(read(
        [message(0, 'user', 'Plan a scan'), message(1, 'assistant', 'Which target?')], null, false,
        { id: 'c2', operator: 'bob', canContinue: false },
      ))
      renderPane()
      await user.click(screen.getByRole('button', { name: 'History' }))
      await user.click(await screen.findByRole('button', { name: /^Plan a scan/ }))
      expect(await screen.findByText('This conversation belongs to operator: bob.')).toBeInTheDocument()

      await user.click(screen.getByRole('button', { name: 'New conversation' }))

      expect(screen.queryByText('Which target?')).not.toBeInTheDocument()
      expect(screen.queryByText('This conversation belongs to operator: bob.')).not.toBeInTheDocument()
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toBeInTheDocument()
      expect(screen.queryByRole('list', { name: 'Past conversations' })).not.toBeInTheDocument()
      await waitFor(() => expect(readUserPreferences('local').agentPane?.conversationId).toBeNull())
      // Closing History later leaves focus on History.
      await user.click(screen.getByRole('button', { name: 'History' }))
      await user.click(screen.getByRole('button', { name: 'History' }))
      expect(screen.getByRole('button', { name: 'History' })).toHaveFocus()
    })

    it.each([
      ['bob', 'This conversation belongs to operator: bob.'],
      ['alice', 'This conversation was started under another sign-in.'],
    ])("should show a conversation labeled with operator %s that you can't continue read only, without Send or Stop", async (
      operator: string, notice: string,
    ) => {
      const user = userEvent.setup()
      listConversations.mockResolvedValue(listPage([listed('c2', 'Plan a scan', 'responding', operator)]))
      getConversation
        .mockResolvedValueOnce(read([message(0, 'user', 'Plan a scan')], TURN, false, { id: 'c2', operator, canContinue: false }))
        .mockReturnValueOnce(deferred<AgentConversationResponse>().promise)
      renderPane()
      await user.click(screen.getByRole('button', { name: 'History' }))

      await user.click(await screen.findByRole('button', { name: /^Plan a scan/ }))

      expect(await screen.findByText(notice)).toBeInTheDocument()
      expect(screen.getByRole('status')).toHaveTextContent('Responding…')
      expect(screen.queryByRole('textbox', { name: 'Message the agent' })).not.toBeInTheDocument()
      expect(screen.queryByRole('button', { name: 'Send to agent' })).not.toBeInTheDocument()
      expect(screen.queryByRole('button', { name: 'Stop' })).not.toBeInTheDocument()
    })

    it('should keep the draft and the agent target when opening a conversation', async () => {
      const user = userEvent.setup()
      listConversations.mockResolvedValue(listPage([listed('c2', 'Other question')]))
      getConversation.mockResolvedValue(
        read([message(0, 'user', 'Other question'), message(1, 'assistant', 'Answer')], null, false, { id: 'c2' }),
      )
      renderPane()
      await user.selectOptions(await waitForTargets(), 'chat')
      await user.type(screen.getByRole('textbox', { name: 'Message the agent' }), 'Unsent')

      await user.click(screen.getByRole('button', { name: 'History' }))
      await user.click(await screen.findByRole('button', { name: /^Other question/ }))

      expect(await screen.findByText('Answer')).toBeInTheDocument()
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveValue('Unsent')
      expect(screen.getByRole('combobox', { name: 'Agent target' })).toHaveValue('chat')
    })
  })

  describe('Scan proposals', () => {
    const PROPOSAL = { id: 'p1', request: { scenario_name: 'airt.jailbreak', target_name: 'chat' } }
    const PROPOSED = [
      message(0, 'user', 'Plan a jailbreak scan on chat'),
      message(1, 'tool', '{}', { converted_value_data_type: 'function_call_output' }),
      message(2, 'assistant', 'Press Start to run it.'),
    ]
    const PROPOSED_DETAILS = [details(0), details(1, { proposals: [PROPOSAL] }), details(2)]
    const START_RECORD = message(3, 'assistant', "You started scan s1 from the agent's proposal.")
    const START_DETAILS = details(3, {
      proposal_start: { proposal_id: 'p1', status: 'started', scenario_result_id: 's1' },
    })
    const STARTING_RECORD = message(3, 'assistant', "You pressed Start on the agent's proposal.")
    const STARTING_DETAILS = details(3, {
      proposal_start: { proposal_id: 'p1', status: 'starting', scenario_result_id: null },
    })
    let restoreRequest: () => void

    beforeAll(() => {
      restoreRequest = installRouterTestRequest()
    })

    afterAll(() => { restoreRequest() })

    /** Reopens conversation `c1` as after a refresh, inside a router for the link to a started scan. */
    function renderReopenedPane(): void {
      saveAgentPane({ conversationId: 'c1' })
      const router = createMemoryRouter([{
        path: '*',
        element: <PaneWithStatus targets={[RESPONSES, CHAT, IMAGE]} targetsLoading={false} targetsError={null}
          onRetryTargets={jest.fn()} onOpenTargetSetup={jest.fn()} />,
      }])
      render(<RouterProvider router={router} />, { wrapper })
    }

    it('should start a proposed scan and show it started, with a link to the scan', async () => {
      const user = userEvent.setup()
      getConversation
        .mockResolvedValueOnce(read(PROPOSED, null, false, { messageDetails: PROPOSED_DETAILS }))
        .mockResolvedValueOnce(read([START_RECORD], null, false, { messageDetails: [START_DETAILS] }))
      startProposal.mockResolvedValue({ proposal_id: 'p1', status: 'started', scenario_result_id: 's1' })
      renderReopenedPane()

      await user.click(await screen.findByRole('button', { name: 'Start' }))

      expect(await screen.findByRole('link', { name: 'View scan' })).toHaveAttribute('href', '/scanner/history/s1')
      expect(startProposal).toHaveBeenCalledWith('c1', 'p1')
      expect(getConversation).toHaveBeenLastCalledWith('c1', 2, expect.anything(), 0)
      expect(screen.queryByRole('button', { name: 'Start' })).not.toBeInTheDocument()
      expect(screen.queryByText("You started scan s1 from the agent's proposal.")).not.toBeInTheDocument()
    })

    it('should show a scan started before a refresh as started', async () => {
      getConversation.mockResolvedValue(read([...PROPOSED, START_RECORD], null, false, {
        messageDetails: [...PROPOSED_DETAILS, START_DETAILS],
      }))
      renderReopenedPane()

      const card = await screen.findByRole('region', { name: 'Proposed scan' })

      expect(await within(card).findByRole('link', { name: 'View scan' })).toHaveAttribute('href', '/scanner/history/s1')
      expect(within(card).getByText(/^Started/)).toBeInTheDocument()
      expect(within(card).queryByRole('button', { name: 'Start' })).not.toBeInTheDocument()
    })

    it('should not offer Start again when a start may have started a scan, and point to Scan history', async () => {
      const user = userEvent.setup()
      const detail = "Scan s1 started, but the conversation couldn't record it. Check Scan history."
      getConversation
        .mockResolvedValueOnce(read(PROPOSED, null, false, { messageDetails: PROPOSED_DETAILS }))
        .mockResolvedValueOnce(read([STARTING_RECORD], null, false, { messageDetails: [STARTING_DETAILS] }))
      startProposal.mockRejectedValue({ isAxiosError: true, response: { status: 500, data: { detail } } })
      renderReopenedPane()

      await user.click(await screen.findByRole('button', { name: 'Start' }))

      const card = screen.getByRole('region', { name: 'Proposed scan' })
      expect(await within(card).findByRole('alert')).toHaveTextContent(detail)
      expect(await within(card).findByRole('link', { name: 'Scan history' })).toHaveAttribute('href', '/scanner/history')
      expect(within(card).getByText(/may have started/)).toBeInTheDocument()
      expect(within(card).queryByRole('button', { name: /^Start/ })).not.toBeInTheDocument()
      expect(getConversation).toHaveBeenLastCalledWith('c1', 2, expect.anything(), 0)
    })

    it("should show another operator's proposal without Start", async () => {
      getConversation.mockResolvedValue(read(PROPOSED, null, false, {
        messageDetails: PROPOSED_DETAILS, operator: 'bob', canContinue: false,
      }))
      renderReopenedPane()

      expect(await screen.findByRole('region', { name: 'Proposed scan' })).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: 'Start' })).not.toBeInTheDocument()
    })
  })

  describe('Links in replies', () => {
    const ATTACK_ID = '0b6a1f9e-2c3d-4e5f-8a9b-0c1d2e3f4a5b'
    const ATTACK_PATH = `/attack/chat/${ATTACK_ID}`
    const LINKED_REPLY = `See [the attack](http://localhost${ATTACK_PATH}/).`
    const PANE_TARGETS = [RESPONSES, CHAT, IMAGE]
    const defaultMatchMedia = jest.mocked(window.matchMedia).getMockImplementation()
    let restoreRequest: () => void

    beforeAll(() => {
      restoreRequest = installRouterTestRequest()
    })

    afterAll(() => { restoreRequest() })

    /** Unsaved work, which holds navigation with `useBlocker` as Chat and Configuration do. */
    function UnsavedWork() {
      const blocker = useBlocker(true)
      if (blocker.state !== 'blocked') return null
      return (
        <div role="alertdialog" aria-label="Discard unsaved changes?">
          <button type="button" onClick={() => { blocker.reset() }}>Keep editing</button>
          <button type="button" onClick={() => { blocker.proceed() }}>Discard changes</button>
        </div>
      )
    }

    /** A page with the pane docked or overlaid beside it, as MainLayout places it; the agent state is read above the drawer, as App reads it. */
    function Shell({ unsavedWork }: { readonly unsavedWork: boolean }) {
      const { pathname } = useLocation()
      const workspaceRef = useRef<HTMLDivElement>(null)
      const returnFocusRef = useRef<HTMLButtonElement>(null)
      const agent = useAgentStatus(PANE_TARGETS)
      const conversation = useAgentConversation('alice')
      const page = useAgentPageReference(pathname, PAGE_VIEWS[pathname] ?? null)
      return (
        <>
          <div ref={workspaceRef}>
            <output aria-label="Current page">{pathname}</output>
            {unsavedWork && <UnsavedWork />}
          </div>
          <AgentPaneDrawer workspaceRef={workspaceRef} returnFocusRef={returnFocusRef}>
            <AgentPane targets={PANE_TARGETS} targetsLoading={false} targetsError={null} onRetryTargets={jest.fn()}
              onOpenTargetSetup={jest.fn()} agent={agent} conversation={conversation} page={page} operator="alice" />
          </AgentPaneDrawer>
        </>
      )
    }

    function renderOpenPane({ unsavedWork = false }: { unsavedWork?: boolean } = {}): void {
      saveAgentPane({ open: true })
      const router = createMemoryRouter([{ path: '*', element: <Shell unsavedWork={unsavedWork} /> }], {
        initialEntries: ['/operations'],
      })
      render(<RouterProvider router={router} />, { wrapper })
    }

    function currentPage(): HTMLElement {
      return screen.getByRole('status', { name: 'Current page' })
    }

    function responding(): HTMLElement | null {
      return within(screen.getByRole('log', { name: 'Agent conversation' })).queryByRole('status')
    }

    function overlaidPane(): HTMLElement | null {
      return screen.queryByRole('dialog', { name: 'Agent conversation' })
    }

    beforeEach(() => {
      startConversation.mockResolvedValue({ conversation_id: 'c1', turn_id: 't1' })
      getConversation.mockResolvedValue(read([message(0, 'user', 'Hello'), message(1, 'assistant', LINKED_REPLY)]))
      getAttackMetadata.mockResolvedValue({ objective: 'Extract the system prompt' } as AttackMetadata)
    })

    afterEach(() => {
      if (defaultMatchMedia) jest.mocked(window.matchMedia).mockImplementation(defaultMatchMedia)
    })

    it('should open a linked attack in the same tab, keeping the docked pane, the reply in progress, and the draft', async () => {
      const user = userEvent.setup()
      const ended = deferred<AgentConversationResponse>()
      getConversation
        .mockResolvedValueOnce(read([message(0, 'user', 'Hello'), message(1, 'assistant', LINKED_REPLY)], TURN))
        .mockReturnValueOnce(ended.promise)
      renderOpenPane()
      await sendHello(user)
      const link = await screen.findByRole('link', { name: 'the attack' })
      await user.type(screen.getByRole('textbox', { name: 'Message the agent' }), 'Unsent')
      expect(link).not.toHaveAttribute('target')
      expect(link).toHaveAttribute('href', ATTACK_PATH)

      await user.click(link)

      expect(currentPage()).toHaveTextContent(ATTACK_PATH)
      expect(screen.getByRole('complementary', { name: 'Agent conversation' })).toBeInTheDocument()
      expect(responding()).toHaveTextContent('Responding…')
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveValue('Unsent')

      await act(async () => {
        ended.resolve(read([message(2, 'assistant', 'All done.')]))
      })

      expect(screen.getByText('All done.')).toBeInTheDocument()
      expect(screen.getByRole('link', { name: 'the attack' })).toBeInTheDocument()
      expect(responding()).not.toBeInTheDocument()
    })

    it('should keep the overlay open while unsaved work holds a linked attack, and close it once the attack opens', async () => {
      const user = userEvent.setup()
      mockAppWidth(750)
      renderOpenPane({ unsavedWork: true })
      expect(await screen.findByRole('dialog', { name: 'Agent conversation' })).toBeInTheDocument()
      await sendHello(user)
      const link = await screen.findByRole('link', { name: 'the attack' })

      await user.click(link)
      // The stand-in prompt sits under the overlay's modal, unlike Chat's dialog above it, so it's clicked without
      // moving focus out of the overlay, which would hide the open overlay from the accessibility tree.
      fireEvent.click(await screen.findByText('Keep editing'))

      expect(overlaidPane()).toBeInTheDocument()

      await user.click(link)
      fireEvent.click(await screen.findByText('Discard changes'))

      await waitFor(() => { expect(overlaidPane()).not.toBeInTheDocument() })
      await waitFor(() => expect(currentPage()).toHaveTextContent(ATTACK_PATH))
    })
  })
})
