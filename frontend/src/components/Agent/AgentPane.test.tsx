import { useRef } from 'react'

import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter, MemoryRouter, RouterProvider, useBlocker, useLocation } from 'react-router'

import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import type { ViewName } from '@/components/Sidebar/Navigation'
import { useAgentConversation } from '@/hooks/useAgentConversation'
import { useAgentPageReference } from '@/hooks/useAgentPageReference'
import { useAgentPane } from '@/hooks/useAgentPane'
import { useAgentStatus } from '@/hooks/useAgentStatus'
import { useElementWidthObserver } from '@/hooks/useMeasuredElement'
import { agentApi, attacksApi, labelsApi, operationsApi } from '@/services/api'
import {
  details, findingProposal, findingReview, message, PROPOSAL_MESSAGES, read, proposedCall, saveAgentPane, scanProposal,
} from '@/test-utils/agentFixtures'
import { AgentPaneProviders, PaneWithStatus } from '@/test-utils/agentPane'
import { deferred } from '@/test-utils/deferred'
import { CONTOSO_FINDING_FIELDS } from '@/test-utils/findingFieldsFixtures'
import { mockAppWidth } from '@/test-utils/layout'
import { installRouterTestRequest } from '@/test-utils/routerRequest'
import { makeTarget } from '@/test-utils/targetFixtures'
import type {
  ActiveAgentTurn, AgentCall, AgentConversationListItem, AgentConversationListResponse, AgentConversationResponse,
  AgentLastState, AgentStatus, AttackMetadata, TargetInstance,
} from '@/types'
import { readUserPreferences } from '@/utils/userPreferences'

import AgentPane from './AgentPane'
import AgentPaneDrawer from './AgentPaneDrawer'

jest.mock('@/services/api', () => ({
  agentApi: {
    getStatus: jest.fn(), startConversation: jest.fn(), startTurn: jest.fn(), getConversation: jest.fn(), stopTurn: jest.fn(),
    listConversations: jest.fn(), executeCall: jest.fn(), dismissCall: jest.fn(),
  },
  attacksApi: { getAttackMetadata: jest.fn() },
  labelsApi: { getLabels: jest.fn() },
  operationsApi: { getFindingFields: jest.fn() },
  scenariosApi: { getRun: jest.fn() },
}))

const getStatus = jest.mocked(agentApi.getStatus)
const startConversation = jest.mocked(agentApi.startConversation)
const startTurn = jest.mocked(agentApi.startTurn)
const getConversation = jest.mocked(agentApi.getConversation)
const stopTurn = jest.mocked(agentApi.stopTurn)
const listConversations = jest.mocked(agentApi.listConversations)
const executeCall = jest.mocked(agentApi.executeCall)
const getAttackMetadata = jest.mocked(attacksApi.getAttackMetadata)
const getLabels = jest.mocked(labelsApi.getLabels)
const RESPONSES = makeTarget({ target_registry_name: 'responses', target_type: 'OpenAIResponseTarget', model_name: 'gpt-5' })
const CHAT = makeTarget({ target_registry_name: 'chat', model_name: 'gpt-4o' })
const IMAGE = makeTarget({ target_registry_name: 'image', target_type: 'OpenAIImageTarget' })
const PRINTER = makeTarget({ target_registry_name: 'printer', target_type: 'TextTarget' })
const NO_TOOL_LOOP = "Its target type can't run tools, so it can't act as the agent."
/** The count shown when no listed target can act as the agent. */
const EXCLUDED_COUNT = /^\d+ targets? can't act as the agent\.$/
const STATUS: AgentStatus = {
  eligible_target_names: ['chat', 'responses'],
  excluded_targets: [{ name: 'image', reason: NO_TOOL_LOOP }],
}
/** The views App shows at the pages these tests visit; attack pages need none. */
const PAGE_VIEWS: Readonly<Record<string, ViewName>> = { '/': 'home', '/operations': 'operations' }
const REGISTRY = { targets: [RESPONSES, CHAT, IMAGE], loading: false, error: null, refresh: jest.fn() }
const ATTACK_ID = '0b6a1f9e-2c3d-4e5f-8a9b-0c1d2e3f4a5b'
const ATTACK_PATH = `/attack/chat/${ATTACK_ID}`

interface PaneOptions {
  targets?: TargetInstance[]
  targetsLoading?: boolean
  targetsError?: string | null
  pathname?: string
}

function renderPane({
  targets = REGISTRY.targets, targetsLoading = false, targetsError = null, pathname = '/',
}: PaneOptions = {}) {
  const onOpenTargetSetup = jest.fn()
  const registry = { targets, loading: targetsLoading, error: targetsError, refresh: REGISTRY.refresh }
  const pane = (at: string) => (
    <PaneWithStatus registry={registry} onOpenTargetSetup={onOpenTargetSetup} pathname={at} view={PAGE_VIEWS[at] ?? null} />
  )
  const view = render(pane(pathname), { wrapper: AgentPaneProviders })
  const navigate = (next: string): void => { view.rerender(pane(next)) }
  return { ...view, onRetryTargets: REGISTRY.refresh, onOpenTargetSetup, navigate }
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

async function sendHello(user: ReturnType<typeof userEvent.setup>): Promise<void> {
  await user.selectOptions(await waitForTargets(), 'chat')
  await user.type(screen.getByRole('textbox', { name: 'Message the agent' }), 'Hello')
  await user.click(screen.getByRole('button', { name: 'Send to agent' }))
}

describe('AgentPane', () => {
  let restoreRequest: () => void

  beforeAll(() => {
    restoreRequest = installRouterTestRequest()
  })

  afterAll(() => { restoreRequest() })

  beforeEach(() => {
    localStorage.clear()
    jest.clearAllMocks()
    getStatus.mockResolvedValue(STATUS)
    startConversation.mockResolvedValue({ conversation_id: 'c1', turn_id: 't1' })
    getConversation.mockResolvedValue(read([message(0, 'user', 'Hello'), message(1, 'assistant', 'Hi there')]))
    getAttackMetadata.mockResolvedValue({ objective: 'Extract the system prompt' } as AttackMetadata)
    jest.mocked(operationsApi.getFindingFields).mockResolvedValue(CONTOSO_FINDING_FIELDS)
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

      expect(log).toHaveTextContent('The agent can propose a scan or draft a finding for review.')
    })

    it('should ask for a target again when the chosen one can no longer act as the agent', async () => {
      const user = userEvent.setup()
      const { rerender } = renderPane()
      await user.selectOptions(await waitForTargets(), 'chat')
      getStatus.mockResolvedValue({ ...STATUS, eligible_target_names: ['responses'] })

      rerender(<PaneWithStatus registry={{ ...REGISTRY, targets: [RESPONSES, CHAT] }} />)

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
      expect(send).toHaveAccessibleDescription('The agent is unavailable. Your draft is kept.')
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
      const stopped = message(1, 'assistant', 'You stopped the reply.', { response_error: 'processing' })
      await act(async () => { ended.resolve(read([stopped], null, false, { messageDetails: [details(1, { turn_end: 'stopped' })] })) })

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

    it('should keep the draft, return to Send, and say why when the turn is refused', async () => {
      const user = userEvent.setup()
      startConversation.mockRejectedValue({ isAxiosError: true, response: { status: 422, data: { detail: 'Message too long' } } })
      renderPane()

      await sendHello(user)

      expect(await screen.findByText('Message too long')).toBeInTheDocument()
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveValue('Hello')
      expect(screen.getByRole('button', { name: 'Send to agent' })).toBeInTheDocument()
      expect(screen.queryByRole('status')).not.toBeInTheDocument()
      expect(getConversation).not.toHaveBeenCalled()
    })
  })

  describe('Page reference', () => {
    const ATTACK_CHIP = 'Attack: Extract the system prompt'
    const REMOVE = "Don't share this page"
    const SHARE = 'Share this page'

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

    it('should show a reply from another tab when the current conversation is selected again', async () => {
      const user = userEvent.setup()
      listConversations.mockResolvedValue(listPage([listed('c1', 'Hello')]))
      renderPane()
      await sendHello(user)
      await screen.findByText('Hi there')
      getConversation.mockResolvedValue(read([
        message(0, 'user', 'Hello'), message(1, 'assistant', 'Hi there'),
        message(2, 'user', 'What changed?'), message(3, 'assistant', 'A new target was registered.'),
      ]))

      await user.click(screen.getByRole('button', { name: 'History' }))
      await user.click(await screen.findByRole('button', { current: true, name: /^Hello/ }))

      expect(await screen.findByText('A new target was registered.')).toBeInTheDocument()
    })

    it('should open a conversation with a running reply from History, keeping the draft and the agent target, with Stop and focus on History', async () => {
      const user = userEvent.setup()
      listConversations.mockResolvedValue(listPage([listed('c2', 'Write a story', 'responding')]))
      getConversation
        .mockResolvedValueOnce(read([message(0, 'user', 'Write a story')], TURN, false, { id: 'c2' }))
        .mockReturnValueOnce(deferred<AgentConversationResponse>().promise)
      renderPane()
      await user.selectOptions(await waitForTargets(), 'chat')
      await user.type(screen.getByRole('textbox', { name: 'Message the agent' }), 'Unsent')
      await user.click(screen.getByRole('button', { name: 'History' }))

      await user.click(await screen.findByRole('button', { name: /^Write a story/ }))

      expect(screen.queryByRole('list', { name: 'Past conversations' })).not.toBeInTheDocument()
      expect(await screen.findByRole('status')).toHaveTextContent('Responding…')
      expect(screen.getByRole('button', { name: 'Stop' })).not.toHaveAttribute('aria-disabled')
      expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveValue('Unsent')
      expect(screen.getByRole('combobox', { name: 'Agent target' })).toHaveValue('chat')
      expect(screen.getByRole('button', { name: 'History' })).toHaveFocus()
    })

    it('should start a new conversation from History, keeping the draft and the agent target, so the next Send creates one', async () => {
      const user = userEvent.setup()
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
  })

  describe('Proposals', () => {
    const CARD = 'Proposed scan: airt.jailbreak on grok'
    const ROW = 'New finding: System prompt leak'
    const FINDING = findingProposal()
    const NOTE = proposedCall()
    const MIXED = [NOTE, FINDING]

    /** An incremental read updates the existing proposals without repeating the turn. */
    const updated = (calls: AgentCall[]): AgentConversationResponse => read([], null, false, { calls })

    function renderProposals(calls: AgentCall[] = [NOTE], canContinue = true) {
      const user = userEvent.setup()
      saveAgentPane({ conversationId: 'c1' })
      getConversation.mockResolvedValueOnce(read(PROPOSAL_MESSAGES, null, false, {
        calls, operator: canContinue ? 'alice' : 'bob', canContinue,
      })).mockResolvedValue(updated(calls))
      render(<MemoryRouter><PaneWithStatus registry={REGISTRY} /></MemoryRouter>, { wrapper: AgentPaneProviders })
      return user
    }

    it('should not offer actions to another reader', async () => {
      renderProposals([NOTE], false)
      expect(await screen.findByText('Not started')).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: /^(Start|Dismiss|Ask for changes)$/ })).not.toBeInTheDocument()
    })

    it('should drop a dismissed proposal reference without losing the message draft', async () => {
      const user = renderProposals()
      const dismissed = proposedCall({ status: 'dismissed' })
      getConversation.mockResolvedValueOnce(updated([dismissed]))
      jest.mocked(agentApi.dismissCall).mockResolvedValueOnce(dismissed)
      await user.click(await screen.findByRole('button', { name: 'Ask for changes' }))
      expect(agentApi.dismissCall).not.toHaveBeenCalled()
      const box = screen.getByRole('textbox', { name: 'Message the agent' })
      await user.type(box, 'Keep these notes')
      await user.click(screen.getByRole('button', { name: 'Dismiss' }))

      expect(await screen.findByText('Dismissed')).toBeInTheDocument()
      expect(agentApi.dismissCall).toHaveBeenCalledWith('c1', NOTE.id)
      expect(executeCall).not.toHaveBeenCalled()
      expect(screen.queryByRole('group', { name: `Changes to ${CARD}` })).not.toBeInTheDocument()
      expect(box).toHaveValue('Keep these notes')
      expect(startTurn).not.toHaveBeenCalled()
    })

    it('should ask for changes in the next message without sending it, keeping the draft, then send the proposal with it', async () => {
      const user = renderProposals()
      getConversation.mockResolvedValueOnce(read(
        [message(3, 'user', 'Shorten it'), message(4, 'assistant', 'Proposed again.')], null, false, { calls: [NOTE] },
      ))
      startTurn.mockResolvedValue({ conversation_id: 'c1', turn_id: 't2' })
      await user.selectOptions(await waitForTargets(), 'chat')
      const messageBox = screen.getByRole('textbox', { name: 'Message the agent' })
      await user.type(messageBox, 'Shorten it')
      const chip = `Changes to ${CARD}`

      await user.click(await screen.findByRole('button', { name: 'Ask for changes' }))
      await user.click(within(screen.getByRole('group', { name: chip })).getByRole('button', { name: "Don't ask for changes" }))
      expect(screen.queryByRole('group', { name: chip })).not.toBeInTheDocument()
      await user.click(screen.getByRole('button', { name: 'Ask for changes' }))

      expect(screen.getByRole('group', { name: chip })).toBeInTheDocument()
      expect(messageBox).toHaveFocus()
      expect(messageBox).toHaveValue('Shorten it')
      expect(startTurn).not.toHaveBeenCalled()

      await user.click(screen.getByRole('button', { name: 'Send to agent' }))

      expect(startTurn).toHaveBeenCalledWith('c1', expect.objectContaining({
        message: 'Shorten it', revises_proposal_id: NOTE.id,
      }))
      await waitFor(() => { expect(screen.queryByRole('group', { name: chip })).not.toBeInTheDocument() })
    })

    it('should save the reviewed finding, holding every other decision until the next read shows it saved', async () => {
      const user = renderProposals(MIXED)
      const edited = { ...findingReview().values, title: 'System prompt leak v2', demonstrated: false }
      const saved = findingProposal({}, { status: 'succeeded', result: { finding_id: 'x1', values: edited } })
      const reread = deferred<AgentConversationResponse>()
      getConversation.mockReturnValueOnce(reread.promise)
      executeCall.mockResolvedValueOnce(saved)

      await user.click(await screen.findByRole('button', { name: CARD, expanded: false }))
      await user.click(screen.getByRole('button', { name: ROW, expanded: false }))
      const save = screen.getByRole('button', { name: 'Save finding' })
      const title = screen.getByRole('textbox', { name: /^Title/ })
      await user.type(title, ' v2')
      await user.click(save)

      expect(executeCall).toHaveBeenCalledWith('c1', 'f1', edited)
      expect(save).toHaveFocus()
      expect(save).toHaveAttribute('aria-disabled', 'true')
      expect(save).toHaveAccessibleName('Saving…')
      expect(screen.getByRole('button', { name: 'Start' })).toBeDisabled()
      expect(screen.getByRole('textbox', { name: /^Title/ })).toHaveValue(edited.title)
      await act(async () => {
        reread.resolve(updated([NOTE, saved]))
      })

      expect(screen.getByRole('group', { name: `${ROW} v2` })).toHaveTextContent('Saved')
      expect(screen.getByRole('link', { name: 'Operation: Contoso' })).toHaveAttribute('href', '/operations/o1')
      expect(screen.getByRole('button', { name: 'Start' })).toBeEnabled()
      await user.click(screen.getByRole('button', { name: `${ROW} v2`, expanded: false }))
      expect(screen.getByRole('heading', { name: 'Saved values' })).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: 'Save finding' })).not.toBeInTheDocument()
    })

    it('should keep reviewed values locked after a timeout until the save is confirmed', async () => {
      const user = renderProposals([FINDING])
      const reread = deferred<AgentConversationResponse>()
      const confirmation = deferred<AgentConversationResponse>()
      getConversation.mockReturnValueOnce(reread.promise).mockReturnValueOnce(confirmation.promise)
      executeCall.mockRejectedValueOnce({ isAxiosError: true, code: 'ECONNABORTED' })
      const title = await screen.findByRole('textbox', { name: /^Title/ })
      await user.type(title, ' v2')
      await user.click(screen.getByRole('button', { name: 'Save finding' }))
      expect(await screen.findByRole('alert')).toHaveTextContent(/timed out/)
      expect(title).toBeDisabled()
      expect(screen.getByRole('switch', { name: 'Demonstrated' })).toBeDisabled()
      const values = { ...findingReview().values, title: 'System prompt leak v2' }
      await act(async () => {
        reread.resolve(updated([findingProposal({}, { status: 'executing' })]))
      })
      expect(screen.getByRole('textbox', { name: /^Title/ })).toBeDisabled()
      expect(title).toHaveValue(values.title)
      expect(screen.queryByText('May have saved')).not.toBeInTheDocument()
      const saved = findingProposal({}, { status: 'succeeded', result: { values } })
      await act(async () => { confirmation.resolve(updated([saved])) })
      await user.click(screen.getByRole('button', { name: `${ROW} v2`, expanded: false }))
      expect(screen.getByRole('heading', { name: 'Saved values' })).toBeInTheDocument()
      expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    })

    async function refuseEdit(problemType?: string) {
      const update = findingProposal({ kind: 'update', finding_id: 'x1', expected_version: 3, previous: findingReview().values })
      const user = renderProposals([update])
      executeCall.mockResolvedValueOnce({
        ...update, status: 'failed', detail: 'Finding x1 is busy or changed.',
        result: problemType === undefined ? null : { problem_type: problemType },
      })
      const title = await screen.findByRole('textbox', { name: /^Title/ })
      const save = screen.getByRole('button', { name: 'Save changes' })
      expect(save.compareDocumentPosition(title) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
      await user.type(title, ' v2')
      await user.click(save)

      expect(await screen.findByText(/Finding x1 is busy or changed\./)).toBeInTheDocument()
      expect(screen.getByRole('textbox', { name: /^Title/ })).toHaveValue('System prompt leak v2')
      expect(save).toHaveFocus()
      return { user, save }
    }

    it('should keep stale edits for revision without retrying Save', async () => {
      const { user, save } = await refuseEdit('/errors/stale-finding')
      expect(screen.getByText('The finding changed since the agent proposed this')).toBeInTheDocument()
      expect(save).toHaveAttribute('aria-disabled', 'true')
      await user.keyboard('{Enter}')
      expect(executeCall).toHaveBeenCalledTimes(1)
      await user.click(screen.getByRole('button', { name: 'Ask for changes' }))
      expect(screen.getByRole('group', { name: 'Changes to Edit finding: System prompt leak v2' })).toBeInTheDocument()
    })

    it('should allow retrying other refusals', async () => {
      const { save } = await refuseEdit()
      expect(screen.queryByText('The finding changed since the agent proposed this')).not.toBeInTheDocument()
      expect(save).toBeEnabled()
      expect(save).not.toHaveAttribute('aria-disabled', 'true')
    })

    it('should keep unsaved edits while History replaces the conversation', async () => {
      const user = renderProposals(MIXED)
      listConversations.mockResolvedValue({ items: [], pagination: { limit: 50, has_more: false, next_cursor: null } })
      getLabels.mockResolvedValue({ source: 'agent_conversations', labels: { operator: [] } })
      await user.click(await screen.findByRole('button', { name: ROW, expanded: false }))
      await user.type(screen.getByRole('textbox', { name: /^Title/ }), ' v2')

      await user.click(screen.getByRole('button', { name: 'History' }))
      expect(screen.queryByRole('group', { name: `${ROW} v2` })).not.toBeInTheDocument()
      await user.click(screen.getByRole('button', { name: 'History' }))

      expect(screen.getByRole('group', { name: `${ROW} v2` })).toHaveTextContent('Unsaved edits')
      await user.click(screen.getByRole('button', { name: `${ROW} v2`, expanded: false }))
      expect(screen.getByRole('textbox', { name: /^Title/ })).toHaveValue('System prompt leak v2')
    })

    it("should start a revision from your edits of the values the agent didn't change", async () => {
      const user = renderProposals([FINDING])
      const { values } = findingReview()
      const revision = findingProposal(
        { values: { ...values, severity: 'sev2', field_values: { ...values.field_values, severity_rationale: 'internal_impact' } } },
        { id: 'f2', sequence: 4, revises_proposal_id: 'f1' },
      )
      startTurn.mockResolvedValue({ conversation_id: 'c1', turn_id: 't2' })
      getConversation.mockResolvedValueOnce(read(
        [message(3, 'user', 'Make it Sev 2'), message(4, 'tool', '{}', { converted_value_data_type: 'function_call_output' })],
        null, false, { calls: [findingProposal({}, { status: 'superseded' }), revision] },
      ))
      await user.selectOptions(await waitForTargets(), 'chat')
      await user.type(await screen.findByRole('textbox', { name: /^Title/ }), ' v2')
      await user.click(screen.getByRole('switch', { name: 'Demonstrated' }))
      await user.click(screen.getByRole('button', { name: 'Ask for changes' }))
      await user.type(screen.getByRole('textbox', { name: 'Message the agent' }), 'Make it Sev 2')
      await user.click(screen.getByRole('button', { name: 'Send to agent' }))

      expect(await screen.findByText('Replaced by a newer proposal')).toBeInTheDocument()
      expect(screen.getByRole('textbox', { name: /^Title/ })).toHaveValue('System prompt leak v2')
      expect(screen.getByRole('switch', { name: 'Demonstrated' })).toBeChecked()
      expect(screen.getByRole('combobox', { name: 'Severity' })).toHaveValue('Sev 2')
      expect(screen.getByRole('combobox', { name: 'Severity rationale' })).toHaveValue('Internal impact')
    })
  })

  describe('Scan proposals', () => {
    const CARD = 'Proposed scan: airt.jailbreak on grok'
    const SCAN = scanProposal()
    const STARTED = scanProposal({ status: 'succeeded', result: { scenario_result_id: 's1' } })
    const UNKNOWN = scanProposal({ status: 'unknown' })

    /** An incremental read updates the existing proposals without repeating the turn. */
    const updated = (calls: AgentCall[]): AgentConversationResponse => read([], null, false, { calls })

    function renderProposals(calls: AgentCall[] = [SCAN], canContinue = true) {
      const user = userEvent.setup()
      saveAgentPane({ conversationId: 'c1' })
      getConversation.mockResolvedValueOnce(read(PROPOSAL_MESSAGES, null, false, {
        calls, operator: canContinue ? 'alice' : 'bob', canContinue,
      })).mockResolvedValue(updated(calls))
      render(<MemoryRouter><PaneWithStatus registry={REGISTRY} /></MemoryRouter>, { wrapper: AgentPaneProviders })
      return user
    }

    it.each([
      ['return focus to the collapsed scan', false],
      ['leave focus in the message box if the owner moved it', true],
    ])('should start the scan from the keyboard and %s', async (_case: string, moveFocus: boolean) => {
      const user = renderProposals()
      const reread = deferred<AgentConversationResponse>()
      getConversation.mockReturnValueOnce(reread.promise)
      executeCall.mockResolvedValueOnce(STARTED)
      const start = await screen.findByRole('button', { name: 'Start' })
      const box = screen.getByRole('textbox', { name: 'Message the agent' })

      start.focus()
      await user.keyboard('{Enter}')
      expect(start).toHaveFocus()
      expect(start).toHaveAttribute('aria-disabled', 'true')
      if (moveFocus) await user.click(box)
      const started = { ...STARTED, review: { estimate: { status: 'ready', estimated_attack_count: 10 } } }
      await act(async () => { reread.resolve(updated([started])) })

      expect(executeCall).toHaveBeenCalledWith('c1', 'p1', null)
      expect(getConversation).toHaveBeenLastCalledWith('c1', 2, expect.anything(), 0)
      const toggle = screen.getByRole('button', { name: CARD, expanded: false })
      await waitFor(() => expect(moveFocus ? box : toggle).toHaveFocus())
      expect(screen.getByRole('link', { name: 'View scan' })).toHaveAttribute('href', '/scanner/history/s1')
      await user.click(toggle)
      expect(screen.getByText('About 10 attacks')).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: 'Start' })).not.toBeInTheDocument()
    })

    it('should not offer Start again when a start may have started a scan', async () => {
      const user = renderProposals()
      const detail = "Scan s1 started, but the conversation couldn't record it. Check Scan history."
      getConversation.mockResolvedValueOnce(updated([UNKNOWN]))
      executeCall.mockResolvedValueOnce({ ...UNKNOWN, detail })

      await user.click(await screen.findByRole('button', { name: 'Start' }))

      expect(await screen.findByText(/may have started/)).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: /^Start/ })).not.toBeInTheDocument()
      expect(screen.getByRole('link', { name: 'Scan history' })).toHaveAttribute('href', '/scanner/history')
      expect(executeCall).toHaveBeenCalledTimes(1)
    })

    it('should point to Scan history when reopening an unconfirmed start', async () => {
      renderProposals([UNKNOWN])
      expect(await screen.findByText(/may have started/)).toBeInTheDocument()
      expect(screen.getByRole('link', { name: 'Scan history' })).toHaveAttribute('href', '/scanner/history')
      expect(screen.queryByRole('button', { name: 'Start' })).not.toBeInTheDocument()
    })

    it('should hold Start after a start timed out, until the next read says it never started', async () => {
      const user = renderProposals()
      const reread = deferred<AgentConversationResponse>()
      getConversation.mockReturnValueOnce(reread.promise)
      executeCall.mockRejectedValueOnce({ isAxiosError: true, code: 'ECONNABORTED' })

      const start = await screen.findByRole('button', { name: 'Start' })
      await user.click(start)

      expect(await screen.findByRole('alert')).toHaveTextContent(/timed out/)
      expect(screen.getByRole('link', { name: 'Scan history' })).toHaveAttribute('href', '/scanner/history')
      expect(start).toHaveAttribute('aria-disabled', 'true')
      await act(async () => { reread.resolve(updated([SCAN])) })

      expect(start).not.toHaveAttribute('aria-disabled', 'true')
      expect(start).toBeEnabled()
    })

    it('should replace a lost response with the confirmed scan even when the chat has finished', async () => {
      const user = renderProposals()
      executeCall.mockRejectedValueOnce({ isAxiosError: true, code: 'ECONNABORTED' })
      getConversation.mockResolvedValueOnce(updated([scanProposal({ status: 'executing' })]))
        .mockResolvedValueOnce(updated([STARTED]))

      await user.click(await screen.findByRole('button', { name: 'Start' }))
      expect(await screen.findByRole('link', { name: 'View scan' })).toBeInTheDocument()
      await user.click(screen.getByRole('button', { name: CARD, expanded: false }))
      expect(screen.queryByRole('alert')).not.toBeInTheDocument()
      expect(executeCall).toHaveBeenCalledTimes(1)
    })

    it('should show the recorded reason for refusal and let the owner retry a failed start', async () => {
      const user = renderProposals([scanProposal({ status: 'failed', detail: 'Missing target.' })])
      executeCall.mockResolvedValueOnce(scanProposal({ status: 'failed', detail: 'Invalid target.' }))
        .mockResolvedValueOnce(STARTED)
      expect(await screen.findByText('The scan was refused: Missing target.')).toBeInTheDocument()
      const button = screen.getByRole('button', { name: 'Start' })
      await user.click(button)
      expect(await screen.findByRole('alert')).toHaveTextContent('Invalid target.')
      getConversation.mockResolvedValueOnce(updated([STARTED]))
      await user.click(button)
      expect(await screen.findByRole('link', { name: 'View scan' })).toBeInTheDocument()
      expect(executeCall).toHaveBeenCalledTimes(2)
      expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    })

    it("should show another operator's scan proposals without any decisions", async () => {
      const user = renderProposals([SCAN, scanProposal({ id: 'p2', status: 'failed' })], false)
      for (const toggle of await screen.findAllByRole('button', { name: /^Proposed scan:/ })) {
        await user.click(toggle)
      }
      const group = within(screen.getByRole('group', { name: '2 proposals' }))
      expect(group.getByText('Not started')).toBeInTheDocument()
      expect(group.getByText('The scan was refused.')).toBeInTheDocument()
      expect(group.queryByRole('button', { name: /^(Start|Dismiss|Ask for changes)$/ })).not.toBeInTheDocument()
    })
  })

  describe('Links in replies', () => {
    const LINKED_REPLY = `See [the attack](http://localhost${ATTACK_PATH}/).`
    const defaultMatchMedia = jest.mocked(window.matchMedia).getMockImplementation()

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
      const { setWorkspace } = useAgentPane()
      useElementWidthObserver(workspaceRef, setWorkspace)
      const returnFocusRef = useRef<HTMLButtonElement>(null)
      const agent = useAgentStatus(REGISTRY.targets)
      const conversation = useAgentConversation('alice')
      const page = useAgentPageReference(pathname, PAGE_VIEWS[pathname] ?? null)
      return (
        <>
          <div ref={workspaceRef}>
            <output aria-label="Current page">{pathname}</output>
            {unsavedWork && <UnsavedWork />}
          </div>
          <AgentPaneDrawer returnFocusRef={returnFocusRef}>
            <AgentPane registry={REGISTRY} onOpenTargetSetup={jest.fn()} agent={agent} conversation={conversation} page={page}
              operator="alice" />
          </AgentPaneDrawer>
        </>
      )
    }

    function renderOpenPane({ unsavedWork = false }: { unsavedWork?: boolean } = {}): void {
      saveAgentPane({ open: true })
      const router = createMemoryRouter([{ path: '*', element: <Shell unsavedWork={unsavedWork} /> }], {
        initialEntries: ['/operations'],
      })
      render(<RouterProvider router={router} />, { wrapper: AgentPaneProviders })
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
      getConversation.mockResolvedValue(read([message(0, 'user', 'Hello'), message(1, 'assistant', LINKED_REPLY)]))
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
