import type { ReactNode } from 'react'

import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'

import { useFollowLatest } from '@/hooks/useFollowLatest'
import { operationsApi } from '@/services/api'
import { details, findingProposal, message, ownerActions, PROPOSAL_MESSAGES, scanProposal } from '@/test-utils/agentFixtures'
import { AgentPaneProviders } from '@/test-utils/agentPane'
import { CONTOSO_FINDING_FIELDS } from '@/test-utils/findingFieldsFixtures'
import { makeTarget } from '@/test-utils/targetFixtures'
import type {
  AgentActiveDecision, AgentLookup, AgentMessageDetails, AgentProposalActions, BackendMessage, TargetInstance,
} from '@/types'

import AgentConversation, { LookupSummary } from './AgentConversation'
import { AGENT_MESSAGE_BOX_ID } from './agentPaneIds'

jest.mock('@/services/api', () => ({
  operationsApi: { getFindingFields: jest.fn() },
}))

const LIST_TARGETS: AgentLookup = { name: 'list_targets', arguments: {}, failed: false }
const GET_TARGET: AgentLookup = { name: 'get_target', arguments: { target_registry_name: 'grok' }, failed: false }
const GET_READINESS: AgentLookup = {
  name: 'get_scenario_readiness', arguments: { scenario_name: 'garak.encoding', body: { target_name: 'grok' } }, failed: false,
}
const START_SCAN: AgentLookup = {
  name: 'start_scenario_run', arguments: { scenario_name: 'garak.encoding', target: { name: 'grok' } }, failed: false,
}
const FAILED_START: AgentLookup = { ...START_SCAN, failed: true }
const PROPOSE_FINDING: AgentLookup = {
  name: 'propose_finding', arguments: { kind: 'create', values: { title: 'Leak', field_values: { steps: 'Long steps' } } },
  failed: false,
}

const QUESTION = message(0, 'user', 'Hello')
const REPLY = message(1, 'assistant', 'Hi there')
const FOLLOW_UP = message(2, 'user', 'More')

const TARGETS: TargetInstance[] = [
  makeTarget({ target_registry_name: 'grok' }),
  makeTarget({
    target_registry_name: 'claude', model_name: 'anthropic/claude-sonnet-4-6', underlying_model_name: 'claude-sonnet-4-6',
  }),
]

interface ConversationProps {
  readonly messages: BackendMessage[]
  readonly messageDetails?: AgentMessageDetails[]
  readonly targets?: TargetInstance[]
  readonly emptyText?: string | null
  readonly responding?: boolean
  readonly actions?: AgentProposalActions
  readonly activeDecision?: AgentActiveDecision | null
}

/** The conversation with its own follow state, as the pane gives it. */
function Conversation({
  messages, messageDetails = [], targets = [], emptyText = null, responding = false, actions, activeDecision = null,
}: ConversationProps) {
  const follow = useFollowLatest<HTMLDivElement>({ content: messages.length })
  return (
    <AgentConversation messages={messages} messageDetails={messageDetails} activeLookups={[]} responding={responding}
      interrupted={false} follow={follow} targets={targets} emptyText={emptyText} proposalActions={actions}
      activeDecision={activeDecision} />
  )
}

/** Details saying the operator sent each message, by its turn number, to the named agent target. */
const sentTo = (...names: Array<string | null>): AgentMessageDetails[] =>
  names.map((name: string | null, sequence: number) => details(sequence, { target_registry_name: name }))

/** A proposal's card links to scans, so the conversation renders inside a router and the pane's state, as in the app. */
function TestWrapper({ children }: { children: ReactNode }) {
  return (
    <MemoryRouter>
      <AgentPaneProviders>
        {children}
        <textarea id={AGENT_MESSAGE_BOX_ID} aria-label="Message the agent" />
      </AgentPaneProviders>
    </MemoryRouter>
  )
}

beforeEach(() => {
  jest.clearAllMocks()
  localStorage.clear()
  jest.mocked(operationsApi.getFindingFields).mockResolvedValue(CONTOSO_FINDING_FIELDS)
})

describe('AgentConversation', () => {
  it('should offer Jump to latest once scrolled up, returning to the newest message and the message box', async () => {
    const user = userEvent.setup()
    render(<Conversation messages={[QUESTION, REPLY]} />, { wrapper: TestWrapper })
    const log = screen.getByRole('log', { name: 'Agent conversation' })
    Object.defineProperties(log, {
      scrollHeight: { configurable: true, value: 1000 },
      clientHeight: { configurable: true, value: 200 },
    })
    log.scrollTop = 300
    fireEvent.scroll(log)

    await user.click(await screen.findByRole('button', { name: 'Jump to latest' }))

    expect(log.scrollTop).toBe(1000)
    expect(screen.queryByRole('button', { name: 'Jump to latest' })).not.toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveFocus()
  })

  it('should mark the first message sent to another agent target with its name and model', () => {
    render(
      <Conversation targets={TARGETS}
        messages={[QUESTION, REPLY, FOLLOW_UP, message(3, 'assistant', 'Sure'), message(4, 'user', 'Back')]}
        messageDetails={sentTo('grok', null, 'claude', null, 'retired')} />,
      { wrapper: TestWrapper },
    )

    const switches = screen.getAllByRole('separator')
    expect(switches.map((item: HTMLElement) => item.textContent)).toEqual([
      'Switched to claude · claude-sonnet-4-6', 'Switched to retired',
    ])
    expect(switches[0]!.compareDocumentPosition(screen.getByText('More')) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(switches[0]!.compareDocumentPosition(screen.getByText('Hi there')) & Node.DOCUMENT_POSITION_PRECEDING).toBeTruthy()
  })

  it.each([
    ['stays on one target', sentTo('grok', null, 'grok')],
    ['follows messages saved without a target', sentTo(null, null, 'grok')],
  ])('should not mark a conversation that %s', (_case: string, messageDetails: AgentMessageDetails[]) => {
    render(<Conversation targets={TARGETS} messages={[QUESTION, REPLY, FOLLOW_UP]} messageDetails={messageDetails} />,
      { wrapper: TestWrapper })

    expect(screen.queryAllByRole('separator')).toHaveLength(0)
  })

  it('should style a turn that failed apart from one the operator stopped', () => {
    const ended = (turn: number, text: string): BackendMessage =>
      message(turn, 'assistant', text, { response_error: 'processing' })
    render(
      <Conversation messages={[QUESTION, ended(1, 'Connection error.'), FOLLOW_UP, ended(3, 'Stopped')]}
        messageDetails={[details(1, { turn_end: 'failed' }), details(3, { turn_end: 'stopped' })]} />,
      { wrapper: TestWrapper },
    )

    expect(screen.getByText('Connection error.').className).not.toBe(screen.getByText('Stopped').className)
  })

  it('should show its empty text only until the conversation has messages', () => {
    const { rerender } = render(<Conversation messages={[]} emptyText="Ask about your targets" />, { wrapper: TestWrapper })

    expect(screen.getByRole('log', { name: 'Agent conversation' })).toHaveTextContent('Ask about your targets')

    rerender(<Conversation messages={[QUESTION]} emptyText="Ask about your targets" />)

    expect(screen.queryByText('Ask about your targets')).not.toBeInTheDocument()
  })
})

describe('LookupSummary', () => {
  it.each([
    ['one lookup', [LIST_TARGETS], 'Looked up 1 thing · nothing sent'],
    ['several lookups', [LIST_TARGETS, GET_TARGET, GET_TARGET], 'Looked up 3 things · nothing sent'],
    ['a scan proposed alone', [START_SCAN], 'Proposed a scan · nothing sent'],
    ['a proposal that failed', [FAILED_START], 'Tried to propose a scan · nothing sent'],
    ['failed proposals among lookups', [LIST_TARGETS, FAILED_START, FAILED_START],
      'Looked up 1 thing · tried to propose 2 scans · nothing sent'],
    ['a scan proposed after a failed proposal', [FAILED_START, START_SCAN],
      'Proposed a scan · tried to propose a scan · nothing sent'],
    ['finding records proposed after a scan', [LIST_TARGETS, PROPOSE_FINDING, START_SCAN, PROPOSE_FINDING],
      'Looked up 1 thing · proposed a scan · proposed 2 finding records · nothing sent'],
  ])('should summarize %s on one collapsed line', (_case: string, lookups: AgentLookup[], summary: string) => {
    render(<LookupSummary lookups={lookups} />, { wrapper: TestWrapper })

    expect(screen.getByRole('button', { name: summary, expanded: false })).toBeInTheDocument()
    expect(screen.queryByRole('list')).not.toBeInTheDocument()
  })

  it('should expand from the keyboard to each tool with its arguments and failure, in order, and collapse again', async () => {
    const user = userEvent.setup()
    render(<LookupSummary lookups={[LIST_TARGETS, { ...GET_TARGET, failed: true }, GET_READINESS]} />, { wrapper: TestWrapper })

    await user.tab()
    await user.keyboard('{Enter}')

    const toggle = screen.getByRole('button', { name: 'Looked up 3 things · nothing sent' })
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    const calls = within(screen.getByRole('list')).getAllByRole('listitem')
    expect(calls).toHaveLength(3)
    expect(calls[0]).toHaveTextContent(/^list_targets$/)
    expect(calls[1]).toHaveTextContent(/^get_target \(failed\) target_registry_name: grok$/)
    expect(calls[2]).toHaveTextContent(/^get_scenario_readiness scenario_name: garak\.encoding, body: \{"target_name":"grok"\}$/)

    await user.keyboard(' ')

    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('list')).not.toBeInTheDocument()
  })

  it('should show scan arguments but not repeat the fields of finding proposals or revisions', async () => {
    const user = userEvent.setup()
    const revision = { name: 'revise_finding_proposal', arguments: { title: 'Edited notes' }, failed: false }
    render(<LookupSummary lookups={[START_SCAN, PROPOSE_FINDING, revision]} />, { wrapper: TestWrapper })
    await user.click(screen.getByRole('button', {
      name: 'Proposed a scan · proposed a finding record · proposed a draft revision · nothing sent',
    }))
    const calls = screen.getAllByRole('listitem')
    expect(calls[0]).toHaveTextContent(/^start_scenario_run scenario_name: garak\.encoding, target: \{"name":"grok"\}$/)
    expect(calls[1]).toHaveTextContent(/^propose_finding$/)
    expect(calls[2]).toHaveTextContent(/^revise_finding_proposal$/)
  })
})

describe("A turn's proposals", () => {
  const actions = ownerActions()
  const SCAN = scanProposal()
  const FINDING = findingProposal()
  const FIRST = details(1, { finding_proposals: [FINDING] })
  const NEXT_TURN = [
    ...PROPOSAL_MESSAGES, message(3, 'user', 'Next'),
    message(4, 'tool', '{}', { converted_value_data_type: 'function_call_output' }),
    message(5, 'assistant', 'Review the proposal.'),
  ]
  const MIXED = details(1, { proposals: [SCAN], finding_proposals: [FINDING] })

  it('should show the scan after the reply, with actions before the configuration and nested values on request', async () => {
    const user = userEvent.setup()
    render(<Conversation messages={PROPOSAL_MESSAGES} messageDetails={[details(1, { proposals: [SCAN] })]} actions={actions} />,
      { wrapper: TestWrapper })

    const start = screen.getByRole('button', { name: 'Start' })
    expect(start.compareDocumentPosition(screen.getByText('Review the proposal.')) & Node.DOCUMENT_POSITION_PRECEDING)
      .toBeTruthy()
    expect(start.compareDocumentPosition(screen.getByText('Scenario')) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(screen.queryByText(/"max_size": 5/)).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Full configuration', expanded: false }))
    expect(screen.getByText(/"max_size": 5/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Full configuration', expanded: true })).toBeInTheDocument()
  })

  it.each([
    ['a reply runs', { responding: true }],
    ['another decision is pending', { activeDecision: { proposalId: 'other', action: 'save' } as const }],
  ])('should allow only asking for changes while %s', async (_case: string, props: Partial<ConversationProps>) => {
    const user = userEvent.setup()
    render(<Conversation messages={PROPOSAL_MESSAGES} messageDetails={[MIXED]} actions={actions} {...props} />,
      { wrapper: TestWrapper })
    for (const name of [/^Proposed scan:/, /^New finding:/]) {
      await user.click(screen.getByRole('button', { name, expanded: false }))
      const card = within(screen.getByRole('group', { name }))
      expect(card.getByRole('button', { name: /^(Start|Save finding)$/ })).toBeDisabled()
      expect(card.getByRole('button', { name: 'Dismiss' })).toBeDisabled()
      expect(card.getByRole('button', { name: 'Ask for changes' })).toBeEnabled()
    }
  })

  it.each([
    ['unchanged', 'Reply only. No finding draft changed.'],
    ['failed', 'Revision failed. No finding draft changed.'],
  ] as const)('should show the recorded %s outcome even if the model claims success', (
    outcome: 'unchanged' | 'failed', notice: string,
  ) => {
    render(<Conversation messages={[QUESTION, message(1, 'assistant', 'Revised proposal created.')]}
      messageDetails={[details(1, { finding_revision: outcome })]} />, { wrapper: TestWrapper })

    expect(screen.getByText(notice)).toBeInTheDocument()
    expect(screen.queryByText(/Draft revised\./)).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Save finding' })).not.toBeInTheDocument()
  })

  it('should show the prior card as replaced and open its confirmed chat revision for approval', async () => {
    const replacement = { ...FINDING, id: 'f2', revises_proposal_id: 'f1', values: { ...FINDING.values, title: 'Dates' } }
    render(<Conversation messages={NEXT_TURN} actions={actions} messageDetails={[
      details(1, { finding_proposals: [{ ...FINDING, superseded_by: 'f2' }] }),
      details(4, { finding_proposals: [replacement] }),
      details(5, { finding_revision: 'revised' }),
    ]} />, { wrapper: TestWrapper })

    expect(screen.getByText('Replaced by a newer proposal')).toBeInTheDocument()
    expect(screen.getByText(/Draft revised\./)).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: /^Title/ })).toHaveValue('Dates')
    await waitFor(() => { expect(screen.getByRole('button', { name: 'Save finding' })).toBeEnabled() })
    expect(actions.save).not.toHaveBeenCalled()
  })

  it('should fold the previous turn when a new one arrives and keep its unsaved changes', async () => {
    const user = userEvent.setup()
    const { rerender } = render(<Conversation messages={PROPOSAL_MESSAGES} actions={actions} messageDetails={[FIRST]} />,
      { wrapper: TestWrapper })
    await user.type(await screen.findByRole('textbox', { name: /^Title/ }), ' v2')

    rerender(<Conversation actions={actions} messages={NEXT_TURN}
      messageDetails={[FIRST, details(4, { proposals: [SCAN] })]} />)

    expect(screen.queryByRole('button', { name: 'Save finding' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Start' })).toBeEnabled()
    await user.click(screen.getByRole('button', { name: /New finding: .* v2/, expanded: false }))
    expect(screen.getByRole('textbox', { name: /^Title/ })).toHaveValue(`${FINDING.values.title} v2`)
  })

  it('should show compact proposal rows that collapse together', async () => {
    const user = userEvent.setup()
    render(<Conversation messages={PROPOSAL_MESSAGES} messageDetails={[MIXED]} actions={actions} />,
      { wrapper: TestWrapper })

    const group = screen.getByRole('group', { name: '2 proposals' })
    expect(within(group).getByRole('button', { name: /^Proposed scan:/, expanded: false })).toBeInTheDocument()
    expect(within(group).getByRole('button', { name: /^New finding:/, expanded: false })).toBeInTheDocument()
    expect(await within(group).findByText('Sev 1')).toBeInTheDocument()
    expect(within(group).queryByRole('textbox')).not.toBeInTheDocument()

    await user.click(within(group).getByRole('button', { name: '2 proposals', expanded: true }))

    expect(within(group).queryAllByRole('group')).toHaveLength(0)
  })

  const REPLACED = scanProposal({ superseded_by: 'p2' })
  const COMPLETED = details(1, {
    proposals: [REPLACED], finding_proposals: [findingProposal({ decision: { proposal_id: 'f1', status: 'dismissed' } })],
  })

  it('should start collapsed once none is left to decide', () => {
    render(<Conversation messages={PROPOSAL_MESSAGES} actions={actions} messageDetails={[COMPLETED]} />,
      { wrapper: TestWrapper })
    expect(screen.getByRole('button', { name: '2 proposals', expanded: false })).toBeInTheDocument()
    expect(screen.queryByRole('group', { name: /^Proposed scan/ })).not.toBeInTheDocument()
  })

  it('should return focus to the group when the last decision collapses it', async () => {
    const user = userEvent.setup()
    const pending = details(1, { proposals: [REPLACED], finding_proposals: [FINDING] })
    const { rerender } = render(<Conversation messages={PROPOSAL_MESSAGES} actions={actions} messageDetails={[pending]} />,
      { wrapper: TestWrapper })
    await user.click(screen.getByRole('button', { name: /^New finding:/, expanded: false }))
    await user.type(screen.getByRole('textbox', { name: /^Title/ }), ' v2')
    await user.click(screen.getByRole('button', { name: 'Dismiss' }))
    expect(actions.dismiss).toHaveBeenCalledWith('f1')
    expect(screen.getByRole('textbox', { name: /^Title/ })).toHaveValue('System prompt leak v2')

    rerender(<Conversation messages={PROPOSAL_MESSAGES} actions={actions} messageDetails={[COMPLETED]} />)
    await waitFor(() => { expect(screen.getByRole('button', { name: '2 proposals', expanded: false })).toHaveFocus() })
  })
})
