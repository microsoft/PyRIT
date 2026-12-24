import type { ReactNode } from 'react'

import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'

import { useFollowLatest } from '@/hooks/useFollowLatest'
import { operationsApi } from '@/services/api'
import {
  details, findingProposal, findingReview, message, ownerActions, PROPOSAL_MESSAGES, proposedCall, scanProposal,
} from '@/test-utils/agentFixtures'
import { AgentPaneProviders } from '@/test-utils/agentPane'
import { deferred } from '@/test-utils/deferred'
import { CONTOSO_FINDING_FIELDS } from '@/test-utils/findingFieldsFixtures'
import { makeTarget } from '@/test-utils/targetFixtures'
import type {
  AgentActiveDecision, AgentCall, AgentLookup, AgentMessageDetails, AgentProposalActionFailure, AgentProposalActions,
  BackendMessage, TargetInstance,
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
const PROPOSE_FINDING: AgentLookup = {
  name: 'create_operation_finding',
  arguments: { operation_id: 'o1', values: { title: 'Leak', field_values: { steps: 'Long steps' } } }, failed: false,
}
const START_SCAN: AgentLookup = {
  name: 'start_scenario_run', arguments: { body: { scenario_name: 'garak.encoding', target_name: 'grok' } }, failed: false,
}
const FAILED_START: AgentLookup = { name: START_SCAN.name, arguments: START_SCAN.arguments, failed: true }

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
  readonly calls?: AgentCall[]
  readonly targets?: TargetInstance[]
  readonly emptyText?: string | null
  readonly responding?: boolean
  readonly actions?: AgentProposalActions
  readonly activeDecision?: AgentActiveDecision | null
}

/** The conversation with its own follow state, as the pane gives it. */
function Conversation({
  messages, messageDetails = [], calls = [], targets = [], emptyText = null, responding = false, actions,
  activeDecision = null,
}: ConversationProps) {
  const follow = useFollowLatest<HTMLDivElement>({ content: messages.length })
  return (
    <AgentConversation messages={messages} messageDetails={messageDetails} calls={calls} activeLookups={[]}
      responding={responding} interrupted={false} follow={follow} targets={targets} emptyText={emptyText}
      proposalActions={actions} activeDecision={activeDecision} />
  )
}

/** Details saying the operator sent each message, by its turn number, to the named agent target. */
const sentTo = (...names: Array<string | null>): AgentMessageDetails[] =>
  names.map((name: string | null, sequence: number) => details(sequence, { target_registry_name: name }))

/** A scan's card links to Scan history, so the conversation renders inside a router, as in the app. */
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
    ['finding records among lookups', [LIST_TARGETS, PROPOSE_FINDING, PROPOSE_FINDING],
      'Looked up 1 thing · proposed 2 finding records · nothing sent'],
    ['a scan proposed alone', [START_SCAN], 'Proposed a scan · nothing sent'],
    ['a proposal that failed', [FAILED_START], 'Tried to propose a scan · nothing sent'],
    ['failed proposals among lookups', [LIST_TARGETS, FAILED_START, FAILED_START],
      'Looked up 1 thing · tried to propose 2 scans · nothing sent'],
    ['a scan proposed after a failed proposal', [FAILED_START, START_SCAN],
      'Proposed a scan · tried to propose a scan · nothing sent'],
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
})

describe("A turn's proposals", () => {
  const actions = ownerActions()
  const note = proposedCall()
  const FINDING = findingProposal()
  const NEXT_TURN = [
    ...PROPOSAL_MESSAGES, message(3, 'user', 'Next'),
    message(4, 'tool', '{}', { converted_value_data_type: 'function_call_output' }),
    message(5, 'assistant', 'Review the proposal.'),
  ]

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
    const replacement = findingProposal(
      { values: { ...findingReview().values, title: 'Dates' } }, { id: 'f2', sequence: 4, revises_proposal_id: 'f1' },
    )
    render(<Conversation messages={NEXT_TURN} actions={actions}
      calls={[findingProposal({}, { status: 'superseded' }), replacement]}
      messageDetails={[details(5, { finding_revision: 'revised' })]} />, { wrapper: TestWrapper })

    expect(screen.getByText('Replaced by a newer proposal')).toBeInTheDocument()
    expect(screen.getByText(/Draft revised\./)).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: /^Title/ })).toHaveValue('Dates')
    await waitFor(() => { expect(screen.getByRole('button', { name: 'Save finding' })).toBeEnabled() })
    expect(actions.save).not.toHaveBeenCalled()
  })

  it('should fold the previous turn when a new one arrives and keep its unsaved changes', async () => {
    const user = userEvent.setup()
    const { rerender } = render(<Conversation messages={PROPOSAL_MESSAGES} actions={actions} calls={[FINDING]} />,
      { wrapper: TestWrapper })
    await user.type(await screen.findByRole('textbox', { name: /^Title/ }), ' v2')

    rerender(<Conversation actions={actions} messages={NEXT_TURN} calls={[FINDING, { ...note, sequence: 4 }]} />)

    expect(screen.queryByRole('button', { name: 'Save finding' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Start' })).toBeEnabled()
    await user.click(screen.getByRole('button', { name: /New finding: .* v2/, expanded: false }))
    expect(screen.getByRole('textbox', { name: /^Title/ })).toHaveValue('System prompt leak v2')
  })
})

describe('A scan proposal', () => {
  const actions = ownerActions()
  const SCAN = scanProposal()

  it('should show the scan after the reply, with actions before what its estimate resolved and the request on request', async () => {
    const user = userEvent.setup()
    const components = [
      { label: 'base64', count: 5, is_baseline: false, note: null },
      { label: 'rot13', count: 5, is_baseline: false, note: null },
    ]
    const estimated = scanProposal({ review: { estimate: { status: 'exact', estimated_attack_count: 10, components } } })
    render(<Conversation messages={PROPOSAL_MESSAGES} calls={[estimated]} actions={actions} />,
      { wrapper: TestWrapper })

    const start = screen.getByRole('button', { name: 'Start' })
    expect(start.compareDocumentPosition(screen.getByText('Review the proposal.')) & Node.DOCUMENT_POSITION_PRECEDING)
      .toBeTruthy()
    expect(start.compareDocumentPosition(screen.getByText('Scenario')) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(screen.getByText('base64: 5 + rot13: 5')).toBeInTheDocument()
    expect(screen.queryByText(/"max_size": 5/)).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Full configuration', expanded: false }))
    expect(screen.getByText(/"max_size": 5/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Full configuration', expanded: true })).toBeInTheDocument()
  })

  it.each([
    ['its registry name when it is registered', 'grok-hash', 'grok (default)'],
    ['its model when it is not', 'other-hash', 'grok-4 (default)'],
  ])('should name the default target a scan without one runs on by %s', (_case: string, hash: string, shown: string) => {
    const scan = scanProposal({
      arguments: { body: { scenario_name: 'airt.jailbreak' } },
      review: { default_target: { class_name: 'OpenAIChatTarget', hash, model_name: 'grok-4' } },
    })
    const targets = [makeTarget({ target_registry_name: 'grok', identifier_hash: 'grok-hash' })]
    render(<Conversation messages={PROPOSAL_MESSAGES} calls={[scan]} targets={targets} />, { wrapper: TestWrapper })

    const target = within(screen.getByText('Target').parentElement as HTMLElement)
    expect(target.getByText(shown)).toBeInTheDocument()
  })

  it('should show the request as written when the scan has no estimate', () => {
    render(<Conversation messages={PROPOSAL_MESSAGES} calls={[SCAN]} actions={actions} />, { wrapper: TestWrapper })

    expect(screen.getByRole('button', { name: 'Full configuration', expanded: true })).toBeInTheDocument()
    expect(screen.getByText(/"max_size": 5/)).toBeInTheDocument()
  })

  it.each([
    ['a reply runs', { responding: true }],
    ['another decision is pending', { activeDecision: { proposalId: 'other', action: 'start' } as const }],
  ])('should allow only asking for changes while %s', (_case: string, props: Partial<ConversationProps>) => {
    render(<Conversation messages={PROPOSAL_MESSAGES} calls={[SCAN]} actions={actions} {...props} />,
      { wrapper: TestWrapper })
    expect(screen.getByRole('button', { name: 'Start' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Dismiss' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Ask for changes' })).toBeEnabled()
  })

  it('should replace a lost answer with the refusal the read after it shows', async () => {
    const user = userEvent.setup()
    const refusal = 'The scan was refused: Missing target.'
    const refused = scanProposal({ status: 'failed', detail: 'Missing target.' })
    const answer = deferred<AgentProposalActionFailure | null>()
    const owner = ownerActions({ start: jest.fn().mockReturnValue(answer.promise) })
    const view = (activeDecision: AgentActiveDecision | null) => (
      <Conversation messages={PROPOSAL_MESSAGES} actions={owner} activeDecision={activeDecision} calls={[refused]} />
    )
    const { rerender } = render(view(null), { wrapper: TestWrapper })
    await user.click(screen.getByRole('button', { name: 'Start' }))
    rerender(view({ proposalId: 'p1', action: 'start' }))
    await act(async () => { answer.resolve({ detail: 'Request timed out.', uncertain: true }) })

    expect(screen.getByRole('alert')).toHaveTextContent('Request timed out.')
    expect(screen.queryByText(refusal)).not.toBeInTheDocument()

    rerender(view(null))

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByText(refusal)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Start' })).toBeEnabled()
  })
})

describe("A turn's proposals", () => {
  const PROPOSAL = proposedCall()
  const CARD = 'Proposed scan: airt.jailbreak on grok'

  it('should send only the owner decision on the saved proposal', async () => {
    const user = userEvent.setup()
    const owner = ownerActions()
    render(<Conversation messages={PROPOSAL_MESSAGES} actions={owner} calls={[PROPOSAL]} />,
      { wrapper: TestWrapper })
    const card = within(screen.getByRole('group', { name: CARD }))

    expect(card.queryByRole('textbox')).not.toBeInTheDocument()
    await user.click(card.getByRole('button', { name: 'Ask for changes' }))
    await user.click(card.getByRole('button', { name: 'Start' }))

    expect(owner.askForChanges).toHaveBeenCalledWith('w1', CARD)
    expect(owner.start).toHaveBeenCalledWith('w1')
    expect(owner.dismiss).not.toHaveBeenCalled()
  })

  it('should group proposals and let other readers inspect them without deciding', async () => {
    const user = userEvent.setup()
    const second = proposedCall({
      id: 'w2', status: 'failed', arguments: { body: { scenario_name: 'garak.encoding', target_name: 'grok' } },
    })
    render(<Conversation messages={PROPOSAL_MESSAGES} calls={[PROPOSAL, second]} />, { wrapper: TestWrapper })
    const group = within(screen.getByRole('group', { name: '2 proposals' }))
    await user.click(group.getByRole('button', { name: CARD, expanded: false }))
    await user.click(group.getByRole('button', { name: 'Proposed scan: garak.encoding on grok', expanded: false }))
    expect(group.getByText('Not started')).toBeInTheDocument()
    expect(group.getByText('The scan was refused.')).toBeInTheDocument()
    expect(group.queryByRole('button', { name: /^(Start|Dismiss|Ask for changes)$/ })).not.toBeInTheDocument()
  })

  it('should not offer a start that may have run again', () => {
    render(<Conversation messages={PROPOSAL_MESSAGES} actions={ownerActions()} calls={[{ ...PROPOSAL, status: 'unknown' }]} />,
      { wrapper: TestWrapper })
    const card = within(screen.getByRole('group', { name: CARD }))

    expect(card.getByText(/The scan may have started/)).toBeInTheDocument()
    expect(card.queryByRole('button', { name: /^(Start|Dismiss|Ask for changes)$/ })).not.toBeInTheDocument()
  })
})
