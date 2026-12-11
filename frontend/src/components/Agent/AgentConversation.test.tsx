import type { ReactNode } from 'react'

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'

import { useFollowLatest } from '@/hooks/useFollowLatest'
import { details, message } from '@/test-utils/agentFixtures'
import { makeTarget } from '@/test-utils/targetFixtures'
import type {
  AgentLookup, AgentMessageDetails, AgentProposalStart, AgentProposalStartFailure, AgentScanProposal, BackendMessage,
  TargetInstance,
} from '@/types'

import AgentConversation, { LookupSummary } from './AgentConversation'
import { AGENT_MESSAGE_BOX_ID } from './agentPaneIds'

const LIST_TARGETS: AgentLookup = { name: 'list_targets', arguments: {}, failed: false }
const GET_TARGET: AgentLookup = { name: 'get_target', arguments: { target_registry_name: 'grok' }, failed: false }
const START_SCAN: AgentLookup = {
  name: 'start_scenario_run', arguments: { scenario_name: 'garak.encoding', target: { name: 'grok' } }, failed: false,
}
const FAILED_START: AgentLookup = { ...START_SCAN, failed: true }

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
  readonly onStartProposal?: (proposalId: string) => Promise<AgentProposalStartFailure | null>
}

/** The conversation with its own follow state, as the pane gives it. */
function Conversation({
  messages, messageDetails = [], targets = [], emptyText = null, responding = false, onStartProposal,
}: ConversationProps) {
  const follow = useFollowLatest<HTMLDivElement>({ content: messages.length })
  return (
    <AgentConversation messages={messages} messageDetails={messageDetails} activeLookups={[]} responding={responding}
      interrupted={false} follow={follow} targets={targets} emptyText={emptyText} onStartProposal={onStartProposal} />
  )
}

const PROPOSAL: AgentScanProposal = {
  id: 'p1',
  request: {
    scenario_name: 'airt.jailbreak', target_name: 'grok', techniques: ['base64', 'rot13'],
    datasets: { sources: [{ name: 'harmbench', max_size: 5 }], max_total: 10 },
  },
  start: null,
}

/** A turn whose agent proposed `PROPOSAL`, then asked the operator to press Start. */
const PROPOSED: BackendMessage[] = [
  QUESTION,
  message(1, 'assistant', '{}', { converted_value_data_type: 'function_call' }),
  message(2, 'tool', '{}', { converted_value_data_type: 'function_call_output' }),
  message(3, 'assistant', 'Press Start to run it.'),
]
const PROPOSED_DETAILS = [details(1, { lookups: [START_SCAN] }), details(2, { proposals: [PROPOSAL] })]

/** `PROPOSED_DETAILS`, with the proposal's latest start record as the backend reads it. */
const detailsWithStart = (start: AgentProposalStart): AgentMessageDetails[] =>
  [details(1, { lookups: [START_SCAN] }), details(2, { proposals: [{ ...PROPOSAL, start }] })]

/** Details saying the operator sent each message, by its turn number, to the named agent target. */
const sentTo = (...names: Array<string | null>): AgentMessageDetails[] =>
  names.map((name: string | null, sequence: number) => details(sequence, { target_registry_name: name }))

/** A proposal's card links to scans, so the conversation renders inside a router, as in the app. */
function TestWrapper({ children }: { children: ReactNode }) {
  return (
    <MemoryRouter>
      <FluentProvider theme={webLightTheme}>
        {children}
        <textarea id={AGENT_MESSAGE_BOX_ID} aria-label="Message the agent" />
      </FluentProvider>
    </MemoryRouter>
  )
}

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
    ['a scan proposed among lookups', [LIST_TARGETS, START_SCAN, GET_TARGET],
      'Looked up 2 things · proposed a scan · nothing sent'],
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
    render(<LookupSummary lookups={[LIST_TARGETS, { ...GET_TARGET, failed: true }, START_SCAN]} />, { wrapper: TestWrapper })

    await user.tab()
    await user.keyboard('{Enter}')

    const toggle = screen.getByRole('button', { name: 'Looked up 2 things · proposed a scan · nothing sent' })
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    const calls = within(screen.getByRole('list')).getAllByRole('listitem')
    expect(calls).toHaveLength(3)
    expect(calls[0]).toHaveTextContent(/^list_targets$/)
    expect(calls[1]).toHaveTextContent(/^get_target \(failed\) target_registry_name: grok$/)
    expect(calls[2]).toHaveTextContent(/^start_scenario_run scenario_name: garak\.encoding, target: \{"name":"grok"\}$/)

    await user.keyboard(' ')

    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('list')).not.toBeInTheDocument()
  })
})

describe('A proposed scan', () => {
  it('should follow its turn with what it runs and Start', () => {
    render(<Conversation messages={PROPOSED} messageDetails={PROPOSED_DETAILS} onStartProposal={jest.fn()} />,
      { wrapper: TestWrapper })

    const card = screen.getByRole('region', { name: 'Proposed scan' })
    expect(card.compareDocumentPosition(screen.getByText('Press Start to run it.')) & Node.DOCUMENT_POSITION_PRECEDING)
      .toBeTruthy()
    expect(within(card).getAllByRole('term').map((term: HTMLElement) => term.textContent)).toEqual([
      'Scenario', 'Target', 'Techniques', 'Datasets', 'Objectives',
    ])
    expect(within(card).getByRole('button', { name: 'Start' })).toBeEnabled()
  })

  it('should say why a start failed and let Start try again', async () => {
    const user = userEvent.setup()
    const start = jest.fn<Promise<AgentProposalStartFailure | null>, [string]>()
      .mockResolvedValueOnce({ detail: "Target 'grok' isn't registered.", final: false })
      .mockResolvedValueOnce(null)
    render(<Conversation messages={PROPOSED} messageDetails={PROPOSED_DETAILS} onStartProposal={start} />,
      { wrapper: TestWrapper })

    await user.click(screen.getByRole('button', { name: 'Start' }))

    expect(await screen.findByRole('alert')).toHaveTextContent("Target 'grok' isn't registered.")
    await user.click(screen.getByRole('button', { name: 'Start' }))
    expect(start.mock.calls).toEqual([['p1'], ['p1']])
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('should disable Start while a reply runs', () => {
    render(<Conversation messages={PROPOSED} messageDetails={PROPOSED_DETAILS} responding onStartProposal={jest.fn()} />,
      { wrapper: TestWrapper })

    expect(screen.getByRole('button', { name: 'Start' })).toBeDisabled()
  })

  it('should say once, with its cause, that a start may have started a scan, and not offer Start again', async () => {
    const user = userEvent.setup()
    const detail = 'Scan s1 started, but the conversation couldn\'t record it. Check Scan history.'
    const start = jest.fn().mockResolvedValue({ detail, final: true })
    const { rerender } = render(<Conversation messages={PROPOSED} messageDetails={PROPOSED_DETAILS} onStartProposal={start} />,
      { wrapper: TestWrapper })

    await user.click(screen.getByRole('button', { name: 'Start' }))
    expect(await screen.findByRole('alert')).toHaveTextContent(detail)
    // The read after the start brings its record, which still left it starting.
    rerender(<Conversation messages={PROPOSED} onStartProposal={start}
      messageDetails={detailsWithStart({ proposal_id: 'p1', status: 'starting', scenario_result_id: null })} />)

    const card = screen.getByRole('region', { name: 'Proposed scan' })
    expect(within(card).getAllByText(/Scan history/)).toHaveLength(1)
    expect(within(card).getByRole('alert')).toHaveTextContent(detail)
    expect(within(card).queryByRole('button', { name: /^Start/ })).not.toBeInTheDocument()
  })

  it('should point a start left starting before a refresh to Scan history, without Start', () => {
    render(<Conversation messages={PROPOSED} onStartProposal={jest.fn()}
      messageDetails={detailsWithStart({ proposal_id: 'p1', status: 'starting', scenario_result_id: null })} />,
    { wrapper: TestWrapper })

    const card = screen.getByRole('region', { name: 'Proposed scan' })
    expect(within(card).getByText(/may have started/)).toBeInTheDocument()
    expect(within(card).getByRole('link', { name: 'Scan history' })).toHaveAttribute('href', '/scanner/history')
    expect(within(card).queryByRole('button', { name: 'Start' })).not.toBeInTheDocument()
  })

  it('should show a refused start with its reason and still offer Start', () => {
    const refused: AgentProposalStart = {
      proposal_id: 'p1', status: 'refused', scenario_result_id: null, detail: "Target 'grok' isn't registered.",
    }
    render(<Conversation messages={PROPOSED} messageDetails={detailsWithStart(refused)} onStartProposal={jest.fn()} />,
      { wrapper: TestWrapper })

    const card = screen.getByRole('region', { name: 'Proposed scan' })
    expect(within(card).getByText("The scan was refused: Target 'grok' isn't registered.")).toBeInTheDocument()
    expect(within(card).getByRole('button', { name: 'Start' })).toBeEnabled()
  })

  it("should show a reader who can't start it what the scan runs and how its start went, without Start", () => {
    const { rerender } = render(<Conversation messages={PROPOSED} messageDetails={PROPOSED_DETAILS} />,
      { wrapper: TestWrapper })

    const card = screen.getByRole('region', { name: 'Proposed scan' })
    expect(within(card).getByText('Not started')).toBeInTheDocument()
    expect(within(card).queryByRole('button', { name: 'Start' })).not.toBeInTheDocument()

    rerender(<Conversation messages={PROPOSED}
      messageDetails={detailsWithStart({ proposal_id: 'p1', status: 'refused', scenario_result_id: null, detail: null })} />)

    expect(within(card).getByText('The scan was refused.')).toBeInTheDocument()
    expect(within(card).queryByRole('button', { name: 'Start' })).not.toBeInTheDocument()
  })
})
