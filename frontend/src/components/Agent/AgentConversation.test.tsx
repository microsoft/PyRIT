import type { ReactNode } from 'react'

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import { useFollowLatest } from '@/hooks/useFollowLatest'
import { details, message } from '@/test-utils/agentFixtures'
import type { AgentLookup, AgentMessageDetails, BackendMessage, TargetInstance } from '@/types'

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
  { target_registry_name: 'grok', identifier: { class_name: 'OpenAIChatTarget', hash: 'h1', model_name: 'grok-4.3' } },
  {
    target_registry_name: 'claude',
    identifier: {
      class_name: 'ClaudeChatTarget', hash: 'h2', model_name: 'anthropic/claude-sonnet-4-6',
      underlying_model_name: 'claude-sonnet-4-6',
    },
  },
]

interface ConversationProps {
  readonly messages: BackendMessage[]
  readonly messageDetails?: AgentMessageDetails[]
  readonly targets?: TargetInstance[]
  readonly emptyText?: string | null
}

/** The conversation with its own follow state, as the pane gives it. */
function Conversation({ messages, messageDetails = [], targets = [], emptyText = null }: ConversationProps) {
  const follow = useFollowLatest<HTMLDivElement>({ content: messages.length })
  return (
    <AgentConversation messages={messages} messageDetails={messageDetails} activeLookups={[]} responding={false}
      interrupted={false} follow={follow} targets={targets} emptyText={emptyText} />
  )
}

/** Details saying the operator sent each message, by its turn number, to the named agent target. */
const sentTo = (...names: Array<string | null>): AgentMessageDetails[] =>
  names.map((name: string | null, sequence: number) => details(sequence, { target_registry_name: name }))

function TestWrapper({ children }: { children: ReactNode }) {
  return (
    <FluentProvider theme={webLightTheme}>
      {children}
      <textarea id={AGENT_MESSAGE_BOX_ID} aria-label="Message the agent" />
    </FluentProvider>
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
    ['a scan started among lookups', [LIST_TARGETS, START_SCAN, GET_TARGET], 'Looked up 2 things · started a scan'],
    ['a scan started alone', [START_SCAN], 'Started a scan'],
    ['a scan start that failed', [FAILED_START], 'Tried to start a scan · nothing sent'],
    ['failed scan starts among lookups', [LIST_TARGETS, FAILED_START, FAILED_START],
      'Looked up 1 thing · tried to start 2 scans · nothing sent'],
    ['a scan started after a failed start', [FAILED_START, START_SCAN], 'Started a scan · tried to start a scan'],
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

    const toggle = screen.getByRole('button', { name: 'Looked up 2 things · started a scan' })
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
