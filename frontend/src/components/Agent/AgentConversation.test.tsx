import type { ReactNode } from 'react'

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import { useFollowLatest } from '@/hooks/useFollowLatest'
import type { AgentLookup, BackendMessage, BackendMessagePiece, TargetInstance } from '@/types'

import AgentConversation from './AgentConversation'
import { AGENT_MESSAGE_BOX_ID } from './agentPaneIds'

const TIMESTAMP = '2026-11-19T00:00:00Z'

const message = (sequence: number, role: string, content: string, dataType = 'text'): BackendMessage => ({
  turn_number: sequence, role, created_at: TIMESTAMP, message_pieces: [{
    id: `piece-${sequence}`, original_value_data_type: dataType, original_value: content,
    converted_value_data_type: dataType, converted_value: content, scores: [], response_error: 'none',
  }],
})

const sentWith = (item: BackendMessage, agentTargetName: string): BackendMessage => ({
  ...item,
  message_pieces: item.message_pieces.map((piece: BackendMessagePiece) => ({
    ...piece, prompt_metadata: { agent_target_registry_name: agentTargetName },
  })),
})

const toolCall = (sequence: number, name: string): BackendMessage => message(sequence, 'assistant', JSON.stringify({
  type: 'function_call', call_id: `call_${sequence}`, name, arguments: '{}',
}), 'function_call')

const toolOutput = (sequence: number): BackendMessage => message(sequence, 'tool', JSON.stringify({
  type: 'function_call_output', call_id: `call_${sequence - 1}`, output: '[]',
}), 'function_call_output')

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
  readonly activeLookups?: AgentLookup[]
  readonly responding: boolean
  readonly interrupted: boolean
  readonly targets?: TargetInstance[]
}

/** The conversation with its own follow state, as the pane gives it. */
function Conversation({ messages, activeLookups = [], responding, interrupted, targets = [] }: ConversationProps) {
  const follow = useFollowLatest<HTMLDivElement>({
    content: `${messages.length}:${activeLookups.length}:${responding}:${interrupted}`,
  })
  return (
    <AgentConversation messages={messages} activeLookups={activeLookups} responding={responding}
      interrupted={interrupted} follow={follow} targets={targets} />
  )
}

function TestWrapper({ children }: { children: ReactNode }) {
  return (
    <FluentProvider theme={webLightTheme}>
      {children}
      <textarea id={AGENT_MESSAGE_BOX_ID} aria-label="Message the agent" />
    </FluentProvider>
  )
}

function setHeights(log: HTMLElement, scrollHeight: number): void {
  Object.defineProperties(log, {
    scrollHeight: { configurable: true, value: scrollHeight },
    clientHeight: { configurable: true, value: 200 },
  })
}

describe('AgentConversation', () => {
  it('should follow new content until scrolled up, then offer Jump to latest to return and follow again', async () => {
    const user = userEvent.setup()
    const { rerender } = render(<Conversation messages={[QUESTION]} responding interrupted={false} />, { wrapper: TestWrapper })
    const log = screen.getByRole('log', { name: 'Agent conversation' })
    setHeights(log, 1000)

    rerender(<Conversation messages={[QUESTION, REPLY]} responding={false} interrupted={false} />)
    expect(log.scrollTop).toBe(1000)
    expect(screen.queryByRole('button', { name: 'Jump to latest' })).not.toBeInTheDocument()

    log.scrollTop = 300
    fireEvent.scroll(log)
    setHeights(log, 1200)
    rerender(<Conversation messages={[QUESTION, REPLY, FOLLOW_UP]} responding interrupted={false} />)
    expect(log.scrollTop).toBe(300)

    await user.click(screen.getByRole('button', { name: 'Jump to latest' }))
    expect(log.scrollTop).toBe(1200)
    expect(screen.queryByRole('button', { name: 'Jump to latest' })).not.toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Message the agent' })).toHaveFocus()

    setHeights(log, 1400)
    rerender(<Conversation messages={[QUESTION, REPLY, FOLLOW_UP]} responding={false} interrupted />)
    expect(log.scrollTop).toBe(1400)
  })

  it('should mark the first message sent to another agent target with its name and model', () => {
    render(
      <Conversation responding={false} interrupted={false} targets={TARGETS} messages={[
        sentWith(QUESTION, 'grok'), sentWith(REPLY, 'grok'),
        sentWith(FOLLOW_UP, 'claude'), sentWith(message(3, 'assistant', 'Sure'), 'claude'),
        sentWith(message(4, 'user', 'Back'), 'retired'),
      ]} />,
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
    ['stays on one target', [sentWith(QUESTION, 'grok'), sentWith(REPLY, 'grok'), sentWith(FOLLOW_UP, 'grok')]],
    ['follows messages saved without a target', [QUESTION, REPLY, sentWith(FOLLOW_UP, 'grok')]],
  ])('should not mark a conversation that %s', (_case: string, messages: BackendMessage[]) => {
    render(<Conversation responding={false} interrupted={false} targets={TARGETS} messages={messages} />,
      { wrapper: TestWrapper })

    expect(screen.queryAllByRole('separator')).toHaveLength(0)
  })

  it("should show one lookup summary per turn and never the tool calls' saved JSON", () => {
    render(
      <Conversation responding={false} interrupted={false} messages={[
        message(0, 'user', 'Which targets do I have?'), toolCall(1, 'list_targets'), toolOutput(2),
        message(3, 'assistant', 'You have grok.'),
        message(4, 'user', 'Any attacks?'), toolCall(5, 'list_attacks'), toolOutput(6), toolCall(7, 'get_attack'),
        toolOutput(8), message(9, 'assistant', 'One, against grok.'),
      ]} />,
      { wrapper: TestWrapper },
    )

    expect(screen.getAllByRole('button', { name: /^Looked up/ }).map((item: HTMLElement) => item.textContent)).toEqual([
      'Looked up 1 thing · nothing sent', 'Looked up 2 things · nothing sent',
    ])
    expect(screen.getByRole('log', { name: 'Agent conversation' })).not.toHaveTextContent(/call_id|function_call/)
    expect(screen.getByText('One, against grok.')).toBeInTheDocument()
  })
})
