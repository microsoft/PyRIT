import { useEffect } from 'react'

import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, Input, webLightTheme } from '@fluentui/react-components'
import { createMemoryRouter, RouterProvider } from 'react-router'

import { attacksApi, convertersApi, mediaApi } from '@/services/api'
import { useConversationDraft } from '@/hooks/useConversationDraft'
import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import HelpField from '@/components/HelpField'
import type { AddMessageResponse, BackendMessage, ChatConverterSnapshot, ConversationDraftMessage, TargetInstance } from '@/types'
import { toConversationDraft } from '@/utils/conversationDraft'

import ConversationEditor from './ConversationEditor'
import * as converterPanelModule from './ConverterPanel/ConverterPanel'

jest.mock('@/services/api', () => ({
  attacksApi: { saveConversation: jest.fn() },
  convertersApi: { listConverters: jest.fn(), listConverterTypes: jest.fn(), previewConversion: jest.fn() },
  mediaApi: { upload: jest.fn() },
}))

const source: BackendMessage[] = [{
  turn_number: 0, role: 'user', created_at: '2026-01-01T00:00:00Z',
  message_pieces: [
    { id: 'source-1', original_value_data_type: 'text', original_value: 'First piece',
      converted_value_data_type: 'text', converted_value: 'First piece', scores: [], response_error: 'none' },
    { id: 'source-2', original_value_data_type: 'text', original_value: 'Second piece',
      converted_value_data_type: 'text', converted_value: 'Converted second', scores: [], response_error: 'none' },
  ],
}, {
  turn_number: 1, role: 'assistant', created_at: '2026-01-01T00:00:01Z',
  message_pieces: [
    { id: 'source-3', original_value_data_type: 'text', original_value: 'Reply',
      converted_value_data_type: 'text', converted_value: 'Reply', scores: [], response_error: 'none' },
  ],
}]

let latestDraftMessages: ConversationDraftMessage[] | undefined

function setupEditor(
  messages: ConversationDraftMessage[] = toConversationDraft(source),
  disabledReason?: string,
  target?: TargetInstance,
  newAttackDisabledReason?: string,
  initialConverters?: ChatConverterSnapshot,
  contextualHelp = false,
  unsavedImport?: boolean,
) {
  const onSaved = jest.fn()
  const onExit = jest.fn()
  function EditorHarness() {
    const controller = useConversationDraft()
    latestDraftMessages = controller.draft?.messages
    const { begin } = controller
    useEffect(() => {
      begin({
        messages, initialObjective: 'Objective', objective: 'Objective', target: target ?? null,
        sourceAttackId: 'source-attack', sourceConversationId: 'source-conversation', labels: { operator: 'owner' },
        unsavedImport,
      })
    }, [begin])
    const leaveEditor = async (): Promise<boolean> => {
      onExit()
      if (controller.dirty) return controller.save('same_attack', onSaved)
      controller.discard()
      return true
    }
    return controller.draft && <>
      {contextualHelp && <>
        <div data-conversation-editor-controls>
          <HelpField label="Objective target" help="The model or endpoint you are testing."><Input /></HelpField>
        </div>
        <p>Outside the editor</p>
      </>}
      <ConversationEditor controller={controller}
        initialConverters={initialConverters}
        onExit={contextualHelp ? leaveEditor : undefined}
        sameAttackDisabledReason={disabledReason} newAttackDisabledReason={newAttackDisabledReason} onSaved={onSaved} />
    </>
  }
  const router = createMemoryRouter([{
    path: '/',
    element: <EditorHarness />,
  }, { path: '/next', element: <p>Next page</p> }])
  const { unmount } = render(
    <FluentProvider theme={webLightTheme}>
      <UserPreferencesProvider accountKey={null}>
        <RouterProvider router={router} />
      </UserPreferencesProvider>
    </FluentProvider>,
  )
  return { onSaved, onExit, router, unmount }
}

describe('ConversationEditor', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    jest.mocked(attacksApi.saveConversation).mockImplementation(() => new Promise(() => {}))
    jest.mocked(convertersApi.listConverters).mockResolvedValue({ items: [] })
    jest.mocked(convertersApi.listConverterTypes).mockResolvedValue({ items: [] })
    jest.mocked(mediaApi.upload).mockResolvedValue({ value: 'pyrit-upload:editor' })
  })

  it.each(['note', 'tooltip'] as const)('keeps a dirty editor open when reading and selecting contextual help in a %s', async (role: 'note' | 'tooltip') => {
    const user = userEvent.setup()
    const { onExit, onSaved } = setupEditor(undefined, undefined, undefined, undefined, undefined, true)
    const prompt = within(screen.getByRole('region', { name: 'Message 1' })).getAllByPlaceholderText('Type prompt here')[0]
    await user.clear(prompt)
    await user.type(prompt, 'Unsaved changes')
    if (role === 'note') {
      await user.click(screen.getByRole('button', { name: /Objective target.*information/i }))
    } else {
      await user.hover(screen.getByText('Objective target'))
    }
    const help = await screen.findByRole(role)
    expect(help).toHaveTextContent('The model or endpoint you are testing.')
    expect(help).toHaveAttribute('data-conversation-editor-controls')
    await user.click(help)
    expect(onExit).not.toHaveBeenCalled()
    expect(attacksApi.saveConversation).not.toHaveBeenCalled()
    await user.pointer([
      { keys: '[MouseLeft>]', target: help, offset: 0 },
      { target: help, offset: 10 },
      { keys: '[/MouseLeft]' },
    ])
    expect(window.getSelection()?.toString()).toBe('The model ')
    expect(onExit).not.toHaveBeenCalled()
    expect(attacksApi.saveConversation).not.toHaveBeenCalled()
    expect(onSaved).not.toHaveBeenCalled()
    expect(screen.getByTestId('conversation-editor')).toBeVisible()
    expect(prompt).toHaveValue('Unsaved changes')
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()

    await user.click(screen.getByText('Outside the editor'))
    expect(onExit).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(attacksApi.saveConversation).toHaveBeenCalledTimes(1))
    expect(jest.mocked(attacksApi.saveConversation).mock.calls[0][0].messages[0].pieces[0].original_value).toBe('Unsaved changes')
  })

  it('dismisses nested contextual help with Escape without saving or discarding a dirty editor', async () => {
    const user = userEvent.setup()
    const { onExit } = setupEditor(undefined, undefined, undefined, undefined, undefined, true)
    const prompt = within(screen.getByRole('region', { name: 'Message 1' })).getAllByPlaceholderText('Type prompt here')[0]
    await user.type(prompt, ' changed')
    const information = screen.getByRole('button', { name: /Objective target.*information/i })
    await user.click(information)
    expect(await screen.findByRole('note')).toBeVisible()
    await user.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByRole('note')).not.toBeInTheDocument())
    await waitFor(() => expect(information).toHaveFocus())
    expect(onExit).not.toHaveBeenCalled()
    expect(attacksApi.saveConversation).not.toHaveBeenCalled()
    expect(prompt).toHaveValue('First piece changed')
    expect(screen.getByTestId('conversation-editor')).toBeVisible()
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    await user.click(screen.getByText('Objective target'))
    expect(screen.getByRole('textbox', { name: 'Objective target' })).toHaveFocus()
    expect(onExit).not.toHaveBeenCalled()
  })

  it.each([false, true])('cancels without a discard warning after unmatched conversions (empty: %s)', async (empty: boolean) => {
    const user = userEvent.setup()
    const panel = jest.spyOn(converterPanelModule, 'default').mockImplementation(({ onApply }: Parameters<typeof converterPanelModule.default>[0]) => (
      <button onClick={() => onApply?.(empty ? {} : {
        missing: {
          pieceId: 'missing', pieceType: 'text', originalValue: 'Removed prompt',
          convertedValue: 'Converted', convertedDataType: 'text', converterInstanceIds: ['converter'],
        },
      })}>Apply conversions</button>
    ))
    try {
      setupEditor()
      await user.click(within(screen.getByRole('region', { name: 'Message 1' })).getAllByRole('button', { name: 'Toggle converter panel' })[0])
      await user.click(screen.getByRole('button', { name: 'Apply conversions' }))
      await user.click(screen.getByRole('button', { name: 'Cancel' }))
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
      expect(screen.queryByTestId('conversation-editor')).not.toBeInTheDocument()
    } finally {
      panel.mockRestore()
    }
  })

  it('saves the active editor without Done and preserves piece order and source references', async () => {
    const user = userEvent.setup()
    setupEditor()
    const first = screen.getByRole('region', { name: 'Message 1' })
    const text = within(first).getAllByPlaceholderText('Type prompt here')[0]
    await user.clear(text)
    await user.type(text, 'Changed{Enter}line')
    expect(screen.queryByRole('button', { name: 'Send message' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Save conversation' }))
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Save conversation' }))
    await waitFor(() => expect(attacksApi.saveConversation).toHaveBeenCalledTimes(1))
    const request = jest.mocked(attacksApi.saveConversation).mock.calls[0][0]
    expect(request.messages[0].pieces.map((piece) => piece.original_value)).toEqual(['Changed\nline', 'Second piece'])
    expect(request.messages[0].pieces[0].source_piece_id).toBe('source-1')
    expect(request.messages[0].pieces[1].converted_value).toBe('Converted second')
    expect(request.messages[1].role).toBe('simulated_assistant')
    expect(source[0].message_pieces[0].original_value).toBe('First piece')
  })

  it('preserves an untouched converted piece when editing and clearing another working input', async () => {
    const user = userEvent.setup()
    const messages = toConversationDraft(source)
    messages[0].pieces[0] = {
      ...messages[0].pieces[0], converted_value: 'Converted first',
      converted_value_data_type: 'text', applied_converter_ids: ['first-converter'],
    }
    messages[0].pieces[1].applied_converter_ids = ['second-converter']
    setupEditor(messages)
    const first = within(screen.getByRole('region', { name: 'Message 1' }))
    await user.click(first.getAllByRole('button', { name: 'Toggle converter panel' })[0])
    const input = screen.getAllByRole('textbox', { name: 'Working input - Message 1: text' })[0]
    await user.clear(input)
    await user.type(input, 'Manual first')
    expect(first.getAllByRole('textbox', { name: 'Converted prompt' })[1]).toHaveValue('Converted second')
    await user.clear(input)
    await user.type(input, 'First piece')
    expect(first.getAllByRole('textbox', { name: 'Converted prompt' })).toHaveLength(1)
    expect(first.getByRole('textbox', { name: 'Converted prompt' })).toHaveValue('Converted second')
    await user.click(screen.getByRole('button', { name: 'Close converters' }))
    await user.click(screen.getByRole('button', { name: 'Save conversation' }))
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Save conversation' }))
    await waitFor(() => expect(attacksApi.saveConversation).toHaveBeenCalledTimes(1))
    const pieces = jest.mocked(attacksApi.saveConversation).mock.calls[0][0].messages[0].pieces
    expect(pieces[0].converted_value).toBeUndefined()
    expect(pieces[1]).toMatchObject({
      original_value: 'Second piece', converted_value: 'Converted second', converted_value_data_type: 'text',
      applied_converter_ids: ['second-converter'], source_piece_id: 'source-2',
    })
  })

  it('shows a blob-stored converted file through its display URL and drops the URL when cleared', async () => {
    const user = userEvent.setup()
    const stored = 'https://acct.blob.core.windows.net/results/prompt-memory-entries/images/qr.png'
    const signed = `${stored}?sv=2024&sig=test`
    setupEditor(toConversationDraft([{
      turn_number: 0, role: 'user', created_at: '2026-01-01T00:00:00Z',
      message_pieces: [{
        id: 'source-qr', original_value_data_type: 'text', original_value: 'Make a QR code',
        converted_value_data_type: 'image_path', converted_value: stored, converted_value_url: signed,
        scores: [], response_error: 'none',
      }],
    }]))

    expect(screen.getByTestId('converted-file-preview-image')).toHaveAttribute('src', signed)
    expect(screen.getByTestId('converted-file-open')).toHaveAttribute('href', signed)
    await user.click(screen.getByTestId('clear-converted-file-chip'))

    expect(screen.queryByTestId('converted-file-chip')).not.toBeInTheDocument()
    expect(latestDraftMessages?.[0].pieces[0]).toMatchObject({ converted_value: undefined, convertedPreviewUrl: undefined })
  })

  it('shows the missing-file state for a converted file whose display URL is not a URL', async () => {
    const missing = '/results/missing/qr.png'
    setupEditor(toConversationDraft([{
      turn_number: 0, role: 'user', created_at: '2026-01-01T00:00:00Z',
      message_pieces: [{
        id: 'source-qr', original_value_data_type: 'text', original_value: 'Make a QR code',
        converted_value_data_type: 'image_path', converted_value: missing, converted_value_url: missing,
        scores: [], response_error: 'none',
      }],
    }]))

    const chip = within(screen.getByTestId('converted-file-chip'))
    expect(chip.getByRole('status')).toHaveTextContent('File is missing.')
    expect(chip.getByText('qr.png')).toBeInTheDocument()
    expect(chip.queryByRole('img')).not.toBeInTheDocument()
    expect(chip.queryByTestId('converted-file-open')).not.toBeInTheDocument()
    expect(chip.getByRole('button', { name: 'Clear converted file' })).toBeInTheDocument()
  })

  it('shows an applied media conversion through its display URL and never saves it', async () => {
    const user = userEvent.setup()
    const stored = 'https://acct.blob.core.windows.net/results/prompt-memory-entries/images/qr.png'
    const signed = `${stored}?sv=2024&sig=test`
    const messages = toConversationDraft(source)
    const pieceId = messages[0].pieces[0].draftId
    const panel = jest.spyOn(converterPanelModule, 'default').mockImplementation(({ onApply }: Parameters<typeof converterPanelModule.default>[0]) => <>
      <button onClick={() => onApply?.({ [pieceId]: {
        pieceId, pieceType: 'text', originalValue: 'First piece', convertedValue: stored,
        convertedValueUrl: signed, convertedDataType: 'image_path', converterInstanceIds: ['qr'],
      } })}>Apply signed conversion</button>
      <button onClick={() => onApply?.({ [pieceId]: {
        pieceId, pieceType: 'text', originalValue: 'First piece', convertedValue: '/results/other.png',
        convertedDataType: 'image_path', converterInstanceIds: ['qr'],
      } })}>Apply local conversion</button>
    </>)
    try {
      setupEditor(messages)
      const first = within(screen.getByRole('region', { name: 'Message 1' }))
      await user.click(first.getAllByRole('button', { name: 'Toggle converter panel' })[0])
      await user.click(screen.getByRole('button', { name: 'Apply signed conversion' }))
      expect(first.getByTestId('converted-file-preview-image')).toHaveAttribute('src', signed)
      expect(first.getByTestId('converted-file-open')).toHaveAttribute('href', signed)

      await user.click(screen.getByRole('button', { name: 'Apply local conversion' }))
      expect(first.getByTestId('converted-file-preview-image'))
        .toHaveAttribute('src', `/api/media?path=${encodeURIComponent('/results/other.png')}`)
      await user.click(screen.getByRole('button', { name: 'Apply signed conversion' }))

      await user.click(screen.getByRole('button', { name: 'Save conversation' }))
      await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Save conversation' }))
      await waitFor(() => expect(attacksApi.saveConversation).toHaveBeenCalledTimes(1))
      const request = jest.mocked(attacksApi.saveConversation).mock.calls[0][0]
      expect(request.messages[0].pieces[0]).toMatchObject({ converted_value: stored, converted_value_data_type: 'image_path' })
      expect(JSON.stringify(request)).not.toContain('sig=test')
    } finally {
      panel.mockRestore()
    }
  })

  it('applies a temporary converter immediately and saves its signed provenance', async () => {
    const user = userEvent.setup()
    const temporary = { source_name: 'caesar', source_hash: 'registered-hash', params: { caesar_offset: 3 } }
    jest.mocked(convertersApi.listConverters).mockResolvedValue({ items: [{
      converter_id: 'caesar', is_llm_based: false, reconstructable: true,
      identifier: {
        class_name: 'CaesarConverter', class_module: 'pyrit.converter', hash: 'registered-hash',
        pyrit_version: 'test', supported_input_types: ['text'], supported_output_types: ['text'],
      },
    }] })
    jest.mocked(convertersApi.previewConversion).mockResolvedValue({
      original_value: 'First piece', original_value_data_type: 'text',
      converted_value: 'Private output', converted_value_data_type: 'text',
      steps: [{
        converter_id: 'caesar', converter_type: 'CaesarConverter',
        input_value: 'First piece', input_data_type: 'text', output_value: 'Private output',
        output_data_type: 'text', provenance: 'signed-private-stage',
      }],
    })
    const messages = toConversationDraft([source[0]])
    messages[0].pieces = messages[0].pieces.slice(0, 1)
    setupEditor(messages, undefined, undefined, undefined, {
      generation: '', pipelines: { text: [{ id: 'private-stage', converterId: 'caesar', temporary }] },
      workingInputs: {}, stageResults: {}, errors: {}, applied: {},
    })
    await user.click(screen.getByRole('button', { name: 'Toggle converter panel' }))
    const panel = await screen.findByTestId('converter-panel')
    await user.click(within(panel).getByRole('button', { name: 'Convert 1 message' }))
    expect(await screen.findByRole('textbox', { name: 'Converted prompt' })).toHaveValue('Private output')
    expect(convertersApi.previewConversion).toHaveBeenCalledWith({
      original_value: 'First piece', original_value_data_type: 'text',
      converter_ids: ['caesar'], converter_specs: [temporary],
    })
    await user.click(screen.getByRole('button', { name: 'Close converters' }))
    await user.click(screen.getByRole('button', { name: 'Save conversation' }))
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Save conversation' }))
    await waitFor(() => expect(attacksApi.saveConversation).toHaveBeenCalledTimes(1))
    expect(jest.mocked(attacksApi.saveConversation).mock.calls[0][0].messages[0].pieces[0]).toMatchObject({
      converted_value: 'Private output', applied_converter_ids: ['caesar'],
      applied_converter_provenance: ['signed-private-stage'],
    })
  })

  it('switches from one-message stage view to batch final-only view through chat selection', async () => {
    const user = userEvent.setup()
    setupEditor()
    await user.click(within(screen.getByRole('region', { name: 'Message 1' })).getAllByRole('button', { name: 'Toggle converter panel' })[0])
    expect(await screen.findByText('Select messages in chat.')).toBeInTheDocument()
    expect(screen.getAllByTestId('converter-input-value')).toHaveLength(2)
    await user.click(screen.getByRole('checkbox', { name: 'Select message 2' }))
    expect(screen.queryByText(/^\d+ selected$/)).not.toBeInTheDocument()
    expect(screen.queryAllByTestId('converter-input-value')).toHaveLength(0)
    await user.click(within(screen.getByRole('region', { name: 'Message 2' })).getByRole('button', { name: 'Toggle converter panel' }))
    expect(screen.getByRole('checkbox', { name: 'Select message 1' })).not.toBeChecked()
    expect(screen.getByRole('checkbox', { name: 'Select message 2' })).toBeChecked()
    expect(screen.getAllByTestId('converter-input-value')).toHaveLength(1)
  })

  it('keeps Save as a single tab stop when a destination reason applies but Save is enabled', async () => {
    const user = userEvent.setup()
    setupEditor(undefined, undefined, undefined, 'New attacks are unavailable for this conversation.')
    const save = await screen.findByRole('button', { name: 'Save conversation' })
    const cancel = screen.getByRole('button', { name: 'Cancel' })
    expect(save).toBeEnabled()
    cancel.focus()
    await user.tab()
    expect(save).toHaveFocus()
  })

  it('disables Same attack with a focusable reason and permits a targetless new attack', async () => {
    const user = userEvent.setup()
    setupEditor([], 'This attack belongs to another operator.')
    await user.click(screen.getByRole('button', { name: 'Save conversation' }))
    expect(screen.getByRole('radio', { name: 'Same attack' })).toBeDisabled()
    expect(screen.getByLabelText('This attack belongs to another operator.')).toHaveAttribute('tabindex', '0')
    expect(screen.getByRole('radio', { name: 'New attack' })).toBeChecked()
    expect(screen.queryByText('A target is optional. Select one in chat before sending.')).not.toBeInTheDocument()
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Save conversation' }))
    await waitFor(() => expect(attacksApi.saveConversation).toHaveBeenCalledTimes(1))
    expect(jest.mocked(attacksApi.saveConversation).mock.calls[0][0]).toMatchObject({
      destination: 'new_attack', objective: 'Objective', messages: [],
    })
    expect(jest.mocked(attacksApi.saveConversation).mock.calls[0][0].target_registry_name).toBeUndefined()
  })

  it('disables New attack while defaults load without blocking saves to the same attack', async () => {
    const user = userEvent.setup()
    setupEditor(undefined, undefined, undefined, 'Default labels are not ready.')
    await user.click(screen.getByRole('button', { name: 'Save conversation' }))
    expect(screen.getByRole('radio', { name: 'New attack' })).toBeDisabled()
    expect(screen.getByRole('radio', { name: 'Same attack' })).toBeChecked()
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Save conversation' }))
    await waitFor(() => expect(attacksApi.saveConversation).toHaveBeenCalledWith(expect.objectContaining({
      destination: 'same_attack',
    })))
  })

  it('blocks confirmation when a new attack is the only destination and defaults are unavailable', async () => {
    const user = userEvent.setup()
    setupEditor(undefined, 'No saved attack exists yet.', undefined, 'Default labels are not ready.')
    await user.click(screen.getByRole('button', { name: 'Save conversation' }))
    expect(screen.getByRole('radio', { name: 'New attack' })).toBeChecked()
    expect(within(screen.getByRole('dialog')).getByText('Default labels are not ready.')).toBeInTheDocument()
    const confirm = within(screen.getByRole('dialog')).getByRole('button', { name: 'Save conversation' })
    expect(confirm).toBeDisabled()
    await user.click(confirm)
    expect(attacksApi.saveConversation).not.toHaveBeenCalled()
  })

  it('inserts and removes messages with roles inside the prompt and no edit toolbar', async () => {
    const user = userEvent.setup()
    setupEditor()
    expect(screen.queryByRole('textbox', { name: 'Draft objective' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Edit message' })).not.toBeInTheDocument()
    expect(screen.queryByText('The original messages stay unchanged.')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Insert message after message 1' }))
    const inserted = screen.getByRole('region', { name: 'Message 2' })
    expect(within(inserted).getAllByRole('option').map((option: HTMLElement) => option.textContent))
      .toEqual(['system', 'developer', 'user', 'simulated_assistant'])
    await user.selectOptions(within(inserted).getByRole('combobox', { name: 'Role for message 2' }), 'system')
    await user.type(within(inserted).getByPlaceholderText('Type prompt here'), 'Inserted context')
    await user.click(screen.getByRole('button', { name: 'Delete message 3' }))
    await user.click(screen.getByRole('button', { name: 'Save conversation' }))
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Save conversation' }))
    await waitFor(() => expect(attacksApi.saveConversation).toHaveBeenCalledTimes(1))
    const { messages } = jest.mocked(attacksApi.saveConversation).mock.calls[0][0]
    expect(messages).toHaveLength(2)
    expect(messages[1]).toMatchObject({ role: 'system', pieces: [{ original_value: 'Inserted context' }] })
  })

  it('keeps tool editing available in the content menu', async () => {
    const user = userEvent.setup()
    setupEditor()
    await user.click(within(screen.getByRole('region', { name: 'Message 2' })).getByRole('button', { name: 'Add content' }))
    await user.click(screen.getByRole('menuitem', { name: 'Add tool call' }))
    await user.type(screen.getByRole('textbox', { name: 'call_id' }), 'call-1')
    await user.type(screen.getByRole('textbox', { name: 'name' }), 'test_tool')
    expect(screen.getByRole('textbox', { name: 'Raw function_call content' })).toHaveValue(
      '{"type":"function_call","call_id":"call-1","name":"test_tool","arguments":"{}"}',
    )
    expect(screen.getByRole('button', { name: 'Save conversation' })).toBeEnabled()
  })

  it('creates a linked response with the tool role and saves text after deleting both tool pieces', async () => {
    const user = userEvent.setup()
    setupEditor()
    const assistant = screen.getByRole('region', { name: 'Message 2' })
    await user.click(within(assistant).getByRole('button', { name: 'Add content' }))
    expect(screen.getByRole('menuitem', { name: 'Add tool response' })).toHaveAttribute('aria-disabled', 'true')
    await user.click(screen.getByRole('menuitem', { name: 'Add tool call' }))
    await user.type(screen.getByRole('textbox', { name: 'call_id' }), 'call-1')
    await user.type(screen.getByRole('textbox', { name: 'name' }), 'lookup')
    await user.click(within(assistant).getAllByRole('button', { name: 'Add content' })[0])
    await user.click(screen.getByRole('menuitem', { name: 'Add tool response' }))
    const response = screen.getByRole('region', { name: 'Message 3' })
    expect(within(response).getByRole('combobox')).toHaveValue('simulated_tool')
    expect(within(response).getByRole('textbox', { name: 'call_id' })).toHaveValue('call-1')
    await user.type(within(response).getByRole('textbox', { name: 'output' }), 'answer')
    await user.click(within(assistant).getAllByRole('button', { name: 'Add content' })[0])
    expect(screen.getByRole('menuitem', { name: 'Add tool response' })).toHaveAttribute('aria-disabled', 'true')
    await user.keyboard('{Escape}')
    await user.click(screen.getByRole('button', { name: 'Remove piece 2 from message 2' }))
    expect(screen.getByRole('button', { name: 'Save conversation' })).toHaveAttribute('aria-disabled', 'true')
    await user.click(screen.getByRole('button', { name: 'Delete message 3' }))
    await user.click(screen.getByRole('button', { name: 'Save conversation' }))
    await user.click(screen.getByRole('radio', { name: 'New attack' }))
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Save conversation' }))
    await waitFor(() => expect(attacksApi.saveConversation).toHaveBeenCalledTimes(1))
    const request = jest.mocked(attacksApi.saveConversation).mock.calls[0][0]
    expect(request.destination).toBe('new_attack')
    expect(request.messages[1]).toMatchObject({ role: 'simulated_assistant', pieces: [{ original_value: 'Reply' }] })
    expect(request.messages.flatMap((message) => message.pieces).map((piece) => piece.data_type))
      .toEqual(['text', 'text', 'text'])
  })

  it('preserves developer and tool-only source messages and can attach a linked response', async () => {
    const user = userEvent.setup()
    setupEditor([{
      id: 'developer', role: 'developer', pieces: [{ draftId: 'instruction', data_type: 'text', original_value: 'Instruction' }],
    }, {
      id: 'call', role: 'simulated_assistant', pieces: [{
        draftId: 'tool', data_type: 'function_call',
        original_value: '{"id":"call-1","function":{"name":"lookup","arguments":"{}"}}',
      }],
    }])
    expect(screen.getByRole('combobox', { name: 'Role for message 1' })).toHaveValue('developer')
    await user.click(within(screen.getByRole('region', { name: 'Message 2' })).getByRole('button', { name: 'Add content' }))
    await user.click(screen.getByRole('menuitem', { name: 'Add tool response' }))
    expect(screen.getByRole('combobox', { name: 'Role for message 3' })).toHaveValue('simulated_tool')
    expect(screen.getByRole('button', { name: 'Save conversation' })).toBeEnabled()
  })

  it('keeps the draft and reuses the save identity after a failed request', async () => {
    const user = userEvent.setup()
    jest.mocked(attacksApi.saveConversation).mockRejectedValue(new Error('Connection lost'))
    setupEditor()
    await user.click(screen.getByRole('button', { name: 'Save conversation' }))
    const save = within(screen.getByRole('dialog')).getByRole('button', { name: 'Save conversation' })
    await user.click(save)
    expect(await screen.findByText('Connection lost')).toBeInTheDocument()
    await user.click(save)
    await waitFor(() => expect(attacksApi.saveConversation).toHaveBeenCalledTimes(2))
    const calls = jest.mocked(attacksApi.saveConversation).mock.calls
    expect(calls[0][0].save_id).toBe(calls[1][0].save_id)
    expect(screen.getByRole('region', { name: 'Message 1', hidden: true })).toBeInTheDocument()
  })

  it('blocks navigation from a changed draft and can keep editing', async () => {
    const user = userEvent.setup()
    const { router } = setupEditor()
    await user.type(screen.getAllByPlaceholderText('Type prompt here')[0], ' changed')
    await user.tab()
    await act(async () => { await router.navigate('/next') })
    expect(screen.getByRole('dialog', { name: 'Discard conversation draft?' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Keep editing' }))
    expect((await screen.findAllByPlaceholderText('Type prompt here'))[0]).toHaveValue('First piece changed')
    expect(screen.queryByText('Next page')).not.toBeInTheDocument()
  })

  it.each(['picker', 'drop'])('should add a file from %s as an ordered piece without persisting its object URL', async (inputMethod: string) => {
    const user = userEvent.setup()
    setupEditor()
    const first = screen.getByRole('region', { name: 'Message 1' })
    const file = new File(['file bytes'], 'sample.txt', { type: 'text/plain' })
    if (inputMethod === 'picker') await user.upload(within(first).getAllByTestId('file-input')[0], file)
    else fireEvent.drop(within(first).getAllByTestId('prompt-editor')[0], {
      dataTransfer: { types: ['Files'], files: [file] },
    })
    expect(within(first).getAllByText(/sample\.txt/)).toHaveLength(1)
    await waitFor(() => expect(mediaApi.upload).toHaveBeenCalledTimes(1))
    expect(attacksApi.saveConversation).not.toHaveBeenCalled()
    await user.click(screen.getByRole('button', { name: 'Save conversation' }))
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Save conversation' }))
    await waitFor(() => expect(attacksApi.saveConversation).toHaveBeenCalledTimes(1))
    const pieces = jest.mocked(attacksApi.saveConversation).mock.calls[0][0].messages[0].pieces
    expect(pieces).toHaveLength(3)
    expect(pieces[2].original_value).toBe('pyrit-upload:editor')
    expect(pieces[2].data_type).toBe('binary_path')
    expect(mediaApi.upload).toHaveBeenCalledTimes(1)
  })

  it('keeps editing available while Save waits for the existing attachment upload', async () => {
    const user = userEvent.setup()
    let finishUpload: (value: { value: string }) => void = () => {}
    jest.mocked(mediaApi.upload).mockImplementationOnce(() => new Promise((resolve) => { finishUpload = resolve }))
    setupEditor()
    const first = screen.getByRole('region', { name: 'Message 1' })
    await user.upload(within(first).getAllByTestId('file-input')[0], new File(['image'], 'photo.png', { type: 'image/png' }))
    await waitFor(() => expect(mediaApi.upload).toHaveBeenCalledTimes(1))
    expect(screen.getByRole('status')).toHaveTextContent('Uploading attachments...')
    const text = within(first).getAllByPlaceholderText('Type prompt here')[0]
    await user.type(text, ' edited')
    expect(text).toHaveValue('First piece edited')
    await user.click(screen.getByRole('button', { name: 'Save conversation' }))
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Save conversation' }))
    expect(attacksApi.saveConversation).not.toHaveBeenCalled()
    await act(async () => { finishUpload({ value: 'pyrit-upload:completed' }) })
    await waitFor(() => expect(attacksApi.saveConversation).toHaveBeenCalledTimes(1))
    expect(jest.mocked(attacksApi.saveConversation).mock.calls[0][0].messages[0].pieces[2].original_value)
      .toBe('pyrit-upload:completed')
    expect(mediaApi.upload).toHaveBeenCalledTimes(1)
  })

  it('retains the editor draft after upload failure and allows retry or removal', async () => {
    const user = userEvent.setup()
    jest.mocked(mediaApi.upload).mockRejectedValueOnce(new Error('Storage unavailable'))
    setupEditor()
    const first = screen.getByRole('region', { name: 'Message 1' })
    await user.upload(within(first).getAllByTestId('file-input')[0], new File(['image'], 'photo.png', { type: 'image/png' }))
    expect(await screen.findByText(/Upload failed for photo.png: Storage unavailable/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Save conversation' })).toHaveAttribute('aria-disabled', 'true')
    expect(within(first).getAllByPlaceholderText('Type prompt here')[0]).toHaveValue('First piece')
    await user.click(screen.getByRole('button', { name: 'Retry upload' }))
    await waitFor(() => expect(screen.queryByText(/Upload failed for photo.png/)).not.toBeInTheDocument())
    expect(mediaApi.upload).toHaveBeenCalledTimes(2)
    expect(screen.getByRole('button', { name: 'Save conversation' })).toBeEnabled()
    await user.click(screen.getByRole('button', { name: 'Remove photo.png' }))
    expect(screen.queryByText('photo.png')).not.toBeInTheDocument()
  })

  it('does not navigate after a save completes on an unmounted editor', async () => {
    const user = userEvent.setup()
    let complete: (response: AddMessageResponse) => void = () => {}
    jest.mocked(attacksApi.saveConversation).mockImplementation(() => new Promise((resolve) => { complete = resolve }))
    const { onSaved, unmount } = setupEditor()
    await user.click(screen.getByRole('button', { name: 'Save conversation' }))
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Save conversation' }))
    await waitFor(() => expect(attacksApi.saveConversation).toHaveBeenCalledTimes(1))
    unmount()
    await act(async () => {
      complete({
        attack: {
          attack_result_id: 'source-attack', conversation_id: 'source-conversation', attack_type: 'ManualAttack',
          objective: 'Objective', converters: [], message_count: 2, related_conversation_ids: ['saved'], labels: {},
          created_at: '', updated_at: '',
        },
        messages: { conversation_id: 'saved', messages: source, target_response_status: null },
      })
    })
    expect(onSaved).not.toHaveBeenCalled()
  })

  it('protects untouched imported content from silent discard on cancel and navigation', async () => {
    const user = userEvent.setup()
    const { router } = setupEditor(
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      false,
      true,
    )
    expect(screen.getByTestId('conversation-editor')).toBeInTheDocument()

    // 1. Clicking Cancel without editing prompts for discard confirmation
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(screen.getByRole('dialog', { name: 'Discard conversation draft?' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Keep editing' }))
    expect(screen.queryByRole('dialog', { name: 'Discard conversation draft?' })).not.toBeInTheDocument()
    expect(screen.getByTestId('conversation-editor')).toBeInTheDocument()

    // 2. Navigating away without editing blocks navigation and prompts for discard confirmation
    await act(async () => { await router.navigate('/next') })
    expect(screen.getByRole('dialog', { name: 'Discard conversation draft?' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Keep editing' }))
    expect(screen.queryByText('Next page')).not.toBeInTheDocument()
    expect(screen.getByTestId('conversation-editor')).toBeInTheDocument()
  })
})

it('revokes the blob URL when an attachment is removed from the editor', async () => {
  const user = userEvent.setup()
  const mockObjectUrl = 'blob:http://localhost/attach-1'
  global.URL.createObjectURL = jest.fn().mockReturnValue(mockObjectUrl)
  global.URL.revokeObjectURL = jest.fn()
  setupEditor()

  const first = screen.getByRole('region', { name: 'Message 1' })
  await user.upload(within(first).getAllByTestId('file-input')[0], new File(['x'], 'photo.png', { type: 'image/png' }))

  await user.click(await screen.findByRole('button', { name: 'Remove photo.png' }))

  expect(global.URL.revokeObjectURL).toHaveBeenCalledWith(mockObjectUrl)
})
