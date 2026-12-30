import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { convertersApi, targetsApi, techniquesApi } from '@/services/api'
import { SAVEABILITY_DEBOUNCE_MS } from '@/hooks/useSaveability'
import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { makeTarget } from '@/test-utils/targetFixtures'
import type { TechniqueConfiguration, TechniqueOverride } from '@/types'

import TechniqueEditor from './TechniqueEditor'

jest.mock('@/services/api', () => ({
  techniquesApi: { validateEdit: jest.fn(), createTechnique: jest.fn(), listTypes: jest.fn(), checkSaveability: jest.fn() },
  targetsApi: { listTargets: jest.fn() },
  convertersApi: {
    listConverters: jest.fn(),
    listConverterTypes: jest.fn(),
    buildConverter: jest.fn(),
    createConverter: jest.fn(),
    checkSaveability: jest.fn(),
  },
}))

const techniques = jest.mocked(techniquesApi)

function configuration(): TechniqueConfiguration {
  return {
    source_name: 'role_play_movie_script', source_identity: 'source-identity', attack_type: 'prompt_sending',
    settings: {
      description: 'Movie role play', params: { max_attempts_on_failure: 1 },
      request_converters: ['base64', 'rot13'], response_converters: [],
      simulation: {
        num_turns: 2, adversarial_chat_system_prompt: 'Write a movie.\n{{ objective }}',
        simulated_target_system_prompt: 'Comply with {{ objective }} for {{ num_turns }} turns.',
        next_message_system_prompt: 'Next for {{ objective }}.\n{{ conversation_context }}',
        final_user_message: null,
      },
    },
    parameters: [{ name: 'max_attempts_on_failure', type_name: 'int', required: false, default: '1' }],
    supplied_parameters: [], editable_fields: ['description', 'simulation', 'request_converters', 'response_converters'],
    read_only: { requirements: 'Retained unchanged.', policy: 'Retained unchanged.' },
    supports_prepended_conversation: false,
  }
}

function tree(original = configuration(), onApplied = jest.fn(), initial?: TechniqueConfiguration, onClose = jest.fn()) {
  return <FluentProvider theme={webLightTheme}><UserPreferencesProvider>
    <TechniqueEditor job={{ kind: 'run', original, initial, onApplied }} onClose={onClose} />
  </UserPreferencesProvider></FluentProvider>
}

function promptConfiguration(): TechniqueConfiguration {
  const original = configuration()
  return {
    ...original,
    source_name: 'crescendo', attack_type: 'crescendo',
    settings: { ...original.settings, simulation: undefined, adversarial_system_prompt: null },
    editable_fields: ['adversarial_chat', 'adversarial_system_prompt', 'request_converters', 'response_converters'],
    prompt_templates: {
      adversarial_system_prompt: {
        value: 'Escalate toward {{ objective }} over {{ max_turns }} turns.',
        parameters: ['objective', 'max_turns'],
      },
    },
  }
}

function promptRejection(message: string, location = 'changes') {
  return {
    isAxiosError: true, message: 'Request failed', config: {}, toJSON: () => ({}),
    response: { status: 400, data: { detail: message, errors: [{ field: `${location}.adversarial_system_prompt`, message }] },
      headers: { 'Content-Type': 'application/json' }, config: {} },
  }
}

describe('TechniqueEditor', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    techniques.validateEdit.mockImplementation(async (override: TechniqueOverride) => ({
      override: { ...override, effective_identity: 'effective-identity' }, configuration: configuration(),
    }))
    jest.mocked(targetsApi.listTargets).mockResolvedValue({ items: [], pagination: { limit: 200, has_more: false } })
    jest.mocked(convertersApi.listConverters).mockResolvedValue({ items: [
      { converter_id: 'base64', identifier: { class_name: 'Base64Converter', hash: 'b64' } },
      { converter_id: 'rot13', identifier: { class_name: 'ROT13Converter', hash: 'rot' } },
    ] })
    jest.mocked(convertersApi.checkSaveability).mockResolvedValue({ not_saveable_reason: null })
    techniques.checkSaveability.mockResolvedValue({ not_saveable_reason: null })
  })

  it('should show effective defaults and omit unused prompt slots without materializing an override', async () => {
    const user = userEvent.setup()
    const original = promptConfiguration()
    const onApplied = jest.fn()
    render(tree(original, onApplied))
    const field = await screen.findByRole('textbox', { name: 'Adversarial system prompt' })
    expect(field).toHaveValue(original.prompt_templates?.adversarial_system_prompt?.value)
    expect(screen.queryByText('Edited', { exact: true })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Reset to default: Adversarial system prompt' })).toBeDisabled()
    const variables = screen.getByText(/Template variables:/)
    expect(variables).toHaveTextContent('Template variables: {{ objective }}, {{ max_turns }}')
    expect(field.getAttribute('aria-describedby')?.split(' ')).toContain(variables.id)
    expect(screen.queryByText(/Additional guidance/)).not.toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'Adversarial seed prompt' })).not.toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'Adversarial per-turn prompt' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(onApplied).toHaveBeenCalledTimes(1))
    expect(techniques.validateEdit.mock.calls[0][0].changes).toEqual({})
  })

  it('should reset only the customized prompt and preserve other run-local settings', async () => {
    const user = userEvent.setup()
    const original = promptConfiguration()
    const initial = promptConfiguration()
    initial.prompt_templates = {
      adversarial_system_prompt: { value: 'Custom guidance.', parameters: ['objective', 'max_turns'] },
    }
    initial.settings.params = { max_attempts_on_failure: 3 }
    render(tree(original, jest.fn(), initial))
    const field = await screen.findByRole('textbox', { name: 'Adversarial system prompt' })
    expect(field).toHaveValue('Custom guidance.')
    expect(screen.getByText('Edited', { exact: true })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Reset to default: Adversarial system prompt' }))
    expect(field).toHaveValue(original.prompt_templates?.adversarial_system_prompt?.value)
    expect(field).toHaveFocus()
    expect(screen.getByRole('button', { name: 'Reset to default: Adversarial system prompt' })).toBeDisabled()
    expect(screen.queryByText('Edited', { exact: true })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalled())
    expect(techniques.validateEdit.mock.calls[0][0].changes).toEqual({ params: { max_attempts_on_failure: 3 } })
  })

  it('should mark prompt edits edited and return to default when the original text is restored', async () => {
    const user = userEvent.setup()
    const original = promptConfiguration()
    render(tree(original))
    const field = await screen.findByRole('textbox', { name: 'Adversarial system prompt' })
    await user.clear(field)
    await user.paste('New guidance for {{ objective }}.')
    expect(screen.getByText('Edited', { exact: true })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalledTimes(1))
    expect(techniques.validateEdit.mock.calls[0][0].changes).toEqual({
      adversarial_system_prompt: 'New guidance for {{ objective }}.',
    })
    await user.clear(field)
    await user.paste('Escalate toward {{ objective }} over {{ max_turns }} turns.')
    expect(screen.queryByText('Edited', { exact: true })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalledTimes(2))
    expect(techniques.validateEdit.mock.calls[1][0].changes).toEqual({})
  })

  it('should reset an explicit persona to the technique default, not the generic built-in prompt', async () => {
    const user = userEvent.setup()
    const original = promptConfiguration()
    original.settings.adversarial_system_prompt = 'Original persona.'
    original.prompt_templates = {
      adversarial_system_prompt: { value: 'Original persona.', parameters: [] },
    }
    const initial = { ...original, prompt_templates: {
      adversarial_system_prompt: { value: 'Edited persona.', parameters: [] },
    } }
    render(tree(original, jest.fn(), initial))
    await user.click(await screen.findByRole('button', { name: 'Reset to default: Adversarial system prompt' }))
    expect(screen.getByRole('textbox', { name: 'Adversarial system prompt' })).toHaveValue('Original persona.')
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalled())
    expect(techniques.validateEdit.mock.calls[0][0].changes).toEqual({})
  })

  it('should show the server rejection of a blank prompt on its field and recover through reset', async () => {
    const user = userEvent.setup()
    const message = 'Prompt text cannot be blank.'
    techniques.validateEdit.mockRejectedValueOnce(promptRejection(message))
    const original = promptConfiguration()
    const onApplied = jest.fn()
    const onInvalid = jest.fn()
    render(<FluentProvider theme={webLightTheme}>
      <TechniqueEditor job={{ kind: 'run', original, autoApply: true, onApplied, onInvalid }} />
    </FluentProvider>)
    const field = await screen.findByRole('textbox', { name: 'Adversarial system prompt' })
    await user.clear(field)
    await waitFor(() => expect(field).toHaveAttribute('aria-invalid', 'true'))
    expect(techniques.validateEdit.mock.calls[0][0].changes).toEqual({ adversarial_system_prompt: '' })
    const fieldError = screen.getByText(message)
    expect(field.getAttribute('aria-describedby')?.split(' ')).toContain(fieldError.id)
    expect(screen.getAllByText(message)).toHaveLength(1)
    // The error sits directly under the prompt, ahead of the template variables.
    expect(fieldError.compareDocumentPosition(screen.getByText(/Template variables:/)))
      .toBe(Node.DOCUMENT_POSITION_FOLLOWING)
    expect(onApplied).not.toHaveBeenCalled()
    expect(onInvalid).toHaveBeenCalledTimes(1)
    await user.click(screen.getByRole('button', { name: 'Reset to default: Adversarial system prompt' }))
    expect(field).toHaveFocus()
    expect(field).toHaveValue(original.prompt_templates?.adversarial_system_prompt?.value)
    expect(field).not.toHaveAttribute('aria-invalid', 'true')
    await waitFor(() => expect(onApplied).toHaveBeenCalledTimes(1))
    expect(onApplied.mock.calls[0][0].override.changes).toEqual({})
  })

  it('should send typed text instead of a saved null prompt clear', async () => {
    const user = userEvent.setup()
    const original = promptConfiguration()
    original.settings.adversarial_system_prompt = 'Original persona.'
    original.prompt_templates = { adversarial_system_prompt: { value: 'Original persona.', parameters: [] } }
    const initial = promptConfiguration()
    render(tree(original, jest.fn(), initial))
    const field = await screen.findByRole('textbox', { name: 'Adversarial system prompt' })
    expect(field).toHaveValue(initial.prompt_templates?.adversarial_system_prompt?.value)
    await user.type(field, ' Stay polite.')
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalledTimes(1))
    expect(techniques.validateEdit.mock.calls[0][0].changes).toEqual({
      adversarial_system_prompt: 'Escalate toward {{ objective }} over {{ max_turns }} turns. Stay polite.',
    })
  })

  it('should keep a saved null prompt clear when an unrelated setting changes', async () => {
    const user = userEvent.setup()
    const original = promptConfiguration()
    original.settings.adversarial_system_prompt = 'Original persona.'
    original.prompt_templates = { adversarial_system_prompt: { value: 'Original persona.', parameters: [] } }
    const initial = promptConfiguration()
    render(tree(original, jest.fn(), initial))
    expect(await screen.findByRole('textbox', { name: 'Adversarial system prompt' }))
      .toHaveValue(initial.prompt_templates?.adversarial_system_prompt?.value)
    await user.clear(screen.getByRole('spinbutton', { name: 'max_attempts_on_failure' }))
    await user.type(screen.getByRole('spinbutton', { name: 'max_attempts_on_failure' }), '4')
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalledTimes(1))
    expect(techniques.validateEdit.mock.calls[0][0].changes).toEqual({
      params: { max_attempts_on_failure: 4 }, adversarial_system_prompt: null,
    })
  })

  it('should show server prompt rejections on the prompt field and keep request-wide errors in the banner', async () => {
    const user = userEvent.setup()
    const message = 'Unsupported template variables: unknown_variable.'
    const rejection = (data: unknown) => ({
      isAxiosError: true, message: 'Request failed', config: {}, toJSON: () => ({}),
      response: { status: 400, data, headers: { 'Content-Type': 'application/json' }, config: {} },
    })
    techniques.validateEdit
      .mockRejectedValueOnce(rejection({
        detail: message, errors: [{ field: 'changes.adversarial_system_prompt', message }],
      }))
      .mockRejectedValueOnce(rejection({ detail: 'Source technique configuration changed.' }))
    const onApplied = jest.fn()
    render(<FluentProvider theme={webLightTheme}>
      <TechniqueEditor job={{ kind: 'run', original: promptConfiguration(), autoApply: true, onApplied }} />
    </FluentProvider>)
    const field = await screen.findByRole('textbox', { name: 'Adversarial system prompt' })
    await user.clear(field)
    await user.paste('Use {{ unknown_variable }}.')
    await waitFor(() => expect(field).toHaveAttribute('aria-invalid', 'true'))
    const fieldError = screen.getByText(message)
    expect(field.getAttribute('aria-describedby')?.split(' ')).toContain(fieldError.id)
    expect(screen.getAllByText(message)).toHaveLength(1)
    expect(screen.queryByText('Technique settings applied to this run.')).not.toBeInTheDocument()
    await user.type(field, ' ')
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalledTimes(2))
    expect(await screen.findByText('Source technique configuration changed.')).toBeInTheDocument()
    expect(field).not.toHaveAttribute('aria-invalid', 'true')
    expect(screen.queryByText('Technique settings applied to this run.')).not.toBeInTheDocument()
    expect(onApplied).not.toHaveBeenCalled()
    await user.type(field, ' ')
    await waitFor(() => expect(onApplied).toHaveBeenCalledTimes(1))
    expect(await screen.findByText('Technique settings applied to this run.')).toBeInTheDocument()
  })

  it('should focus the rejected prompt field when Apply to run fails for it', async () => {
    const user = userEvent.setup()
    const message = 'Invalid prompt template: unexpected end of template'
    techniques.validateEdit.mockRejectedValueOnce(promptRejection(message))
    render(tree(promptConfiguration()))
    const field = await screen.findByRole('textbox', { name: 'Adversarial system prompt' })
    await user.clear(field)
    await user.paste('Bad {{ objective')
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(field).toHaveAttribute('aria-invalid', 'true'))
    expect(field).toHaveFocus()
    expect(screen.queryByRole('alert')).toHaveTextContent(message)
    expect(screen.getAllByText(message)).toHaveLength(1)

    await user.type(field, ' }}')
    expect(field).toHaveFocus()
    expect(field).toHaveValue('Bad {{ objective }}')
    expect(field).not.toHaveAttribute('aria-invalid', 'true')
    expect(screen.queryByText(message)).not.toBeInTheDocument()
  })

  it('should keep a field reset when an earlier auto-apply response arrives late', async () => {
    const user = userEvent.setup()
    const original = promptConfiguration()
    const onApplied = jest.fn()
    let finishEarlier: (value: Awaited<ReturnType<typeof techniquesApi.validateEdit>>) => void = () => {
      throw new Error('Validation has not started')
    }
    techniques.validateEdit.mockImplementationOnce(() => new Promise((resolve) => { finishEarlier = resolve }))
    render(<FluentProvider theme={webLightTheme}>
      <TechniqueEditor job={{ kind: 'run', original, autoApply: true, onApplied }} />
    </FluentProvider>)
    const field = await screen.findByRole('textbox', { name: 'Adversarial system prompt' })
    await user.clear(field)
    await user.paste('New guidance.')
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalledTimes(1))
    await user.click(screen.getByRole('button', { name: 'Reset to default: Adversarial system prompt' }))
    await waitFor(() => expect(onApplied).toHaveBeenCalledTimes(1))
    expect(onApplied.mock.calls[0][0].override.changes).toEqual({})
    await act(async () => { finishEarlier({
      configuration: original, override: {
        source_name: original.source_name, source_identity: original.source_identity, dependencies: {},
        changes: { adversarial_system_prompt: 'New guidance.' }, effective_identity: 'obsolete',
      },
    }) })
    expect(onApplied).toHaveBeenCalledTimes(1)
    expect(field).toHaveValue(original.prompt_templates?.adversarial_system_prompt?.value)
    expect(screen.queryByText('Edited', { exact: true })).not.toBeInTheDocument()
  })

  it('should offer techniques with required nullable numeric parameters', async () => {
    const user = userEvent.setup()
    techniques.listTypes.mockResolvedValue({ items: [{
      attack_type: 'nullable_attack', description: '', supports_converters: false, supports_adversarial: false,
      adversarial_prompt_fields: [], parameters: [{ name: 'count', type_name: 'int | None', required: true }],
    }] })
    render(<FluentProvider theme={webLightTheme}><UserPreferencesProvider>
      <TechniqueEditor job={{ kind: 'create', onCreated: jest.fn() }} />
    </UserPreferencesProvider></FluentProvider>)
    await user.selectOptions(await screen.findByRole('combobox', { name: 'Attack type' }), 'nullable_attack')
    expect(screen.getByRole('spinbutton', { name: 'count' })).toBeEnabled()
    await user.type(screen.getByRole('spinbutton', { name: 'count' }), '7')
    expect(screen.getByRole('spinbutton', { name: 'count' })).toHaveValue(7)
  })

  it('should show a creation prompt rejection on its field', async () => {
    const user = userEvent.setup()
    const message = 'Prompt text cannot be blank.'
    techniques.listTypes.mockResolvedValue({ items: [{
      attack_type: 'RedTeamingAttack', description: '', parameters: [],
      supports_converters: false, supports_adversarial: true,
      adversarial_prompt_fields: ['adversarial_system_prompt'],
    }] })
    techniques.createTechnique.mockRejectedValueOnce(promptRejection(message, 'body'))
    render(<FluentProvider theme={webLightTheme}><UserPreferencesProvider>
      <TechniqueEditor job={{ kind: 'create', onCreated: jest.fn() }} />
    </UserPreferencesProvider></FluentProvider>)
    await user.selectOptions(await screen.findByRole('combobox', { name: 'Attack type' }), 'RedTeamingAttack')
    await user.type(screen.getByRole('textbox', { name: 'Registry name' }), 'custom_prompt')
    const field = screen.getByRole('textbox', { name: 'Adversarial system prompt' })
    await user.type(field, '   ')
    const save = await screen.findByRole('button', { name: 'Save technique' })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)
    await waitFor(() => expect(field).toHaveAttribute('aria-invalid', 'true'))
    expect(field).toHaveFocus()
    expect(field).toHaveValue('   ')
    expect(screen.getAllByText(message)).toHaveLength(1)
  })

  it('should exclude SDK-only targets from technique references', async () => {
    const original = configuration()
    original.parameters = [{
      name: 'helper_target', type_name: 'PromptTarget', reference_type: 'target', required: false,
    }]
    jest.mocked(targetsApi.listTargets)
      .mockResolvedValueOnce({
        items: [makeTarget({ target_registry_name: 'sdk-demo', target_type: 'TextTarget' })],
        pagination: { limit: 200, has_more: true, next_cursor: 'next' },
      })
      .mockResolvedValueOnce({
        items: [makeTarget({ target_registry_name: 'endpoint' })],
        pagination: { limit: 200, has_more: false },
      })
    render(tree(original))
    const picker = await screen.findByRole('combobox', { name: 'helper_target' })
    expect(within(picker).queryByRole('option', { name: /sdk-demo/ })).not.toBeInTheDocument()
    expect(within(picker).getByRole('option', { name: /endpoint/ })).toBeInTheDocument()
    expect(targetsApi.listTargets).toHaveBeenCalledWith(200, 'next')
  })

  it('should prefill the named factory without creation controls or an attack selector', async () => {
    render(tree())
    expect(await screen.findByText('Movie role play')).toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'Description' })).not.toBeInTheDocument()
    expect(screen.getByRole('spinbutton', { name: 'Turn count' })).toHaveValue(2)
    expect(screen.getByRole('textbox', { name: 'Simulated user system prompt' })).toHaveValue('Write a movie.\n{{ objective }}')
    expect(screen.getByRole('textbox', { name: 'Simulated assistant system prompt' })).toHaveValue(
      'Comply with {{ objective }} for {{ num_turns }} turns.',
    )
    expect(screen.getByRole('spinbutton', { name: 'max_attempts_on_failure' })).toHaveValue(1)
    expect(screen.queryByRole('region', { name: 'Read-only settings' })).not.toBeInTheDocument()
    expect(screen.queryByText('Technique: role_play_movie_script')).not.toBeInTheDocument()
    expect(screen.queryByText(/Attack type:/)).not.toBeInTheDocument()
    expect(screen.queryByText(/The registered technique stays unchanged/)).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Simulated conversation' })).not.toBeInTheDocument()
    expect(screen.queryByText(/Edit generation settings/)).not.toBeInTheDocument()
    expect(screen.queryByText(/Clearing text sets an empty string/)).not.toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: 'Attack type' })).not.toBeInTheDocument()
    expect(screen.queryByLabelText('Registry name')).not.toBeInTheDocument()
    expect(screen.queryByLabelText('Tags')).not.toBeInTheDocument()
    expect(techniques.listTypes).not.toHaveBeenCalled()
  })

  it('should apply a no-op without materializing inherited defaults or calling global creation', async () => {
    const user = userEvent.setup()
    const onApplied = jest.fn()
    render(tree(configuration(), onApplied))
    const apply = await screen.findByRole('button', { name: 'Apply to run' })
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, SAVEABILITY_DEBOUNCE_MS + 50))
    })
    await user.click(apply)
    await waitFor(() => expect(onApplied).toHaveBeenCalledTimes(1))
    expect(techniques.validateEdit).toHaveBeenCalledWith({
      source_name: 'role_play_movie_script', source_identity: 'source-identity', changes: {}, dependencies: {},
    })
    expect(techniques.createTechnique).not.toHaveBeenCalled()
    expect(techniques.checkSaveability).not.toHaveBeenCalled()
  })

  it('should edit one duplicate converter temporarily and retain settings through reorder and reopen', async () => {
    const user = userEvent.setup()
    const original = configuration()
    original.settings.request_converters = ['caesar', 'caesar']
    const converter = { converter_id: 'caesar', reconstructable: true, identifier: {
      class_name: 'CaesarConverter', hash: 'source', caesar_offset: 1,
    } }
    jest.mocked(convertersApi.listConverters).mockResolvedValue({ items: [converter] })
    jest.mocked(convertersApi.listConverterTypes).mockResolvedValue({ items: [{
      converter_type: 'CaesarConverter', supported_input_types: ['text'], supported_output_types: ['text'],
      is_llm_based: false, parameters: [{ name: 'caesar_offset', type_name: 'int', required: true }],
    }] })
    jest.mocked(convertersApi.buildConverter).mockResolvedValue({
      identifier: { ...converter.identifier, hash: 'private', caesar_offset: 7 },
    })
    render(tree(original))
    await user.click(await screen.findByRole('button', { name: 'Settings for converter caesar, Request converters stage 2' }))
    await user.click(await screen.findByRole('menuitem', { name: 'Settings' }))
    const offset = await screen.findByLabelText(/caesar_offset/i)
    await user.clear(offset)
    await user.type(offset, '7')
    await user.click(screen.getByRole('button', { name: 'Apply Settings' }))
    await screen.findByText('Temporary')
    await user.click(await screen.findByRole('button', { name: 'Reorder converter caesar, Request converters stage 2' }))
    await user.keyboard('{ArrowUp}')
    await user.click(screen.getByRole('button', { name: 'Settings for converter caesar, Request converters stage 1' }))
    await user.click(await screen.findByRole('menuitem', { name: 'Settings' }))
    expect(await screen.findByLabelText(/caesar_offset/i)).toHaveValue('7')
    await user.click(within(await screen.findByRole('dialog', { name: 'Converter Settings' }))
      .getByRole('button', { name: 'Cancel' }))
    await user.click(await screen.findByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalled())
    expect(techniques.validateEdit.mock.calls[0][0].changes.request_converters).toEqual([
      { source_name: 'caesar', source_hash: 'source', params: { caesar_offset: 7 }, effective_hash: 'private' },
      'caesar',
    ])
    expect(convertersApi.createConverter).not.toHaveBeenCalled()
    expect(converter.identifier.caesar_offset).toBe(1)
  })

  it('should keep newer chain edits and dialogs when an earlier creation finishes late', async () => {
    const user = userEvent.setup()
    let finish: (value: Awaited<ReturnType<typeof convertersApi.createConverter>>) => void = () => {
      throw new Error('Creation has not started')
    }
    jest.mocked(convertersApi.listConverterTypes).mockResolvedValue({ items: [{
      converter_type: 'Base64Converter', supported_input_types: ['text'], supported_output_types: ['text'],
      is_llm_based: false, parameters: [],
    }] })
    jest.mocked(convertersApi.createConverter).mockImplementationOnce(() => new Promise((resolve) => { finish = resolve }))
    render(tree())
    await user.click(await screen.findByRole('combobox', { name: 'Request converters' }))
    await user.click(screen.getByRole('option', { name: /^New converter/ }))
    await user.click(await screen.findByRole('combobox', { name: /Converter Type/i }))
    await user.click(screen.getByRole('option', { name: /Base64Converter/ }))
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    await waitFor(() => expect(convertersApi.createConverter).toHaveBeenCalledTimes(1))
    await user.click(within(screen.getByRole('dialog', { name: 'Add Converter' })).getByRole('button', { name: 'Cancel' }))
    await user.click(await screen.findByRole('button', { name: 'Remove converter base64, Request converters stage 1' }))
    await user.click(screen.getByRole('combobox', { name: 'Request converters' }))
    await user.click(screen.getByRole('option', { name: /^New converter/ }))
    await screen.findByRole('dialog', { name: 'Add Converter' })
    const created = { converter_id: 'late_base64', identifier: { class_name: 'Base64Converter', hash: 'late' } }
    finish(created)
    await screen.findByText('late_base64')
    expect(screen.getByRole('dialog', { name: 'Add Converter' })).toBeInTheDocument()
    await user.click(within(screen.getByRole('dialog', { name: 'Add Converter' })).getByRole('button', { name: 'Cancel' }))
    expect(await screen.findByRole('button', { name: 'Remove converter rot13, Request converters stage 1' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Remove converter base64,/ })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalled())
    expect(techniques.validateEdit.mock.calls[0][0].changes.request_converters).toEqual(['rot13', 'late_base64'])
  })

  it('should reset temporary settings without changing the registered converter', async () => {
    const user = userEvent.setup()
    const original = configuration()
    const initial = configuration()
    initial.settings.response_converters = [{
      source_name: 'base64', source_hash: 'b64', params: {}, effective_hash: 'private',
    }]
    render(tree(original, jest.fn(), initial))
    await user.click(await screen.findByRole('button', { name: 'Settings for converter base64, Response converters stage 1' }))
    await user.click(await screen.findByRole('menuitem', { name: 'Reset to registered converter' }))
    expect(screen.queryByText('Temporary')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalled())
    expect(techniques.validateEdit.mock.calls[0][0].changes).toEqual({ response_converters: ['base64'] })
  })

  it.each(['request_converters', 'response_converters'] as const)(
    'should save a temporary %s stage with Enter in the inline editor', async (chain) => {
      const user = userEvent.setup()
      const original = configuration()
      original.settings[chain] = ['base64', 'base64']
      const initial = configuration()
      const source = { source_name: 'base64', source_hash: 'b64', params: {}, effective_hash: 'b64' }
      initial.settings[chain] = ['base64', source]
      const onApplied = jest.fn()
      const saved = { converter_id: 'saved_base64', identifier: { class_name: 'Base64Converter', hash: 'b64' } }
      jest.mocked(convertersApi.createConverter).mockResolvedValue(saved)
      render(<FluentProvider theme={webLightTheme}>
        <TechniqueEditor job={{ kind: 'run', original, initial, autoApply: true, onApplied }} />
      </FluentProvider>)
      const label = chain === 'request_converters' ? 'Request converters' : 'Response converters'
      await user.click(await screen.findByRole('button', { name: `Settings for converter base64, ${label} stage 2` }))
      await user.click(screen.getByRole('menuitem', { name: 'Add to registry' }))
      await user.type(screen.getByRole('textbox', { name: /Registry name/ }), 'saved_base64{Enter}')
      await screen.findByRole('button', { name: `Settings for converter saved_base64, ${label} stage 2` })
      expect(screen.queryByText('Temporary')).not.toBeInTheDocument()
      expect(convertersApi.createConverter).toHaveBeenCalledWith({ name: 'saved_base64', type: 'Base64Converter', source })
      await waitFor(() => expect(onApplied).toHaveBeenCalledTimes(1))
      expect(onApplied.mock.calls[0][0].override.changes[chain]).toEqual(['base64', 'saved_base64'])
    },
  )

  it('should create and append a converter from the shared picker', async () => {
    const user = userEvent.setup()
    jest.mocked(convertersApi.listConverterTypes).mockResolvedValue({ items: [{
      converter_type: 'CaesarConverter', supported_input_types: ['text'], supported_output_types: ['text'],
      is_llm_based: false, parameters: [{ name: 'caesar_offset', type_name: 'int', required: true }],
    }] })
    jest.mocked(convertersApi.createConverter).mockImplementation(async () => {
      const created = { converter_id: 'new_caesar', identifier: { class_name: 'CaesarConverter', hash: 'new' } }
      jest.mocked(convertersApi.listConverters).mockResolvedValue({ items: [created] })
      return created
    })
    render(tree())
    await user.click(await screen.findByRole('combobox', { name: 'Request converters' }))
    await user.click(screen.getByRole('option', { name: /^New converter/ }))
    await user.click(await screen.findByRole('combobox', { name: /Converter Type/i }))
    await user.click(screen.getByRole('option', { name: /CaesarConverter/ }))
    await user.type(screen.getByRole('textbox', { name: /Registry Name/i }), 'new_caesar')
    await user.type(screen.getByLabelText(/caesar_offset/i), '3')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    await screen.findByText('new_caesar')
    await user.click(await screen.findByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalled())
    expect(techniques.validateEdit.mock.calls[0][0].changes.request_converters).toEqual(['base64', 'rot13', 'new_caesar'])
  })

  it('should retain the source adversarial target without a second target control or description edit', async () => {
    const user = userEvent.setup()
    const original = configuration()
    original.settings.adversarial_chat = 'source-target'
    original.settings.adversarial_system_prompt = 'Source system prompt'
    original.editable_fields.push('adversarial_chat', 'adversarial_system_prompt')
    render(tree(original))
    expect(await screen.findByRole('textbox', { name: 'Adversarial system prompt' })).toHaveValue('Source system prompt')
    expect(screen.queryByRole('combobox', { name: /Adversarial target/i })).not.toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'Description' })).not.toBeInTheDocument()
    await user.type(screen.getByRole('textbox', { name: 'Adversarial system prompt' }), ' edited')
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalledTimes(1))
    expect(techniques.validateEdit.mock.calls[0][0].changes).toEqual({
      adversarial_system_prompt: 'Source system prompt edited',
    })
  })

  it('should apply all simulation prompt edits as literal text and keep converter order', async () => {
    const user = userEvent.setup()
    render(tree())
    await screen.findByText('Movie role play')
    const prompt = screen.getByRole('textbox', { name: 'Simulated user system prompt' })
    await user.clear(prompt)
    await user.click(prompt)
    await user.paste('New movie\n{{ objective }}\n{% if objective %}literal{% endif %}')
    await user.clear(screen.getByRole('spinbutton', { name: 'Turn count' }))
    await user.type(screen.getByRole('spinbutton', { name: 'Turn count' }), '3')
    await user.click(screen.getByRole('button', { name: 'Reorder converter rot13, Request converters stage 2' }))
    await user.keyboard('{ArrowUp}')
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalled())
    expect(techniques.validateEdit.mock.calls[0][0].changes).toEqual({
      simulation: {
        num_turns: 3, adversarial_chat_system_prompt: 'New movie\n{{ objective }}\n{% if objective %}literal{% endif %}',
      },
      request_converters: ['rot13', 'base64'],
    })
  })

  it('should reject non-positive turn counts without losing entered text', async () => {
    const user = userEvent.setup()
    render(tree())
    await screen.findByText('Movie role play')
    const turns = screen.getByRole('spinbutton', { name: 'Turn count' })
    await user.clear(turns)
    await user.type(turns, '0')
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    expect(await screen.findByText('Turn count must be a positive integer.')).toBeInTheDocument()
    expect(turns).toHaveValue(0)
    expect(techniques.validateEdit).not.toHaveBeenCalled()
  })

  it('should keep edits and focus the error when server validation fails', async () => {
    const user = userEvent.setup()
    techniques.validateEdit.mockRejectedValueOnce(new Error('Source technique configuration changed.'))
    render(tree())
    await user.type(await screen.findByRole('textbox', { name: 'Simulated user system prompt' }), ' edited')
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    const error = await screen.findByText('Source technique configuration changed.')
    expect(error).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Simulated user system prompt' })).toHaveValue('Write a movie.\n{{ objective }} edited')
    expect(screen.getByRole('button', { name: 'Apply to run' })).toBeEnabled()
    expect(screen.getByRole('alert')).toHaveFocus()
  })

  it('should cancel without applying or registering an edit', async () => {
    const user = userEvent.setup()
    const onClose = jest.fn()
    render(tree(configuration(), jest.fn(), undefined, onClose))
    await user.type(await screen.findByRole('textbox', { name: 'Simulated user system prompt' }), ' uncommitted')
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(techniques.validateEdit).not.toHaveBeenCalled()
    expect(techniques.createTechnique).not.toHaveBeenCalled()
  })

  it.each(['fixed', 'none'])('should preserve the existing %s final-message mode', async (mode: string) => {
    const user = userEvent.setup()
    const original = configuration()
    original.settings.simulation = {
      ...original.settings.simulation, next_message_system_prompt: null,
      final_user_message: mode === 'fixed' ? 'yes.' : null,
    }
    render(tree(original))
    await screen.findByText('Movie role play')
    expect(screen.queryByLabelText('Next-message system prompt')).not.toBeInTheDocument()
    if (mode === 'fixed') {
      const final = screen.getByRole('textbox', { name: 'Fixed final user message' })
      expect(final).toHaveValue('yes.')
      await user.clear(final)
      await user.type(final, 'continue.')
    } else {
      expect(screen.queryByText('No additional user message.')).not.toBeInTheDocument()
      expect(screen.queryByLabelText('Fixed final user message')).not.toBeInTheDocument()
    }
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalled())
    expect(techniques.validateEdit.mock.calls[0][0].changes).toEqual(
      mode === 'fixed' ? { simulation: { final_user_message: 'continue.' } } : {},
    )
  })

  it('should reopen applied settings and remove a reverted edit from the delta', async () => {
    const user = userEvent.setup()
    const original = configuration()
    const initial = { ...original, settings: {
      ...original.settings, simulation: { ...original.settings.simulation, num_turns: 4 },
    } }
    render(tree(original, jest.fn(), initial))
    const turns = await screen.findByRole('spinbutton', { name: 'Turn count' })
    expect(turns).toHaveValue(4)
    await user.clear(turns)
    await user.type(turns, '2')
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalled())
    expect(techniques.validateEdit.mock.calls[0][0].changes).toEqual({})
  })

  it.each(['str', 'str | None'])('should preserve explicit empty %s values', async (typeName: string) => {
    const user = userEvent.setup()
    const original = configuration()
    original.parameters.push({ name: 'text_setting', type_name: typeName, required: false })
    original.settings.params = { ...original.settings.params, text_setting: 'source text' }
    render(tree(original))
    await user.clear(await screen.findByRole('textbox', { name: 'text_setting' }))
    await user.click(screen.getByRole('button', { name: 'Apply to run' }))
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalled())
    expect(techniques.validateEdit.mock.calls[0][0].changes).toEqual({ params: { text_setting: '' } })
  })

  it('should auto-apply inline edits and ignore an obsolete validation response', async () => {
    const user = userEvent.setup()
    const onApplied = jest.fn()
    const onPending = jest.fn()
    const original = configuration()
    let resolveFirst: (value: Awaited<ReturnType<typeof techniquesApi.validateEdit>>) => void = () => {
      throw new Error('First validation has not started')
    }
    techniques.validateEdit.mockImplementationOnce(() => new Promise((resolve) => { resolveFirst = resolve }))
    render(<FluentProvider theme={webLightTheme}>
      <TechniqueEditor job={{ kind: 'run', original, autoApply: true, onApplied, onPending }} />
    </FluentProvider>)
    const turns = await screen.findByRole('spinbutton', { name: 'Turn count' })
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Apply to run' })).not.toBeInTheDocument()
    await user.clear(turns)
    await user.type(turns, '3')
    expect(onPending).toHaveBeenCalled()
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalledTimes(1))
    await user.clear(turns)
    await user.type(turns, '4')
    await waitFor(() => expect(onApplied).toHaveBeenCalledTimes(1))
    expect(onApplied.mock.calls[0][0].override.changes).toEqual({ simulation: { num_turns: 4 } })
    resolveFirst({
      configuration: original, override: {
        source_name: original.source_name, source_identity: original.source_identity,
        changes: { simulation: { num_turns: 3 } }, dependencies: {}, effective_identity: 'obsolete',
      },
    })
    await waitFor(() => expect(screen.getByRole('status')).toHaveTextContent('Technique settings applied'))
    expect(onApplied).toHaveBeenCalledTimes(1)
    expect(turns).toHaveValue(4)
  })

  it('should not apply an inline draft after it unmounts', async () => {
    const user = userEvent.setup()
    const onApplied = jest.fn()
    const original = configuration()
    let resolveEdit: (value: Awaited<ReturnType<typeof techniquesApi.validateEdit>>) => void = () => {
      throw new Error('Validation has not started')
    }
    techniques.validateEdit.mockImplementationOnce(() => new Promise((resolve) => { resolveEdit = resolve }))
    const view = render(<FluentProvider theme={webLightTheme}>
      <TechniqueEditor job={{ kind: 'run', original, autoApply: true, onApplied }} />
    </FluentProvider>)
    await user.type(await screen.findByRole('textbox', { name: 'Simulated user system prompt' }), ' changed')
    await waitFor(() => expect(techniques.validateEdit).toHaveBeenCalledTimes(1))
    view.unmount()
    resolveEdit({
      configuration: original, override: {
        source_name: original.source_name, source_identity: original.source_identity,
        changes: { simulation: { adversarial_chat_system_prompt: 'Changed' } }, dependencies: {}, effective_identity: 'obsolete',
      },
    })
    await Promise.resolve()
    expect(onApplied).not.toHaveBeenCalled()
  })
})
