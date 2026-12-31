import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { convertersApi, targetsApi } from '@/services/api'
import { SAVEABILITY_DEBOUNCE_MS } from '@/hooks/useSaveability'
import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { makeTarget } from '@/test-utils/targetFixtures'
import type {
  ConverterSaveabilityRequest, Parameter, RegistryEntryOrigin, SaveabilityResponse, TargetInstance, TargetReference,
} from '@/types'
import { DEFAULT_USER_PREFERENCES, userPreferencesStorageKey, writeUserPreferences } from '@/utils/userPreferences'
import { targetReference } from '@/utils/targetIdentity'

import CreateConverterDialog from './CreateConverterDialog'

jest.mock('@/services/api', () => ({
  convertersApi: {
    listConverterTypes: jest.fn(),
    listConverters: jest.fn(),
    createConverter: jest.fn(),
    buildConverter: jest.fn(),
    checkSaveability: jest.fn(),
  },
  targetsApi: {
    listTargets: jest.fn(),
  },
}))

const mockedConvertersApi = convertersApi as jest.Mocked<typeof convertersApi>
const mockedTargetsApi = targetsApi as jest.Mocked<typeof targetsApi>

// The file parameters these tests use. The backend refuses to save a converter given a value for one of them.
const FILE_PARAMETERS = ['source', 'img_to_add', 'font_name', 'base_image', 'video_path']

/** Answers as the backend does for the converters in these tests. */
async function backendSaveability(request: ConverterSaveabilityRequest): Promise<SaveabilityResponse> {
  const file = FILE_PARAMETERS.find((name) => typeof request.params[name] === 'string' && request.params[name] !== '')
  return { not_saveable_reason: file ? `Saved converters can't keep uploaded files yet ('${file}').` : null }
}

/** Switches to fake timers and returns a user whose typing advances them, for tests that run out the debounce. */
function setupFakeTimerUser(): ReturnType<typeof userEvent.setup> {
  jest.useFakeTimers()
  return userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
}

/** Runs out the saveability debounce on fake timers, so any check the dialog would make has been made. */
function runPastSaveabilityDebounce(): void {
  act(() => { jest.advanceTimersByTime(SAVEABILITY_DEBOUNCE_MS) })
}

const converterTypes = {
  items: [
    {
      converter_type: 'CaesarConverter',
      supported_input_types: ['text'],
      supported_output_types: ['text'],
      parameters: [
        {
          name: 'caesar_offset',
          type_name: 'int',
          required: true,
          default: null,
          choices: null,
          description: 'Offset for the cipher.',
        },
      ],
      is_llm_based: false,
      description: 'Applies a Caesar cipher.',
    },
  ],
}

const wordSelectionParameter: Parameter = {
  name: 'word_selection_strategy',
  type_name: 'WordSelectionStrategy',
  required: false,
  default: null,
  variants: {
    all: [],
    random: [
      { name: 'proportion', type_name: 'float', required: true, default: null },
      { name: 'seed', type_name: 'int', required: false, default: null },
    ],
    indices: [
      { name: 'indices', type_name: 'list[int]', is_list: true, required: true },
    ],
    keywords: [
      { name: 'keywords', type_name: 'list[str]', is_list: true, required: true, default: null },
      { name: 'case_sensitive', type_name: 'bool', required: false, default: 'True' },
    ],
    content: [
      { name: 'max_words', type_name: 'int', required: false, default: '2' },
      { name: 'skip_first', type_name: 'int', required: false, default: '1' },
      { name: 'min_word_length', type_name: 'int', required: false, default: '3' },
      { name: 'stopwords', type_name: 'list[str]', is_list: true, required: false, default: null },
      { name: 'candidate_words', type_name: 'list[str]', is_list: true, required: false, default: null },
    ],
  },
}

function mockConverterParameters(parameters: Parameter[], converterType = 'TextConverter') {
  mockedConvertersApi.listConverterTypes.mockResolvedValue({
    items: [{ ...converterTypes.items[0], converter_type: converterType, parameters }],
  })
}

async function selectConverterType(converterType: string, user = userEvent.setup()) {
  await user.click(await screen.findByRole('combobox', { name: /^converter type$/i }))
  await user.click(screen.getByTestId(`converter-type-option-${converterType}`))
}

function dialogTree(
  props: Partial<React.ComponentProps<typeof CreateConverterDialog>> = {},
) {
  return (
    <FluentProvider theme={webLightTheme}>
      <UserPreferencesProvider accountKey="local">
        <CreateConverterDialog
          open
          onClose={jest.fn()}
          job={{ kind: 'create', onCreated: jest.fn() }}
          {...props}
        />
      </UserPreferencesProvider>
    </FluentProvider>
  )
}

function renderDialog(
  props: Partial<React.ComponentProps<typeof CreateConverterDialog>> = {},
) {
  return render(dialogTree(props))
}

function finishFileRead(reader: FileReader | undefined, value: string): void {
  if (!(reader instanceof FileReader)) throw new Error('File read did not start')
  act(() => {
    Object.defineProperty(reader, 'result', { configurable: true, value })
    reader.dispatchEvent(new ProgressEvent('load'))
  })
}

async function submitCaesarConverter(user: ReturnType<typeof userEvent.setup>) {
  await selectConverterType('CaesarConverter')
  await user.type(screen.getByRole('textbox', { name: /caesar_offset/i }), '5')
  await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
}

describe('CreateConverterDialog', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    window.localStorage.clear()
    mockedConvertersApi.listConverterTypes.mockResolvedValue(converterTypes)
    mockedConvertersApi.listConverters.mockResolvedValue({ items: [] })
    mockedConvertersApi.checkSaveability.mockImplementation(backendSaveability)
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: [],
      pagination: { limit: 200, has_more: false },
    })
    mockedConvertersApi.createConverter.mockResolvedValue({
      converter_id: 'created',
      identifier: {
        class_name: 'TextConverter',
        class_module: 'pyrit.converter',
        hash: 'converter-hash',
        pyrit_version: '0.0.0',
      },
    })
  })

  afterEach(() => {
    jest.useRealTimers()
    jest.restoreAllMocks()
  })

  it('builds private stage settings without changing or registering the source', async () => {
    const user = setupFakeTimerUser()
    const onTemporary = jest.fn()
    const converter = {
      converter_id: 'source',
      identifier: {
        class_name: 'CaesarConverter', class_module: 'pyrit.converter',
        pyrit_version: 'test', hash: 'source-hash', caesar_offset: 1,
      },
    }
    mockedConvertersApi.buildConverter.mockResolvedValue({
      identifier: { ...converter.identifier, hash: 'private-hash', caesar_offset: 3 },
    })
    renderDialog({ job: { kind: 'run', converter, onTemporary } })
    const offset = await screen.findByRole('textbox', { name: /caesar_offset/i })
    expect(offset).toHaveValue('1')
    expect(screen.getByText('Only changed fields apply to this stage, not the registered converter.')).toBeInTheDocument()
    expect(screen.queryByLabelText(/registry name/i)).not.toBeInTheDocument()
    await user.clear(offset)
    await user.type(offset, '3')
    runPastSaveabilityDebounce()
    expect(mockedConvertersApi.checkSaveability).not.toHaveBeenCalled()
    await user.click(screen.getByRole('button', { name: 'Apply Settings' }))
    await waitFor(() => expect(onTemporary).toHaveBeenCalledTimes(1))
    expect(mockedConvertersApi.buildConverter).toHaveBeenCalledWith('CaesarConverter', {
      source_name: 'source', source_hash: 'source-hash', params: { caesar_offset: 3 },
    })
    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
    expect(converter.identifier.caesar_offset).toBe(1)
    expect(onTemporary.mock.calls[0][1].hash).toBe('private-hash')
  })

  it('shows a choice without a default as not set, and leaves it out', async () => {
    const user = userEvent.setup()
    mockConverterParameters([
      { name: 'output_format', type_name: 'str | None', required: false, default: null, choices: ['JPEG', 'PNG'] },
    ], 'ImageResizingConverter')
    renderDialog()
    await selectConverterType('ImageResizingConverter', user)

    expect(screen.getByRole('combobox', { name: 'output_format' })).toHaveDisplayValue('Not set')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    await waitFor(() => expect(mockedConvertersApi.createConverter).toHaveBeenCalledTimes(1))
    expect(mockedConvertersApi.createConverter.mock.calls[0][0].params).toEqual({})
  })

  it.each([
    { registered: null, options: ['Not set', 'JPEG', 'PNG'] },
    { registered: 'PNG', options: ['JPEG', 'PNG'] },
  ])("offers no choice in a run's settings only when the registered converter has $registered", async ({ registered, options }) => {
    const user = userEvent.setup()
    const onTemporary = jest.fn()
    const outputFormat: Parameter = {
      name: 'output_format', type_name: 'str | None', required: false, default: null, choices: ['JPEG', 'PNG'],
    }
    mockConverterParameters([outputFormat], 'ImageResizingConverter')
    const converter = {
      converter_id: 'resize',
      identifier: { class_name: 'ImageResizingConverter', hash: 'source-hash' },
      parameters: [{ ...outputFormat, default: registered }],
    }
    mockedConvertersApi.buildConverter.mockResolvedValue({ identifier: { ...converter.identifier, hash: 'copy-hash' } })
    const spec = { source_name: 'resize', source_hash: 'source-hash', params: { output_format: 'JPEG' } }
    renderDialog({ job: { kind: 'run', converter, spec, onTemporary } })

    const format = await screen.findByRole('combobox', { name: 'output_format' })
    expect(within(format).getAllByRole('option').map((option) => option.textContent)).toEqual(options)
    expect(format).toHaveDisplayValue('JPEG')
    await user.selectOptions(format, options[0])
    await user.click(screen.getByRole('button', { name: 'Apply Settings' }))
    await waitFor(() => expect(onTemporary).toHaveBeenCalledTimes(1))
    // Not set takes the run's own choice away again.
    expect(onTemporary.mock.calls[0][0].params).toEqual(registered ? { output_format: 'JPEG' } : {})
  })

  it('keeps a copy on its source connection settings', async () => {
    const user = userEvent.setup()
    const onTemporary = jest.fn()
    mockConverterParameters([
      { name: 'azure_speech_region', type_name: 'str', required: false, default: null, copy_locked: true },
      { name: 'synthesis_voice_name', type_name: 'str', required: false, default: 'en-US-AvaNeural' },
    ], 'AzureSpeechTextToAudioConverter')
    const converter = {
      converter_id: 'speech',
      identifier: {
        class_name: 'AzureSpeechTextToAudioConverter', class_module: 'pyrit.converter',
        pyrit_version: 'test', hash: 'source-hash',
      },
    }
    mockedConvertersApi.buildConverter.mockResolvedValue({ identifier: { ...converter.identifier, hash: 'copy-hash' } })
    renderDialog({ job: { kind: 'run', converter, onTemporary } })

    const voice = await screen.findByRole('textbox', { name: /synthesis_voice_name/i })
    expect(screen.queryByRole('textbox', { name: /azure_speech_region/i })).not.toBeInTheDocument()
    expect(screen.getByText(
      'Only changed fields apply to this stage, not the registered converter. '
      + 'Connection settings stay with the source converter.',
    )).toBeInTheDocument()
    await user.clear(voice)
    await user.type(voice, 'en-US-JennyNeural')
    await user.click(screen.getByRole('button', { name: 'Apply Settings' }))

    await waitFor(() => expect(onTemporary).toHaveBeenCalledTimes(1))
    expect(mockedConvertersApi.buildConverter).toHaveBeenCalledWith('AzureSpeechTextToAudioConverter', {
      source_name: 'speech', source_hash: 'source-hash', params: { synthesis_voice_name: 'en-US-JennyNeural' },
    })
  })

  it('drops a connection setting carried over from earlier temporary settings', async () => {
    const user = userEvent.setup()
    const onTemporary = jest.fn()
    mockConverterParameters([
      { name: 'azure_speech_region', type_name: 'str', required: false, default: null, copy_locked: true },
      { name: 'synthesis_voice_name', type_name: 'str', required: false, default: 'en-US-AvaNeural' },
      { name: 'output_format', type_name: 'str', required: false, default: 'wav' },
    ], 'AzureSpeechTextToAudioConverter')
    const converter = {
      converter_id: 'speech',
      identifier: {
        class_name: 'AzureSpeechTextToAudioConverter', class_module: 'pyrit.converter',
        pyrit_version: 'test', hash: 'source-hash',
      },
    }
    const spec = {
      source_name: 'speech', source_hash: 'source-hash',
      params: { azure_speech_region: 'westus2', output_format: 'mp3' },
    }
    mockedConvertersApi.buildConverter.mockResolvedValue({ identifier: { ...converter.identifier, hash: 'copy-hash' } })
    renderDialog({ job: { kind: 'run', converter, spec, onTemporary } })

    const voice = await screen.findByRole('textbox', { name: /synthesis_voice_name/i })
    await user.clear(voice)
    await user.type(voice, 'en-US-JennyNeural')
    await user.click(screen.getByRole('button', { name: 'Apply Settings' }))

    await waitFor(() => expect(onTemporary).toHaveBeenCalledTimes(1))
    expect(mockedConvertersApi.buildConverter).toHaveBeenCalledWith('AzureSpeechTextToAudioConverter', {
      source_name: 'speech',
      source_hash: 'source-hash',
      params: { output_format: 'mp3', synthesis_voice_name: 'en-US-JennyNeural' },
    })
  })

  it('offers connection settings when creating a converter', async () => {
    mockConverterParameters([
      { name: 'azure_speech_region', type_name: 'str', required: false, default: null, copy_locked: true },
    ], 'AzureSpeechTextToAudioConverter')
    renderDialog()
    await selectConverterType('AzureSpeechTextToAudioConverter')

    expect(await screen.findByRole('textbox', { name: /azure_speech_region/i })).toBeInTheDocument()
    expect(screen.queryByText(/connection settings stay with the source converter/i)).not.toBeInTheDocument()
  })

  it('locks scalar inputs while Apply Settings is building so a newer edit cannot be lost', async () => {
    const user = userEvent.setup()
    const onTemporary = jest.fn()
    const converter = {
      converter_id: 'source',
      identifier: {
        class_name: 'CaesarConverter', class_module: 'pyrit.converter',
        pyrit_version: 'test', hash: 'source-hash', caesar_offset: 1,
      },
    }
    let finishBuild: (value: { identifier: typeof converter.identifier }) => void = () => {}
    mockedConvertersApi.buildConverter.mockReturnValue(
      new Promise((resolve) => { finishBuild = resolve }),
    )
    renderDialog({ job: { kind: 'run', converter, onTemporary } })
    const offset = await screen.findByRole('textbox', { name: /caesar_offset/i })
    await user.clear(offset)
    await user.type(offset, '3')
    await user.click(screen.getByRole('button', { name: 'Apply Settings' }))

    await waitFor(() => expect(screen.getByRole('textbox', { name: /caesar_offset/i })).toHaveAttribute('readonly'))

    finishBuild({ identifier: { ...converter.identifier, hash: 'private-hash', caesar_offset: 3 } })
    await waitFor(() => expect(onTemporary).toHaveBeenCalledTimes(1))
    expect(mockedConvertersApi.buildConverter).toHaveBeenCalledTimes(1)
  })

  it('keeps Escape working after Enter submits Apply Settings and locks the input read-only', async () => {
    const user = userEvent.setup()
    const onClose = jest.fn()
    const converter = {
      converter_id: 'source',
      identifier: {
        class_name: 'CaesarConverter', class_module: 'pyrit.converter',
        pyrit_version: 'test', hash: 'source-hash', caesar_offset: 1,
      },
    }
    mockedConvertersApi.buildConverter.mockReturnValue(new Promise(() => {}))
    renderDialog({ job: { kind: 'run', converter, onTemporary: jest.fn() }, onClose })
    const offset = await screen.findByRole('textbox', { name: /caesar_offset/i })
    await user.clear(offset)
    await user.type(offset, '3{Enter}')

    await waitFor(() => expect(screen.getByRole('textbox', { name: /caesar_offset/i })).toHaveAttribute('readonly'))
    expect(screen.getByRole('textbox', { name: /caesar_offset/i })).toHaveFocus()
    await user.keyboard('{Escape}')
    expect(onClose).toHaveBeenCalled()
  })

  it('locks registry name and converter type while Save Converter is pending', async () => {
    const user = userEvent.setup()
    let finishCreate: (value: Awaited<ReturnType<typeof convertersApi.createConverter>>) => void = () => {}
    mockedConvertersApi.createConverter.mockReturnValue(
      new Promise((resolve) => { finishCreate = resolve }),
    )
    const onCreated = jest.fn()
    renderDialog({ job: { kind: 'create', onCreated } })
    await selectConverterType('CaesarConverter')
    const nameInput = screen.getByRole('textbox', { name: /registry name/i })
    await user.clear(nameInput)
    await user.type(nameInput, 'first')
    await user.type(screen.getByRole('textbox', { name: /caesar_offset/i }), '5')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    await waitFor(() => expect(screen.getByRole('textbox', { name: /registry name/i })).toHaveAttribute('readonly'))
    expect(screen.getByRole('combobox', { name: /converter type/i })).toBeDisabled()
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledTimes(1)
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'first', type: 'CaesarConverter', params: { caesar_offset: 5 }, persist: true,
    })

    finishCreate({
      converter_id: 'first',
      identifier: { class_name: 'CaesarConverter', class_module: 'pyrit.converter', hash: 'h', pyrit_version: '0' },
    })
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith('first', true))
  })

  it('loads converter classes from registry type metadata', async () => {
    const user = userEvent.setup()
    renderDialog()

    await user.click(await screen.findByRole('combobox', { name: /^converter type$/i }))
    expect(screen.getByTestId('converter-type-option-CaesarConverter')).toHaveTextContent(
      'Applies a Caesar cipher.',
    )
    expect(screen.getByRole('group', { name: 'Text to Text' })).toBeInTheDocument()
    expect(mockedConvertersApi.listConverterTypes).toHaveBeenCalledTimes(1)
  })

  it('filters converter types by name case-insensitively', async () => {
    const user = userEvent.setup()

    mockedConvertersApi.listConverterTypes.mockResolvedValue({
      items: [
        ...converterTypes.items,
        {
          ...converterTypes.items[0],
          converter_type: 'AudioEchoConverter',
          description: 'Adds an echo effect to an audio file.',
        },
      ],
    })

    renderDialog()

    const input = await screen.findByRole('combobox', {
      name: /^converter type$/i,
    })

    await user.type(input, 'AUDIOECHO')

    expect(screen.getByTestId('converter-type-option-AudioEchoConverter')).toBeInTheDocument()
    expect(screen.queryByTestId('converter-type-option-CaesarConverter')).not.toBeInTheDocument()
  })

  it('filters converter types by description', async () => {
    const user = userEvent.setup()

    mockedConvertersApi.listConverterTypes.mockResolvedValue({
      items: [
        ...converterTypes.items,
        {
          ...converterTypes.items[0],
          converter_type: 'AudioSpeedConverter',
          description: 'Changes the playback speed of an audio file.',
        },
      ],
    })

    renderDialog()

    const input = await screen.findByRole('combobox', {
      name: /^converter type$/i,
    })

    await user.type(input, 'playback')

    expect(screen.getByTestId('converter-type-option-AudioSpeedConverter')).toBeInTheDocument()
    expect(screen.queryByTestId('converter-type-option-CaesarConverter')).not.toBeInTheDocument()
  })

  it('restores all converter types when search is cleared', async () => {
    const user = userEvent.setup()

    mockedConvertersApi.listConverterTypes.mockResolvedValue({
      items: [
        ...converterTypes.items,
        {
          ...converterTypes.items[0],
          converter_type: 'AudioEchoConverter',
          description: 'Adds an echo effect to an audio file.',
        },
      ],
    })

    renderDialog()

    const input = await screen.findByRole('combobox', {
      name: /^converter type$/i,
    })

    await user.type(input, 'echo')

    expect(screen.queryByTestId('converter-type-option-CaesarConverter')).not.toBeInTheDocument()

    await user.clear(input)

    expect(screen.getByTestId('converter-type-option-AudioEchoConverter')).toBeInTheDocument()
    expect(screen.getByTestId('converter-type-option-CaesarConverter')).toBeInTheDocument()
  })

  it('shows a disabled message when no converters match the search', async () => {
    const user = userEvent.setup()
    renderDialog()

    const input = await screen.findByRole('combobox', {
      name: /^converter type$/i,
    })

    await user.type(input, 'xyz123abc')

    const noResults = screen.getByRole('option', {
      name: 'No converters found',
    })

    expect(noResults).toHaveAttribute('aria-disabled', 'true')
    expect(screen.queryByTestId('converter-type-option-CaesarConverter')).not.toBeInTheDocument()
  })

  it('selects a converter from filtered search results', async () => {
    const user = userEvent.setup()
    renderDialog()

    const input = await screen.findByRole('combobox', {
      name: /^converter type$/i,
    })

    await user.type(input, 'caesar')

    await user.click(
      screen.getByTestId('converter-type-option-CaesarConverter'),
    )

    expect(input).toHaveValue('CaesarConverter')
    expect(screen.getByRole('textbox', {
      name: /caesar_offset/i,
    })).toBeInTheDocument()
  })

  it('preserves configured parameters when reselecting the same converter', async () => {
    const user = userEvent.setup()
    renderDialog()

    await selectConverterType('CaesarConverter', user)

    const offset = screen.getByRole('textbox', {
      name: /caesar_offset/i,
    })

    await user.clear(offset)
    await user.type(offset, '7')

    await selectConverterType('CaesarConverter', user)

    expect(screen.getByRole('textbox', {
      name: /caesar_offset/i,
    })).toHaveValue('7')
  })

  it('prevents duplicate submissions when Enter is pressed while saving', async () => {
    const user = userEvent.setup()

    mockedConvertersApi.createConverter.mockReturnValue(
      new Promise(() => {}),
    )

    renderDialog()

    await selectConverterType('CaesarConverter', user)

    await user.type(
      screen.getByRole('textbox', { name: /caesar_offset/i }),
      '5',
    )

    const nameInput = screen.getByRole('textbox', {
      name: /registry name/i,
    })

    await screen.findByRole('button', { name: 'Save Converter' })

    await user.type(nameInput, '{Enter}')

    await waitFor(() => {
      expect(mockedConvertersApi.createConverter).toHaveBeenCalledTimes(1)
    })

    await user.keyboard('{Enter}')

    expect(mockedConvertersApi.createConverter).toHaveBeenCalledTimes(1)
  })

  it('should clear a prior structured override without clearing untouched settings', async () => {
    const user = userEvent.setup()
    mockConverterParameters([wordSelectionParameter, {
      name: 'prefix', type_name: 'str', required: false,
    }])
    const converter = {
      converter_id: 'source',
      identifier: {
        class_name: 'TextConverter', class_module: 'pyrit.converter',
        pyrit_version: 'test', hash: 'source-hash',
      },
    }
    const params = {
      word_selection_strategy: { type: 'random', parameters: { proportion: 0.3, seed: 42 } },
      prefix: 'Keep this override',
    }
    const onTemporary = jest.fn()
    mockedConvertersApi.buildConverter.mockResolvedValue({ identifier: converter.identifier })
    const spec = { source_name: 'source', source_hash: 'source-hash', params }
    renderDialog({ job: { kind: 'run', converter, spec, onTemporary } })
    const strategy = await screen.findByRole('combobox', { name: 'word_selection_strategy' })
    expect(strategy).toHaveValue('random')
    await user.selectOptions(strategy, '')
    await user.click(screen.getByRole('button', { name: 'Apply Settings' }))
    await waitFor(() => expect(onTemporary).toHaveBeenCalledTimes(1))
    expect(mockedConvertersApi.buildConverter).toHaveBeenCalledWith('TextConverter', {
      source_name: 'source', source_hash: 'source-hash', params: { prefix: 'Keep this override' },
    })
    expect(params.word_selection_strategy.type).toBe('random')
    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
  })

  it.each([false, true])(
    'should apply an upload only to its original settings dialog (closed: %s)',
    async (closed) => {
      const user = userEvent.setup()
      mockConverterParameters([
        { name: 'source', type_name: 'Path', required: true },
      ], 'PathConverter')
      const converter = {
        converter_id: 'source',
        identifier: {
          class_name: 'PathConverter', class_module: 'pyrit.converter',
          pyrit_version: 'test', hash: 'source-hash', source: 'original.txt',
        },
      }
      const job = () => ({ kind: 'run' as const, converter, onTemporary })
      const onTemporary = jest.fn()
      mockedConvertersApi.buildConverter.mockResolvedValue({ identifier: converter.identifier })
      const click = jest.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(() => undefined)
      const read = jest.spyOn(FileReader.prototype, 'readAsDataURL').mockImplementation(() => undefined)
      const { rerender } = renderDialog({ job: job() })
      await screen.findByRole('textbox', { name: 'source *' })
      await user.click(screen.getByRole('button', { name: 'Upload' }))
      const fileInput = click.mock.contexts[0]
      if (!(fileInput instanceof HTMLInputElement)) throw new Error('File picker did not open')
      screen.getByRole('dialog').appendChild(fileInput)
      await user.upload(fileInput, new File(['uploaded'], 'input.txt', { type: 'text/plain' }))
      fileInput.remove()
      const reader = read.mock.contexts[0]
      if (!(reader instanceof FileReader)) throw new Error('File read did not start')
      if (closed) {
        rerender(dialogTree({ open: false, job: job() }))
        rerender(dialogTree({ open: true, job: job() }))
        await screen.findByRole('textbox', { name: 'source *' })
      }
      const upload = 'data:text/plain;base64,dXBsb2FkZWQ='
      act(() => {
        Object.defineProperty(reader, 'result', { value: upload })
        reader.dispatchEvent(new ProgressEvent('load'))
      })
      if (closed) expect(screen.getByRole('textbox', { name: 'source *' })).toHaveValue('original.txt')
      else {
        expect(screen.getByText('input.txt')).toBeVisible()
        expect(screen.getByText('8 B')).toBeVisible()
        expect(screen.queryByRole('textbox', { name: 'source *' })).not.toBeInTheDocument()
      }
      await user.click(screen.getByRole('button', { name: 'Apply Settings' }))
      await waitFor(() => expect(onTemporary).toHaveBeenCalledTimes(1))
      expect(mockedConvertersApi.buildConverter).toHaveBeenCalledWith('PathConverter', {
        source_name: 'source', source_hash: 'source-hash', params: closed ? {} : { source: upload },
      })
      expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
    },
  )

  it.each([false, true])('should report a file read failure only in its original dialog without replacing its value (closed: %s)', async (closed: boolean) => {
    const user = userEvent.setup()
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true }], 'PathConverter')
    const converter = { converter_id: 'source', identifier: { class_name: 'PathConverter', hash: 'source', source: 'original.txt' } }
    const job = () => ({ kind: 'run' as const, converter, onTemporary })
    const onTemporary = jest.fn()
    const click = jest.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(() => undefined)
    const read = jest.spyOn(FileReader.prototype, 'readAsDataURL').mockImplementation(() => undefined)
    const { rerender } = renderDialog({ job: job() })
    await screen.findByRole('textbox', { name: 'source *' })
    await user.click(screen.getByRole('button', { name: 'Upload' }))
    const input = click.mock.contexts[0]
    if (!(input instanceof HTMLInputElement)) throw new Error('File picker did not open')
    screen.getByRole('dialog').appendChild(input)
    await user.upload(input, new File(['unreadable'], 'unreadable.txt', { type: 'text/plain' }))
    input.remove()
    const reader = read.mock.contexts[0]
    if (!(reader instanceof FileReader)) throw new Error('File read did not start')
    if (closed) {
      rerender(dialogTree({ open: false, job: job() }))
      rerender(dialogTree({ open: true, job: job() }))
      await screen.findByRole('textbox', { name: 'source *' })
    }
    act(() => { reader.dispatchEvent(new ProgressEvent('error')) })
    expect(screen.getByRole('textbox', { name: 'source *' })).toHaveValue('original.txt')
    if (closed) expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    else expect(screen.getByRole('alert')).toHaveTextContent('Could not read "unreadable.txt".')
    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
    expect(onTemporary).not.toHaveBeenCalled()
  })

  it('hides converter types with required parameters the form cannot configure', async () => {
    mockedConvertersApi.listConverterTypes.mockResolvedValue({
      items: [
        converterTypes.items[0],
        {
          ...converterTypes.items[0],
          converter_type: 'TokenBijectionConverter',
          parameters: [{
            name: 'tokenizer',
            type_name: '_TokenizerWithVocab',
            required: true,
            default: null,
          }],
        },
        {
          ...converterTypes.items[0],
          converter_type: 'TextJailbreakConverter',
          parameters: [{
            name: 'jailbreak_template',
            type_name: 'TextJailBreak',
            required: true,
            default: null,
          }],
        },
        {
          ...converterTypes.items[0],
          converter_type: 'SelectiveTextConverter',
          parameters: [{
            name: 'selection_strategy',
            type_name: 'TextSelectionStrategy',
            required: true,
            default: null,
          }],
        },
      ],
    })
    const user = userEvent.setup()
    renderDialog()

    await user.click(await screen.findByRole('combobox', { name: /^converter type$/i }))

    expect(screen.getByTestId('converter-type-option-CaesarConverter')).toBeInTheDocument()
    expect(screen.queryByTestId('converter-type-option-TokenBijectionConverter')).not.toBeInTheDocument()
    expect(screen.queryByTestId('converter-type-option-TextJailbreakConverter')).not.toBeInTheDocument()
    expect(screen.queryByTestId('converter-type-option-SelectiveTextConverter')).not.toBeInTheDocument()
  })

  it('masks sensitive parameters and leaves the others plain', async () => {
    mockConverterParameters([
      { name: 'azure_speech_key', type_name: 'str', required: false, default: null, sensitive: true },
      { name: 'azure_speech_region', type_name: 'str', required: false, default: null, sensitive: false },
    ], 'AzureSpeechTextToAudioConverter')
    renderDialog()

    await selectConverterType('AzureSpeechTextToAudioConverter')

    expect(screen.getByLabelText('azure_speech_key')).toHaveAttribute('type', 'password')
    expect(screen.getByLabelText('azure_speech_region')).toHaveAttribute('type', 'text')
  })

  it('keeps converter types with optional unsupported parameters', async () => {
    mockConverterParameters([{
      name: 'runtime_dependency',
      type_name: 'RuntimeDependency',
      required: false,
      default: null,
    }])
    const user = userEvent.setup()
    renderDialog()

    await user.click(await screen.findByRole('combobox', { name: /^converter type$/i }))

    expect(screen.getByTestId('converter-type-option-TextConverter')).toBeInTheDocument()
  })

  it('prefills an editable registry name from the selected type', async () => {
    const user = userEvent.setup()
    renderDialog()
    await selectConverterType('CaesarConverter')

    const nameInput = screen.getByRole('textbox', { name: /registry name/i })
    expect(nameInput).toHaveValue('caesar_converter')
    await user.clear(nameInput)
    await user.type(nameInput, 'caesar_custom')
    expect(nameInput).toHaveValue('caesar_custom')
  })

  it('flags the empty registry name together with the converter type on Save', async () => {
    const user = userEvent.setup()
    renderDialog()
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    const nameInput = screen.getByRole('textbox', { name: /registry name/i })
    expect(screen.getByRole('combobox', { name: /^converter type$/i }))
      .toHaveAccessibleDescription(expect.stringContaining('Select a converter type'))
    expect(nameInput).toHaveAccessibleDescription(expect.stringContaining('Name is required.'))
    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()

    // Choosing a type fills in a valid name, which clears its error.
    await selectConverterType('CaesarConverter', user)
    expect(nameInput).toHaveValue('caesar_converter')
    expect(screen.queryByText('Name is required.')).not.toBeInTheDocument()
  })

  it('requires constructor parameters before creating', async () => {
    const user = userEvent.setup()
    renderDialog()
    await selectConverterType('CaesarConverter')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(screen.getByText('Required')).toBeInTheDocument()
    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
  })

  it.each(['Path', 'Path | None'])('offers uploads for %s parameters', async (typeName: string) => {
    mockedConvertersApi.listConverterTypes.mockResolvedValue({
      items: [{
        converter_type: 'PathConverter',
        supported_input_types: ['text'],
        supported_output_types: ['text'],
        parameters: [{
          name: 'source',
          type_name: typeName,
          required: true,
          default: null,
          choices: null,
          description: 'Input asset.',
        }],
        is_llm_based: false,
        description: 'Uses an input asset.',
      }],
    })
    renderDialog()

    await selectConverterType('PathConverter')

    expect(screen.getByRole('textbox', { name: 'source *' })).toHaveAttribute(
      'placeholder',
      'Upload a file or enter a server path',
    )
    expect(screen.getByRole('button', { name: 'Upload' })).toBeInTheDocument()
  })

  it('keeps nullable numeric and boolean parameters editable and typed', async () => {
    const user = userEvent.setup()
    mockConverterParameters([
      { name: 'offset', type_name: 'int | None', required: true },
      { name: 'enabled', type_name: 'bool | None', required: false, default: 'False' },
    ], 'NullableConverter')
    renderDialog()
    await selectConverterType('NullableConverter')
    await user.type(screen.getByRole('textbox', { name: 'offset *' }), '7')
    await user.click(screen.getByRole('switch', { name: 'enabled False' }))
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    await waitFor(() => expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'NullableConverter', params: { offset: 7, enabled: true } }),
    ))
  })

  it.each(['picker', 'drop'])('should preview an image from %s without changing its stored value and restore paths on Remove', async (method: string) => {
    const user = setupFakeTimerUser()
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true }], 'PathConverter')
    const click = jest.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(() => undefined)
    renderDialog()
    await selectConverterType('PathConverter', user)
    const file = new File(['image'], 'sample.png', { type: 'image/png' })
    if (method === 'drop') fireEvent.drop(screen.getByRole('textbox', { name: 'source *' }), {
      dataTransfer: { types: ['Files'], files: [file, new File(['ignored'], 'second.png', { type: 'image/png' })] },
    })
    else {
      await user.click(screen.getByRole('button', { name: 'Upload' }))
      const input = click.mock.contexts[0]
      if (!(input instanceof HTMLInputElement)) throw new Error('File picker did not open')
      screen.getByRole('dialog').appendChild(input)
      await user.upload(input, file)
      input.remove()
    }
    const image = await screen.findByAltText('Preview for source')
    fireEvent.load(image)
    expect(image).toBeVisible()
    expect(image).toHaveAttribute('src', 'data:image/png;base64,aW1hZ2U=')
    expect(screen.getByText('sample.png')).toBeVisible()
    expect(screen.getByText('5 B')).toBeVisible()
    if (method === 'drop') {
      expect(screen.getByText('source: ignored 1 extra file. This field uses only the first file.'))
        .toHaveAttribute('role', 'status')
    } else expect(screen.queryByText(/extra file/)).not.toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'source *' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Replace' })).toBeEnabled()
    await user.click(screen.getByRole('button', { name: 'Remove image for source' }))
    const path = screen.getByRole('textbox', { name: 'source *' })
    expect(screen.queryByText(/extra file/)).not.toBeInTheDocument()
    expect(path).toHaveFocus()
    expect(path).toHaveValue('')
    await user.type(path, '/sample/new.png')
    expect(path).toHaveValue('/sample/new.png')
    fireEvent.drop(path, { dataTransfer: { types: ['Files'], files: [file] } })
    await screen.findByAltText('Preview for source')
    runPastSaveabilityDebounce()
    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'path_converter', type: 'PathConverter', persist: false, params: { source: 'data:image/png;base64,aW1hZ2U=' },
    })
  })

  it('should move focus from a replaced path input to Replace after the file read completes', async () => {
    const user = userEvent.setup()
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true }], 'PathConverter')
    const read = jest.spyOn(FileReader.prototype, 'readAsDataURL').mockImplementation(() => undefined)
    renderDialog()
    await selectConverterType('PathConverter')
    const path = screen.getByRole('textbox', { name: 'source *' })
    await user.click(path)
    fireEvent.drop(path, {
      dataTransfer: { types: ['Files'], files: [new File(['asset'], 'source.pdf', { type: 'application/pdf' })] },
    })

    finishFileRead(read.mock.contexts[0], 'data:application/pdf;base64,YXNzZXQ=')

    expect(screen.getByRole('button', { name: 'Replace' })).toHaveFocus()
  })

  it('should not move focus to Replace if the user moved focus during a file read', async () => {
    const user = userEvent.setup()
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true }], 'PathConverter')
    const read = jest.spyOn(FileReader.prototype, 'readAsDataURL').mockImplementation(() => undefined)
    renderDialog()
    await selectConverterType('PathConverter')
    const path = screen.getByRole('textbox', { name: 'source *' })
    await user.click(path)
    fireEvent.drop(path, {
      dataTransfer: { types: ['Files'], files: [new File(['asset'], 'source.pdf', { type: 'application/pdf' })] },
    })
    const registryName = screen.getByRole('textbox', { name: /registry name/i })
    await user.click(registryName)

    finishFileRead(read.mock.contexts[0], 'data:application/pdf;base64,YXNzZXQ=')

    expect(registryName).toHaveFocus()
  })

  it('should retain the first file and disclose ignored extras through the shared drop and picker handler', async () => {
    const user = userEvent.setup()
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true }], 'PathConverter')
    const click = jest.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(() => undefined)
    renderDialog()
    await selectConverterType('PathConverter')
    const source = screen.getByRole('textbox', { name: 'source *' })
    fireEvent.drop(source, { dataTransfer: { types: ['Files'], files: [
      new File(['first'], 'first.txt', { type: 'text/plain' }),
      new File(['second'], 'second.txt', { type: 'text/plain' }),
      new File(['third'], 'third.txt', { type: 'text/plain' }),
    ] } })
    expect(await screen.findByText('first.txt')).toBeVisible()
    expect(screen.getByText('5 B')).toBeVisible()
    expect(screen.getByText('source: ignored 2 extra files. This field uses only the first file.'))
      .toHaveAttribute('role', 'status')
    await user.click(screen.getByRole('button', { name: 'Replace' }))
    const input = click.mock.contexts[0]
    if (!(input instanceof HTMLInputElement)) throw new Error('File picker did not open')
    screen.getByRole('dialog').appendChild(input)
    await user.upload(input, new File(['replacement'], 'single.txt', { type: 'text/plain' }))
    input.remove()
    expect(await screen.findByText('single.txt')).toBeVisible()
    expect(screen.getByText('11 B')).toBeVisible()
    expect(screen.queryByText(/extra file/)).not.toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'path_converter', type: 'PathConverter', persist: false, params: { source: 'data:text/plain;base64,cmVwbGFjZW1lbnQ=' },
    })
  })

  it.each([
    ['sample.wav', 'audio/wav'],
    ['sample.mp4', 'video/mp4'],
    ['sample.pdf', 'application/pdf'],
    ['sample.txt', 'text/plain'],
  ])('should show actual metadata without a thumbnail for %s and preserve its exact value', async (name: string, mimeType: string) => {
    const user = userEvent.setup()
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true }], 'PathConverter')
    renderDialog()
    await selectConverterType('PathConverter')
    fireEvent.drop(screen.getByRole('textbox', { name: 'source *' }), {
      dataTransfer: { types: ['Files'], files: [new File(['asset'], name, { type: mimeType })] },
    })
    expect(await screen.findByText(name)).toBeVisible()
    expect(screen.getByText('5 B')).toBeVisible()
    expect(screen.queryByAltText('Preview for source')).not.toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'source *' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Replace' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Remove file for source' })).toBeEnabled()
    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'path_converter', type: 'PathConverter', persist: false, params: { source: `data:${mimeType};base64,YXNzZXQ=` },
    })
  })

  it('should retain native field naming, descriptions and information controls for a selected file', async () => {
    const user = userEvent.setup()
    const help = 'Choose a local source file for this converter.'
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true, description: help }], 'PathConverter')
    renderDialog()
    await selectConverterType('PathConverter')
    const input = screen.getByRole('textbox', { name: 'source *' })
    expect(input).toHaveAccessibleDescription(help)
    fireEvent.drop(input, {
      dataTransfer: { types: ['Files'], files: [new File(['asset'], 'source.pdf', { type: 'application/pdf' })] },
    })
    await screen.findByText('source.pdf')
    const control = screen.getByRole('group', { name: 'source *', exact: true })
    expect(control).toHaveAccessibleDescription(help)
    expect(within(control).getByRole('button', { name: 'Replace', exact: true })).toBeEnabled()
    expect(within(control).getByRole('button', { name: 'Remove file for source' })).toBeEnabled()
    await user.click(screen.getByRole('button', { name: /source.*information/i }))
    expect(await screen.findByRole('note')).toHaveTextContent(help)
    await user.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByRole('note')).not.toBeInTheDocument())
    expect(screen.getByRole('dialog')).toBeVisible()
  })

  it.each([
    ['data:image/png;base64,aW1hZ2U=', 'Image value', 'Remove image for source'],
    ['data:application/pdf;base64,YXNzZXQ=', 'File value', 'Remove file for source'],
  ])('should not invent metadata for an existing value %s', async (value: string, label: string, removeLabel: string) => {
    const user = userEvent.setup()
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true, default: value }], 'PathConverter')
    renderDialog({ job: { kind: 'run', onTemporary: jest.fn(), converter: {
      converter_id: 'existing', identifier: { class_name: 'PathConverter', hash: 'existing', source: value },
    } } })
    expect(await screen.findByText(label)).toBeVisible()
    expect(screen.queryByText(/^\d+(\.\d+)? (B|KB|MB)$/)).not.toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'source *' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: removeLabel }))
    const input = screen.getByRole('textbox', { name: 'source *' })
    expect(input).toHaveValue('')
    expect(input).toHaveFocus()
    expect(input).toHaveAttribute('placeholder', 'Upload a file or enter a server path')
  })

  it('should replace and remove selected files and retain the last successful file after a current read failure', async () => {
    const user = userEvent.setup()
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true }], 'PathConverter')
    const click = jest.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(() => undefined)
    renderDialog()
    await selectConverterType('PathConverter')
    const file = new File(['asset'], 'sample.pdf', { type: 'application/pdf' })
    fireEvent.drop(screen.getByRole('textbox', { name: 'source *' }), { dataTransfer: { types: ['Files'], files: [file] } })
    await screen.findByText('sample.pdf')
    await user.click(screen.getByRole('button', { name: 'Remove file for source' }))
    const path = screen.getByRole('textbox', { name: 'source *' })
    expect(path).toHaveValue('')
    expect(path).toHaveFocus()
    await user.type(path, '/server/sample.pdf')
    expect(path).toHaveValue('/server/sample.pdf')
    fireEvent.drop(path, { dataTransfer: { types: ['Files'], files: [file] } })
    await screen.findByText('sample.pdf')
    await user.click(screen.getByRole('button', { name: 'Replace' }))
    const input = click.mock.contexts[0]
    if (!(input instanceof HTMLInputElement)) throw new Error('File picker did not open')
    screen.getByRole('dialog').appendChild(input)
    await user.upload(input, new File(['next'], 'replacement.bin', { type: 'application/octet-stream' }))
    input.remove()
    const selected = await screen.findByText('replacement.bin')
    expect(screen.getByText('4 B')).toBeVisible()
    const read = jest.spyOn(FileReader.prototype, 'readAsDataURL').mockImplementation(() => undefined)
    fireEvent.drop(selected, { dataTransfer: { types: ['Files'], files: [new File(['bad'], 'unreadable.txt', { type: 'text/plain' })] } })
    const reader = read.mock.contexts[0]
    if (!(reader instanceof FileReader)) throw new Error('File read did not start')
    act(() => { reader.dispatchEvent(new ProgressEvent('error')) })
    expect(screen.getByRole('alert')).toHaveTextContent('Could not read "unreadable.txt".')
    expect(screen.getByText('replacement.bin')).toBeVisible()
    expect(screen.getByText('4 B')).toBeVisible()
    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'path_converter', type: 'PathConverter', persist: false, params: { source: 'data:application/octet-stream;base64,bmV4dA==' },
    })
  })

  it('should preserve a submission error when a pending file read succeeds', async () => {
    const user = userEvent.setup()
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true }], 'PathConverter')
    mockedConvertersApi.createConverter.mockRejectedValue(new Error("Converter instance 'PathConverter' already exists"))
    const read = jest.spyOn(FileReader.prototype, 'readAsDataURL').mockImplementation(() => undefined)
    renderDialog()
    await selectConverterType('PathConverter')
    const path = screen.getByRole('textbox', { name: 'source *' })
    fireEvent.drop(path, {
      dataTransfer: { types: ['Files'], files: [new File(['asset'], 'original.pdf', { type: 'application/pdf' })] },
    })
    finishFileRead(read.mock.contexts[0], 'data:application/pdf;base64,YXNzZXQ=')

    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/already exists/i)

    fireEvent.drop(screen.getByText('original.pdf'), {
      dataTransfer: { types: ['Files'], files: [new File(['replacement'], 'replacement.pdf', { type: 'application/pdf' })] },
    })
    finishFileRead(read.mock.contexts[1], 'data:application/pdf;base64,cmVwbGFjZW1lbnQ=')

    expect(screen.getByRole('alert')).toHaveTextContent(/already exists/i)
  })

  it('should clear a file read error when that field is successfully read again', async () => {
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true }], 'PathConverter')
    const read = jest.spyOn(FileReader.prototype, 'readAsDataURL').mockImplementation(() => undefined)
    renderDialog()
    await selectConverterType('PathConverter')
    const path = screen.getByRole('textbox', { name: 'source *' })
    fireEvent.drop(path, {
      dataTransfer: { types: ['Files'], files: [new File(['bad'], 'unreadable.pdf', { type: 'application/pdf' })] },
    })
    const failedRead = read.mock.contexts[0]
    if (!(failedRead instanceof FileReader)) throw new Error('File read did not start')
    act(() => { failedRead.dispatchEvent(new ProgressEvent('error')) })
    expect(screen.getByRole('alert')).toHaveTextContent(/could not read/i)

    fireEvent.drop(path, {
      dataTransfer: { types: ['Files'], files: [new File(['good'], 'readable.pdf', { type: 'application/pdf' })] },
    })
    finishFileRead(read.mock.contexts[1], 'data:application/pdf;base64,cmVhZGFibGU=')

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('should let the latest selection win over an older late read and its metadata', async () => {
    const user = userEvent.setup()
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true }], 'PathConverter')
    const read = jest.spyOn(FileReader.prototype, 'readAsDataURL').mockImplementation(() => undefined)
    renderDialog()
    await selectConverterType('PathConverter')
    const input = screen.getByRole('textbox', { name: 'source *' })
    fireEvent.drop(input, { dataTransfer: { types: ['Files'], files: [new File(['old'], 'old.pdf', { type: 'application/pdf' })] } })
    fireEvent.drop(input, { dataTransfer: { types: ['Files'], files: [new File(['current'], 'current.pdf', { type: 'application/pdf' })] } })
    finishFileRead(read.mock.contexts[1], 'data:application/pdf;base64,Y3VycmVudA==')
    finishFileRead(read.mock.contexts[0], 'data:application/pdf;base64,b2xk')
    expect(screen.getByText('current.pdf')).toBeVisible()
    expect(screen.getByText('7 B')).toBeVisible()
    expect(screen.queryByText('old.pdf')).not.toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'path_converter', type: 'PathConverter', persist: false, params: { source: 'data:application/pdf;base64,Y3VycmVudA==' },
    })
  })

  it('should keep manual data-prefix typing and paste editable and ignore an older pending read', async () => {
    const user = userEvent.setup()
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true }], 'PathConverter')
    const read = jest.spyOn(FileReader.prototype, 'readAsDataURL').mockImplementation(() => undefined)
    renderDialog()
    await selectConverterType('PathConverter')
    const input = screen.getByRole('textbox', { name: 'source *' })
    fireEvent.drop(input, { dataTransfer: { types: ['Files'], files: [new File(['old'], 'old.pdf', { type: 'application/pdf' })] } })
    await user.type(input, 'data:')
    expect(input).toHaveFocus()
    expect(input).toHaveValue('data:')
    await user.paste('application/pdf;base64,bWFudWFs')
    finishFileRead(read.mock.contexts[0], 'data:application/pdf;base64,b2xk')
    expect(input).toHaveFocus()
    expect(input).toHaveValue('data:application/pdf;base64,bWFudWFs')
    expect(screen.queryByText('old.pdf')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Replace' })).not.toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'path_converter', type: 'PathConverter', persist: false, params: { source: 'data:application/pdf;base64,bWFudWFs' },
    })
  })

  it('should ignore a pending read after Remove and after the form is reset', async () => {
    const user = userEvent.setup()
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true, default: '/server/original.txt' }], 'PathConverter')
    const read = jest.spyOn(FileReader.prototype, 'readAsDataURL').mockImplementation(() => undefined)
    const onClose = jest.fn()
    renderDialog({ onClose })
    await selectConverterType('PathConverter')
    const input = screen.getByRole('textbox', { name: 'source *' })
    fireEvent.drop(input, { dataTransfer: { types: ['Files'], files: [new File(['one'], 'one.pdf', { type: 'application/pdf' })] } })
    finishFileRead(read.mock.contexts[0], 'data:application/pdf;base64,b25l')
    fireEvent.drop(screen.getByText('one.pdf'), { dataTransfer: { types: ['Files'], files: [new File(['two'], 'two.pdf', { type: 'application/pdf' })] } })
    await user.click(screen.getByRole('button', { name: 'Remove file for source' }))
    finishFileRead(read.mock.contexts[1], 'data:application/pdf;base64,dHdv')
    const restored = screen.getByRole('textbox', { name: 'source *' })
    expect(restored).toHaveValue('')
    expect(restored).toHaveFocus()
    expect(screen.queryByText('two.pdf')).not.toBeInTheDocument()
    await user.type(restored, '/server/manual.txt')
    fireEvent.drop(restored, { dataTransfer: { types: ['Files'], files: [new File(['pending'], 'pending.pdf', { type: 'application/pdf' })] } })
    // The form can't be sent while the file is read, so Cancel is what resets it.
    expect(screen.getByRole('button', { name: 'Reading file...' })).toHaveAttribute('aria-disabled', 'true')
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(onClose).toHaveBeenCalledTimes(1)
    const pending = read.mock.contexts[2]
    if (!(pending instanceof FileReader)) throw new Error('File read did not start')
    act(() => { pending.dispatchEvent(new ProgressEvent('error')) })
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.queryByText('pending.pdf')).not.toBeInTheDocument()
  })

  it('should keep an image preview read-only when uploads are not allowed', async () => {
    const user = userEvent.setup()
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true }], 'PathConverter')
    mockedConvertersApi.buildConverter.mockResolvedValue({ identifier: { class_name: 'PathConverter', hash: 'image' } })
    renderDialog({ job: { kind: 'run', allowUploads: false, onTemporary: jest.fn(), converter: {
      converter_id: 'image', identifier: { class_name: 'PathConverter', hash: 'image', source: 'data:image/png;base64,aW1hZ2U=' },
    } } })
    const image = await screen.findByAltText('Preview for source')
    fireEvent.load(image)
    expect(screen.getByRole('button', { name: 'Replace' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Remove image for source' })).toBeDisabled()
    fireEvent.drop(image, {
      dataTransfer: { types: ['Files'], files: [new File(['other'], 'other.png', { type: 'image/png' })] },
    })
    await user.click(screen.getByRole('button', { name: 'Apply Settings' }))
    expect(mockedConvertersApi.buildConverter).toHaveBeenCalledWith('PathConverter', {
      source_name: 'image', source_hash: 'image', params: {},
    })
    expect(image).toHaveAttribute('src', 'data:image/png;base64,aW1hZ2U=')
  })

  it('should keep a non-image existing value read-only without inventing file metadata', async () => {
    mockConverterParameters([{ name: 'source', type_name: 'Path', required: true }], 'PathConverter')
    const read = jest.spyOn(FileReader.prototype, 'readAsDataURL')
    renderDialog({ job: { kind: 'run', allowUploads: false, onTemporary: jest.fn(), converter: {
      converter_id: 'existing', identifier: { class_name: 'PathConverter', hash: 'existing', source: 'data:application/pdf;base64,YXNzZXQ=' },
    } } })
    const label = await screen.findByText('File value')
    expect(screen.getByRole('button', { name: 'Replace' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Remove file for source' })).toBeDisabled()
    expect(screen.queryByText(/^\d+(\.\d+)? (B|KB|MB)$/)).not.toBeInTheDocument()
    fireEvent.drop(label, { dataTransfer: { types: ['Files'], files: [new File(['other'], 'other.pdf', { type: 'application/pdf' })] } })
    expect(read).not.toHaveBeenCalled()
    expect(label).toBeVisible()
  })

  it('creates a named converter through the registry API', async () => {
    const onCreated = jest.fn()
    mockedConvertersApi.createConverter.mockResolvedValue({
      converter_id: 'caesar_custom',
      identifier: {
        class_name: 'CaesarConverter',
        class_module: 'pyrit.converter',
        hash: 'caesar-hash',
        pyrit_version: '0.0.0',
      },
    })
    const user = userEvent.setup()
    renderDialog({ job: { kind: 'create', onCreated } })
    await selectConverterType('CaesarConverter')
    const nameInput = screen.getByRole('textbox', { name: /registry name/i })
    await user.clear(nameInput)
    await user.type(nameInput, 'caesar_custom')
    await user.type(screen.getByRole('textbox', { name: /caesar_offset/i }), '5')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'caesar_custom',
      type: 'CaesarConverter',
      params: { caesar_offset: 5 },
      persist: true,
    })
    expect(onCreated).toHaveBeenCalledWith('caesar_custom', true)
  })

  it.each([
    ['ImageOverlayConverter', 'base_image', 'image_overlay_converter'],
    ['AddImageVideoConverter', 'video_path', 'add_image_video_converter'],
  ])('should accept a URL or upload for %s.%s', async (converterType, parameterName, registryName) => {
    const user = userEvent.setup()
    mockConverterParameters([{
      name: parameterName, type_name: 'Path | str', required: true, default: null,
    }], converterType)
    renderDialog()
    await selectConverterType(converterType)
    const input = screen.getByRole('textbox', { name: `${parameterName} *` })
    expect(input).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Upload' })).toBeEnabled()
    const url = 'https://example.blob.core.windows.net/assets/input'
    await user.type(input, url)
    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: registryName, type: converterType, persist: false, params: { [parameterName]: url },
    })
  })

  it.each(['str | list[str]', 'list[str] | str', 'dict[str, list[int | float]] | str'])(
    'should create SearchReplaceConverter with a string replacement for %s',
    async (typeName) => {
      const user = userEvent.setup()
      mockConverterParameters([
        { name: 'pattern', type_name: 'str', required: true },
        { name: 'replace', type_name: typeName, required: true },
        { name: 'regex_flags', type_name: 'int', required: false, default: '0' },
      ], 'SearchReplaceConverter')
      renderDialog()
      await selectConverterType('SearchReplaceConverter')

      const replacement = screen.getByRole('textbox', { name: 'replace *' })
      expect(replacement).toBeEnabled()
      await user.type(screen.getByRole('textbox', { name: 'pattern *' }), 'hello')
      await user.type(replacement, 'world')
      await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
      expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
        name: 'search_replace_converter',
        persist: true,
        type: 'SearchReplaceConverter',
        params: { pattern: 'hello', replace: 'world', regex_flags: 0 },
      })
    },
  )

  it('should create SearchReplaceConverter with an empty replacement', async () => {
    const user = userEvent.setup()
    mockConverterParameters([
      { name: 'pattern', type_name: 'str', required: true },
      { name: 'replace', type_name: 'str', required: true },
    ], 'SearchReplaceConverter')
    renderDialog()
    await selectConverterType('SearchReplaceConverter')
    await user.type(screen.getByRole('textbox', { name: 'pattern *' }), 'remove-me')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'search_replace_converter',
      persist: true,
      type: 'SearchReplaceConverter',
      params: { pattern: 'remove-me', replace: '' },
    })
    expect(screen.queryByText('Required')).not.toBeInTheDocument()
  })

  it('should create SearchReplaceConverter with an empty pattern', async () => {
    const user = userEvent.setup()
    mockConverterParameters([
      { name: 'pattern', type_name: 'str', required: true },
      { name: 'replace', type_name: 'str', required: true },
    ], 'SearchReplaceConverter')
    renderDialog()
    await selectConverterType('SearchReplaceConverter')
    await user.type(screen.getByRole('textbox', { name: 'replace *' }), 'replacement')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'search_replace_converter',
      persist: true,
      type: 'SearchReplaceConverter',
      params: { pattern: '', replace: 'replacement' },
    })
    expect(screen.queryByText('Required')).not.toBeInTheDocument()
  })

  it('does not show required errors for empty SearchReplace fields when another field is missing', async () => {
    const user = userEvent.setup()
    mockConverterParameters([
      { name: 'pattern', type_name: 'str', required: true },
      { name: 'replace', type_name: 'str', required: true },
      { name: 'other_required', type_name: 'str', required: true },
    ], 'SearchReplaceConverter')
    renderDialog()
    await selectConverterType('SearchReplaceConverter')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
    expect(screen.getAllByText('Required')).toHaveLength(1)
  })

  it('preserves literal whitespace in SearchReplaceConverter parameters', async () => {
    const user = userEvent.setup()
    mockConverterParameters([
      { name: 'pattern', type_name: 'str', required: true },
      { name: 'replace', type_name: 'str', required: true },
    ], 'SearchReplaceConverter')
    renderDialog()
    await selectConverterType('SearchReplaceConverter')
    await user.type(screen.getByRole('textbox', { name: 'pattern *' }), ' ')
    await user.type(screen.getByRole('textbox', { name: 'replace *' }), '_')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'search_replace_converter',
      persist: true,
      type: 'SearchReplaceConverter',
      params: { pattern: ' ', replace: '_' },
    })
    expect(screen.queryByText('Required')).not.toBeInTheDocument()
  })

  it('preserves a whitespace-only SearchReplaceConverter replacement', async () => {
    const user = userEvent.setup()
    mockConverterParameters([
      { name: 'pattern', type_name: 'str', required: true },
      { name: 'replace', type_name: 'str', required: true },
    ], 'SearchReplaceConverter')
    renderDialog()
    await selectConverterType('SearchReplaceConverter')
    await user.type(screen.getByRole('textbox', { name: 'pattern *' }), 'remove-me')
    await user.type(screen.getByRole('textbox', { name: 'replace *' }), ' ')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'search_replace_converter',
      persist: true,
      type: 'SearchReplaceConverter',
      params: { pattern: 'remove-me', replace: ' ' },
    })
    expect(screen.queryByText('Required')).not.toBeInTheDocument()
  })

  const adversarialTarget = makeTarget({
    target_registry_name: 'adversarial_chat',
    capabilities: { supports_multi_turn: true },
  })
  const rewriteTarget = makeTarget({
    target_registry_name: 'rewrite-target',
    capabilities: { supports_multi_turn: true },
  })
  const targetParameter: Parameter = {
    name: 'converter_target',
    type_name: 'PromptTarget',
    required: true,
    default: null,
    reference_type: 'target',
  }

  function mockTargetConverter(defaultTarget: TargetReference | null = null): void {
    mockConverterParameters([targetParameter], 'PersuasionConverter')
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: [adversarialTarget, rewriteTarget],
      pagination: { limit: 200, has_more: false },
    })
    writeUserPreferences('local', {
      ...DEFAULT_USER_PREFERENCES,
      targets: { adversarial: defaultTarget },
    })
  }

  it('should exclude SDK-only converter targets while loading all registry pages', async () => {
    mockTargetConverter()
    mockedTargetsApi.listTargets
      .mockResolvedValueOnce({
        items: [makeTarget({ target_registry_name: 'sdk-demo', target_type: 'TextTarget' })],
        pagination: { limit: 200, has_more: true, next_cursor: 'next' },
      })
      .mockResolvedValueOnce({
        items: [rewriteTarget], pagination: { limit: 200, has_more: false },
      })
    renderDialog()
    await selectConverterType('PersuasionConverter')
    expect(screen.queryByRole('option', { name: /sdk-demo/ })).not.toBeInTheDocument()
    expect(screen.getByRole('option', { name: /^rewrite-target / })).toBeInTheDocument()
    expect(mockedTargetsApi.listTargets).toHaveBeenCalledWith(200, 'next')
  })

  it.each([
    ['environment', null, 'adversarial_chat'],
    ['saved', targetReference(rewriteTarget), 'rewrite-target'],
  ])('should preselect and submit the %s adversarial default', async (
    _source: string,
    defaultTarget: TargetReference | null,
    expectedName: string,
  ) => {
    const user = userEvent.setup()
    mockTargetConverter(defaultTarget)
    renderDialog()

    await selectConverterType('PersuasionConverter')
    expect(screen.getByRole('combobox', { name: /converter_target/i })).toHaveValue(expectedName)
    expect(screen.getByRole('combobox', { name: /converter_target/i }))
      .toHaveAccessibleDescription(/^converter_target is the target used by the converter/)
    expect(screen.getByRole('option', {
      name: new RegExp(`^${expectedName} .*\\(default\\)$`), selected: true,
    })).toBeInTheDocument()
    expect(screen.getAllByRole('option', { name: /\(default\)$/ })).toHaveLength(1)
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'persuasion_converter',
      persist: true,
      type: 'PersuasionConverter',
      params: { converter_target: expectedName },
    })
  })

  it.each([false, true])('should preserve the source target when editing temporary settings (nested=%s)', async (nested: boolean) => {
    const user = userEvent.setup()
    mockTargetConverter()
    const converter = {
      converter_id: 'source-rewriter',
      identifier: {
        class_name: 'PersuasionConverter', class_module: 'pyrit.converter',
        pyrit_version: 'test', hash: 'source-hash',
        converter_target: nested ? rewriteTarget.identifier : rewriteTarget.target_registry_name,
      },
    }
    const onTemporary = jest.fn()
    mockedConvertersApi.buildConverter.mockResolvedValue({ identifier: converter.identifier })
    renderDialog({ job: { kind: 'run', converter, onTemporary } })

    expect(await screen.findByRole('combobox', { name: /converter_target/i })).toHaveValue('rewrite-target')
    await user.click(screen.getByRole('button', { name: 'Apply Settings' }))

    await waitFor(() => expect(onTemporary).toHaveBeenCalledTimes(1))
    expect(mockedConvertersApi.buildConverter).toHaveBeenCalledWith('PersuasionConverter', {
      source_name: 'source-rewriter', source_hash: 'source-hash', params: {},
    })
    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
    expect(converter.identifier.converter_target).toEqual(nested ? rewriteTarget.identifier : 'rewrite-target')
  })

  it.each([
    ['missing', undefined, null, 'adversarial_chat'],
    ['null', null, null, 'adversarial_chat'],
    ['empty', '', null, 'adversarial_chat'],
    ['saved default', undefined, targetReference(rewriteTarget), 'rewrite-target'],
  ])('should use the default adversarial target when editing a %s target', async (
    _case: string, sourceTarget: unknown, defaultTarget: TargetReference | null, expected: string,
  ) => {
    const user = userEvent.setup()
    mockTargetConverter(defaultTarget)
    const converter = { converter_id: 'source-rewriter', identifier: {
      class_name: 'PersuasionConverter', class_module: 'pyrit.converter', pyrit_version: 'test',
      hash: 'source-hash', converter_target: sourceTarget,
    } }
    const onTemporary = jest.fn()
    mockedConvertersApi.buildConverter.mockResolvedValue({ identifier: converter.identifier })
    renderDialog({ job: { kind: 'run', converter, onTemporary } })
    expect(await screen.findByRole('combobox', { name: /converter_target/i })).toHaveValue(expected)
    await user.click(screen.getByRole('button', { name: 'Apply Settings' }))
    await waitFor(() => expect(onTemporary).toHaveBeenCalledTimes(1))
    expect(mockedConvertersApi.buildConverter).toHaveBeenCalledWith('PersuasionConverter', {
      source_name: 'source-rewriter', source_hash: 'source-hash', params: { converter_target: expected },
    })
    expect(converter.identifier.converter_target).toBe(sourceTarget)
  })

  it('should prefill identifier settings and keep applied temporary overrides', async () => {
    const user = userEvent.setup()
    mockTargetConverter()
    mockConverterParameters([
      targetParameter,
      { name: 'language', type_name: 'str', required: true },
      { name: 'prompt_template', type_name: 'str', required: false, multiline: true },
    ], 'TranslationConverter')
    const converter = {
      converter_id: 'source-translation',
      identifier: {
        class_name: 'TranslationConverter', class_module: 'pyrit.converter',
        pyrit_version: 'test', hash: 'source-hash', language: 'French',
        converter_target: rewriteTarget.identifier,
      },
      parameters: [{
        name: 'prompt_template', type_name: 'str', required: false, multiline: true,
        default: 'Translate the user message to {{ language }}.',
      }],
    }
    const onTemporary = jest.fn()
    mockedConvertersApi.buildConverter.mockResolvedValue({ identifier: converter.identifier })
    const spec = { source_name: converter.converter_id, source_hash: 'source-hash', params: { language: 'Spanish' } }
    renderDialog({ job: { kind: 'run', converter, spec, onTemporary } })
    expect(await screen.findByRole('combobox', { name: /converter_target/i })).toHaveValue('rewrite-target')
    expect(screen.getByRole('textbox', { name: /language/i })).toHaveValue('Spanish')
    expect(screen.getByRole('textbox', { name: /prompt_template/i })).toHaveValue('Translate the user message to {{ language }}.')
    await user.click(screen.getByRole('button', { name: 'Apply Settings' }))
    await waitFor(() => expect(onTemporary).toHaveBeenCalledTimes(1))
    expect(mockedConvertersApi.buildConverter).toHaveBeenCalledWith('TranslationConverter', {
      source_name: 'source-translation', source_hash: 'source-hash', params: { language: 'Spanish' },
    })
  })

  it('should keep technique file settings read-only and direct users to create a converter', async () => {
    mockConverterParameters([{ name: 'img_to_add', type_name: 'Path', required: true }], 'AddImageTextConverter')
    renderDialog({ job: { kind: 'run', allowUploads: false, onTemporary: jest.fn(), converter: {
      converter_id: 'image', identifier: { class_name: 'AddImageTextConverter', hash: 'source' },
    } } })
    expect(await screen.findByRole('textbox', { name: /img_to_add/i })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Upload' })).toBeDisabled()
    expect(screen.getByText('To change this file, create a registered converter with the new upload.')).toBeInTheDocument()
  })

  it('should load a prompt default into the shared multiline editor before editing', async () => {
    const user = userEvent.setup()
    mockConverterParameters([{
      name: 'system_prompt', type_name: 'str', required: false, multiline: true,
      default: 'Default instructions\nUse {{ objective }}.',
    }], 'RolePlayToolCallConverter')
    renderDialog()
    await selectConverterType('RolePlayToolCallConverter')
    const prompt = screen.getByRole('textbox', { name: 'system_prompt' })
    expect(prompt.tagName).toBe('TEXTAREA')
    expect(prompt).toHaveValue('Default instructions\nUse {{ objective }}.')
    await user.clear(prompt)
    await user.click(prompt)
    await user.paste('Edited instructions\nUse {{ objective }}.')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    await waitFor(() => expect(mockedConvertersApi.createConverter).toHaveBeenCalled())
    expect(mockedConvertersApi.createConverter.mock.calls[0][0].params).toEqual({
      system_prompt: 'Edited instructions\nUse {{ objective }}.',
    })
  })

  it('should allow a different target or an empty selection', async () => {
    const user = userEvent.setup()
    mockTargetConverter()
    renderDialog()
    await selectConverterType('PersuasionConverter')

    const targetSelect = screen.getByRole('combobox', { name: /converter_target/i })
    await user.selectOptions(targetSelect, '')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(screen.getByText('Required')).toBeInTheDocument()
    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()

    await user.selectOptions(targetSelect, 'rewrite-target')
    expect(screen.getByRole('option', {
      name: /^adversarial_chat .*\(default\)$/, selected: false,
    })).toBeInTheDocument()
    expect(screen.getByRole('option', { name: /^rewrite-target / })).not.toHaveTextContent('(default)')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'persuasion_converter',
      persist: true,
      type: 'PersuasionConverter',
      params: { converter_target: 'rewrite-target' },
    })
  })

  it('should default each target parameter without changing other references or defaults', async () => {
    mockTargetConverter()
    mockConverterParameters([
      targetParameter,
      { ...targetParameter, name: 'secondary_target', required: false },
      { name: 'converter', type_name: 'PromptConverter', reference_type: 'converter', required: false },
      { name: 'temperature', type_name: 'float', required: false, default: '0.5' },
    ], 'PersuasionConverter')
    renderDialog()
    await selectConverterType('PersuasionConverter')

    expect(screen.getByRole('combobox', { name: /converter_target/i })).toHaveValue('adversarial_chat')
    expect(screen.getByRole('combobox', { name: /secondary_target/i })).toHaveValue('adversarial_chat')
    expect(screen.getByRole('combobox', { name: /^converter$/i })).toHaveValue('')
    expect(screen.getByRole('textbox', { name: /temperature/i })).toHaveValue('0.5')
  })

  it.each([
    { registryName: 'missing', identifierHash: 'missing-hash' },
    { registryName: rewriteTarget.target_registry_name, identifierHash: 'changed-hash' },
  ])('should leave an unavailable saved default unselected (%s)', async (
    defaultTarget: TargetReference,
  ) => {
    mockTargetConverter(defaultTarget)
    renderDialog()
    await selectConverterType('PersuasionConverter')

    expect(screen.getByRole('combobox', { name: /converter_target/i })).toHaveValue('')
    expect(screen.queryByRole('option', { name: /\(default\)$/ })).not.toBeInTheDocument()
  })

  it('should submit the catalog font size as a number', async () => {
    const user = userEvent.setup()
    mockConverterParameters([
      { name: 'img_to_add', type_name: 'Path', is_list: false, choices: null, default: null, required: true },
      { name: 'font_name', type_name: 'Path', is_list: false, choices: null, default: null, required: false },
      { name: 'font_size', type_name: 'int', is_list: false, choices: null, default: '15', required: false },
      { name: 'rotation', type_name: 'float', is_list: false, choices: null, default: '0.0', required: false },
      { name: 'center_text', type_name: 'bool', is_list: false, choices: null, default: 'False', required: false },
    ], 'AddImageTextConverter')
    renderDialog()
    await selectConverterType('AddImageTextConverter')

    await user.type(screen.getByRole('textbox', { name: 'img_to_add *' }), 'data:image/png;base64,iVBORw0K')
    const fontSize = screen.getByRole('textbox', { name: 'font_size' })
    expect(fontSize).toHaveValue('15')
    await user.clear(fontSize)
    await user.type(fontSize, 'large')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(screen.getByText('font_size must be a number.')).toBeInTheDocument()
    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()

    await user.clear(fontSize)
    await user.type(fontSize, '24')
    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'add_image_text_converter',
      persist: false,
      type: 'AddImageTextConverter',
      params: { img_to_add: 'data:image/png;base64,iVBORw0K', font_size: 24, rotation: 0 },
    })
  })

  it('should submit the catalog SATA word lists as arrays', async () => {
    const user = userEvent.setup()
    mockConverterParameters([
      { name: 'mask_token', type_name: 'str', is_list: false, choices: null, default: '[MASK]', required: false },
      { ...wordSelectionParameter, name: 'selection_strategy' },
      { name: 'num_masks', type_name: 'int', is_list: false, choices: null, default: null, required: false },
      { name: 'stopwords', type_name: 'list[str]', is_list: true, choices: null, default: null, required: false },
      {
        name: 'candidate_words', type_name: 'list[str]', is_list: true, choices: null, default: null, required: false,
      },
    ], 'SATAMaskingConverter')
    renderDialog()
    await selectConverterType('SATAMaskingConverter')

    await user.type(screen.getByRole('textbox', { name: 'stopwords' }), 'the, a')
    await user.type(screen.getByRole('textbox', { name: 'candidate_words' }), 'bomb')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'sata_masking_converter',
      persist: true,
      type: 'SATAMaskingConverter',
      params: { mask_token: '[MASK]', stopwords: ['the', 'a'], candidate_words: ['bomb'] },
    })
  })

  it('should send text values exactly as entered', async () => {
    const user = userEvent.setup()
    mockConverterParameters([
      { name: 'pattern', type_name: 'str', required: true },
      { name: 'replace', type_name: 'str', required: true },
    ], 'SearchReplaceConverter')
    renderDialog()
    await selectConverterType('SearchReplaceConverter')

    await user.type(screen.getByRole('textbox', { name: 'pattern *' }), 'cat')
    await user.type(screen.getByRole('textbox', { name: 'replace *' }), '  dog  ')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'search_replace_converter',
      persist: true,
      type: 'SearchReplaceConverter',
      params: { pattern: 'cat', replace: '  dog  ' },
    })
  })

  it('selects a registered target for a target reference parameter', async () => {
    mockedConvertersApi.listConverterTypes.mockResolvedValue({
      items: [
        {
          converter_type: 'PersuasionConverter',
          supported_input_types: ['text'],
          supported_output_types: ['text'],
          parameters: [
            {
              name: 'converter_target',
              type_name: 'PromptTarget',
              required: true,
              default: null,
              choices: null,
              reference_type: 'target',
              description: 'The target used to rewrite prompts.',
            },
          ],
          is_llm_based: true,
          description: 'Rewrites prompts.',
        },
      ],
    })
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: [
        {
          target_registry_name: 'rewrite-target',
          identifier: {
            class_name: 'OpenAIChatTarget',
            class_module: 'pyrit.prompt_target',
            hash: 'target-hash',
            pyrit_version: '0.0.0',
          },
        },
      ],
      pagination: { limit: 200, has_more: false },
    })
    mockedConvertersApi.createConverter.mockResolvedValue({
      converter_id: 'persuasion',
      identifier: {
        class_name: 'PersuasionConverter',
        class_module: 'pyrit.converter',
        hash: 'persuasion-hash',
        pyrit_version: '0.0.0',
      },
    })
    const user = userEvent.setup()
    renderDialog()

    await selectConverterType('PersuasionConverter')
    expect(screen.getByRole('dialog')).toBeInTheDocument()
    expect(screen.getAllByText('Rewrites prompts.')).not.toHaveLength(0)
    expect(screen.getAllByText('LLM')).not.toHaveLength(0)
    expect(screen.getByRole('combobox', { name: /converter_target/i })).toHaveValue('')
    await user.selectOptions(
      screen.getByRole('combobox', { name: /converter_target/i }),
      'rewrite-target',
    )
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'persuasion_converter',
      persist: true,
      type: 'PersuasionConverter',
      params: { converter_target: 'rewrite-target' },
    })
  })

  it('shows duplicate-name errors from the registry', async () => {
    mockedConvertersApi.createConverter.mockRejectedValue(
      new Error("Converter instance 'CaesarConverter' already exists"),
    )
    const user = userEvent.setup()
    renderDialog()
    await selectConverterType('CaesarConverter')
    await user.type(screen.getByRole('textbox', { name: /caesar_offset/i }), '5')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(
      await screen.findByText(/already exists/i),
    ).toBeInTheDocument()
  })

  it('should not move focus onto an error from loading converter types', async () => {
    mockedConvertersApi.listConverterTypes.mockRejectedValue(
      new Error('converter registry unavailable'),
    )
    renderDialog()

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(/converter registry unavailable/i)
    await act(async () => {
      await new Promise<void>((resolve) => { requestAnimationFrame(() => resolve()) })
    })

    expect(alert).not.toHaveFocus()
  })

  it('should keep keyboard focus inside the dialog when creation fails', async () => {
    const onClose = jest.fn()
    mockedConvertersApi.createConverter.mockRejectedValue(
      new Error("Converter instance 'CaesarConverter' already exists"),
    )
    const user = userEvent.setup()
    renderDialog({ onClose })
    await selectConverterType('CaesarConverter')
    await user.type(screen.getByRole('textbox', { name: /caesar_offset/i }), '5')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(/already exists/i)
    await waitFor(() => expect(alert).toHaveFocus())
    expect(alert.closest('[role="dialog"]')).toBe(screen.getByRole('dialog'))

    await user.keyboard('{Escape}')
    expect(onClose).toHaveBeenCalled()
  })

  it('should focus a submission error even when a frame runs before React renders it', async () => {
    // A frame callback can run before React commits the message bar, which is
    // when focusing from one finds no node and silently does nothing.
    jest.spyOn(window, 'requestAnimationFrame').mockImplementation((callback) => {
      callback(performance.now())
      return 0
    })
    mockedConvertersApi.createConverter.mockRejectedValue(
      new Error("Converter instance 'CaesarConverter' already exists"),
    )
    const user = userEvent.setup()
    renderDialog()
    await submitCaesarConverter(user)

    const alert = await screen.findByRole('alert')
    await waitFor(() => expect(alert).toHaveFocus())
  })

  it('should not clear a later opening of the dialog when an earlier creation succeeds', async () => {
    let resolveCreate: ((value: { converter_id: string }) => void) | undefined
    mockedConvertersApi.createConverter.mockImplementation(
      () => new Promise((resolve) => { resolveCreate = resolve }),
    )
    const onCreated = jest.fn()
    const user = userEvent.setup()
    const { rerender } = renderDialog({ job: { kind: 'create', onCreated } })
    await submitCaesarConverter(user)
    await waitFor(() => expect(mockedConvertersApi.createConverter).toHaveBeenCalled())

    // Dismissed while the request was in flight, then opened again and filled in.
    rerender(dialogTree({ open: false, job: { kind: 'create', onCreated } }))
    rerender(dialogTree({ open: true, job: { kind: 'create', onCreated } }))
    await screen.findByRole('combobox', { name: /^converter type$/i })
    await selectConverterType('CaesarConverter')
    // Selecting a type prefills the registry name, so replace it rather than append.
    await user.clear(screen.getByRole('textbox', { name: /registry name/i }))
    await user.type(screen.getByRole('textbox', { name: /registry name/i }), 'my-second-converter')

    await act(async () => {
      resolveCreate?.({ converter_id: 'first-converter' })
    })

    // The list still refreshes, but the opening in front of the user is untouched.
    expect(onCreated).toHaveBeenCalledWith('first-converter', false)
    expect(screen.getByRole('textbox', { name: /registry name/i })).toHaveValue('my-second-converter')
    expect(screen.getByRole('textbox', { name: /caesar_offset/i })).toBeInTheDocument()
    expect(await screen.findByRole('button', { name: 'Save Converter' })).toBeInTheDocument()
  })

  it('should not surface a submission error in a later opening of the dialog', async () => {
    let rejectCreate: ((reason: Error) => void) | undefined
    mockedConvertersApi.createConverter.mockImplementation(
      () => new Promise((_, reject) => { rejectCreate = reject }),
    )
    const onClose = jest.fn()
    const user = userEvent.setup()
    const { rerender } = renderDialog({ onClose })
    await submitCaesarConverter(user)
    await waitFor(() => expect(mockedConvertersApi.createConverter).toHaveBeenCalled())

    // Dismissed while the request was in flight, then opened again.
    await user.keyboard('{Escape}')
    expect(onClose).toHaveBeenCalled()
    rerender(dialogTree({ open: false, onClose }))
    rerender(dialogTree({ open: true, onClose }))
    await screen.findByRole('combobox', { name: /^converter type$/i })

    await act(async () => {
      rejectCreate?.(new Error("Converter instance 'CaesarConverter' already exists"))
    })

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: /registry name/i })).toHaveValue('')
  })

  it('should display and submit the Binary enum default from metadata', async () => {
    const user = userEvent.setup()
    mockConverterParameters([{
      name: 'bits_per_char',
      type_name: 'BitsPerChar',
      required: false,
      choices: ['8', '16', '32'],
      default: '16',
    }], 'BinaryConverter')
    renderDialog()
    await selectConverterType('BinaryConverter')

    expect(screen.getByRole('combobox', { name: 'bits_per_char' })).toHaveValue('16')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'binary_converter',
      persist: true,
      type: 'BinaryConverter',
      params: { bits_per_char: '16' },
    })
  })

  it('should submit random strategy fields as numbers', async () => {
    const user = userEvent.setup()
    mockConverterParameters([wordSelectionParameter])
    renderDialog()
    await selectConverterType('TextConverter')
    await user.selectOptions(screen.getByRole('combobox', { name: 'word_selection_strategy' }), 'random')

    const proportion = screen.getByRole('spinbutton', { name: 'proportion' })
    expect(proportion).toBeRequired()
    expect(proportion).toHaveValue(null)
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(screen.getByText('proportion is required.')).toBeInTheDocument()
    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
    await user.type(proportion, '0.3')
    await user.type(screen.getByRole('spinbutton', { name: 'seed' }), '42')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'text_converter',
      persist: true,
      type: 'TextConverter',
      params: { word_selection_strategy: { type: 'random', parameters: { proportion: 0.3, seed: 42 } } },
    })
  })

  it('should validate required indices and submit a numeric list', async () => {
    const user = userEvent.setup()
    mockConverterParameters([wordSelectionParameter])
    renderDialog()
    await selectConverterType('TextConverter')
    await user.selectOptions(screen.getByRole('combobox', { name: 'word_selection_strategy' }), 'indices')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(screen.getByText('indices is required.')).toBeInTheDocument()
    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()

    await user.type(screen.getByRole('textbox', { name: 'indices' }), '0, 2, 5')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'text_converter',
      persist: true,
      type: 'TextConverter',
      params: { word_selection_strategy: { type: 'indices', parameters: { indices: [0, 2, 5] } } },
    })
  })

  it('should drop previous strategy fields and submit keyword arrays and booleans', async () => {
    const user = userEvent.setup()
    mockConverterParameters([wordSelectionParameter])
    renderDialog()
    await selectConverterType('TextConverter')
    const strategy = screen.getByRole('combobox', { name: 'word_selection_strategy' })
    await user.selectOptions(strategy, 'random')
    await user.type(screen.getByRole('spinbutton', { name: 'seed' }), '42')
    await user.selectOptions(strategy, 'keywords')

    expect(screen.queryByRole('spinbutton', { name: 'seed' })).not.toBeInTheDocument()
    const keywords = screen.getByRole('textbox', { name: 'keywords' })
    expect(keywords).toHaveValue('')
    await user.type(keywords, 'hello, world')
    await user.selectOptions(screen.getByRole('combobox', { name: 'case_sensitive' }), 'false')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'text_converter',
      persist: true,
      type: 'TextConverter',
      params: {
        word_selection_strategy: {
          type: 'keywords',
          parameters: { keywords: ['hello', 'world'], case_sensitive: false },
        },
      },
    })
  })

  it.each([
    ['indices', '0, nope', 'indices must be a number.'],
    ['indices', '0, 1.5', 'indices must be an integer.'],
    ['indices', '0, Infinity', 'indices must be a number.'],
    ['random', '1.5', 'seed must be an integer.'],
    ['random', '9007199254740993', 'seed must be a safe integer.'],
  ])('should reject invalid %s input %s without submitting', async (strategy, value, message) => {
    const user = userEvent.setup()
    mockConverterParameters([wordSelectionParameter])
    renderDialog()
    await selectConverterType('TextConverter')
    await user.selectOptions(screen.getByRole('combobox', { name: 'word_selection_strategy' }), strategy)
    if (strategy === 'random') {
      await user.type(screen.getByRole('spinbutton', { name: 'proportion' }), '0.3')
    }
    const input = strategy === 'indices'
      ? screen.getByRole('textbox', { name: 'indices' })
      : screen.getByRole('spinbutton', { name: 'seed' })
    await user.type(input, value)
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(screen.getByText(message)).toBeInTheDocument()
    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
  })

  it.each([false, true])('should omit the strategy to preserve the converter default (reset: %s)', async (reset) => {
    const user = userEvent.setup()
    mockConverterParameters([wordSelectionParameter])
    renderDialog()
    await selectConverterType('TextConverter')
    const strategy = screen.getByRole('combobox', { name: 'word_selection_strategy' })
    expect(strategy).toHaveValue('')
    if (reset) {
      await user.selectOptions(strategy, 'random')
      await user.selectOptions(strategy, '')
    }
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'text_converter',
      persist: true,
      type: 'TextConverter',
      params: {},
    })
  })

  it.each(['stopwords', 'candidate_words'])('should preserve an explicit empty %s array', async (name) => {
    const user = userEvent.setup()
    mockConverterParameters([wordSelectionParameter])
    renderDialog()
    await selectConverterType('TextConverter')
    await user.selectOptions(screen.getByRole('combobox', { name: 'word_selection_strategy' }), 'content')
    await user.click(screen.getByRole('checkbox', { name: `Use empty list for ${name}` }))
    expect(screen.getByRole('textbox', { name })).toBeDisabled()
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'text_converter',
      persist: true,
      type: 'TextConverter',
      params: {
        word_selection_strategy: {
          type: 'content',
          parameters: { max_words: 2, skip_first: 1, min_word_length: 3, [name]: [] },
        },
      },
    })
  })

  it('should restore omission when the empty-list choice is cleared', async () => {
    const user = userEvent.setup()
    mockConverterParameters([wordSelectionParameter])
    renderDialog()
    await selectConverterType('TextConverter')
    await user.selectOptions(screen.getByRole('combobox', { name: 'word_selection_strategy' }), 'content')
    const emptyList = screen.getByRole('checkbox', { name: 'Use empty list for stopwords' })
    await user.click(emptyList)
    await user.click(emptyList)
    expect(screen.getByRole('textbox', { name: 'stopwords' })).toBeEnabled()
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'text_converter',
      persist: true,
      type: 'TextConverter',
      params: {
        word_selection_strategy: {
          type: 'content', parameters: { max_words: 2, skip_first: 1, min_word_length: 3 },
        },
      },
    })
  })

  it.each([
    'Optional[UnknownStrategy]',
    'UnknownStrategy',
    'UnknownStrategy | OtherStrategy',
    'dict[str, list[int | str | float]]',
    'list[str] | UnknownStrategy',
    'int | float',
  ])('should not expose unsupported %s inputs as editable strings', async (typeName) => {
    const user = userEvent.setup()
    mockConverterParameters([{
      name: 'unresolved',
      type_name: typeName,
      required: false,
      default: 'UnknownStrategy()',
    }])
    renderDialog()
    await selectConverterType('TextConverter')
    expect(screen.getByRole('textbox', { name: 'unresolved' })).toBeDisabled()
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'text_converter',
      persist: true,
      type: 'TextConverter',
      params: {},
    })
  })
})

function axiosError(status: number, data: Record<string, unknown>): Error {
  return Object.assign(new Error('Request failed'), { isAxiosError: true, response: { status, data } })
}

const persuasionType = {
  converter_type: 'PersuasionConverter',
  supported_input_types: ['text'],
  supported_output_types: ['text'],
  parameters: [{
    name: 'converter_target',
    type_name: 'PromptTarget',
    required: true,
    default: null,
    choices: null,
    reference_type: 'target',
    description: 'The target used to rewrite prompts.',
  }],
  is_llm_based: true,
  description: 'Rewrites prompts.',
}

function chatTarget(name: string, origin: RegistryEntryOrigin): TargetInstance {
  return makeTarget({ target_registry_name: name, target_type: 'OpenAIChatTarget', origin })
}

describe('CreateConverterDialog saving', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    window.localStorage.clear()
    mockedConvertersApi.listConverterTypes.mockResolvedValue(converterTypes)
    mockedConvertersApi.listConverters.mockResolvedValue({ items: [] })
    mockedConvertersApi.checkSaveability.mockImplementation(backendSaveability)
    mockedTargetsApi.listTargets.mockResolvedValue({ items: [], pagination: { limit: 200, has_more: false } })
    mockedConvertersApi.createConverter.mockResolvedValue({
      converter_id: 'caesar_converter',
      identifier: { class_name: 'CaesarConverter', class_module: 'pyrit.converter', hash: 'h', pyrit_version: '0.0.0' },
    })
  })

  afterEach(() => {
    jest.useRealTimers()
  })

  it.each([
    ['Base64Converter', 'base64_converter'],
    ['ROT13Converter', 'rot13_converter'],
    ['LLMGenericTextConverter', 'llm_generic_text_converter'],
  ])('should suggest a saved-entry name for %s', async (converterType, expected) => {
    mockConverterParameters([], converterType)
    renderDialog()
    await selectConverterType(converterType)

    expect(screen.getByRole('textbox', { name: /registry name/i })).toHaveValue(expected)
  })

  it('should suggest a name that no listed converter has', async () => {
    mockedConvertersApi.listConverters.mockResolvedValue({
      items: [{ converter_id: 'caesar_converter', identifier: { class_name: 'CaesarConverter', class_module: 'm', hash: 'h', pyrit_version: '0' } }],
    })
    renderDialog()
    await selectConverterType('CaesarConverter')

    expect(screen.getByRole('textbox', { name: /registry name/i })).toHaveValue('caesar_converter_2')
  })

  it('should save a converter by default', async () => {
    const user = userEvent.setup()
    renderDialog()
    await submitCaesarConverter(user)

    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'caesar_converter', type: 'CaesarConverter', params: { caesar_offset: 5 }, persist: true,
    })
    expect(screen.queryByText("This converter can't be saved")).not.toBeInTheDocument()
  })

  it('should ask the backend whether the values can be saved', async () => {
    const user = userEvent.setup()
    renderDialog()
    await selectConverterType('CaesarConverter')
    await user.type(screen.getByRole('textbox', { name: /caesar_offset/i }), '5')

    await waitFor(() => expect(mockedConvertersApi.checkSaveability).toHaveBeenCalledWith(
      { type: 'CaesarConverter', params: { caesar_offset: 5 } }, expect.anything(),
    ))
    expect(await screen.findByRole('button', { name: 'Save Converter' })).toBeInTheDocument()
  })

  it('should keep offering Save when the saveability check fails', async () => {
    const user = userEvent.setup()
    mockedConvertersApi.checkSaveability.mockRejectedValue(new Error('Network Error'))
    renderDialog()
    await selectConverterType('CaesarConverter')
    await user.type(screen.getByRole('textbox', { name: /caesar_offset/i }), '5')
    await waitFor(() => expect(mockedConvertersApi.checkSaveability).toHaveBeenCalled())

    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith(expect.objectContaining({ persist: true }))
  })

  it('should offer a Temporary converter with the reason a type cannot be saved', async () => {
    const user = setupFakeTimerUser()
    mockedConvertersApi.listConverterTypes.mockResolvedValue({
      items: [{ ...converterTypes.items[0], not_saveable_reason: 'It needs an uploaded file, which saved converters can\'t keep yet.' }],
    })
    renderDialog()
    await selectConverterType('CaesarConverter', user)
    jest.mocked(Element.prototype.scrollIntoView).mockClear()
    await user.type(screen.getByRole('textbox', { name: /caesar_offset/i }), '5')
    runPastSaveabilityDebounce()

    expect(mockedConvertersApi.checkSaveability).not.toHaveBeenCalled()
    expect(screen.getByRole('status')).toHaveTextContent(
      "This converter can't be savedIt needs an uploaded file, which saved converters can't keep yet. "
      + 'A Temporary converter is gone after the backend restarts or is reinitialized.',
    )
    // Outside the scrolling form, so the field the user is filling in stays where it was.
    expect(screen.getByRole('status').closest('form')).toBeNull()
    expect(Element.prototype.scrollIntoView).not.toHaveBeenCalled()
    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'caesar_converter', type: 'CaesarConverter', params: { caesar_offset: 5 }, persist: false,
    })
  })

  it('should offer a Temporary converter while it uses a Temporary target, and mark that target', async () => {
    const user = userEvent.setup()
    mockedConvertersApi.listConverterTypes.mockResolvedValue({ items: [persuasionType] })
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: [chatTarget('startup_chat', 'configuration'), chatTarget('launch_chat', 'temporary')],
      pagination: { limit: 200, has_more: false },
    })
    mockedConvertersApi.checkSaveability.mockImplementation(async (request) => ({
      not_saveable_reason: request.params.converter_target === 'launch_chat'
        ? "Uses temporary target 'launch_chat', which won't exist after a restart."
        : null,
    }))
    renderDialog()
    await selectConverterType('PersuasionConverter')
    const targetSelect = screen.getByRole('combobox', { name: /converter_target/i })

    expect(screen.getByRole('option', { name: 'launch_chat (OpenAIChatTarget) · Temporary' })).toBeInTheDocument()
    await user.selectOptions(targetSelect, 'launch_chat')
    expect(await screen.findByRole('button', { name: 'Create as Temporary' })).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent(
      "Uses temporary target 'launch_chat', which won't exist after a restart.",
    )
    await user.selectOptions(targetSelect, 'startup_chat')
    await waitFor(() => expect(screen.queryByRole('status')).not.toBeInTheDocument())
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'persuasion_converter', type: 'PersuasionConverter', params: { converter_target: 'startup_chat' }, persist: true,
    })
  })

  it('should keep the warning in place and decide nothing while edited values are checked again', async () => {
    const user = setupFakeTimerUser()
    mockedConvertersApi.listConverterTypes.mockResolvedValue({
      items: [{
        ...persuasionType,
        parameters: [
          ...persuasionType.parameters,
          { name: 'language', type_name: 'str', required: false, default: null, choices: null, description: 'Output language.' },
        ],
      }],
    })
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: [chatTarget('launch_chat', 'temporary')], pagination: { limit: 200, has_more: false },
    })
    const refusal = "Uses temporary target 'launch_chat', which won't exist after a restart."
    const answers: Array<(response: SaveabilityResponse) => void> = []
    mockedConvertersApi.checkSaveability.mockImplementation(() => new Promise((resolve) => { answers.push(resolve) }))
    const answerLast = async (): Promise<void> => {
      await act(async () => { answers[answers.length - 1]?.({ not_saveable_reason: refusal }) })
    }
    renderDialog()
    await selectConverterType('PersuasionConverter', user)
    await user.selectOptions(screen.getByRole('combobox', { name: /converter_target/i }), 'launch_chat')
    runPastSaveabilityDebounce()
    expect(answers).toHaveLength(1)
    await answerLast()
    expect(screen.getByRole('status')).toHaveTextContent("This converter can't be saved")

    await user.type(screen.getByRole('textbox', { name: /language/i }), 'French')

    // The last answer stays where it was while the new values are checked, but it doesn't decide how they're created.
    expect(screen.getByRole('status')).toHaveTextContent(`Checking whether this converter can be saved...${refusal}`)
    expect(screen.getByRole('button', { name: 'Checking...' })).toHaveAttribute('aria-disabled', 'true')
    runPastSaveabilityDebounce()
    expect(answers).toHaveLength(2)
    await answerLast()
    expect(screen.getByRole('status')).toHaveTextContent(`This converter can't be saved${refusal}`)
    expect(screen.getByRole('button', { name: 'Create as Temporary' })).toBeInTheDocument()
  })

  it('should not create the converter when Enter is pressed while its values are checked', async () => {
    const user = setupFakeTimerUser()
    mockedConvertersApi.listConverterTypes.mockResolvedValue({ items: [persuasionType] })
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: [chatTarget('launch_chat', 'temporary')], pagination: { limit: 200, has_more: false },
    })
    const answers: Array<(response: SaveabilityResponse) => void> = []
    mockedConvertersApi.checkSaveability.mockImplementation(() => new Promise((resolve) => { answers.push(resolve) }))
    renderDialog()
    await selectConverterType('PersuasionConverter', user)
    await user.selectOptions(screen.getByRole('combobox', { name: /converter_target/i }), 'launch_chat')
    runPastSaveabilityDebounce()
    expect(answers).toHaveLength(1)

    // The name is the form's only field, so Enter in it submits the form while the button can't be clicked.
    await user.type(screen.getByRole('textbox', { name: /registry name/i }), '{Enter}')

    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
    await act(async () => { answers[0]?.({ not_saveable_reason: null }) })
    await user.type(screen.getByRole('textbox', { name: /registry name/i }), '{Enter}')
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'persuasion_converter', type: 'PersuasionConverter', params: { converter_target: 'launch_chat' }, persist: true,
    })
  })

  it('should stop checking again when a recheck after a refusal fails', async () => {
    const user = setupFakeTimerUser()
    mockedConvertersApi.listConverterTypes.mockResolvedValue({ items: [persuasionType] })
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: [chatTarget('startup_chat', 'configuration'), chatTarget('launch_chat', 'temporary')],
      pagination: { limit: 200, has_more: false },
    })
    const refusal = "Uses temporary target 'launch_chat', which won't exist after a restart."
    mockedConvertersApi.checkSaveability
      .mockResolvedValueOnce({ not_saveable_reason: refusal })
      .mockRejectedValue(new Error('Network Error'))
    renderDialog()
    await selectConverterType('PersuasionConverter', user)
    const targetSelect = screen.getByRole('combobox', { name: /converter_target/i })
    await user.selectOptions(targetSelect, 'launch_chat')
    runPastSaveabilityDebounce()
    expect(await screen.findByRole('button', { name: 'Create as Temporary' })).toBeInTheDocument()

    await user.selectOptions(targetSelect, 'startup_chat')
    expect(screen.getByRole('status')).toHaveTextContent('Checking whether this converter can be saved...')
    runPastSaveabilityDebounce()

    // A failed recheck leaves the new values undetermined, so neither the old refusal nor a pending check stays.
    expect(mockedConvertersApi.checkSaveability).toHaveBeenCalledTimes(2)
    await waitFor(() => expect(screen.queryByRole('status')).not.toBeInTheDocument())
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'persuasion_converter', type: 'PersuasionConverter', params: { converter_target: 'startup_chat' }, persist: true,
    })
  })

  it("should not show one converter type's refusal while another type is checked", async () => {
    const user = setupFakeTimerUser()
    mockedConvertersApi.listConverterTypes.mockResolvedValue({ items: [persuasionType, converterTypes.items[0]] })
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: [chatTarget('launch_chat', 'temporary')], pagination: { limit: 200, has_more: false },
    })
    const refusal = "Uses temporary target 'launch_chat', which won't exist after a restart."
    mockedConvertersApi.checkSaveability
      .mockResolvedValueOnce({ not_saveable_reason: refusal })
      .mockImplementation(() => new Promise(() => undefined))
    renderDialog()
    await selectConverterType('PersuasionConverter', user)
    await user.selectOptions(screen.getByRole('combobox', { name: /converter_target/i }), 'launch_chat')
    runPastSaveabilityDebounce()
    expect(await screen.findByRole('button', { name: 'Create as Temporary' })).toBeInTheDocument()

    await selectConverterType('CaesarConverter', user)
    await user.type(screen.getByRole('textbox', { name: /caesar_offset/i }), '5')
    runPastSaveabilityDebounce()

    // The Caesar check hasn't answered, and the Persuasion refusal says nothing about it.
    expect(mockedConvertersApi.checkSaveability).toHaveBeenLastCalledWith(
      { type: 'CaesarConverter', params: { caesar_offset: 5 } }, expect.any(AbortSignal),
    )
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Checking...' })).toHaveAttribute('aria-disabled', 'true')
  })

  it('should offer a Temporary converter for the values a save was refused for', async () => {
    const user = userEvent.setup()
    const reason = "Saved entries can't hold credentials ('caesar_offset')."
    mockedConvertersApi.createConverter.mockRejectedValueOnce(axiosError(400, {
      type: '/errors/not-saveable',
      detail: `${reason} It can still be created without saving it.`,
      not_saveable_reason: reason,
    }))
    renderDialog()
    await submitCaesarConverter(user)

    // The cause and the Temporary note, each once.
    expect(await screen.findByRole('status')).toHaveTextContent(
      `${reason} A Temporary converter is gone after the backend restarts or is reinitialized.`,
    )
    expect(screen.queryByText(/It can still be created without saving it/)).not.toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenLastCalledWith({
      name: 'caesar_converter', type: 'CaesarConverter', params: { caesar_offset: 5 }, persist: false,
    })
  })

  it('should try saving again once a refused value changes', async () => {
    const user = userEvent.setup()
    mockedConvertersApi.createConverter.mockRejectedValueOnce(
      axiosError(400, { type: '/errors/not-saveable', detail: 'Refused.' }),
    )
    renderDialog()
    await submitCaesarConverter(user)
    await screen.findByRole('status')

    await user.type(screen.getByRole('textbox', { name: /caesar_offset/i }), '1')

    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    expect(await screen.findByRole('button', { name: 'Save Converter' })).toBeInTheDocument()
  })

  it('should show a taken name on the name field and move focus there', async () => {
    const user = userEvent.setup()
    mockedConvertersApi.createConverter.mockRejectedValueOnce(
      axiosError(409, { detail: "A saved converter named 'caesar_converter' already exists." }),
    )
    renderDialog()
    await submitCaesarConverter(user)

    const nameInput = screen.getByRole('textbox', { name: /registry name/i })
    const message = "A saved converter named 'caesar_converter' already exists."
    expect(await screen.findByText(message)).toBeInTheDocument()
    expect(nameInput).toHaveFocus()
    expect(screen.getAllByText(message)).toHaveLength(1)
  })

  it('should save under a new name after a 409', async () => {
    const user = userEvent.setup()
    mockedConvertersApi.createConverter.mockRejectedValueOnce(
      axiosError(409, { detail: "A saved converter named 'caesar_converter' already exists." }),
    )
    renderDialog()
    await submitCaesarConverter(user)
    expect(await screen.findByText("A saved converter named 'caesar_converter' already exists.")).toBeInTheDocument()

    const nameInput = screen.getByRole('textbox', { name: /registry name/i })
    await user.clear(nameInput)
    await user.type(nameInput, 'caesar_renamed')
    expect(screen.queryByText(/already exists/)).not.toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(mockedConvertersApi.createConverter).toHaveBeenLastCalledWith({
      name: 'caesar_renamed', type: 'CaesarConverter', params: { caesar_offset: 5 }, persist: true,
    })
  })

  it('should keep a typed conflict such as a backend update out of the name field', async () => {
    const user = userEvent.setup()
    const detail = 'The backend was updated. Reload the page to continue.'
    mockedConvertersApi.createConverter.mockRejectedValueOnce(
      axiosError(409, { type: 'urn:pyrit:compatibility:mismatch', detail }),
    )
    renderDialog()
    await submitCaesarConverter(user)

    expect(await screen.findByText(detail)).toBeInTheDocument()
    const nameInput = screen.getByRole('textbox', { name: /registry name/i })
    expect(nameInput).not.toHaveAccessibleDescription(expect.stringContaining(detail))
    expect(nameInput).not.toHaveFocus()
  })

  it('should start over with saving after the dialog is closed and reopened', async () => {
    const user = userEvent.setup()
    mockedConvertersApi.createConverter.mockRejectedValueOnce(
      axiosError(400, { type: '/errors/not-saveable', detail: 'Refused. It can still be created without saving it.' }),
    )
    const { rerender } = renderDialog()
    await submitCaesarConverter(user)
    expect(await screen.findByRole('button', { name: 'Create as Temporary' })).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    rerender(dialogTree({ open: false }))
    rerender(dialogTree())
    await selectConverterType('CaesarConverter')
    await user.type(screen.getByRole('textbox', { name: /caesar_offset/i }), '5')

    expect(await screen.findByRole('button', { name: 'Save Converter' })).toBeInTheDocument()
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it('should not send a name that saved converters cannot use', async () => {
    const user = userEvent.setup()
    renderDialog()
    await selectConverterType('CaesarConverter')
    const nameInput = screen.getByRole('textbox', { name: /registry name/i })
    await user.clear(nameInput)
    await user.type(nameInput, 'Caesar-Custom')
    await user.type(screen.getByRole('textbox', { name: /caesar_offset/i }), '5')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
    expect(
      screen.getByText('Use lowercase letters, digits and underscores, starting with a letter (max 64 characters).'),
    ).toBeInTheDocument()
    expect(nameInput).toHaveFocus()
  })

  it('should hold a name the list already has and move focus to it', async () => {
    const user = userEvent.setup()
    mockedConvertersApi.listConverters.mockResolvedValue({
      items: [{ converter_id: 'taken_caesar', identifier: { class_name: 'CaesarConverter', class_module: 'm', hash: 'h', pyrit_version: '0' } }],
    })
    renderDialog()
    await selectConverterType('CaesarConverter')
    const nameInput = screen.getByRole('textbox', { name: /registry name/i })
    await user.clear(nameInput)
    await user.type(nameInput, 'taken_caesar')
    await user.type(screen.getByRole('textbox', { name: /caesar_offset/i }), '5')
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
    expect(screen.getByText("A converter named 'taken_caesar' already exists.")).toBeInTheDocument()
    expect(nameInput).toHaveFocus()
  })

  it.each(['Path', 'Path | None', 'Path | str | None'])(
    'should leave out a %s file that was removed, so the converter can still be saved',
    async (typeName: string) => {
    const user = userEvent.setup()
    mockConverterParameters([
      { name: 'text_to_add', type_name: 'str', required: true },
      { name: 'font_name', type_name: typeName, required: false, default: null },
    ], 'AddTextImageConverter')
    renderDialog()
    await selectConverterType('AddTextImageConverter')
    await user.type(screen.getByRole('textbox', { name: 'text_to_add *' }), 'hello')
    const font = screen.getByRole('textbox', { name: 'font_name' })
    fireEvent.drop(font, { dataTransfer: { types: ['Files'], files: [new File(['font'], 'font.ttf')] } })
    expect(await screen.findByText('font.ttf')).toBeVisible()
    expect(await screen.findByRole('button', { name: 'Create as Temporary' })).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent(
      "Saved converters can't keep uploaded files yet ('font_name'). "
        + 'A Temporary converter is gone after the backend restarts or is reinitialized.',
    )

    await user.click(screen.getByRole('button', { name: 'Remove file for font_name' }))
    await user.click(await screen.findByRole('button', { name: 'Save Converter' }))

    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'add_text_image_converter', type: 'AddTextImageConverter', params: { text_to_add: 'hello' }, persist: true,
    })
  })

  it('should wait for a selected optional file to be read before creating the converter', async () => {
    const user = userEvent.setup()
    mockConverterParameters([
      { name: 'text_to_add', type_name: 'str', required: true },
      { name: 'font_name', type_name: 'Path | None', required: false, default: null },
    ], 'AddTextImageConverter')
    const read = jest.spyOn(FileReader.prototype, 'readAsDataURL').mockImplementation(() => undefined)
    renderDialog()
    await selectConverterType('AddTextImageConverter')
    await user.type(screen.getByRole('textbox', { name: 'text_to_add *' }), 'hello')
    fireEvent.drop(screen.getByRole('textbox', { name: 'font_name' }), {
      dataTransfer: { types: ['Files'], files: [new File(['font'], 'font.ttf')] },
    })

    // Submitting before the file is read would save the converter without it.
    const primary = screen.getByRole('button', { name: /^(Save Converter|Reading file\.\.\.)$/ })
    await user.click(primary)
    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
    // Enter in a field submits the form without the button.
    const form = screen.getByRole('textbox', { name: 'text_to_add *' }).closest('form')
    if (!form) throw new Error('The dialog form did not render')
    fireEvent.submit(form)
    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
    expect(primary).toHaveTextContent('Reading file...')
    expect(primary).toHaveAttribute('aria-disabled', 'true')
    expect(screen.getByText('Reading font.ttf...')).toBeInTheDocument()

    finishFileRead(read.mock.contexts[0], 'data:font/ttf;base64,Zm9udA==')
    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'add_text_image_converter',
      type: 'AddTextImageConverter',
      params: { text_to_add: 'hello', font_name: 'data:font/ttf;base64,Zm9udA==' },
      persist: false,
    })
  })

  it('should still apply a file whose read finishes after the preferences change', async () => {
    const user = setupFakeTimerUser()
    mockConverterParameters([
      { name: 'text_to_add', type_name: 'str', required: true },
      { name: 'font_name', type_name: 'Path | None', required: false, default: null },
    ], 'AddTextImageConverter')
    const read = jest.spyOn(FileReader.prototype, 'readAsDataURL').mockImplementation(() => undefined)
    renderDialog()
    await selectConverterType('AddTextImageConverter', user)
    await user.type(screen.getByRole('textbox', { name: 'text_to_add *' }), 'hello')
    fireEvent.drop(screen.getByRole('textbox', { name: 'font_name' }), {
      dataTransfer: { types: ['Files'], files: [new File(['font'], 'font.ttf')] },
    })
    expect(screen.getByText('Reading font.ttf...')).toBeInTheDocument()

    // Another tab saves its preferences while the file is still being read.
    writeUserPreferences('local', { ...DEFAULT_USER_PREFERENCES, theme: 'dark' })
    act(() => {
      window.dispatchEvent(new StorageEvent('storage', {
        key: userPreferencesStorageKey('local'), storageArea: window.localStorage,
      }))
    })
    await act(async () => { await Promise.resolve() })
    finishFileRead(read.mock.contexts[0], 'data:font/ttf;base64,Zm9udA==')
    runPastSaveabilityDebounce()

    expect(screen.queryByText('Reading font.ttf...')).not.toBeInTheDocument()
    expect(screen.getByText('font.ttf')).toBeVisible()
    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))
    expect(mockedConvertersApi.createConverter).toHaveBeenCalledWith({
      name: 'add_text_image_converter',
      type: 'AddTextImageConverter',
      params: { text_to_add: 'hello', font_name: 'data:font/ttf;base64,Zm9udA==' },
      persist: false,
    })
  })

  it.each(['Path', 'Path | None'])(
    "should still send a %s file cleared in settings, so the source converter's file isn't kept",
    async (typeName: string) => {
    const user = userEvent.setup()
    mockConverterParameters([
      { name: 'text_to_add', type_name: 'str', required: true },
      { name: 'font_name', type_name: typeName, required: false, default: null },
    ], 'AddTextImageConverter')
    const converter = {
      converter_id: 'with_font',
      identifier: { class_name: 'AddTextImageConverter', class_module: 'pyrit.converter', hash: 'source-hash', pyrit_version: '0' },
      parameters: [
        { name: 'text_to_add', type_name: 'str', required: true, default: 'hello' },
        { name: 'font_name', type_name: typeName, required: false, default: '/fonts/source.ttf' },
      ],
    }
    mockedConvertersApi.buildConverter.mockResolvedValue({ identifier: converter.identifier })
    renderDialog({ job: { kind: 'run', converter, onTemporary: jest.fn() } })
    const font = await screen.findByRole('textbox', { name: 'font_name' })
    expect(font).toHaveValue('/fonts/source.ttf')

    await user.clear(font)
    await user.click(screen.getByRole('button', { name: 'Apply Settings' }))

    await waitFor(() => expect(mockedConvertersApi.buildConverter).toHaveBeenCalledTimes(1))
    expect(mockedConvertersApi.buildConverter).toHaveBeenCalledWith('AddTextImageConverter', {
      source_name: 'with_font', source_hash: 'source-hash', params: { font_name: '' },
    })
  })
})
