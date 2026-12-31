import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { convertersApi } from '@/services/api'

import ConverterRegistry from './ConverterRegistry'
import { advanceAutoRefresh, installAutoRefreshTimers } from '@/test-utils/autoRefresh'

installAutoRefreshTimers()

jest.mock('@/services/api', () => ({
  convertersApi: {
    listConverters: jest.fn(),
    getConverter: jest.fn(),
    deleteConverter: jest.fn(),
  },
}))

// Holds the onCreated of the render that "started" a slow create, the way an
// in-flight request does, so a test can resolve it after that dialog is gone.
let mockPendingCreate: ((converterId: string) => void) | undefined

// The real dialog loads converter type metadata of its own, but it stays a Fluent
// Dialog here so that focus restoration is exercised against real dialog behaviour.
jest.mock('./CreateConverterDialog', () => {
  const fluent = jest.requireActual('@fluentui/react-components')
  return {
    __esModule: true,
    default: ({ open, onClose, job }: {
      open: boolean
      onClose: () => void
      job: { kind: 'create', onCreated: (converterId: string) => void } | { kind: 'saved', name: string, onSaved: () => void }
    }) => (
      <fluent.Dialog
        open={open}
        onOpenChange={(_: unknown, data: { open: boolean }) => { if (!data.open) onClose() }}
      >
        <fluent.DialogSurface>
          <fluent.DialogBody>
            <fluent.DialogTitle>{job.kind === 'saved' ? `Edit converter '${job.name}'` : 'Create converter'}</fluent.DialogTitle>
            <fluent.DialogActions>
              <fluent.Button onClick={onClose}>Cancel</fluent.Button>
              {job.kind === 'saved' ? <fluent.Button onClick={job.onSaved}>Save Changes</fluent.Button> : <>
                <fluent.Button onClick={() => job.onCreated('base64-default')}>Create</fluent.Button>
                <fluent.Button onClick={() => { mockPendingCreate = job.onCreated }}>
                  Create slowly
                </fluent.Button>
              </>}
            </fluent.DialogActions>
          </fluent.DialogBody>
        </fluent.DialogSurface>
      </fluent.Dialog>
    ),
  }
})

const mockedConvertersApi = convertersApi as jest.Mocked<typeof convertersApi>
const converter = {
  converter_id: 'base64-default',
  identifier: {
    class_name: 'Base64Converter',
    class_module: 'pyrit.converter.Base64Converter',
    hash: 'hash',
    pyrit_version: '0.0.0',
    supported_input_types: ['text'],
    supported_output_types: ['text'],
    encoding_func: 'b64encode',
  },
  is_llm_based: false,
}

function renderRegistry() {
  return render(
    <FluentProvider theme={webLightTheme}>
      <ConverterRegistry />
    </FluentProvider>,
  )
}

// The queued restore runs in a frame callback, so a test has to let one pass
// before it can claim focus was left alone.
async function settleFrame() {
  await act(async () => {
    await new Promise<void>((resolve) => { requestAnimationFrame(() => resolve()) })
  })
}

// Run frame callbacks where they are registered, so a restore scheduled on a
// frame lands before React commits the update that requested it. Same lever as
// `should focus a submission error even when a frame runs before React renders
// it` in CreateConverterDialog.test.tsx.
function runFramesImmediately() {
  jest.spyOn(window, 'requestAnimationFrame').mockImplementation((callback) => {
    callback(performance.now())
    return 0
  })
}

// The dialog says what deleting does once it has read the converter, and only then can it delete it.
async function openDeleteDialog(user: ReturnType<typeof userEvent.setup>, name: string) {
  await user.click(screen.getByRole('button', { name: `Delete converter ${name}` }))
  const dialog = await screen.findByRole('dialog', { name: `Delete converter '${name}'?` })
  await within(dialog).findByText(/for everyone/)
  return dialog
}

async function confirmDelete(user: ReturnType<typeof userEvent.setup>, name: string) {
  const dialog = await openDeleteDialog(user, name)
  await user.click(within(dialog).getByRole('button', { name: 'Delete' }))
  return dialog
}

async function startSlowCreate(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole('button', { name: 'New Converter' }))
  const dialog = await screen.findByRole('dialog')
  await user.click(within(dialog).getByRole('button', { name: 'Create slowly' }))
  await user.keyboard('{Escape}')
  await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
  // Let the restore queued by the dismissal land, so what follows can only be
  // the work of the late response.
  await settleFrame()
}

describe('ConverterRegistry', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    mockPendingCreate = undefined
    mockedConvertersApi.listConverters.mockResolvedValue({ items: [converter] })
    mockedConvertersApi.getConverter.mockImplementation(async (converterId) => (
      { ...converter, converter_id: converterId, origin: 'temporary' }
    ))
    mockedConvertersApi.deleteConverter.mockResolvedValue()
  })

  // `clearAllMocks` resets calls but leaves spies installed, and these tests
  // replace `requestAnimationFrame`.
  afterEach(() => {
    jest.restoreAllMocks()
  })

  it('lists registered converter instances and configuration', async () => {
    const user = userEvent.setup()
    renderRegistry()

    expect(screen.getByText('Loading converters...')).toBeInTheDocument()
    expect(await screen.findByText('base64-default')).toBeInTheDocument()
    expect(within(screen.getByRole('table', { name: 'Converter instances' })).getByText('Base64Converter')).toBeInTheDocument()
    expect(screen.queryByRole('region')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Identity for base64-default' }))
    const details = screen.getByRole('region', { name: 'Identity for base64-default' })
    expect(JSON.parse(details.textContent ?? '')).toEqual(converter.identifier)
    expect(screen.queryByRole('button', { name: /set active/i })).not.toBeInTheDocument()
  })

  it('says in each identity where the converter comes from', async () => {
    const user = userEvent.setup()
    mockedConvertersApi.listConverters.mockResolvedValue({
      items: [
        { ...converter, converter_id: 'saved_base64', origin: 'saved' },
        { ...converter, converter_id: 'startup_base64', origin: 'configuration' },
        { ...converter, converter_id: 'launch_base64', origin: 'temporary' },
        { ...converter, converter_id: 'unlabeled_base64' },
      ],
    })
    renderRegistry()

    const table = await screen.findByRole('table', { name: 'Converter instances' })
    // Only a converter that's gone after a restart says so before its row is expanded.
    const origins = within(table).getAllByText(/^(Saved|From configuration|Temporary)$/)
    expect(origins.map((origin) => origin.closest('tr'))).toEqual([within(table).getByText('launch_base64').closest('tr')])
    const identityOf = async (name: string): Promise<string> => {
      await user.click(within(table).getByRole('button', { name: `Identity for ${name}` }))
      return within(table).getByRole('region', { name: `Identity for ${name}` }).textContent ?? ''
    }
    expect(await identityOf('saved_base64')).toMatch(/^saved_converter\n\{/)
    expect(await identityOf('startup_base64')).toMatch(/^from_configuration\n\{/)
    expect(await identityOf('launch_base64')).toMatch(/^temporary_converter\n\{/)
    expect(await identityOf('unlabeled_base64')).toMatch(/^\{/)
  })

  it('changes only saved converters, then loads the list again and returns to the Edit button', async () => {
    const user = userEvent.setup()
    mockedConvertersApi.listConverters.mockResolvedValue({
      items: [
        { ...converter, converter_id: 'saved_base64', origin: 'saved' },
        { ...converter, converter_id: 'startup_base64', origin: 'configuration' },
        { ...converter, converter_id: 'launch_base64', origin: 'temporary' },
        { ...converter, converter_id: 'unlabeled_base64' },
      ],
    })
    renderRegistry()

    const table = await screen.findByRole('table', { name: 'Converter instances' })
    const edit = within(table).getByRole('button', { name: 'Edit converter saved_base64' })
    expect(edit).not.toHaveAttribute('aria-disabled', 'true')
    for (const [name, reason] of [
      ['startup_base64', "An initializer registered it, so it can't be edited here."],
      ['launch_base64', "It's temporary, so it has no saved settings to edit."],
    ]) {
      const blocked = within(table).getByRole('button', { name: `Edit converter ${name}` })
      expect(blocked).toHaveAccessibleDescription(reason)
      blocked.focus()
      expect(blocked).toHaveFocus()
      await user.keyboard('{Enter}')
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    }
    expect(within(table).queryByRole('button', { name: 'Edit converter unlabeled_base64' })).not.toBeInTheDocument()

    await user.click(edit)
    await user.click(within(await screen.findByRole('dialog', { name: "Edit converter 'saved_base64'" }))
      .getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(edit).toHaveFocus())
    expect(mockedConvertersApi.listConverters).toHaveBeenCalledTimes(1)

    await user.click(edit)
    await user.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Save Changes' }))
    await waitFor(() => expect(mockedConvertersApi.listConverters).toHaveBeenCalledTimes(2))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    await waitFor(() => expect(edit).toHaveFocus())
  })

  it('deletes a converter of any origin by the identity it showed and loads the list again', async () => {
    const user = userEvent.setup()
    mockedConvertersApi.listConverters.mockResolvedValue({
      items: [
        { ...converter, converter_id: 'saved_base64', origin: 'saved' },
        { ...converter, converter_id: 'startup_base64', origin: 'configuration' },
        { ...converter, converter_id: 'launch_base64', origin: 'temporary' },
      ],
    })
    mockedConvertersApi.getConverter.mockResolvedValue({ ...converter, converter_id: 'saved_base64', origin: 'saved' })
    renderRegistry()

    const table = await screen.findByRole('table', { name: 'Converter instances' })
    expect(within(table).getAllByRole('button', { name: /^Delete converter / }).map((button) => button.getAttribute('aria-label')))
      .toEqual(['Delete converter saved_base64', 'Delete converter startup_base64', 'Delete converter launch_base64'])
    const dialog = await openDeleteDialog(user, 'saved_base64')
    expect(within(dialog).getByText(/doesn't come back after the backend restarts/)).toBeInTheDocument()
    const calls = mockedConvertersApi.listConverters.mock.calls.length
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(mockedConvertersApi.deleteConverter).toHaveBeenCalledWith('saved_base64', 'hash')
    await waitFor(() => expect(mockedConvertersApi.listConverters.mock.calls.length).toBeGreaterThan(calls))
    await waitFor(() => expect(screen.getByRole('button', { name: 'New Converter' })).toHaveFocus())
  })

  it('filters by name, type, and output without changing the registered instances', async () => {
    const audio = {
      ...converter, converter_id: 'speech',
      identifier: { ...converter.identifier, class_name: 'SpeechConverter', supported_output_types: ['audio_path'] },
    }
    mockedConvertersApi.listConverters.mockResolvedValue({ items: [converter, audio] })
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('speech')
    await user.type(screen.getByRole('textbox', { name: 'Search converters' }), 'speech')
    expect(screen.queryByText('base64-default')).not.toBeInTheDocument()
    expect(screen.getByText('1 of 2 converters')).toBeVisible()
    await user.click(screen.getByRole('button', { name: 'Clear filters' }))
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by type' }), 'Base64Converter')
    expect(screen.queryByText('speech')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Clear filters' }))
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by output' }), 'audio_path')
    expect(screen.queryByText('base64-default')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Delete converter speech' }).textContent).toBe('')
    expect(mockedConvertersApi.deleteConverter).not.toHaveBeenCalled()
    await user.type(screen.getByRole('textbox', { name: 'Search converters' }), 'missing')
    expect(screen.getByText('No converters match these filters.')).toBeVisible()
  })

  it('keeps search, focus, and expanded identity state through an empty automatic snapshot', async () => {
    const user = userEvent.setup()
    mockedConvertersApi.listConverters
      .mockResolvedValueOnce({ items: [converter] })
      .mockResolvedValueOnce({ items: [] })
      .mockResolvedValueOnce({ items: [converter] })
    renderRegistry()
    const search = await screen.findByRole('textbox', { name: 'Search converters' })
    await user.click(screen.getByRole('button', { name: 'Identity for base64-default' }))
    await user.type(search, 'base64')
    search.focus()
    await advanceAutoRefresh()
    await screen.findByText('No Converters Registered')
    expect(screen.getByRole('textbox', { name: 'Search converters' })).toBe(search)
    expect(search).toHaveValue('base64')
    expect(search).toHaveFocus()
    await advanceAutoRefresh()
    expect(await screen.findByRole('region', { name: 'Identity for base64-default' })).toBeVisible()
    expect(search).toHaveValue('base64')
  })

  it('clears a type filter after deleting its last converter and retains search', async () => {
    const caesar = {
      ...converter,
      converter_id: 'caesar',
      identifier: { ...converter.identifier, class_name: 'CaesarConverter' },
    }
    mockedConvertersApi.listConverters
      .mockResolvedValueOnce({ items: [converter, caesar] })
      .mockResolvedValueOnce({ items: [caesar] })
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('caesar')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by type' }), 'Base64Converter')
    await user.type(screen.getByRole('textbox', { name: 'Search converters' }), 'converter')

    await confirmDelete(user, 'base64-default')

    expect(await screen.findByText('caesar')).toBeInTheDocument()
    expect(await screen.findByRole('combobox', { name: 'Filter by type' })).toHaveValue('')
    expect(screen.getByRole('textbox', { name: 'Search converters' })).toHaveValue('converter')
    expect(screen.getByText('1 of 1 converters')).toBeVisible()
  })

  it('clears removed type and unique output filters after deleting their only converter', async () => {
    const audio = {
      ...converter,
      converter_id: 'audio',
      identifier: {
        ...converter.identifier,
        class_name: 'AudioConverter',
        supported_output_types: ['audio_path'],
      },
    }
    const text = {
      ...converter,
      converter_id: 'text',
      identifier: { ...converter.identifier, class_name: 'TextConverter' },
    }
    mockedConvertersApi.listConverters
      .mockResolvedValueOnce({ items: [audio, text] })
      .mockResolvedValueOnce({ items: [text] })
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByRole('button', { name: 'Identity for audio' })
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by type' }), 'AudioConverter')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by output' }), 'audio_path')

    await confirmDelete(user, 'audio')

    expect(await screen.findByRole('button', { name: 'Identity for text' })).toBeInTheDocument()
    expect(await screen.findByRole('combobox', { name: 'Filter by type' })).toHaveValue('')
    expect(screen.getByRole('combobox', { name: 'Filter by output' })).toHaveValue('')
    expect(screen.getByText('1 of 1 converters')).toBeVisible()
  })

  it('retains type and output filters while another matching converter remains', async () => {
    const matching = { ...converter, converter_id: 'base64-second' }
    const other = {
      ...converter,
      converter_id: 'speech',
      identifier: { ...converter.identifier, class_name: 'SpeechConverter', supported_output_types: ['audio_path'] },
    }
    mockedConvertersApi.listConverters
      .mockResolvedValueOnce({ items: [converter, matching, other] })
      .mockResolvedValueOnce({ items: [matching, other] })
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByRole('button', { name: 'Identity for speech' })
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by type' }), 'Base64Converter')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by output' }), 'text')

    await confirmDelete(user, 'base64-default')

    expect(await screen.findByText('base64-second')).toBeInTheDocument()
    expect(await screen.findByRole('combobox', { name: 'Filter by type' })).toHaveValue('Base64Converter')
    expect(screen.getByRole('combobox', { name: 'Filter by output' })).toHaveValue('text')
    expect(screen.getByText('1 of 2 converters')).toBeVisible()
  })

  it('retains valid intersecting filters that currently match no converters', async () => {
    const imageConverter = {
      ...converter,
      identifier: { ...converter.identifier, supported_output_types: ['image_path'] },
    }
    const textConverter = {
      ...converter,
      converter_id: 'text',
      identifier: { ...converter.identifier, class_name: 'TextConverter' },
    }
    mockedConvertersApi.listConverters.mockResolvedValue({ items: [imageConverter, textConverter] })
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByRole('button', { name: 'Identity for text' })
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by type' }), 'Base64Converter')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by output' }), 'text')
    expect(screen.getByText('No converters match these filters.')).toBeVisible()

    await advanceAutoRefresh()

    expect(await screen.findByText('No converters match these filters.')).toBeVisible()
    expect(screen.getByRole('combobox', { name: 'Filter by type' })).toHaveValue('Base64Converter')
    expect(screen.getByRole('combobox', { name: 'Filter by output' })).toHaveValue('text')
  })

  it('retains filters across failed and empty automatic snapshots', async () => {
    const audio = {
      ...converter,
      converter_id: 'audio',
      identifier: {
        ...converter.identifier,
        class_name: 'AudioConverter',
        supported_output_types: ['audio_path'],
      },
    }
    const text = {
      ...converter,
      converter_id: 'text',
      identifier: { ...converter.identifier, class_name: 'TextConverter' },
    }
    mockedConvertersApi.listConverters
      .mockResolvedValueOnce({ items: [audio, text] })
      .mockRejectedValueOnce(new Error('registry unavailable'))
      .mockResolvedValueOnce({ items: [audio, text] })
      .mockResolvedValueOnce({ items: [] })
      .mockResolvedValueOnce({ items: [audio, text] })
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByRole('button', { name: 'Identity for audio' })
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by type' }), 'AudioConverter')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by output' }), 'audio_path')

    await advanceAutoRefresh()
    expect(await screen.findByText(/registry unavailable/i)).toBeInTheDocument()
    await advanceAutoRefresh()
    expect(await screen.findByRole('button', { name: 'Identity for audio' })).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Filter by type' })).toHaveValue('AudioConverter')
    expect(screen.getByRole('combobox', { name: 'Filter by output' })).toHaveValue('audio_path')

    await advanceAutoRefresh()
    expect(await screen.findByText('No Converters Registered')).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Filter by type' })).toHaveValue('AudioConverter')
    expect(screen.getByRole('combobox', { name: 'Filter by output' })).toHaveValue('audio_path')
    await advanceAutoRefresh()

    expect(await screen.findByRole('button', { name: 'Identity for audio' })).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Filter by type' })).toHaveValue('AudioConverter')
    expect(screen.getByRole('combobox', { name: 'Filter by output' })).toHaveValue('audio_path')
    expect(screen.getByText('1 of 2 converters')).toBeVisible()
  })

  it('shows an empty state', async () => {
    mockedConvertersApi.listConverters.mockResolvedValue({ items: [] })
    renderRegistry()

    expect(await screen.findByText('No Converters Registered')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Create First Converter' })).toBeInTheDocument()
  })

  it('shows the error text and recovers on the next automatic check', async () => {
    mockedConvertersApi.listConverters
      .mockRejectedValueOnce(new Error('registry unavailable'))
      .mockResolvedValueOnce({ items: [converter] })
    renderRegistry()

    expect(await screen.findByText(/registry unavailable/i)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Refresh|Retry/ })).not.toBeInTheDocument()
    await advanceAutoRefresh()

    expect(await screen.findByText('base64-default')).toBeInTheDocument()
    expect(mockedConvertersApi.listConverters).toHaveBeenCalledTimes(2)
  })

  it('opens the shared create dialog', async () => {
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('base64-default')

    await user.click(screen.getByRole('button', { name: 'New Converter' }))

    expect(screen.getByRole('dialog')).toHaveTextContent('Create converter')
  })

  it('confirms deletion and refreshes the registry', async () => {
    mockedConvertersApi.listConverters
      .mockResolvedValueOnce({ items: [converter] })
      .mockResolvedValueOnce({ items: [] })
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('base64-default')

    await confirmDelete(user, 'base64-default')

    expect(mockedConvertersApi.deleteConverter).toHaveBeenCalledWith('base64-default', 'hash')
    expect(await screen.findByText('No Converters Registered')).toBeInTheDocument()
  })

  it('shows an HTTP 404 deletion error inside the open dialog and allows retry', async () => {
    mockedConvertersApi.deleteConverter
      .mockRejectedValueOnce({
        isAxiosError: true,
        response: { status: 404, data: { detail: 'Converter was already deleted' } },
      })
      .mockResolvedValueOnce()
    mockedConvertersApi.listConverters
      .mockResolvedValueOnce({ items: [converter] })
      .mockResolvedValueOnce({ items: [] })
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('base64-default')

    const dialog = await confirmDelete(user, 'base64-default')

    const alert = await within(dialog).findByRole('alert')
    expect(alert).toHaveTextContent('Converter was already deleted')
    expect(within(dialog).getByRole('button', { name: 'Cancel' })).toBeEnabled()
    expect(within(dialog).getByRole('button', { name: 'Delete' })).toBeEnabled()
    expect(screen.getAllByText('Converter was already deleted')).toHaveLength(1)

    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(mockedConvertersApi.deleteConverter).toHaveBeenCalledTimes(2)
    expect(await screen.findByText('No Converters Registered')).toBeInTheDocument()
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it('clears a deletion error when the dialog is cancelled and reopened', async () => {
    mockedConvertersApi.deleteConverter.mockRejectedValueOnce(new Error('Converter not found'))
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('base64-default')

    const trigger = screen.getByRole('button', { name: 'Delete converter base64-default' })
    let dialog = await confirmDelete(user, 'base64-default')
    await within(dialog).findByRole('alert')
    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    await waitFor(() => expect(trigger).toHaveFocus())

    await user.click(trigger)
    dialog = await screen.findByRole('dialog')
    expect(within(dialog).queryByRole('alert')).not.toBeInTheDocument()
  })

  it('should restore focus to New Converter after the add dialog is dismissed', async () => {
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('base64-default')
    const trigger = screen.getByRole('button', { name: 'New Converter' })

    await user.click(trigger)
    const dialog = await screen.findByRole('dialog')
    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))

    await waitFor(() => expect(trigger).toHaveFocus())
  })

  it('should restore focus to New Converter when the add dialog is dismissed with Escape', async () => {
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('base64-default')
    const trigger = screen.getByRole('button', { name: 'New Converter' })

    await user.click(trigger)
    await screen.findByRole('dialog')
    await user.keyboard('{Escape}')

    await waitFor(() => expect(trigger).toHaveFocus())
  })

  it('should restore focus to Create First Converter after the add dialog is dismissed', async () => {
    mockedConvertersApi.listConverters.mockResolvedValue({ items: [] })
    const user = userEvent.setup()
    renderRegistry()
    const trigger = await screen.findByRole('button', { name: 'Create First Converter' })

    await user.click(trigger)
    const dialog = await screen.findByRole('dialog')
    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))

    await waitFor(() => expect(trigger).toHaveFocus())
  })

  it("should restore focus to the converter's Delete button after cancelling deletion", async () => {
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('base64-default')
    const trigger = screen.getByRole('button', { name: 'Delete converter base64-default' })

    await user.click(trigger)
    const dialog = await screen.findByRole('dialog')
    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))

    await waitFor(() => expect(trigger).toHaveFocus())
  })

  it("should restore focus to the converter's Delete button when deletion is dismissed with Escape", async () => {
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('base64-default')
    const trigger = screen.getByRole('button', { name: 'Delete converter base64-default' })

    await user.click(trigger)
    await screen.findByRole('dialog')
    await user.keyboard('{Escape}')

    await waitFor(() => expect(trigger).toHaveFocus())
  })

  it('should move focus to New Converter after a successful deletion', async () => {
    mockedConvertersApi.listConverters
      .mockResolvedValueOnce({ items: [converter] })
      .mockResolvedValueOnce({ items: [] })
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('base64-default')
    const newConverter = screen.getByRole('button', { name: 'New Converter' })

    await confirmDelete(user, 'base64-default')

    expect(await screen.findByText('No Converters Registered')).toBeInTheDocument()
    await waitFor(() => expect(newConverter).toHaveFocus())
  })

  it('should move focus to New Converter after the first converter is created', async () => {
    mockedConvertersApi.listConverters
      .mockResolvedValueOnce({ items: [] })
      .mockResolvedValueOnce({ items: [converter] })
    const user = userEvent.setup()
    renderRegistry()
    const newConverter = screen.getByRole('button', { name: 'New Converter' })

    await user.click(await screen.findByRole('button', { name: 'Create First Converter' }))
    const dialog = await screen.findByRole('dialog')
    await user.click(within(dialog).getByRole('button', { name: 'Create' }))

    expect(await screen.findByText('base64-default')).toBeInTheDocument()
    await waitFor(() => expect(newConverter).toHaveFocus())
  })

  it('should move focus to New Converter when a frame runs before the registry refresh commits', async () => {
    // The restore used to run on a frame, which React does not wait for: the
    // callback could land while the empty-state button was still connected,
    // take focus, and lose it to <body> when the refresh unmounted that button.
    mockedConvertersApi.listConverters
      .mockResolvedValueOnce({ items: [] })
      .mockResolvedValueOnce({ items: [converter] })
    const user = userEvent.setup()
    renderRegistry()
    // Captured before the dialog opens: Tabster hides the rest of the page from
    // the accessibility tree while a modal is up, deferred, so re-querying here
    // is flaky.
    const newConverter = screen.getByRole('button', { name: 'New Converter' })
    const firstConverter = await screen.findByRole('button', { name: 'Create First Converter' })

    await user.click(firstConverter)
    const dialog = await screen.findByRole('dialog')
    runFramesImmediately()
    await user.click(within(dialog).getByRole('button', { name: 'Create' }))

    expect(await screen.findByText('base64-default')).toBeInTheDocument()
    // The trigger really was removed, so this is the doomed-node case rather
    // than a test that would pass for the wrong reason.
    expect(firstConverter.isConnected).toBe(false)
    expect(document.activeElement).not.toBe(document.body)
    await waitFor(() => expect(newConverter).toHaveFocus())
  })

  it('should move focus to New Converter when a frame runs before a deletion refresh commits', async () => {
    // Same shape on the deletion path: the row that opened the dialog is about
    // to be unmounted by the refresh.
    mockedConvertersApi.listConverters
      .mockResolvedValueOnce({ items: [converter] })
      .mockResolvedValueOnce({ items: [] })
    const user = userEvent.setup()
    renderRegistry()
    const newConverter = screen.getByRole('button', { name: 'New Converter' })
    await screen.findByText('base64-default')
    const remove = screen.getByRole('button', { name: 'Delete converter base64-default' })

    const dialog = await openDeleteDialog(user, 'base64-default')
    runFramesImmediately()
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(await screen.findByText('No Converters Registered')).toBeInTheDocument()
    expect(remove.isConnected).toBe(false)
    expect(document.activeElement).not.toBe(document.body)
    await waitFor(() => expect(newConverter).toHaveFocus())
  })

  it('should leave focus alone when a dialog opens while the deletion refresh is in flight', async () => {
    let releaseRefresh: (() => void) | undefined
    mockedConvertersApi.listConverters
      .mockResolvedValueOnce({ items: [converter] })
      .mockImplementationOnce(() => new Promise((resolve) => {
        releaseRefresh = () => resolve({ items: [] })
      }))
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('base64-default')

    await confirmDelete(user, 'base64-default')
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())

    // A restore is queued while the refresh runs; opening another dialog inside
    // that window must not hand focus back to the control behind it.
    await user.click(screen.getByRole('button', { name: 'New Converter' }))
    const addDialog = await screen.findByRole('dialog')
    await act(async () => { releaseRefresh?.() })
    await act(async () => {
      await new Promise<void>((resolve) => { requestAnimationFrame(() => resolve()) })
    })

    expect(addDialog).toContainElement(document.activeElement as HTMLElement)
  })

  it('should leave the deletion dialog in place when a dismissed creation succeeds', async () => {
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('base64-default')
    await startSlowCreate(user)

    const removeDialog = await openDeleteDialog(user, 'base64-default')
    await act(async () => { mockPendingCreate?.('caesar-custom') })
    await settleFrame()

    // The response still refreshes the list, but the dialog the user is looking
    // at keeps its state and its focus.
    expect(mockedConvertersApi.listConverters).toHaveBeenCalledTimes(2)
    expect(removeDialog).toBeInTheDocument()
    expect(removeDialog).toContainElement(document.activeElement as HTMLElement)
  })

  it('should not move focus when a creation succeeds after its dialog was dismissed', async () => {
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('base64-default')
    const newConverter = screen.getByRole('button', { name: 'New Converter' })
    await startSlowCreate(user)

    // Dismissal already restored focus to the trigger; move it away so a second
    // restore would be visible.
    await waitFor(() => expect(newConverter).toHaveFocus())
    await user.tab({ shift: true })
    expect(newConverter).not.toHaveFocus()

    await act(async () => { mockPendingCreate?.('caesar-custom') })
    await settleFrame()

    expect(mockedConvertersApi.listConverters).toHaveBeenCalledTimes(2)
    expect(newConverter).not.toHaveFocus()
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it('should keep a reopened add dialog open when the earlier creation succeeds', async () => {
    const user = userEvent.setup()
    renderRegistry()
    await screen.findByText('base64-default')
    await startSlowCreate(user)

    await user.click(screen.getByRole('button', { name: 'New Converter' }))
    const reopened = await screen.findByRole('dialog')
    await act(async () => { mockPendingCreate?.('caesar-custom') })
    await settleFrame()

    expect(mockedConvertersApi.listConverters).toHaveBeenCalledTimes(2)
    expect(reopened).toBeInTheDocument()
    expect(reopened).toContainElement(document.activeElement as HTMLElement)
  })
})
