import { act, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { convertersApi, savedRecipesApi, targetsApi } from '@/services/api'
import { makeTarget } from '@/test-utils/targetFixtures'
import type { ComponentRecipe, Parameter } from '@/types'

import CreateConverterDialog from './CreateConverterDialog'

jest.mock('@/services/api', () => ({
  convertersApi: {
    listConverterTypes: jest.fn(), listConverters: jest.fn(), createConverter: jest.fn(), checkSaveability: jest.fn(),
  },
  savedRecipesApi: { read: jest.fn(), replace: jest.fn() },
  targetsApi: { listTargets: jest.fn() },
}))

const mockedConvertersApi = jest.mocked(convertersApi)
const mockedRecipesApi = jest.mocked(savedRecipesApi)

function parameter(name: string, typeName: string, extra: Partial<Parameter> = {}): Parameter {
  return { name, type_name: typeName, required: false, default: null, ...extra }
}

const PARAMETERS: Parameter[] = [
  parameter('offset', 'int', { required: true }),
  parameter('suffix', 'str', { default: '!' }),
  parameter('words', 'list[str]', { is_list: true }),
  parameter('converter_target', 'PromptTarget', { required: true, reference_type: 'target' }),
  parameter('region', 'str | None', { copy_locked: true }),
  parameter('speech_key', 'str | None', { sensitive: true }),
  parameter('font', 'Path | None'),
  parameter('file_label', 'str | None', { description: 'The file name to show.' }),
  parameter('opaque', 'dict[str, Callable]', { default: null }),
]

function recipe(params: Record<string, unknown>, extra: Partial<ComponentRecipe> = {}): ComponentRecipe {
  return { schema_version: 1, class_module: 'pyrit.converter', class_name: 'TextConverter', params, ...extra }
}

const SAVED = recipe({ offset: 5, suffix: ' ?', words: ['a, b', 'c'], converter_target: 'chat', opaque: { keep: null } })

function mockConverterType(name: string, parameters: Parameter[]): void {
  mockedConvertersApi.listConverterTypes.mockResolvedValue({ items: [{
    converter_type: name, supported_input_types: ['text'], supported_output_types: ['text'], is_llm_based: false, parameters,
  }] })
}

function mockRecipe(...files: Array<[ComponentRecipe, string]>): void {
  for (const [saved, version] of files) {
    mockedRecipesApi.read.mockResolvedValueOnce({ version, problem: null, recipe: saved })
  }
}

function sentRecipe(): unknown {
  expect(mockedRecipesApi.replace).toHaveBeenCalledTimes(1)
  return mockedRecipesApi.replace.mock.calls[0]?.[3]
}

function axiosError(status: number, data: Record<string, unknown>): Error {
  return Object.assign(new Error('Request failed'), { isAxiosError: true, response: { status, data } })
}

const onSaved = jest.fn()
const onClose = jest.fn()

function renderEdit(): void {
  render(
    <FluentProvider theme={webLightTheme}>
      <UserPreferencesProvider accountKey="local">
        <CreateConverterDialog open onClose={onClose} job={{ kind: 'saved', name: 'saved_text', onSaved }} />
      </UserPreferencesProvider>
    </FluentProvider>,
  )
}

const saveButton = (): HTMLElement => screen.getByRole('button', { name: 'Save Changes' })
const textbox = (name: RegExp): Promise<HTMLElement> => screen.findByRole('textbox', { name })

describe('CreateConverterDialog changing a saved converter', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    mockedRecipesApi.read.mockReset()
    mockedRecipesApi.replace.mockReset()
    mockConverterType('TextConverter', PARAMETERS)
    mockedConvertersApi.listConverters.mockResolvedValue({ items: [] })
    jest.mocked(targetsApi.listTargets).mockResolvedValue({
      items: [makeTarget({ target_registry_name: 'chat' }), makeTarget({ target_registry_name: 'other_chat' })],
      pagination: { limit: 200, has_more: false },
    })
    mockedRecipesApi.replace.mockResolvedValue(undefined)
  })

  it('fills the form from the saved file and sends back only what the user changed', async () => {
    const user = userEvent.setup()
    mockRecipe([SAVED, 'v1'])
    renderEdit()

    expect(await screen.findByRole('dialog', { name: "Edit converter 'saved_text'" })).toBeVisible()
    const offset = await textbox(/^offset/)
    expect(offset).toHaveValue('5')
    expect(await textbox(/^suffix/)).toHaveValue(' ?')
    // The field's text would split the first entry in two.
    const words = await textbox(/^words/)
    expect(words).toHaveValue('["a, b","c"]')
    expect(words).toHaveAttribute('readonly')
    expect(screen.getByRole('combobox', { name: /converter_target/ })).toHaveValue('chat')
    // The type can't change, so it's shown once, without the field that picks one.
    expect(screen.getByText('TextConverter')).toBeVisible()
    expect(screen.queryByRole('combobox', { name: 'Converter type' })).not.toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: /registry name/i })).not.toBeInTheDocument()
    // Nothing to save yet.
    expect(saveButton()).toHaveAttribute('aria-disabled', 'true')
    await user.type(offset, '{Enter}')
    expect(mockedRecipesApi.replace).not.toHaveBeenCalled()

    await user.clear(offset)
    await user.type(offset, '7')
    await user.selectOptions(screen.getByRole('combobox', { name: /converter_target/ }), 'other_chat')
    await user.click(saveButton())

    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(mockedRecipesApi.replace).toHaveBeenCalledWith('converters', 'saved_text', 'v1', {
      ...SAVED, params: { ...SAVED.params, offset: 7, converter_target: 'other_chat' },
    }, undefined)
    // The save is the check, and a saved converter isn't offered as Temporary.
    expect(mockedConvertersApi.checkSaveability).not.toHaveBeenCalled()
    expect(mockedConvertersApi.createConverter).not.toHaveBeenCalled()
  })

  it('saves cleared text empty, and needs a required setting', async () => {
    const user = userEvent.setup()
    mockRecipe([SAVED, 'v1'])
    renderEdit()

    await user.clear(await textbox(/^suffix/))
    await user.clear(await textbox(/^offset/))
    await user.click(saveButton())
    expect(await screen.findByText('Required')).toBeVisible()
    expect(screen.getByText('offset is required.')).toBeVisible()
    await user.type(await textbox(/^offset/), 'six')
    await user.click(saveButton())
    expect(await screen.findByText('offset must be a number.')).toBeVisible()
    await user.clear(await textbox(/^offset/))
    await user.type(await textbox(/^offset/), '6')
    const target = screen.getByRole('combobox', { name: /converter_target/ })
    await user.selectOptions(target, '')
    await user.click(saveButton())
    expect(await screen.findByText('converter_target is required.')).toBeVisible()
    expect(mockedRecipesApi.replace).not.toHaveBeenCalled()

    await user.selectOptions(target, 'chat')
    await user.click(saveButton())
    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(sentRecipe()).toEqual({ ...SAVED, params: { ...SAVED.params, offset: 6, suffix: '' } })
  })

  it("fills in a default the file leaves out, and puts what isn't text back to it when it's cleared", async () => {
    const user = userEvent.setup()
    mockConverterType('UrlConverter', [
      parameter('safe', 'str', { default: '/' }), parameter('note', 'str | None'), parameter('retries', 'int', { default: '3' }),
    ])
    const saved = recipe({ note: 'x', retries: 5 }, { class_name: 'UrlConverter' })
    mockRecipe([saved, 'v1'])
    renderEdit()

    const safe = await textbox(/^safe/)
    expect(safe).toHaveValue('/')
    await user.clear(await textbox(/^note/))
    const retries = await textbox(/^retries/)
    await user.clear(retries)
    expect(retries).toHaveAttribute('placeholder', '3')
    await user.click(saveButton())
    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(sentRecipe()).toEqual({ ...saved, params: {} })

    mockedRecipesApi.replace.mockClear()
    await user.clear(safe)
    await user.click(saveButton())
    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(2) })
    expect(sentRecipe()).toEqual({ ...saved, params: { safe: '' } })
  })

  it("doesn't show the default where the saved text is empty", async () => {
    mockRecipe([recipe({ ...SAVED.params, suffix: '' }), 'v1'])
    renderEdit()

    const suffix = await textbox(/^suffix/)
    expect(suffix).toHaveValue('')
    expect(suffix).not.toHaveAttribute('placeholder')
    expect(saveButton()).toHaveAttribute('aria-disabled', 'true')
  })

  it('shows saved text with a line break on several lines, and keeps it when the text changes', async () => {
    const user = userEvent.setup()
    mockConverterType('PromptTemplateConverter', [
      parameter('template', 'str', { required: true }), parameter('strip_characters', 'str', { default: '' }),
    ])
    const saved = recipe({ template: 'Line one\nLine two: {{ prompt }}' }, { class_name: 'PromptTemplateConverter' })
    mockRecipe([saved, 'v1'])
    renderEdit()

    const template = await textbox(/^template/)
    expect(template).toHaveValue('Line one\nLine two: {{ prompt }}')
    await user.type(template, '!')
    await user.click(saveButton())

    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(sentRecipe()).toEqual({ ...saved, params: { template: 'Line one\nLine two: {{ prompt }}!' } })
  })

  it("shows a choice the saved converter doesn't have as not set, and can take one away", async () => {
    const user = userEvent.setup()
    mockConverterType('ImageResizingConverter', [parameter('output_format', 'str | None', { choices: ['JPEG', 'PNG'] })])
    const saved = recipe({}, { class_name: 'ImageResizingConverter' })
    mockRecipe([saved, 'v1'])
    renderEdit()

    const format = await screen.findByRole('combobox', { name: 'output_format' })
    expect(format).toHaveDisplayValue('Not set')
    await user.selectOptions(format, 'JPEG')
    await user.click(saveButton())
    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(sentRecipe()).toEqual({ ...saved, params: { output_format: 'JPEG' } })

    await user.selectOptions(format, 'Not set')
    expect(saveButton()).toHaveAttribute('aria-disabled', 'true')
  })

  it('keeps an empty replacement, which means deleting the match', async () => {
    const user = userEvent.setup()
    mockConverterType('SearchReplaceConverter', [
      parameter('pattern', 'str', { required: true }), parameter('replace', 'str', { required: true }),
    ])
    const saved = recipe({ pattern: 'a', replace: 'b' }, { class_name: 'SearchReplaceConverter' })
    mockRecipe([saved, 'v1'])
    renderEdit()

    await user.clear(await textbox(/^replace/))
    await user.click(saveButton())

    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(sentRecipe()).toEqual({ ...saved, params: { pattern: 'a', replace: '' } })
  })

  it("keeps a saved value the form can't send while other settings change", async () => {
    const user = userEvent.setup()
    mockConverterType('TextConverter', [...PARAMETERS, parameter('seed', 'int')])
    // Too large for a browser to send exactly.
    const seed = 2 ** 60
    mockRecipe([recipe({ ...SAVED.params, seed }), 'v1'])
    renderEdit()

    await user.clear(await textbox(/^suffix/))
    await user.click(saveButton())

    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(sentRecipe()).toEqual(recipe({ ...SAVED.params, suffix: '', seed }))
  })

  it('changes one part of a structured setting and leaves the rest as saved', async () => {
    const user = userEvent.setup()
    mockConverterType('JoinConverter', [parameter('selection', 'WordSelection', { variants: { keywords: [
      parameter('keywords', 'list[str]', { is_list: true }), parameter('case_sensitive', 'bool'), parameter('limit', 'int'),
    ] } })])
    // The form can't send this limit, which only matters once the user changes it.
    const selection = (caseSensitive: boolean) => recipe({
      selection: { type: 'keywords', parameters: { keywords: ['north, south'], case_sensitive: caseSensitive, limit: 2 ** 60 } },
    }, { class_name: 'JoinConverter' })
    mockRecipe([selection(true), 'v1'])
    renderEdit()

    await user.selectOptions(await screen.findByLabelText(/^case_sensitive/), 'false')
    expect(screen.getByLabelText(/^keywords/)).toHaveAttribute('readonly')
    const limit = screen.getByLabelText(/^limit/)
    await user.type(limit, '0')
    await user.click(saveButton())
    expect(await screen.findByRole('alert')).toHaveTextContent('limit must be a safe integer.')
    await user.type(limit, '{Backspace}')
    await user.click(saveButton())

    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(sentRecipe()).toEqual(selection(false))
  })

  it("leaves out a key, and says which settings can't be changed here", async () => {
    mockRecipe([SAVED, 'v1'])
    renderEdit()

    // Text that only mentions a file is still typed; an upload isn't possible.
    expect(await textbox(/^file_label/)).toBeEnabled()
    expect(await textbox(/^font/)).toBeDisabled()
    // Only a copy made for one run keeps its source's connection settings.
    expect(await textbox(/^region/)).toBeEnabled()
    expect(screen.getByText("Saved converters can't keep uploaded files, so this can't be changed here.")).toBeVisible()
    expect(screen.getByRole('textbox', { name: /^opaque/ }))
      .toHaveAccessibleDescription("This setting can't be changed here, so it stays as saved.")
    expect(screen.queryByLabelText(/^speech_key/)).not.toBeInTheDocument()
  })

  it('shows a refusal with the form as it was', async () => {
    const user = userEvent.setup()
    mockRecipe([SAVED, 'v1'])
    mockedRecipesApi.replace.mockRejectedValue(axiosError(400, {
      type: '/errors/not-saveable',
      detail: "Uses temporary target 'other_chat', which won't exist after a restart. It can still be created without saving it.",
      not_saveable_reason: "Uses temporary target 'other_chat', which won't exist after a restart.",
    }))
    renderEdit()

    await textbox(/^offset/)
    await user.selectOptions(screen.getByRole('combobox', { name: /converter_target/ }), 'other_chat')
    await user.click(saveButton())

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(/^Uses temporary target 'other_chat', which won't exist after a restart\.$/)
    await waitFor(() => { expect(alert).toHaveFocus() })
    expect(screen.getByRole('combobox', { name: /converter_target/ })).toHaveValue('other_chat')
    expect(screen.queryByRole('button', { name: /temporary|look again/i })).not.toBeInTheDocument()
    expect(onSaved).not.toHaveBeenCalled()
  })

  it('puts the changes on top of newer settings when someone else saved first', async () => {
    const user = userEvent.setup()
    const newer = recipe({ ...SAVED.params, offset: 9, suffix: '...' })
    mockRecipe([SAVED, 'v1'], [newer, 'v2'])
    mockedRecipesApi.replace.mockRejectedValueOnce(axiosError(409, {
      type: '/errors/entry-changed', detail: "Saved converter 'saved_text' changed since it was read.",
    }))
    renderEdit()

    const offset = await textbox(/^offset/)
    await user.clear(offset)
    await user.type(offset, '7')
    await user.click(saveButton())
    expect(await screen.findByRole('alert')).toHaveTextContent("Saved converter 'saved_text' changed since it was read.")
    expect(saveButton()).toHaveAttribute('aria-disabled', 'true')
    // Looking again only reads the file, so nothing else failing can lose the changes.
    mockedConvertersApi.listConverterTypes.mockRejectedValue(new Error('registry unavailable'))
    await user.click(screen.getByRole('button', { name: 'Look again' }))

    expect(await screen.findByText('These are the latest settings, with your changes on top. '
      + 'Someone else also changed offset; saving replaces their value.')).toBeVisible()
    // Look again is gone, so the keyboard moved to Cancel.
    expect(screen.getByRole('button', { name: 'Cancel' })).toHaveFocus()
    expect(await textbox(/^offset/)).toHaveValue('7')
    expect(await textbox(/^suffix/)).toHaveValue('...')
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Look again' })).not.toBeInTheDocument()
    await user.click(saveButton())
    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(mockedRecipesApi.replace).toHaveBeenLastCalledWith('converters', 'saved_text', 'v2', {
      ...newer, params: { ...newer.params, offset: 7 },
    }, undefined)
  })

  it('says that nothing is left to save when the newer settings already have the changes', async () => {
    const user = userEvent.setup()
    // The first save was written, but its answer was lost.
    mockRecipe([SAVED, 'v1'], [recipe({ ...SAVED.params, offset: 7 }), 'v2'])
    mockedRecipesApi.replace.mockRejectedValueOnce(axiosError(409, { type: '/errors/entry-changed', detail: 'Changed.' }))
    renderEdit()

    const offset = await textbox(/^offset/)
    await user.clear(offset)
    await user.type(offset, '7')
    await user.click(saveButton())
    await user.click(await screen.findByRole('button', { name: 'Look again' }))

    expect(await screen.findByText('The saved settings already have your changes.')).toBeVisible()
    expect(saveButton()).toHaveAttribute('aria-disabled', 'true')
  })

  it('shows a target registered since it was opened after looking again', async () => {
    const user = userEvent.setup()
    mockRecipe([SAVED, 'v1'], [recipe({ ...SAVED.params, converter_target: 'new_chat' }), 'v2'])
    mockedRecipesApi.replace.mockRejectedValueOnce(axiosError(409, { type: '/errors/entry-changed', detail: 'Changed.' }))
    renderEdit()

    await user.type(await textbox(/^offset/), '1')
    await user.click(saveButton())
    // Without the newest targets the form can't show the newer file, so it isn't filled from it.
    jest.mocked(targetsApi.listTargets).mockRejectedValueOnce(new Error('Targets unavailable'))
    await user.click(await screen.findByRole('button', { name: 'Look again' }))
    expect(await screen.findByText('Targets unavailable')).toBeVisible()
    expect(await textbox(/^offset/)).toHaveValue('51')
    jest.mocked(targetsApi.listTargets).mockResolvedValue({
      items: [makeTarget({ target_registry_name: 'chat' }), makeTarget({ target_registry_name: 'new_chat' })],
      pagination: { limit: 200, has_more: false },
    })
    await user.click(screen.getByRole('button', { name: 'Look again' }))

    await waitFor(() => { expect(screen.getByRole('combobox', { name: /converter_target/ })).toHaveValue('new_chat') })
    // Nobody else changed the offset, so saving replaces nobody's value.
    expect(screen.getByText('These are the latest settings, with your changes on top.')).toBeVisible()
    expect(await textbox(/^offset/)).toHaveValue('51')
  })

  it("can't be dismissed while the change is being saved", async () => {
    const user = userEvent.setup()
    mockRecipe([SAVED, 'v1'])
    let finish!: () => void
    mockedRecipesApi.replace.mockReturnValue(new Promise((resolve) => { finish = () => { resolve(undefined) } }))
    renderEdit()
    await user.type(await textbox(/^offset/), '1')
    await user.click(saveButton())

    expect(screen.getByRole('button', { name: 'Saving...' })).toHaveAttribute('aria-disabled', 'true')
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    await user.keyboard('{Escape}')
    expect(onClose).not.toHaveBeenCalled()

    finish()
    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
  })

  it('shows no fields until the file is read', async () => {
    let finish!: () => void
    mockedRecipesApi.read.mockReturnValue(new Promise((resolve) => {
      finish = () => { resolve({ version: 'v1', problem: null, recipe: SAVED }) }
    }))
    renderEdit()

    expect(await screen.findByText('Loading saved converter...')).toBeVisible()
    await waitFor(() => { expect(mockedConvertersApi.listConverters).toHaveBeenCalled() })
    await act(async () => { await Promise.resolve() })
    expect(screen.queryByRole('combobox')).not.toBeInTheDocument()

    finish()
    expect(await textbox(/^offset/)).toHaveValue('5')
  })

  it("says why a saved converter can't be changed, and tries again", async () => {
    const user = userEvent.setup()
    mockedRecipesApi.read.mockRejectedValueOnce(axiosError(503, { detail: "Saved entries can't be read." }))
    mockRecipe([SAVED, 'v1'])
    renderEdit()

    expect(await screen.findByRole('alert')).toHaveTextContent("This converter can't be changed now. Saved entries can't be read.")
    expect(screen.queryByText('No converter types are available.')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await textbox(/^offset/)).toHaveValue('5')
  })
})
