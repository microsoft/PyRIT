import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { convertersApi, savedRecipesApi, targetsApi } from '@/services/api'
import { makeTarget } from '@/test-utils/targetFixtures'
import type { ComponentRecipe, ConverterInstance, Parameter } from '@/types'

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
        <CreateConverterDialog open savedName="saved_text" onSaved={onSaved} onClose={onClose}
          onCreated={() => { throw new Error('An edit must not register a converter.') }} />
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
    expect(await textbox(/^words/)).toHaveValue('a, b, c')
    expect(screen.getByRole('combobox', { name: /converter_target/ })).toHaveValue('chat')
    expect(screen.getByRole('combobox', { name: 'Converter type' })).toBeDisabled()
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

  it("puts emptied text back to the converter's default, and needs a required setting", async () => {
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
    expect(sentRecipe()).toEqual(recipe({ offset: 6, words: ['a, b', 'c'], converter_target: 'chat', opaque: { keep: null } }))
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
    expect(sentRecipe()).toEqual(recipe({
      offset: 5, words: ['a, b', 'c'], converter_target: 'chat', opaque: { keep: null }, seed,
    }))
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
    expect(screen.getByText("Saved converters can't keep uploaded files, so this can't be changed here.")).toBeVisible()
    expect(screen.getByText("This setting can't be changed here, so it stays as saved.")).toBeVisible()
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

    expect(await screen.findByText(/Also changed since you opened it: offset\./)).toBeVisible()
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

  describe('that is a copy', () => {
    const source: ConverterInstance = {
      converter_id: 'original',
      identifier: {
        class_name: 'TextConverter', class_module: 'pyrit.converter', hash: 'original-hash', pyrit_version: '1.0.0',
      },
      parameters: [
        parameter('offset', 'int', { default: '3' }), parameter('suffix', 'str', { default: '!' }),
        parameter('words', 'list[str]', { is_list: true, default: ['x', 'y'] }),
      ],
    }
    const copy = recipe({ suffix: '?', font: null }, { source: 'original' })

    beforeEach(() => {
      mockedConvertersApi.listConverters.mockResolvedValue({ items: [source] })
    })

    it("shows its source's settings under its own, and saves only its changes", async () => {
      const user = userEvent.setup()
      mockRecipe([copy, 'v1'])
      renderEdit()

      const offset = await textbox(/^offset/)
      expect(offset).toHaveValue('3')
      expect(await textbox(/^suffix/)).toHaveValue('?')
      expect(await textbox(/^words/)).toHaveValue('x, y')
      expect(screen.getByText(/^A saved copy of original\. The settings it doesn't change follow original\./))
        .toHaveTextContent('Connection settings stay with original.')
      expect(screen.queryByRole('textbox', { name: /^region/ })).not.toBeInTheDocument()

      await user.clear(offset)
      await user.type(offset, '4')
      // Leaving the text out would follow the source's, so it's sent empty.
      await user.clear(await textbox(/^suffix/))
      await user.click(saveButton())
      await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
      expect(sentRecipe()).toEqual({ ...copy, params: { ...copy.params, offset: 4, suffix: '' } })
    })

    it("follows its source again for a setting put back to the source's value", async () => {
      const user = userEvent.setup()
      mockRecipe([copy, 'v1'])
      renderEdit()

      const suffix = await textbox(/^suffix/)
      await user.clear(suffix)
      await user.type(suffix, '!')
      await user.click(saveButton())

      await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
      expect(sentRecipe()).toEqual({ ...copy, params: { font: null } })
    })

    it("follows its source once its own value is cleared, also when they're the same", async () => {
      const user = userEvent.setup()
      const ownWords = { ...copy, params: { ...copy.params, words: ['x', 'y'] } }
      mockRecipe([ownWords, 'v1'])
      renderEdit()

      const suffix = await textbox(/^suffix/)
      await user.type(suffix, '?')
      await user.click(saveButton())
      await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
      expect(sentRecipe()).toEqual({ ...ownWords, params: { ...ownWords.params, suffix: '??' } })

      mockedRecipesApi.replace.mockClear()
      await user.clear(await textbox(/^words/))
      await user.click(saveButton())
      await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(2) })
      expect(sentRecipe()).toEqual({ ...copy, params: { ...copy.params, suffix: '??' } })
    })

    it("changes part of its source's structured setting and keeps the rest as its source has it", async () => {
      const user = userEvent.setup()
      const selection = parameter('selection', 'WordSelection', { variants: { keywords: [
        parameter('keywords', 'list[str]', { is_list: true }), parameter('case_sensitive', 'bool'),
      ] } })
      const setting = (caseSensitive: boolean) => ({
        type: 'keywords', parameters: { keywords: ['alpha,beta'], case_sensitive: caseSensitive },
      })
      mockConverterType('TextConverter', [...PARAMETERS, selection])
      mockedConvertersApi.listConverters.mockResolvedValue({ items: [
        { ...source, parameters: [...(source.parameters ?? []), { ...selection, default: setting(true) as never }] },
      ] })
      mockRecipe([copy, 'v1'])
      renderEdit()

      const caseSensitive = await screen.findByLabelText(/^case_sensitive/)
      await user.selectOptions(caseSensitive, 'false')
      await user.click(saveButton())
      await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
      expect(sentRecipe()).toEqual({ ...copy, params: { ...copy.params, selection: setting(false) } })
      // Put back, it follows its source again, so there's nothing to save.
      await user.selectOptions(caseSensitive, 'true')
      expect(saveButton()).toHaveAttribute('aria-disabled', 'true')
    })

    it("shows its source's newer settings after looking again", async () => {
      const user = userEvent.setup()
      mockRecipe([copy, 'v1'], [copy, 'v2'])
      mockedRecipesApi.replace.mockRejectedValueOnce(axiosError(409, { type: '/errors/entry-changed', detail: 'Changed.' }))
      renderEdit()

      const suffix = await textbox(/^suffix/)
      await user.type(suffix, '?')
      await user.click(saveButton())
      mockedConvertersApi.listConverters.mockResolvedValue({ items: [{
        ...source, parameters: [parameter('offset', 'int', { default: '8' }), parameter('suffix', 'str', { default: '~' })],
      }] })
      await user.click(await screen.findByRole('button', { name: 'Look again' }))

      await waitFor(async () => { expect(await textbox(/^offset/)).toHaveValue('8') })
      expect(await textbox(/^suffix/)).toHaveValue('??')
      // What the setting is put back to is the source's value now, not when the dialog opened.
      await user.clear(await textbox(/^suffix/))
      await user.type(await textbox(/^suffix/), '~')
      await user.click(saveButton())
      await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
      expect(mockedRecipesApi.replace).toHaveBeenLastCalledWith('converters', 'saved_text', 'v2', {
        ...copy, params: { font: null },
      }, undefined)
    })

    it("says when its source isn't registered", async () => {
      mockedConvertersApi.listConverters.mockResolvedValue({ items: [] })
      mockRecipe([copy, 'v1'])
      renderEdit()

      const dialog = await screen.findByRole('dialog')
      expect(await within(dialog).findByRole('alert')).toHaveTextContent(
        "It's a copy of 'original', which isn't registered now, so it can't be changed.")
      expect(screen.queryByRole('textbox', { name: /^offset/ })).not.toBeInTheDocument()
      expect(saveButton()).toHaveAttribute('aria-disabled', 'true')
    })
  })
})
