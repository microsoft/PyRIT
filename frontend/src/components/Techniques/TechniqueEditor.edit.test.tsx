import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { convertersApi, savedRecipesApi, targetsApi, techniquesApi } from '@/services/api'
import { makeTarget } from '@/test-utils/targetFixtures'
import type { TechniqueRecipe } from '@/types'

import TechniqueEditor from './TechniqueEditor'

jest.mock('@/services/api', () => ({
  savedRecipesApi: { read: jest.fn(), replace: jest.fn() },
  techniquesApi: { checkSaveability: jest.fn(), createTechnique: jest.fn(), listTypes: jest.fn() },
  targetsApi: { listTargets: jest.fn() },
  convertersApi: { listConverters: jest.fn() },
}))

const recipes = jest.mocked(savedRecipesApi)
const techniques = jest.mocked(techniquesApi)

// The form can't show callback, a required setting, so New technique doesn't offer this type, or stop as separate values.
const SAVED: TechniqueRecipe = {
  type: 'CallbackAttack', description: 'First note', tags: ['mine', 'basic'],
  params: { callback: { keep: true }, max_attempts_on_failure: 1, stop: ['a, b'] },
  request_converters: ['base64'], response_converters: [], adversarial_chat: 'local',
  adversarial_system_prompt: 'Escalate.', adversarial_seed_prompt: 'Begin.',
}

function axiosError(status: number, data: Record<string, unknown>): Error {
  return Object.assign(new Error('Request failed'), { isAxiosError: true, response: { status, data } })
}

function mockRecipe(...files: Array<[TechniqueRecipe, string]>): void {
  for (const [saved, version] of files) recipes.read.mockResolvedValueOnce({ version, problem: null, recipe: saved })
}

const onSaved = jest.fn()
const onClose = jest.fn()

function renderEdit(): void {
  render(
    <FluentProvider theme={webLightTheme}>
      <TechniqueEditor job={{ kind: 'saved', name: 'escalate', onSaved }} onClose={onClose} />
    </FluentProvider>,
  )
}

const textbox = (name: string): Promise<HTMLElement> => screen.findByRole('textbox', { name })
const saveButton = (): HTMLElement => screen.getByRole('button', { name: 'Save changes' })

describe('TechniqueEditor changing a saved technique', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    recipes.read.mockReset()
    recipes.replace.mockReset().mockResolvedValue(undefined)
    techniques.listTypes.mockResolvedValue({ items: [{
      attack_type: 'CallbackAttack', description: '', supports_converters: true, supports_adversarial: true,
      adversarial_prompt_fields: ['adversarial_system_prompt', 'adversarial_seed_prompt'],
      parameters: [
        { name: 'callback', type_name: 'Callable', required: true },
        { name: 'max_attempts_on_failure', type_name: 'int', required: false, default: '0' },
        { name: 'stop', type_name: 'list[str] | None', required: false, is_list: true },
      ],
    }] })
    jest.mocked(targetsApi.listTargets).mockResolvedValue({
      items: [makeTarget({ target_registry_name: 'local' })], pagination: { limit: 200, has_more: false },
    })
    jest.mocked(convertersApi.listConverters).mockResolvedValue({ items: [
      { converter_id: 'base64', identifier: {
        class_name: 'Base64Converter', class_module: 'pyrit.converter', hash: 'b64', pyrit_version: '1',
      } },
    ] })
  })

  it('fills the form from the saved file and sends back only what the user changed', async () => {
    const user = userEvent.setup()
    mockRecipe([SAVED, 'v1'])
    renderEdit()

    expect(await screen.findByRole('dialog', { name: "Edit technique 'escalate'" })).toBeVisible()
    const tags = await textbox('Tags')
    expect(tags).toHaveValue('mine, basic')
    expect(await textbox('Description')).toHaveValue('First note')
    expect(await textbox('Adversarial system prompt')).toHaveValue('Escalate.')
    expect(screen.getByRole('combobox', { name: 'Adversarial target' })).toHaveValue('local')
    expect(screen.getByRole('combobox', { name: 'Attack type' })).toHaveValue('CallbackAttack')
    expect(screen.getByRole('combobox', { name: 'Attack type' })).toBeDisabled()
    expect(screen.queryByRole('textbox', { name: 'Registry name' })).not.toBeInTheDocument()
    const stop = screen.getByRole('textbox', { name: 'stop' })
    expect(stop).toHaveValue('["a, b"]')
    expect(stop).toHaveAttribute('readonly')
    expect(screen.getByText(/A scan that changed this technique's settings for one run can't be resumed/)).toBeVisible()
    expect(saveButton()).toBeDisabled()

    await user.type(tags, ', slow')
    await user.clear(screen.getByRole('spinbutton', { name: 'max_attempts_on_failure' }))
    await user.type(screen.getByRole('spinbutton', { name: 'max_attempts_on_failure' }), '3')
    await user.click(saveButton())

    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(recipes.replace).toHaveBeenCalledTimes(1)
    expect(recipes.replace).toHaveBeenCalledWith('techniques', 'escalate', 'v1', {
      ...SAVED, tags: ['mine', 'basic', 'slow'], params: { ...SAVED.params, max_attempts_on_failure: 3 },
    }, undefined)
    // The save is the check, and a saved technique isn't offered as Temporary.
    expect(techniques.checkSaveability).not.toHaveBeenCalled()
    expect(techniques.createTechnique).not.toHaveBeenCalled()
  })

  it('leaves out what the user emptied, so it goes back to its default', async () => {
    const user = userEvent.setup()
    mockRecipe([SAVED, 'v1'])
    renderEdit()

    for (const name of ['Description', 'Adversarial system prompt']) await user.clear(await textbox(name))
    await user.clear(screen.getByRole('spinbutton', { name: 'max_attempts_on_failure' }))
    await user.selectOptions(screen.getByRole('combobox', { name: 'Adversarial target' }), '')
    await user.click(screen.getByRole('button', { name: /^Remove.*base64/ }))
    await user.click(saveButton())

    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(recipes.replace.mock.calls[0]?.[3]).toEqual({
      type: 'CallbackAttack', tags: ['mine', 'basic'], params: { callback: { keep: true }, stop: ['a, b'] },
      response_converters: [],
      adversarial_seed_prompt: 'Begin.',
    })
  })

  it('puts the changes on top of newer settings when someone else saved first', async () => {
    const user = userEvent.setup()
    const newer: TechniqueRecipe = {
      ...SAVED, description: 'Second note', adversarial_seed_prompt: 'Start.', response_converters: ['base64'],
    }
    mockRecipe([SAVED, 'v1'], [newer, 'v2'])
    recipes.replace.mockRejectedValueOnce(axiosError(409, {
      type: '/errors/entry-changed', detail: "Saved technique 'escalate' changed since it was read.",
    }))
    renderEdit()

    const seed = await textbox('Adversarial seed prompt')
    await user.clear(seed)
    await user.type(seed, 'Go.')
    await user.click(screen.getByRole('button', { name: /^Remove.*base64/ }))
    await user.click(saveButton())
    expect(await screen.findByRole('alert')).toHaveTextContent("Saved technique 'escalate' changed since it was read.")
    expect(saveButton()).toBeDisabled()
    await user.click(screen.getByRole('button', { name: 'Look again' }))
    expect(screen.getByRole('button', { name: 'Cancel' })).toHaveFocus()

    expect(await screen.findByText(/Someone else also changed Adversarial seed prompt; saving replaces their value\./))
      .toBeVisible()
    expect(await textbox('Description')).toHaveValue('Second note')
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    await user.click(saveButton())
    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    // Only the request converters were removed, so the ones someone else added for responses stay.
    expect(recipes.replace).toHaveBeenLastCalledWith('techniques', 'escalate', 'v2', {
      ...newer, adversarial_seed_prompt: 'Go.', request_converters: undefined,
    }, undefined)
  })

  it('shows what was registered since it was opened after looking again', async () => {
    const user = userEvent.setup()
    mockRecipe([SAVED, 'v1'], [{ ...SAVED, adversarial_chat: 'new_chat', request_converters: ['rot13'] }, 'v2'])
    recipes.replace.mockRejectedValueOnce(axiosError(409, { type: '/errors/entry-changed', detail: 'Changed.' }))
    renderEdit()

    await user.type(await textbox('Tags'), ', slow')
    await user.click(saveButton())
    // Without the newest lists the form can't show the newer file, so it isn't filled from it.
    jest.mocked(convertersApi.listConverters).mockRejectedValueOnce(new Error('Converters unavailable'))
    await user.click(await screen.findByRole('button', { name: 'Look again' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Converters unavailable')
    expect(screen.getByRole('combobox', { name: 'Adversarial target' })).toHaveValue('local')
    jest.mocked(targetsApi.listTargets).mockResolvedValue({
      items: [makeTarget({ target_registry_name: 'new_chat' })], pagination: { limit: 200, has_more: false },
    })
    jest.mocked(convertersApi.listConverters).mockResolvedValue({ items: [
      { converter_id: 'rot13', identifier: {
        class_name: 'ROT13Converter', class_module: 'pyrit.converter', hash: 'rot13', pyrit_version: '1',
      } },
    ] })
    await user.click(screen.getByRole('button', { name: 'Look again' }))

    await waitFor(() => { expect(screen.getByRole('combobox', { name: 'Adversarial target' })).toHaveValue('new_chat') })
    expect(screen.getByText('ROT13Converter')).toBeVisible()
    expect(screen.queryByText('This converter is no longer registered.')).not.toBeInTheDocument()
    expect(await textbox('Tags')).toHaveValue('mine, basic, slow')
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('says why a change was refused and keeps the form, which stays open while it saves', async () => {
    const user = userEvent.setup()
    const detail = "Tag 'fast' is the name of a registered technique."
    mockRecipe([SAVED, 'v1'])
    let refuse!: () => void
    recipes.replace.mockReturnValueOnce(new Promise((_, reject) => { refuse = () => { reject(axiosError(409, { detail })) } }))
    renderEdit()

    await user.type(await textbox('Tags'), ', fast')
    await user.click(saveButton())
    expect(screen.getByRole('button', { name: 'Saving...' })).toHaveAttribute('aria-disabled', 'true')
    await user.keyboard('{Escape}')
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(onClose).not.toHaveBeenCalled()

    refuse()
    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(detail)
    await waitFor(() => { expect(alert).toHaveFocus() })
    expect(await textbox('Tags')).toHaveValue('mine, basic, fast')
    expect(onSaved).not.toHaveBeenCalled()
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(onClose).toHaveBeenCalledTimes(1)
  })
})
