import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { savedRecipesApi, targetsApi } from '@/services/api'
import { makeTarget } from '@/test-utils/targetFixtures'
import type { ComponentRecipe, Parameter, TargetTypeEntry } from '@/types'

import CreateTargetDialog from './CreateTargetDialog'

jest.mock('@/services/api', () => ({
  savedRecipesApi: { read: jest.fn(), replace: jest.fn() },
  targetsApi: { checkSaveability: jest.fn(), createTarget: jest.fn(), listTargetTypes: jest.fn(), listTargets: jest.fn() },
}))

const mockedRecipesApi = jest.mocked(savedRecipesApi)
const mockedTargetsApi = jest.mocked(targetsApi)

function parameter(name: string, typeName: string, extra: Partial<Parameter> = {}): Parameter {
  return { name, type_name: typeName, required: false, default: null, ...extra }
}

const OPENAI_CHAT: TargetTypeEntry = {
  target_type: 'OpenAIChatTarget',
  description: 'Chat model.',
  supported_auth_modes: ['api_key', 'identity', 'none'],
  saveable_auth_modes: ['identity', 'none'],
  server_credentials: [
    { name: 'contoso', endpoint: 'https://api.contoso.com/v1' },
    { name: 'contoso_eu', endpoint: 'https://eu.api.contoso.com/v1' },
  ],
  parameters: [
    parameter('endpoint', 'str', { required: true }),
    parameter('model_name', 'str', { required: true }),
    parameter('underlying_model', 'str | None'),
    parameter('api_key', 'str | None', { sensitive: true }),
    parameter('api_key_header', 'str | None'),
    parameter('headers', 'str | None', { sensitive: true }),
    parameter('temperature', 'float | None'),
    parameter('stop', 'list[str] | None', { is_list: true }),
    parameter('seed', 'int | None'),
  ],
}
const ROUND_ROBIN: TargetTypeEntry = {
  target_type: 'RoundRobinTarget',
  description: 'Spreads requests.',
  supported_auth_modes: ['api_key'],
  saveable_auth_modes: ['api_key'],
  parameters: [parameter('targets', 'list[PromptTarget]', { is_list: true, required: true, reference_type: 'target' })],
}

function recipe(params: Record<string, unknown>, extra: Partial<ComponentRecipe> = {}): ComponentRecipe {
  return { schema_version: 1, class_module: 'pyrit.prompt_target', class_name: 'OpenAIChatTarget', params, ...extra }
}

// The form doesn't show headers or legacy, can't show stop as separate values, and can't send a seed this large.
const SAVED = recipe({
  endpoint: 'http://localhost:11434/v1', model_name: 'llama', headers: '{}', stop: ['a, b'], legacy: { keep: null },
  seed: 2 ** 53,
}, { auth_mode: 'none' })
const LISTED = recipe(
  { endpoint: 'https://api.contoso.com/v1', model_name: 'gpt-4o', api_key_header: 'api-key' },
  { auth_mode: 'api_key', server_credential: 'contoso' },
)
const IDENTITY_CHANGE = { type: '/errors/identity-change', detail: "These settings change the identity of saved target 'chat'." }

function axiosError(status: number, data: Record<string, unknown>): Error {
  return Object.assign(new Error('Request failed'), { isAxiosError: true, response: { status, data } })
}

function mockRecipe(...files: Array<[ComponentRecipe, string]>): void {
  for (const [saved, version] of files) {
    mockedRecipesApi.read.mockResolvedValueOnce({ version, problem: null, recipe: saved })
  }
}

const onSaved = jest.fn()

function renderEdit(): void {
  render(
    <FluentProvider theme={webLightTheme}>
      <CreateTargetDialog open onClose={jest.fn()} job={{ kind: 'saved', name: 'chat', onSaved }}
        existingTargets={[
          makeTarget({ target_registry_name: 'first', model_name: 'llama' }),
          makeTarget({ target_registry_name: 'second', model_name: 'llama' }),
        ]} />
    </FluentProvider>,
  )
}

const model = (): Promise<HTMLElement> => screen.findByRole('textbox', { name: 'Model / Deployment Name' })
const saveButton = (): HTMLElement => screen.getByRole('button', { name: 'Save Changes' })

async function replaceText(user: ReturnType<typeof userEvent.setup>, field: HTMLElement, text: string): Promise<void> {
  await user.clear(field)
  await user.type(field, text)
}

describe('CreateTargetDialog changing a saved target', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    mockedRecipesApi.read.mockReset()
    mockedRecipesApi.replace.mockReset().mockResolvedValue(undefined)
    mockedTargetsApi.listTargetTypes.mockResolvedValue({ items: [OPENAI_CHAT, ROUND_ROBIN] })
  })

  it('fills the form from the saved file and sends back only what the user changed', async () => {
    const user = userEvent.setup()
    mockRecipe([SAVED, 'v1'])
    renderEdit()

    expect(await screen.findByRole('dialog', { name: "Edit target 'chat'" })).toBeVisible()
    const modelName = await model()
    expect(modelName).toHaveValue('llama')
    expect(screen.getByRole('textbox', { name: 'Endpoint URL' })).toHaveValue('http://localhost:11434/v1')
    expect(screen.getByRole('radio', { name: /^No key/ })).toBeChecked()
    // The type can't change, so the card says it, without a picker.
    expect(screen.queryByRole('combobox', { name: 'Target Type' })).not.toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'Selected target details' })).toHaveTextContent('OpenAIChatTarget')
    // A saved target is shared and holds no key, and its name stays.
    for (const name of [/API key$/i, 'Only me']) expect(screen.queryByRole('radio', { name })).not.toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'Registry Name' })).not.toBeInTheDocument()
    expect(screen.queryByRole('switch', { name: 'Allow updates' })).not.toBeInTheDocument()
    expect(screen.queryByLabelText('Headers')).not.toBeInTheDocument()
    const stop = screen.getByLabelText('Stop')
    expect(stop).toHaveValue('["a, b"]')
    expect(stop).toHaveAttribute('readonly')
    expect(stop).toHaveAccessibleDescription("This setting can't be changed here, so it stays as saved.")
    expect(saveButton()).toBeDisabled()

    await replaceText(user, modelName, 'llama3')
    await user.click(saveButton())

    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(mockedRecipesApi.replace.mock.calls).toEqual([
      ['targets', 'chat', 'v1', { ...SAVED, params: { ...SAVED.params, model_name: 'llama3' } }, true],
    ])
    expect(mockedTargetsApi.checkSaveability).not.toHaveBeenCalled()
    expect(mockedTargetsApi.createTarget).not.toHaveBeenCalled()
  })

  it("asks before it changes the target's identity, and again once the change is a different one", async () => {
    const user = userEvent.setup()
    mockRecipe([SAVED, 'v1'])
    mockedRecipesApi.replace.mockRejectedValueOnce(axiosError(409, IDENTITY_CHANGE))
      .mockRejectedValueOnce(axiosError(409, IDENTITY_CHANGE))
    renderEdit()

    const modelName = await model()
    await replaceText(user, modelName, 'llama3')
    await user.click(saveButton())
    const warning = (await screen.findByText("This changes the target's identity")).closest('[role="status"]')
    await waitFor(() => { expect(warning).toHaveFocus() })
    expect(screen.getByText(/Existing chats that use it will ask for a new attack/))
      .toHaveTextContent('anyone who made it their default adversarial target has to select it again.')
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()

    await user.type(modelName, '.1')
    expect(screen.queryByText("This changes the target's identity")).not.toBeInTheDocument()
    await user.click(saveButton())
    await user.click(await screen.findByRole('button', { name: 'Save anyway' }))

    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(mockedRecipesApi.replace.mock.calls.map(([, , , sent, keepIdentity]) => [
      (sent as ComponentRecipe).params.model_name, keepIdentity,
    ])).toEqual([['llama3', true], ['llama3.1', true], ['llama3.1', false]])
  })

  it('switches from a server credential to no key, leaving out what no key rules out', async () => {
    const user = userEvent.setup()
    mockRecipe([LISTED, 'v1'])
    renderEdit()

    await model()
    expect(screen.getByRole('radio', { name: 'Server credential' })).toBeChecked()
    expect(screen.getByRole('combobox', { name: 'Server credential' })).toHaveValue('contoso')
    await user.click(screen.getByRole('radio', { name: /^No key/ }))
    await replaceText(user, screen.getByRole('textbox', { name: 'Endpoint URL' }), 'http://localhost:11434/v1')
    await user.click(saveButton())

    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(mockedRecipesApi.replace.mock.calls[0]?.[3]).toEqual(
      recipe({ endpoint: 'http://localhost:11434/v1', model_name: 'gpt-4o' }, { auth_mode: 'none' }))
  })

  it('has nothing to save after trying another way to sign in and going back', async () => {
    const user = userEvent.setup()
    mockRecipe([LISTED, 'v1'])
    renderEdit()

    await model()
    await user.click(screen.getByRole('radio', { name: /^No key/ }))
    expect(screen.queryByRole('textbox', { name: 'API Key Header' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('radio', { name: 'Server credential' }))

    expect(screen.getByRole('textbox', { name: 'API Key Header' })).toHaveValue('api-key')
    expect(saveButton()).toBeDisabled()
  })

  it("says why a setting the user changed can't be sent", async () => {
    const user = userEvent.setup()
    mockRecipe([SAVED, 'v1'])
    renderEdit()

    await model()
    await user.type(screen.getByLabelText('Seed'), '1')
    await user.click(saveButton())

    expect(await screen.findByRole('alert')).toHaveTextContent('seed must be a safe integer.')
    expect(mockedRecipesApi.replace).not.toHaveBeenCalled()
  })

  it("follows another server credential's address", async () => {
    const user = userEvent.setup()
    mockRecipe([LISTED, 'v1'])
    renderEdit()

    await model()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Server credential' }), 'contoso_eu')
    await user.click(saveButton())

    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(mockedRecipesApi.replace.mock.calls[0]?.[3]).toEqual({
      ...LISTED, params: { ...LISTED.params, endpoint: 'https://eu.api.contoso.com/v1' }, server_credential: 'contoso_eu',
    })
  })

  it('puts the changes on top of newer settings when someone else saved first', async () => {
    const user = userEvent.setup()
    const newer = { ...SAVED, params: { ...SAVED.params, model_name: 'mistral' } }
    mockRecipe([SAVED, 'v1'])
    let answer!: () => void
    mockedRecipesApi.read.mockReturnValueOnce(new Promise((resolve) => {
      answer = () => { resolve({ version: 'v2', problem: null, recipe: newer }) }
    }))
    mockedRecipesApi.replace.mockRejectedValueOnce(axiosError(409, IDENTITY_CHANGE)).mockRejectedValueOnce(axiosError(409, {
      type: '/errors/entry-changed', detail: "Saved target 'chat' changed since it was read.",
    }))
    renderEdit()

    await replaceText(user, await model(), 'llama3')
    await user.click(saveButton())
    await user.click(await screen.findByRole('button', { name: 'Save anyway' }))
    expect(await screen.findByRole('alert')).toHaveTextContent("Saved target 'chat' changed since it was read.")
    expect(screen.queryByText("This changes the target's identity")).not.toBeInTheDocument()
    expect(saveButton()).toBeDisabled()
    await user.click(screen.getByRole('button', { name: 'Look again' }))
    expect(screen.getByRole('button', { name: 'Cancel' })).toHaveFocus()

    // What's typed while the file is read would be lost, so nothing can be, and the keyboard stays in the dialog.
    await user.type(await model(), 'typed late')
    expect(await model()).toHaveValue('llama3')
    expect(screen.getByRole('radio', { name: /^No key/ })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Cancel' })).toHaveAttribute('aria-disabled', 'true')
    answer()
    expect(await screen.findByText(/Someone else also changed Model \/ Deployment Name; saving replaces their value\./)).toBeVisible()
    expect(await model()).toHaveValue('llama3')
    // The newer settings are checked on their own, so the confirmation for the same change is asked for again.
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    await user.click(saveButton())
    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(mockedRecipesApi.replace).toHaveBeenLastCalledWith(
      'targets', 'chat', 'v2', { ...newer, params: { ...newer.params, model_name: 'llama3' } }, true)
  })

  it('shows why a test request failed and keeps the form', async () => {
    const user = userEvent.setup()
    const detail = "The target wasn't changed, because a test request shows it can't be used. No such model (HTTP 404)."
    mockRecipe([SAVED, 'v1'])
    mockedRecipesApi.replace.mockRejectedValueOnce(axiosError(400, { detail }))
    renderEdit()

    await replaceText(user, await model(), 'missing')
    await user.click(saveButton())

    expect(await screen.findByRole('alert')).toHaveTextContent(detail)
    expect(await model()).toHaveValue('missing')
    expect(saveButton()).toBeEnabled()
    expect(onSaved).not.toHaveBeenCalled()
  })

  it("changes a round robin's weights and keeps its targets", async () => {
    const user = userEvent.setup()
    const pool = recipe({ targets: ['first', 'second'], weights: [2, 1] }, { class_name: 'RoundRobinTarget' })
    mockRecipe([pool, 'v1'])
    renderEdit()

    const weight = await screen.findByRole('spinbutton', { name: 'Weight for first' })
    expect(weight).toHaveValue(2)
    expect(saveButton()).toBeDisabled()
    await replaceText(user, weight, '5')
    await user.click(saveButton())

    await waitFor(() => { expect(onSaved).toHaveBeenCalledTimes(1) })
    expect(mockedRecipesApi.replace.mock.calls[0]?.[3]).toEqual({ ...pool, params: { targets: ['first', 'second'], weights: [5, 1] } })
  })

  it("can't change a target whose type details can't be loaded", async () => {
    mockedTargetsApi.listTargetTypes.mockRejectedValue(new Error('registry unavailable'))
    mockRecipe([SAVED, 'v1'])
    renderEdit()

    const dialog = await screen.findByRole('dialog')
    expect(await within(dialog).findByText("Target details could not be loaded, so this target can't be changed now.")).toBeVisible()
    expect(within(dialog).queryByRole('textbox')).not.toBeInTheDocument()
    expect(saveButton()).toBeDisabled()
  })
})
