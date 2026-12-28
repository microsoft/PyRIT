import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { convertersApi, savedRecipesApi, targetsApi, techniquesApi } from '@/services/api'
import { makeTarget } from '@/test-utils/targetFixtures'
import type {
  Parameter, SaveabilityResponse, TechniqueInstance, TechniqueListResponse, TechniqueTypeResponse,
} from '@/types'

import TechniqueRegistry from './TechniqueRegistry'
import { advanceAutoRefresh, installAutoRefreshTimers } from '@/test-utils/autoRefresh'

installAutoRefreshTimers()

let mockRuntime = { generation: 1, ready: true }
jest.mock('@/hooks/useRuntime', () => ({ useRuntime: () => mockRuntime }))
jest.mock('@/services/api', () => ({
  savedRecipesApi: { read: jest.fn(), replace: jest.fn() },
  techniquesApi: { listTechniques: jest.fn(), listTypes: jest.fn(), createTechnique: jest.fn(), checkSaveability: jest.fn() },
  targetsApi: { listTargets: jest.fn() },
  convertersApi: { listConverters: jest.fn() },
}))

const techniques = jest.mocked(techniquesApi)
const targets = jest.mocked(targetsApi)
const converters = jest.mocked(convertersApi)
const recipes = jest.mocked(savedRecipesApi)

function technique(name: string, attackType = 'PromptSendingAttack', tags = ['basic']): TechniqueInstance {
  return { name, attack_type: attackType, tags, description: `${name} description`,
    uses_adversarial: false, uses_default_adversarial_target: false,
    identifier: { class_name: 'AttackTechniqueFactory', class_module: 'pyrit.scenario', hash: name,
      name, attack_class: attackType },
    creation_statement: `AttackTechniqueFactory(\n    name="${name}",\n    attack_class=${attackType},\n)` }
}

function axiosError(status: number, data: Record<string, unknown>): Error {
  return Object.assign(new Error('Request failed'), { isAxiosError: true, response: { status, data } })
}

function techniquePage(items: TechniqueInstance[]): TechniqueListResponse {
  return { items, pagination: { limit: 200, has_more: false } }
}

const metadata: TechniqueTypeResponse = {
  items: [
    { attack_type: 'PromptSendingAttack', description: 'Implementation of a prompt-sending attack.', supports_converters: true, supports_adversarial: false,
      adversarial_prompt_fields: [], parameters: [{ name: 'max_attempts_on_failure', type_name: 'int', required: false },
        { name: 'prompt_normalizer', type_name: 'PromptNormalizer', required: false },
        { name: 'settings', type_name: 'Settings', required: false, variants: { basic: [
          { name: 'enabled', type_name: 'bool', required: false },
          { name: 'limit', type_name: 'int', required: true },
          { name: 'prompt_normalizer', type_name: 'PromptNormalizer', required: false },
        ] } }] },
    { attack_type: 'RedTeamingAttack', description: 'Uses an adversarial target', parameters: [],
      supports_adversarial: true, supports_converters: true,
      adversarial_prompt_fields: ['adversarial_system_prompt', 'adversarial_seed_prompt', 'adversarial_prompt_template'] },
    { attack_type: 'ComplexAttack', description: 'Requires Python', parameters: [
      { name: 'callback', type_name: 'Callable', required: true },
    ], supports_adversarial: false, adversarial_prompt_fields: [], supports_converters: false },
  ],
}

function tree() {
  return <FluentProvider theme={webLightTheme}><TechniqueRegistry /></FluentProvider>
}

async function openCreate() {
  const user = userEvent.setup()
  await screen.findByRole('table', { name: 'Registered techniques' })
  await user.click(screen.getByRole('button', { name: 'New technique' }))
  await screen.findByRole('combobox', { name: 'Attack type' })
  return user
}

interface HeldCheck {
  readonly resolve: (response: SaveabilityResponse) => void
  readonly reject: (error: Error) => void
}

/** Hold each check of a technique that uses the Temporary converter 'rot13' until the test settles it. */
function holdTemporaryConverterChecks(): HeldCheck[] {
  converters.listConverters.mockResolvedValue({ items: [
    { converter_id: 'rot13', origin: 'temporary',
      identifier: { class_name: 'ROT13Converter', class_module: 'pyrit.converter', hash: 'rot13', pyrit_version: '1' } },
  ] })
  const checks: HeldCheck[] = []
  techniques.checkSaveability.mockImplementation(async (request) => request.request_converters?.includes('rot13')
    ? new Promise<SaveabilityResponse>((resolve, reject) => { checks.push({ resolve, reject }) })
    : { not_saveable_reason: null })
  return checks
}

async function openTemporaryConverterTechnique() {
  const user = await openCreate()
  await user.type(screen.getByRole('textbox', { name: 'Registry name' }), 'encoded')
  await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')
  await user.click(screen.getByRole('combobox', { name: 'Request converters' }))
  await user.click(screen.getByTestId('converter-option-rot13'))
  return user
}

describe('TechniqueRegistry', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    for (const method of [
      ...Object.values(techniques), ...Object.values(targets),
      ...Object.values(converters), ...Object.values(recipes),
    ]) method.mockReset()
    mockRuntime = { generation: 1, ready: true }
    techniques.listTechniques.mockResolvedValue(techniquePage([technique('first'), technique('second', 'RedTeamingAttack', ['advanced'])]))
    techniques.listTypes.mockResolvedValue(metadata)
    techniques.createTechnique.mockResolvedValue(technique('created'))
    techniques.checkSaveability.mockResolvedValue({ not_saveable_reason: null })
    targets.listTargets.mockResolvedValue({
      items: [makeTarget({ target_registry_name: 'local' })], pagination: { limit: 200, has_more: false },
    })
    converters.listConverters.mockResolvedValue({ items: [
      { converter_id: 'b64', identifier: { class_name: 'Base64Converter', class_module: 'pyrit.converter', hash: 'b64', pyrit_version: '1' } },
      { converter_id: 'rot13', identifier: { class_name: 'ROT13Converter', class_module: 'pyrit.converter', hash: 'rot13', pyrit_version: '1' } },
    ] })
    recipes.read.mockResolvedValue({
      version: 'v1', problem: null, recipe: { type: 'PromptSendingAttack', tags: ['basic'], params: {} },
    })
    recipes.replace.mockResolvedValue(undefined)
  })

  it('loads, filters, expands identity JSON, and refreshes the list', async () => {
    const user = userEvent.setup()
    render(tree())
    expect(screen.getByText('Named configurations of existing attack techniques')).toBeInTheDocument()
    expect(screen.queryByText(/Runtime only|No attack runs when you add/)).not.toBeInTheDocument()
    expect(screen.getByText('Loading techniques...')).toBeInTheDocument()
    await screen.findByRole('table', { name: 'Registered techniques' })
    await user.type(screen.getByRole('textbox', { name: 'Search techniques' }), 'first')
    expect(screen.queryByText('second description')).not.toBeInTheDocument()
    await user.clear(screen.getByRole('textbox', { name: 'Search techniques' }))
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by attack type' }), 'RedTeamingAttack')
    expect(screen.queryByText('first description')).not.toBeInTheDocument()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by attack type' }), '')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by tag' }), 'basic')
    await user.click(screen.getByRole('button', { name: 'Identity for first' }))
    const details = screen.getByRole('region', { name: 'Identity for first' })
    expect(JSON.parse(details.textContent ?? '')).toEqual(technique('first').identifier)
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(within(details).queryByRole('button')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Identity for first' }))
    await user.selectOptions(await screen.findByRole('combobox', { name: 'Filter by tag' }), '')
    await advanceAutoRefresh()
    await waitFor(() => expect(techniques.listTechniques).toHaveBeenCalledTimes(2))
  })

  it('shows the supplied identity instead of a creation statement', async () => {
    const item = technique('simulated')
    item.creation_statement = 'AttackTechniqueFactory.with_simulated_conversation(\n    name="simulated",\n    num_turns=2,\n)'
    techniques.listTechniques.mockResolvedValue(techniquePage([item]))
    const user = userEvent.setup()
    render(tree())
    await user.click(await screen.findByRole('button', { name: 'Identity for simulated' }))
    expect(JSON.parse(screen.getByRole('region', { name: 'Identity for simulated' }).textContent ?? ''))
      .toEqual(item.identifier)
    expect(screen.queryByText(item.creation_statement)).not.toBeInTheDocument()
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it('shows empty and no-match states', async () => {
    techniques.listTechniques.mockResolvedValueOnce(techniquePage([]))
    const user = userEvent.setup()
    render(tree())
    await screen.findByText(/No techniques registered/)
    await advanceAutoRefresh()
    await screen.findByRole('table')
    await user.type(screen.getByRole('textbox', { name: 'Search techniques' }), 'missing')
    expect(screen.getByText('No techniques match these filters.')).toBeInTheDocument()
  })

  it('reports list errors and recovers on the next automatic check', async () => {
    techniques.listTechniques.mockRejectedValueOnce(new Error('List unavailable'))
    render(tree())
    await screen.findByText('List unavailable')
    expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument()
    await advanceAutoRefresh()
    await screen.findByRole('table')
  })

  it('loads all pages so later techniques remain searchable and filterable', async () => {
    techniques.listTechniques
      .mockResolvedValueOnce({
        items: [technique('first')],
        pagination: { limit: 200, has_more: true, next_cursor: 'first' },
      })
      .mockResolvedValueOnce(techniquePage([technique('later', 'RedTeamingAttack', ['later_tag'])]))
    const user = userEvent.setup()
    render(tree())
    await screen.findByText('later description')
    expect(techniques.listTechniques.mock.calls).toEqual([[200, undefined], [200, 'first']])
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by tag' }), 'later_tag')
    expect(screen.queryByText('first description')).not.toBeInTheDocument()
    await user.type(screen.getByRole('textbox', { name: 'Search techniques' }), 'later')
    await user.click(screen.getByRole('button', { name: 'Identity for later' }))
    expect(JSON.parse(screen.getByRole('region', { name: 'Identity for later' }).textContent ?? ''))
      .toEqual(technique('later', 'RedTeamingAttack', ['later_tag']).identifier)
  })

  it('reports a later page failure instead of showing an incomplete catalog', async () => {
    techniques.listTechniques
      .mockResolvedValueOnce({
        items: [technique('first')],
        pagination: { limit: 200, has_more: true, next_cursor: 'first' },
      })
      .mockRejectedValueOnce(new Error('Next page unavailable'))
    render(tree())
    await screen.findByText('Next page unavailable')
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
    await advanceAutoRefresh()
    await screen.findByRole('table')
    expect(techniques.listTechniques).toHaveBeenLastCalledWith(200, undefined)
  })

  it('creates a metadata-driven configuration with false, zero, and ordered duplicate references', async () => {
    render(tree())
    const user = await openCreate()
    await user.type(screen.getByRole('textbox', { name: 'Registry name' }), 'created')
    await user.type(screen.getByRole('textbox', { name: 'Description' }), 'Custom settings')
    await user.type(screen.getByRole('textbox', { name: 'Tags' }), 'mine, basic')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')
    await user.type(screen.getByLabelText('max_attempts_on_failure'), '0')
    await user.selectOptions(screen.getByLabelText('settings'), 'basic')
    await user.selectOptions(screen.getByLabelText('enabled'), 'false')
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('limit is required.')
    await user.type(screen.getByRole('spinbutton', { name: 'limit' }), '0')
    await user.click(screen.getByRole('combobox', { name: 'Request converters' }))
    await user.click(screen.getByTestId('converter-option-b64'))
    await user.click(screen.getByRole('combobox', { name: 'Request converters' }))
    await user.click(screen.getByTestId('converter-option-b64'))
    await user.click(screen.getByRole('combobox', { name: 'Request converters' }))
    await user.click(screen.getByTestId('converter-option-rot13'))
    await user.click(screen.getByRole('button', { name: 'Reorder converter rot13, Request converters stage 3' }))
    await user.keyboard('{ArrowUp}')
    await user.click(screen.getByRole('combobox', { name: 'Response converters' }))
    await user.click(screen.getByTestId('converter-option-rot13'))
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    await waitFor(() => expect(techniques.createTechnique).toHaveBeenCalledTimes(1))
    const request = techniques.createTechnique.mock.calls[0][0]
    expect(request).toMatchObject({ name: 'created', description: 'Custom settings', tags: ['mine', 'basic'], type: 'PromptSendingAttack', params: {
      max_attempts_on_failure: 0, settings: { type: 'basic', parameters: { enabled: false, limit: 0 } },
    }, request_converters: ['b64', 'rot13', 'b64'], response_converters: ['rot13'], persist: true })
    expect(request.params).not.toHaveProperty('objective_target')
    expect(request.params).not.toHaveProperty('prompt_normalizer')
    await waitFor(() => expect(screen.getByRole('button', { name: 'New technique' })).toHaveFocus())
    expect(techniques.listTechniques).toHaveBeenCalledTimes(2)
  })

  it('captures optional adversarial target and inline prompts without an objective target', async () => {
    render(tree())
    const user = await openCreate()
    await user.type(screen.getByRole('textbox', { name: 'Registry name' }), 'adversarial')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'RedTeamingAttack')
    expect(screen.queryByText(/resolve the default adversarial target at execution/)).not.toBeInTheDocument()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Adversarial target' }), 'local')
    await user.type(screen.getByRole('textbox', { name: 'Adversarial system prompt' }), 'system')
    await user.type(screen.getByRole('textbox', { name: 'Adversarial seed prompt' }), 'seed')
    await user.type(screen.getByRole('textbox', { name: 'Adversarial per-turn prompt' }), 'turn')
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    await waitFor(() => expect(techniques.createTechnique).toHaveBeenCalled())
    expect(techniques.createTechnique.mock.calls[0][0]).toMatchObject({
      adversarial_chat: 'local', adversarial_system_prompt: 'system', adversarial_seed_prompt: 'seed', adversarial_prompt_template: 'turn',
    })
  })

  it('shows and sends only the prompts the selected attack uses', async () => {
    techniques.listTypes.mockResolvedValue({ items: [...metadata.items, {
      attack_type: 'CrescendoAttack', description: 'Escalates gradually', parameters: [],
      supports_adversarial: true, supports_converters: true, adversarial_prompt_fields: ['adversarial_system_prompt'],
    }] })
    render(tree())
    const user = await openCreate()
    await user.type(screen.getByRole('textbox', { name: 'Registry name' }), 'crescendo')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'RedTeamingAttack')
    await user.type(screen.getByRole('textbox', { name: 'Adversarial seed prompt' }), 'seed')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'CrescendoAttack')
    expect(screen.queryByRole('textbox', { name: 'Adversarial seed prompt' })).not.toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'Adversarial per-turn prompt' })).not.toBeInTheDocument()
    await user.type(screen.getByRole('textbox', { name: 'Adversarial system prompt' }), 'system')
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    await waitFor(() => expect(techniques.createTechnique).toHaveBeenCalled())
    const request = techniques.createTechnique.mock.calls[0][0]
    expect(request).toMatchObject({ type: 'CrescendoAttack', adversarial_system_prompt: 'system' })
    expect(request).not.toHaveProperty('adversarial_seed_prompt')
    expect(request).not.toHaveProperty('adversarial_prompt_template')
  })

  it('shows only configurable inputs without implementation notes', async () => {
    render(tree())
    const user = await openCreate()
    const dialog = within(screen.getByRole('dialog'))
    expect(dialog.queryByRole('option', { name: 'ComplexAttack' })).not.toBeInTheDocument()
    await user.selectOptions(dialog.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')
    expect(dialog.getByLabelText('max_attempts_on_failure')).toBeInTheDocument()
    expect(dialog.queryByText(/Implementation of|This form shows|Runtime only|prompt_normalizer|Use Python/)).not.toBeInTheDocument()
    await user.selectOptions(dialog.getByLabelText('settings'), 'basic')
    expect(dialog.getByRole('spinbutton', { name: 'limit' })).toBeRequired()
    expect(dialog.queryByText(/prompt_normalizer/)).not.toBeInTheDocument()
  })

  it('does not offer attacks with unsupported required inputs and reports invalid selectors', async () => {
    techniques.createTechnique.mockRejectedValueOnce(new Error('Do not use all, default, or types.'))
    render(tree())
    const user = await openCreate()
    expect(screen.queryByRole('option', { name: 'ComplexAttack' })).not.toBeInTheDocument()
    expect(await screen.findByRole('button', { name: 'Save technique' })).toBeDisabled()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')
    await user.type(screen.getByRole('textbox', { name: 'Registry name' }), 'all')
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    await screen.findByText(/Do not use all, default, or types\./)
    expect(techniques.createTechnique).toHaveBeenCalledTimes(1)
  })

  it('hides nested variants but keeps valid single-level settings configurable', async () => {
    const child: Parameter = {
      name: 'child', type_name: 'ChildSettings', required: true,
      variants: { child: [{ name: 'enabled', type_name: 'bool', required: false }] },
    }
    techniques.listTypes.mockResolvedValue({ items: [
      { attack_type: 'NestedRequiredAttack', description: '', supports_adversarial: false, adversarial_prompt_fields: [],
        supports_converters: false,
        parameters: [{ name: 'settings', type_name: 'ParentSettings', required: true, variants: { parent: [child] } }] },
      { attack_type: 'MixedAttack', description: '', supports_adversarial: false, adversarial_prompt_fields: [],
        supports_converters: false,
        parameters: [{ name: 'settings', type_name: 'ParentSettings', required: true, variants: {
          nested_required: [child],
          basic: [{ ...child, required: false }, { name: 'limit', type_name: 'int', required: true }],
        } }] },
    ] })
    render(tree())
    const user = await openCreate()
    expect(screen.queryByRole('option', { name: 'NestedRequiredAttack' })).not.toBeInTheDocument()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'MixedAttack')
    const settings = screen.getByRole('combobox', { name: 'settings' })
    expect(within(settings).queryByRole('option', { name: 'nested_required' })).not.toBeInTheDocument()
    await user.selectOptions(settings, 'basic')
    expect(screen.queryByLabelText('child')).not.toBeInTheDocument()
    await user.type(screen.getByRole('spinbutton', { name: 'limit' }), '0')
    await user.type(screen.getByRole('textbox', { name: 'Registry name' }), 'basic_settings')
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    await waitFor(() => expect(techniques.createTechnique).toHaveBeenCalledTimes(1))
    expect(techniques.createTechnique.mock.calls[0][0].params).toEqual({
      settings: { type: 'basic', parameters: { limit: 0 } },
    })
  })

  it('loads all target-reference pages with the shared loader', async () => {
    targets.listTargets
      .mockResolvedValueOnce({ items: [makeTarget({ target_registry_name: 'local' })],
        pagination: { limit: 200, has_more: true, next_cursor: 'local' } })
      .mockResolvedValueOnce({ items: [makeTarget({ target_registry_name: 'later' })],
        pagination: { limit: 200, has_more: false } })
    render(tree())
    const user = await openCreate()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'RedTeamingAttack')
    expect(screen.getByRole('option', { name: /later/ })).toBeInTheDocument()
    expect(targets.listTargets.mock.calls).toEqual([[200, undefined], [200, 'local']])
  })

  it('reports invalid reference cursors instead of showing a partial form', async () => {
    targets.listTargets.mockResolvedValue({
      items: [], pagination: { limit: 200, has_more: true },
    })
    render(tree())
    const user = userEvent.setup()
    await screen.findByRole('table', { name: 'Registered techniques' })
    await user.click(await screen.findByRole('button', { name: 'New technique' }))
    await screen.findByText('Target registry pagination did not advance')
    expect(screen.queryByRole('combobox', { name: 'Attack type' })).not.toBeInTheDocument()
    targets.listTargets.mockResolvedValue({
      items: [makeTarget({ target_registry_name: 'local' })], pagination: { limit: 200, has_more: false },
    })
    await user.click(screen.getByRole('button', { name: 'Retry metadata' }))
    await screen.findByRole('combobox', { name: 'Attack type' })
  })

  it('reports metadata failure and permits retry', async () => {
    techniques.listTypes.mockRejectedValueOnce(new Error('Metadata unavailable'))
    render(tree())
    const user = userEvent.setup()
    await screen.findByRole('table', { name: 'Registered techniques' })
    await user.click(screen.getByRole('button', { name: 'New technique' }))
    await screen.findByText('Metadata unavailable')
    await user.click(screen.getByRole('button', { name: 'Retry metadata' }))
    await screen.findByRole('combobox', { name: 'Attack type' })
  })

  it('reports creation errors and restores focus after cancel', async () => {
    techniques.createTechnique.mockRejectedValueOnce(new Error('Name already exists'))
    render(tree())
    const user = await openCreate()
    await user.type(screen.getByRole('textbox', { name: 'Registry name' }), 'first')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    await screen.findByText('Name already exists')
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.getByRole('button', { name: 'New technique' })).toHaveFocus())
  })

  it('ignores create completion after cancel and old list responses after runtime replacement', async () => {
    let completeCreate: ((value: TechniqueInstance) => void) | undefined
    techniques.createTechnique.mockReturnValue(new Promise((resolve) => { completeCreate = resolve }))
    const { rerender } = render(tree())
    const user = await openCreate()
    await user.type(screen.getByRole('textbox', { name: 'Registry name' }), 'later')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    await act(async () => { completeCreate?.(technique('later')) })
    expect(techniques.listTechniques).toHaveBeenCalledTimes(1)
    let completeList: ((value: TechniqueListResponse) => void) | undefined
    techniques.listTechniques.mockReturnValueOnce(new Promise((resolve) => { completeList = resolve }))
    await advanceAutoRefresh()
    mockRuntime = { generation: 2, ready: true }
    rerender(tree())
    await screen.findByRole('table')
    await waitFor(() => expect(screen.getByText('New technique', { selector: 'button' })).toHaveFocus())
    await act(async () => { completeList?.(techniquePage([technique('obsolete')])) })
    expect(screen.queryByText('obsolete description')).not.toBeInTheDocument()
  })

  it('ignores pending creation when the runtime generation changes', async () => {
    let completeCreate: ((value: TechniqueInstance) => void) | undefined
    techniques.createTechnique.mockReturnValue(new Promise((resolve) => { completeCreate = resolve }))
    const { rerender } = render(tree())
    const user = await openCreate()
    await user.type(screen.getByRole('textbox', { name: 'Registry name' }), 'previous_runtime')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    mockRuntime = { generation: 2, ready: true }
    rerender(tree())
    await screen.findByText('first description')
    await waitFor(() => expect(screen.getByText('New technique', { selector: 'button' })).toHaveFocus())
    expect(techniques.listTechniques).toHaveBeenCalledTimes(2)
    // Browser coverage checks accessibility after Tabster's modal teardown.
    expect(screen.queryByRole('dialog', { hidden: true })).not.toBeInTheDocument()
    await act(async () => { completeCreate?.(technique('previous_runtime')) })
    expect(techniques.listTechniques).toHaveBeenCalledTimes(2)
    expect(screen.queryByText('previous_runtime description')).not.toBeInTheDocument()
  })

  it('changes only saved techniques, then loads the list again and returns to the Edit button', async () => {
    const user = userEvent.setup()
    techniques.listTechniques.mockResolvedValue(techniquePage([
      { ...technique('saved_one'), origin: 'saved' },
      { ...technique('startup_one'), origin: 'configuration' },
      { ...technique('temporary_one'), origin: 'temporary' },
    ]))
    render(tree())
    const table = await screen.findByRole('table', { name: 'Registered techniques' })
    // One that isn't saved says why it can't be edited.
    const startup = within(table).getByRole('button', { name: 'Edit technique startup_one' })
    expect(startup).toHaveAccessibleDescription("An initializer registered it, so it can't be edited here.")
    expect(within(table).getByRole('button', { name: 'Edit technique temporary_one' }))
      .toHaveAccessibleDescription("It's temporary, so it has no saved settings to edit.")
    await user.click(startup)
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    const edit = within(table).getByRole('button', { name: 'Edit technique saved_one' })
    await user.click(edit)
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(edit).toHaveFocus())
    expect(techniques.listTechniques).toHaveBeenCalledTimes(1)

    await user.click(edit)
    await user.type(await screen.findByRole('textbox', { name: 'Tags' }), ', slow')
    await user.click(screen.getByRole('button', { name: 'Save changes' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(techniques.listTechniques).toHaveBeenCalledTimes(2)
    await waitFor(() => expect(edit).toHaveFocus())
  })

  it('moves to New technique when the change takes the row out of the filters', async () => {
    const user = userEvent.setup()
    const saved: TechniqueInstance = { ...technique('saved_one', 'PromptSendingAttack', ['basic']), origin: 'saved' }
    let load!: () => void
    techniques.listTechniques.mockResolvedValueOnce(techniquePage([saved]))
      .mockReturnValueOnce(new Promise((resolve) => {
        load = () => { resolve(techniquePage([{ ...saved, tags: ['slow'] }])) }
      }))
    render(tree())
    await screen.findByRole('table', { name: 'Registered techniques' })
    await user.selectOptions(screen.getByRole('combobox', { name: 'Filter by tag' }), 'basic')
    const edit = screen.getByRole('button', { name: 'Edit technique saved_one' })
    await user.click(edit)
    const tags = await screen.findByRole('textbox', { name: 'Tags' })
    await user.clear(tags)
    await user.type(tags, 'slow')
    await user.click(screen.getByRole('button', { name: 'Save changes' }))

    await waitFor(() => expect(edit).toHaveFocus())
    expect(techniques.listTechniques).toHaveBeenCalledTimes(2)
    await act(async () => { load() })
    expect(await screen.findByText('No techniques match these filters.')).toBeVisible()
    await waitFor(() => expect(screen.getByRole('button', { name: 'New technique' })).toHaveFocus())
  })

  it("doesn't let a save that finishes late close another edit", async () => {
    const user = userEvent.setup()
    techniques.listTechniques.mockResolvedValue(techniquePage([{ ...technique('saved_one'), origin: 'saved' }]))
    let finish!: () => void
    recipes.replace.mockReturnValueOnce(new Promise((resolve) => { finish = () => { resolve(undefined) } }))
    const { rerender } = render(tree())
    await user.click(await screen.findByRole('button', { name: 'Edit technique saved_one' }))
    await user.type(await screen.findByRole('textbox', { name: 'Tags' }), ', slow')
    await user.click(screen.getByRole('button', { name: 'Save changes' }))
    mockRuntime = { generation: 2, ready: true }
    rerender(tree())
    await user.click(await screen.findByRole('button', { name: 'Edit technique saved_one' }))
    await user.type(await screen.findByRole('textbox', { name: 'Tags' }), ', new')
    await act(async () => { finish() })

    expect(screen.getByRole('textbox', { name: 'Tags' })).toHaveValue('basic, new')
  })

  it('closes an edit when the runtime generation changes', async () => {
    const user = userEvent.setup()
    techniques.listTechniques.mockResolvedValue(techniquePage([{ ...technique('saved_one'), origin: 'saved' }]))
    const { rerender } = render(tree())
    await user.click(await screen.findByRole('button', { name: 'Edit technique saved_one' }))
    await screen.findByRole('textbox', { name: 'Tags' })
    mockRuntime = { generation: 2, ready: true }
    rerender(tree())
    await screen.findByText('saved_one description')
    expect(screen.queryByRole('dialog', { hidden: true })).not.toBeInTheDocument()
    await waitFor(() => expect(screen.getByText('New technique', { selector: 'button' })).toHaveFocus())
  })

  it('says that expanding a name shows where the technique comes from', async () => {
    const user = userEvent.setup()
    render(tree())
    const table = await screen.findByRole('table', { name: 'Registered techniques' })

    expect(screen.getByText('Expand a name to view its identity')).toBeInTheDocument()
    await user.click(within(table).getByRole('button', { name: /^Name.*information/i }))
    expect(await screen.findByRole('note')).toHaveTextContent(
      'The registry name used to select this technique for a run. Expand it to see where the technique comes from: '
        + 'saved_technique comes back after the backend restarts or is reinitialized, from_configuration comes back '
        + 'because the server registers it again, and temporary_technique is gone.',
    )
  })

  it('shows where each technique comes from in its identity', async () => {
    const user = userEvent.setup()
    techniques.listTechniques.mockResolvedValue(techniquePage([
      { ...technique('saved_one'), origin: 'saved' },
      { ...technique('startup_one'), origin: 'configuration' },
      { ...technique('temporary_one'), origin: 'temporary' },
    ]))
    render(tree())
    const table = await screen.findByRole('table', { name: 'Registered techniques' })
    expect(within(table).queryByText(/^(Saved|From configuration|Temporary)$/)).not.toBeInTheDocument()
    const identityOf = async (name: string): Promise<string> => {
      await user.click(within(table).getByRole('button', { name: `Identity for ${name}` }))
      return within(table).getByRole('region', { name: `Identity for ${name}` }).textContent ?? ''
    }

    expect(await identityOf('saved_one')).toMatch(/^saved_technique\n\{/)
    expect(await identityOf('startup_one')).toMatch(/^from_configuration\n\{/)
    expect(await identityOf('temporary_one')).toMatch(/^temporary_technique\n\{/)
    const deletes = within(table).getAllByRole('button', { name: /^Delete technique/ })
    expect(deletes.map((button) => button.getAttribute('aria-label')))
      .toEqual(['Delete technique saved_one', 'Delete technique startup_one', 'Delete technique temporary_one'])
    // Delete is an icon in each row's last cell, under an Actions header, as in the other registry tables.
    expect(deletes.every((button) => button.closest('td') === button.closest('tr')?.lastElementChild)).toBe(true)
    expect(deletes.every((button) => button.textContent === '')).toBe(true)
    expect(within(table).getByRole('columnheader', { name: 'Actions' })).toBeInTheDocument()
  })

  it('creates a Temporary technique when a converter it uses is Temporary', async () => {
    converters.listConverters.mockResolvedValue({ items: [
      { converter_id: 'b64', origin: 'configuration',
        identifier: { class_name: 'Base64Converter', class_module: 'pyrit.converter', hash: 'b64', pyrit_version: '1' } },
      { converter_id: 'rot13', origin: 'temporary',
        identifier: { class_name: 'ROT13Converter', class_module: 'pyrit.converter', hash: 'rot13', pyrit_version: '1' } },
    ] })
    techniques.checkSaveability.mockImplementation(async (request) => ({
      not_saveable_reason: request.request_converters?.includes('rot13')
        ? "Uses temporary converter 'rot13', which won't exist after a restart."
        : null,
    }))
    render(tree())
    const user = await openCreate()
    const name = screen.getByRole('textbox', { name: 'Registry name' })
    await user.type(name, 'encoded')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')
    await user.click(screen.getByRole('combobox', { name: 'Request converters' }))
    await user.click(screen.getByTestId('converter-option-b64'))
    expect(await screen.findByRole('button', { name: 'Save technique' })).toBeEnabled()
    await user.click(screen.getByRole('combobox', { name: 'Request converters' }))
    await user.click(screen.getByTestId('converter-option-rot13'))

    expect(await screen.findByText("This technique can't be saved")).toBeInTheDocument()
    expect(screen.getByText(/Uses temporary converter 'rot13', which won't exist after a restart\. A Temporary technique is gone after the backend restarts or is reinitialized\./)).toBeInTheDocument()
    // The saved-name rule doesn't apply to a Temporary technique, so it takes a name the rule refuses.
    await user.clear(name)
    await user.type(name, 'Encoded')
    expect(screen.queryByText(/Use lowercase letters/)).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Create as Temporary' }))
    await waitFor(() => expect(techniques.createTechnique).toHaveBeenCalledTimes(1))
    expect(techniques.createTechnique.mock.calls[0][0]).toMatchObject({
      name: 'Encoded', request_converters: ['b64', 'rot13'], persist: false,
    })
  })

  it('keeps the warning in place and decides nothing while edited values are checked again', async () => {
    const refusal = "Uses temporary converter 'rot13', which won't exist after a restart."
    const checks = holdTemporaryConverterChecks()
    render(tree())
    const user = await openTemporaryConverterTechnique()
    await waitFor(() => expect(checks).toHaveLength(1))
    await act(async () => { checks[0].resolve({ not_saveable_reason: refusal }) })
    expect(screen.getByRole('status')).toHaveTextContent(`This technique can't be saved${refusal}`)
    // A Temporary technique takes a name the saved-name rule refuses.
    const name = screen.getByRole('textbox', { name: 'Registry name' })
    await user.clear(name)
    await user.type(name, 'Encoded')

    await user.type(screen.getByRole('spinbutton', { name: 'max_attempts_on_failure' }), '1')

    // The last answer stays in view while the new values are checked, but it doesn't decide how they're created.
    expect(screen.getByRole('status')).toHaveTextContent(`Checking whether this technique can be saved...${refusal}`)
    const checking = screen.getByRole('button', { name: 'Checking...' })
    expect(checking).toHaveAttribute('aria-disabled', 'true')
    expect(screen.queryByText(/Use lowercase letters/)).not.toBeInTheDocument()
    await user.click(checking)
    expect(techniques.createTechnique).not.toHaveBeenCalled()
    await waitFor(() => expect(checks).toHaveLength(2))
    await act(async () => { checks[1].resolve({ not_saveable_reason: refusal }) })
    expect(screen.getByRole('status')).toHaveTextContent(`This technique can't be saved${refusal}`)
    expect(screen.queryByText(/Use lowercase letters/)).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Create as Temporary' }))
    await waitFor(() => expect(techniques.createTechnique).toHaveBeenCalledTimes(1))
    expect(techniques.createTechnique.mock.calls[0][0]).toMatchObject({ name: 'Encoded', persist: false })
  })

  it('stops checking again when a recheck after a refusal fails, so saving reports its own refusal', async () => {
    const checks = holdTemporaryConverterChecks()
    render(tree())
    const user = await openTemporaryConverterTechnique()
    await waitFor(() => expect(checks).toHaveLength(1))
    await act(async () => { checks[0].resolve({ not_saveable_reason: 'Refused.' }) })
    await user.type(screen.getByRole('spinbutton', { name: 'max_attempts_on_failure' }), '1')
    expect(screen.getByRole('status')).toHaveTextContent('Checking whether this technique can be saved...Refused.')

    await waitFor(() => expect(checks).toHaveLength(2))
    await act(async () => { checks[1].reject(new Error('Network Error')) })

    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    await waitFor(() => expect(techniques.createTechnique).toHaveBeenCalledTimes(1))
    expect(techniques.createTechnique.mock.calls[0][0]).toMatchObject({
      name: 'encoded', params: { max_attempts_on_failure: 1 }, request_converters: ['rot13'], persist: true,
    })
  })

  it("doesn't show one attack type's refusal while another type is checked", async () => {
    const checks = holdTemporaryConverterChecks()
    render(tree())
    const user = await openTemporaryConverterTechnique()
    await waitFor(() => expect(checks).toHaveLength(1))
    await act(async () => { checks[0].resolve({ not_saveable_reason: 'Refused.' }) })
    expect(screen.getByRole('status')).toHaveTextContent("This technique can't be saved")

    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'RedTeamingAttack')

    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Checking...' })).toHaveAttribute('aria-disabled', 'true')
  })

  it('creates a Temporary technique when its adversarial target is Temporary', async () => {
    targets.listTargets.mockResolvedValue({
      items: [makeTarget({ target_registry_name: 'local', origin: 'temporary' })], pagination: { limit: 200, has_more: false },
    })
    techniques.checkSaveability.mockImplementation(async (request) => ({
      not_saveable_reason: request.adversarial_chat === 'local'
        ? "Uses temporary target 'local', which won't exist after a restart."
        : null,
    }))
    render(tree())
    const user = await openCreate()
    await user.type(screen.getByRole('textbox', { name: 'Registry name' }), 'adversarial')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'RedTeamingAttack')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Adversarial target' }), 'local')

    expect(await screen.findByText(/Uses temporary target 'local', which won't exist after a restart\./)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Create as Temporary' }))
    await waitFor(() => expect(techniques.createTechnique).toHaveBeenCalledTimes(1))
    expect(techniques.createTechnique.mock.calls[0][0]).toMatchObject({ adversarial_chat: 'local', persist: false })
  })

  it('asks the backend whether the technique can be saved', async () => {
    render(tree())
    const user = await openCreate()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')
    await user.click(screen.getByRole('combobox', { name: 'Request converters' }))
    await user.click(screen.getByTestId('converter-option-b64'))

    await waitFor(() => expect(techniques.checkSaveability).toHaveBeenLastCalledWith(
      { type: 'PromptSendingAttack', params: {}, request_converters: ['b64'], response_converters: [] },
      expect.anything(),
    ))
    expect(await screen.findByRole('button', { name: 'Save technique' })).toBeInTheDocument()
  })

  it('keeps offering Save when the saveability check fails', async () => {
    techniques.checkSaveability.mockRejectedValue(new Error('Network Error'))
    render(tree())
    const user = await openCreate()
    await user.type(screen.getByRole('textbox', { name: 'Registry name' }), 'offline')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')
    await waitFor(() => expect(techniques.checkSaveability).toHaveBeenCalled())

    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    await waitFor(() => expect(techniques.createTechnique).toHaveBeenCalledTimes(1))
    expect(techniques.createTechnique.mock.calls[0][0]).toMatchObject({ name: 'offline', persist: true })
  })

  it('offers a Temporary technique when the server refuses to save it, until a value changes', async () => {
    techniques.createTechnique.mockRejectedValueOnce(axiosError(400, {
      type: '/errors/not-saveable',
      detail: 'Refused. It can still be created without saving it.',
      not_saveable_reason: 'Refused.',
    }))
    render(tree())
    const user = await openCreate()
    await user.type(screen.getByRole('textbox', { name: 'Registry name' }), 'refused')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))

    // The cause and the Temporary note, each once.
    expect(await screen.findByRole('status')).toHaveTextContent(
      'Refused. A Temporary technique is gone after the backend restarts or is reinitialized.',
    )
    expect(screen.queryByText(/It can still be created without saving it/)).not.toBeInTheDocument()
    expect(techniques.createTechnique.mock.calls[0][0]).toMatchObject({ persist: true })
    await user.type(screen.getByRole('spinbutton', { name: 'max_attempts_on_failure' }), '1')
    expect(screen.queryByText(/Refused\./)).not.toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    await waitFor(() => expect(techniques.createTechnique).toHaveBeenCalledTimes(2))
    expect(techniques.createTechnique.mock.calls[1][0]).toMatchObject({
      name: 'refused', params: { max_attempts_on_failure: 1 }, persist: true,
    })
  })

  it('creates the refused technique as Temporary when asked', async () => {
    techniques.createTechnique.mockRejectedValueOnce(
      axiosError(400, { type: '/errors/not-saveable', detail: 'Refused. It can still be created without saving it.' }),
    )
    render(tree())
    const user = await openCreate()
    await user.type(screen.getByRole('textbox', { name: 'Registry name' }), 'refused')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))

    await waitFor(() => expect(techniques.createTechnique).toHaveBeenCalledTimes(2))
    expect(techniques.createTechnique.mock.calls[1][0]).toMatchObject({ name: 'refused', persist: false })
  })

  it('shows a taken name on the name field and needs a lowercase name to save', async () => {
    const taken = "Technique 'first' already exists (names are case-insensitive)"
    techniques.createTechnique.mockRejectedValueOnce(
      axiosError(409, { detail: taken, errors: [{ field: 'body.name', message: taken }] }),
    )
    render(tree())
    const user = await openCreate()
    const name = screen.getByRole('textbox', { name: 'Registry name' })
    await user.type(name, 'First')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')

    // Once the check says it can be saved, the rule is given once, by the error, then the field's help.
    expect(await screen.findByRole('button', { name: 'Save technique' })).toBeDisabled()
    expect(name).toHaveAccessibleDescription(
      'Use lowercase letters, digits and underscores, starting with a letter (max 64 characters). '
        + 'A unique name used to find and reuse this technique. Adding a technique does not run an attack.',
    )
    await user.clear(name)
    await user.type(name, 'first')
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    expect(await screen.findByText("Technique 'first' already exists (names are case-insensitive)")).toBeInTheDocument()
    expect(await screen.findByRole('button', { name: 'Save technique' })).toBeDisabled()
    await user.type(name, '_2')
    expect(screen.queryByText("Technique 'first' already exists (names are case-insensitive)")).not.toBeInTheDocument()
    expect(await screen.findByRole('button', { name: 'Save technique' })).toBeEnabled()
  })

  it('shows a taken tag on Tags and lets it be changed and saved again', async () => {
    const taken = "Tag 'first' conflicts with a technique name"
    techniques.createTechnique.mockRejectedValueOnce(
      axiosError(409, { detail: taken, errors: [{ field: 'body.tags', message: taken }] }),
    )
    render(tree())
    const user = await openCreate()
    const name = screen.getByRole('textbox', { name: 'Registry name' })
    await user.type(name, 'fresh')
    const tags = screen.getByRole('textbox', { name: 'Tags' })
    await user.type(tags, 'first')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))
    await waitFor(() => expect(tags).toHaveAccessibleDescription(expect.stringContaining(taken)))
    expect(tags).toHaveAttribute('aria-invalid', 'true')
    expect(name).not.toHaveAccessibleDescription(expect.stringContaining(taken))
    expect(name).not.toHaveAttribute('aria-invalid', 'true')
    expect(await screen.findByRole('button', { name: 'Save technique' })).toBeDisabled()

    await user.clear(tags)
    await user.type(tags, 'single_turn')
    expect(screen.queryByText(taken)).not.toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))

    await waitFor(() => expect(techniques.createTechnique).toHaveBeenCalledTimes(2))
    expect(techniques.createTechnique.mock.calls[1][0]).toMatchObject({ name: 'fresh', tags: ['single_turn'] })
  })

  it('shows a conflict that names no field above the form', async () => {
    const taken = "The technique name or tag 'fresh' is taken."
    techniques.createTechnique.mockRejectedValueOnce(axiosError(409, { detail: taken }))
    render(tree())
    const user = await openCreate()
    const name = screen.getByRole('textbox', { name: 'Registry name' })
    await user.type(name, 'fresh')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Attack type' }), 'PromptSendingAttack')
    await user.click(await screen.findByRole('button', { name: 'Save technique' }))

    expect(await screen.findByRole('alert')).toHaveTextContent(taken)
    expect(name).not.toHaveAccessibleDescription(expect.stringContaining(taken))
  })
})
