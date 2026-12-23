import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { scorersApi } from '@/services/api'
import { listRegisteredScorers } from '@/services/scorerRegistry'
import { listRegisteredTargets } from '@/services/targetRegistry'
import { makeTarget } from '@/test-utils/targetFixtures'
import type { SaveabilityResponse, ScorerInstance, ScorerTypeEntry } from '@/types'

import CreateScorerDialog from './CreateScorerDialog'
import ScorerRegistry from './ScorerRegistry'

jest.mock('@/services/api', () => ({ scorersApi: { listTypes: jest.fn(), createScorer: jest.fn(), checkSaveability: jest.fn() } }))
jest.mock('@/services/scorerRegistry', () => ({ listRegisteredScorers: jest.fn() }))
jest.mock('@/services/targetRegistry', () => ({ listRegisteredTargets: jest.fn() }))

const TestWrapper = ({ children }: { children: React.ReactNode }) => (
  <FluentProvider theme={webLightTheme}>{children}</FluentProvider>
)
const local: ScorerTypeEntry = {
  scorer_type: 'SubStringScorer', is_llm_based: false, supports_objective_scoring: true,
  parameters: [
    { name: 'substring', type_name: 'str', required: true },
    { name: 'categories', type_name: 'list[str] | None', is_list: true, required: false },
    { name: 'validator', type_name: 'ScorerValidator | None', required: false },
  ],
}
// The catalog lists SelfAskRefusalScorer's target as optional and StrongRejectScorer's as required.
const judge: ScorerTypeEntry = {
  scorer_type: 'SelfAskRefusalScorer', is_llm_based: true, supports_objective_scoring: true,
  parameters: [
    { name: 'chat_target', type_name: 'PromptChatTarget | None', reference_type: 'target', required: false },
    { name: 'trace_source', type_name: 'Source | None', reference_type: 'source', required: false },
  ],
}
const strictJudge: ScorerTypeEntry = {
  scorer_type: 'StrongRejectScorer', is_llm_based: true, supports_objective_scoring: false,
  parameters: [{ name: 'chat_target', type_name: 'PromptChatTarget', reference_type: 'target', required: true }],
}
const judgeTarget = makeTarget({ target_registry_name: 'judge', model_name: 'gpt-4o' })
const inverter: ScorerTypeEntry = {
  scorer_type: 'TrueFalseInverterScorer', is_llm_based: false, supports_objective_scoring: true,
  parameters: [{ name: 'scorer', type_name: 'TrueFalseScorer', reference_type: 'scorer', required: true }],
}
const hasYes: ScorerInstance = {
  scorer_registry_name: 'has_yes', display_type: 'SubStringScorer',
  identifier: { class_name: 'SubStringScorer', class_module: 'pyrit.score', hash: 'has-yes-hash' },
}

/** The button that saves the scorer; it says Checking... until the backend has said the values can be saved. */
async function saveButton(): Promise<HTMLElement> {
  return screen.findByRole('button', { name: 'Save Scorer' })
}

function axiosError(status: number, data: Record<string, unknown>): Error {
  return Object.assign(new Error('Request failed'), { isAxiosError: true, response: { status, data } })
}

describe('CreateScorerDialog', () => {
  const onClose = jest.fn()
  const onCreated = jest.fn()
  beforeEach(() => {
    jest.clearAllMocks()
    jest.mocked(listRegisteredTargets).mockResolvedValue([judgeTarget])
    jest.mocked(listRegisteredScorers).mockResolvedValue([hasYes])
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [local] })
    jest.mocked(scorersApi.checkSaveability).mockResolvedValue({ not_saveable_reason: null })
    jest.mocked(scorersApi.createScorer).mockResolvedValue({ scorer_registry_name: 'local', identifier: { class_name: 'SubStringScorer', class_module: 'pyrit.score', hash: 'local-hash' } })
  })

  it('saves a local scorer from an empty registry and refreshes the list', async () => {
    const user = userEvent.setup()
    render(<TestWrapper><UserPreferencesProvider accountKey="alice">
      <ScorerRegistry scorers={[]} loading={false} error={null} onRefresh={onCreated} />
    </UserPreferencesProvider></TestWrapper>)
    expect(screen.getByText('No Scorers Registered')).toBeVisible()
    await user.click(screen.getByRole('button', { name: 'Create First Scorer' }))
    expect(await screen.findByRole('dialog', { name: 'Add Scorer' })).toBeVisible()
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    await user.type(screen.getByRole('textbox', { name: /substring/i }), 'unsafe')
    expect(screen.getByRole('textbox', { name: /registry name/i })).toHaveValue('sub_string_scorer')
    expect(screen.queryByRole('textbox', { name: /validator/i })).not.toBeInTheDocument()
    expect(screen.queryByRole('checkbox', { name: /empty list/i })).not.toBeInTheDocument()
    await user.type(screen.getByRole('textbox', { name: /categories/i }), 'harm, risk')
    await user.click(await saveButton())
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1))
    expect(scorersApi.createScorer).toHaveBeenCalledWith({ type: 'SubStringScorer', name: 'sub_string_scorer', params: { substring: 'unsafe', categories: ['harm', 'risk'] }, register: true, persist: true })
    // The check gets what the save sends.
    expect(scorersApi.checkSaveability).toHaveBeenLastCalledWith(
      { type: 'SubStringScorer', params: { substring: 'unsafe', categories: ['harm', 'risk'] } }, expect.anything())
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(screen.getByRole('button', { name: 'New Scorer' })).toHaveFocus()
  })

  it('sends text parameters exactly as entered', async () => {
    const user = userEvent.setup()
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    await user.type(screen.getByRole('textbox', { name: /registry name/i }), 'local')
    await user.type(screen.getByRole('textbox', { name: /substring/i }), ' no ')
    await user.click(await saveButton())
    await waitFor(() => expect(scorersApi.createScorer).toHaveBeenCalledWith(expect.objectContaining({ params: { substring: ' no ' } })))
  })

  it('hides types with required unsupported parameters', async () => {
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [local, judge, inverter,
      { ...local, scorer_type: 'Composite', parameters: [{ name: 'scorers', type_name: 'list[TrueFalseScorer]', is_list: true, required: true, reference_type: 'scorer' }] },
      { ...local, scorer_type: 'Validator', parameters: [{ name: 'validator', type_name: 'ScorerValidator', required: true }] },
      { ...local, scorer_type: 'Nested', parameters: [{ name: 'condition', type_name: 'Condition', required: true, variants: {} }] },
    ] })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await screen.findByRole('option', { name: 'SubStringScorer' })
    expect(screen.getByRole('option', { name: 'SelfAskRefusalScorer' })).toBeInTheDocument()
    expect(screen.getByRole('option', { name: 'TrueFalseInverterScorer' })).toBeInTheDocument()
    for (const name of ['Composite', 'Validator', 'Nested']) {
      expect(screen.queryByRole('option', { name })).not.toBeInTheDocument()
    }
  })

  it('creates an LLM scorer with a registered target', async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [local, strictJudge] })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'StrongRejectScorer')
    await user.click(await saveButton())
    expect(await screen.findByText('Required')).toBeVisible()
    expect(scorersApi.createScorer).not.toHaveBeenCalled()
    await user.selectOptions(screen.getByRole('combobox', { name: /chat_target/i }), 'judge (gpt-4o)')
    await user.click(await saveButton())
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1))
    expect(scorersApi.createScorer).toHaveBeenCalledWith({
      type: 'StrongRejectScorer', name: 'strong_reject_scorer', params: { chat_target: 'judge' }, register: true, persist: true,
    })
  })

  it('leaves an optional target to the backend and shows its error', async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [judge] })
    jest.mocked(scorersApi.createScorer).mockRejectedValueOnce(new Error('A chat_target must be provided.'))
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SelfAskRefusalScorer')
    expect(screen.queryByRole('combobox', { name: /trace_source/i })).not.toBeInTheDocument()
    await user.click(await saveButton())
    expect(await screen.findByText('A chat_target must be provided.')).toBeVisible()
    expect(scorersApi.createScorer).toHaveBeenCalledWith(expect.objectContaining({ params: {} }))
    expect(screen.queryByText('Required')).not.toBeInTheDocument()
    await user.selectOptions(screen.getByRole('combobox', { name: /chat_target/i }), 'judge (gpt-4o)')
    await user.click(await saveButton())
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1))
    expect(scorersApi.createScorer).toHaveBeenLastCalledWith(expect.objectContaining({ params: { chat_target: 'judge' } }))
  })

  it('creates a wrapper scorer around a registered scorer', async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [local, inverter] })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'TrueFalseInverterScorer')
    await user.click(await saveButton())
    expect(await screen.findByText('Required')).toBeVisible()
    expect(scorersApi.createScorer).not.toHaveBeenCalled()
    await user.selectOptions(screen.getByRole('combobox', { name: /^scorer(?! type)/i }), 'has_yes (SubStringScorer)')
    await user.click(await saveButton())
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1))
    expect(scorersApi.createScorer).toHaveBeenCalledWith({
      type: 'TrueFalseInverterScorer', name: 'true_false_inverter_scorer', params: { scorer: 'has_yes' }, register: true, persist: true,
    })
  })

  it('says to create a scorer first when none is registered to wrap', async () => {
    const user = userEvent.setup()
    jest.mocked(listRegisteredScorers).mockResolvedValue([])
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [inverter] })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'TrueFalseInverterScorer')
    expect(screen.getByText('No scorers are registered. Create one first.')).toBeVisible()
    expect(screen.getAllByRole('option', { name: /registered scorer/i })).toHaveLength(1)
  })

  it('says to add a target when none is registered', async () => {
    const user = userEvent.setup()
    jest.mocked(listRegisteredTargets).mockResolvedValue([])
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [judge] })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SelfAskRefusalScorer')
    expect(screen.getByText('No targets are registered. Add one on the Targets tab first.')).toBeVisible()
    expect(screen.getAllByRole('option', { name: /registered target/i })).toHaveLength(1)
  })

  it('shows the catalog error when targets cannot be loaded', async () => {
    jest.mocked(listRegisteredTargets).mockRejectedValueOnce(new Error('Targets unavailable'))
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    expect(await screen.findByText('Targets unavailable')).toBeVisible()
    expect(screen.getByRole('button', { name: 'Retry' })).toBeEnabled()
  })

  it('validates required inputs and preserves the form after a server error', async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.createScorer).mockRejectedValueOnce(new Error('Name already registered'))
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    await user.type(screen.getByRole('textbox', { name: /registry name/i }), 'local')
    await user.click(await saveButton())
    expect(await screen.findByText('Required')).toBeVisible()
    expect(screen.getByRole('textbox', { name: /substring/i })).toHaveAttribute('aria-invalid', 'true')
    expect(scorersApi.createScorer).not.toHaveBeenCalled()
    await user.type(screen.getByRole('textbox', { name: /substring/i }), ' ')
    await user.click(await saveButton())
    expect(scorersApi.createScorer).not.toHaveBeenCalled()
    await user.clear(screen.getByRole('textbox', { name: /substring/i }))
    await user.type(screen.getByRole('textbox', { name: /substring/i }), 'unsafe')
    await user.click(await saveButton())
    expect(await screen.findByText('Name already registered')).toBeVisible()
    expect(screen.getByRole('textbox', { name: /substring/i })).toHaveValue('unsafe')
    expect(onClose).not.toHaveBeenCalled()
    await user.click(await saveButton())
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1))
    expect(scorersApi.createScorer).toHaveBeenLastCalledWith(expect.objectContaining({ params: { substring: 'unsafe' } }))
  })

  it('clears old parameters when switching type and serializes lists, zero and false', async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [local, { ...local, scorer_type: 'Other', parameters: [
      { name: 'threshold', type_name: 'float', required: true },
      { name: 'words', type_name: 'list[str]', is_list: true, required: true },
      { name: 'strict', type_name: 'bool', required: false, default: 'True' },
    ] }] })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    const select = await screen.findByRole('combobox', { name: /scorer type/i })
    await user.selectOptions(select, 'SubStringScorer')
    await user.type(screen.getByRole('textbox', { name: /substring/i }), 'discard')
    await user.selectOptions(select, 'Other')
    expect(screen.getByRole('option', { name: 'Use default (True)' })).toBeInTheDocument()
    expect(screen.queryByText(/^Defaults to/)).not.toBeInTheDocument()
    await user.type(screen.getByRole('textbox', { name: /registry name/i }), 'local')
    await user.type(screen.getByRole('spinbutton', { name: /threshold/i }), '0')
    await user.type(screen.getByRole('textbox', { name: /words/i }), 'yes, no')
    await user.selectOptions(screen.getByRole('combobox', { name: /strict/i }), 'false')
    await user.click(await saveButton())
    await waitFor(() => expect(scorersApi.createScorer).toHaveBeenCalledWith(expect.objectContaining({ params: { threshold: 0, words: ['yes', 'no'], strict: false } })))
  })

  it('supports retrying a failed catalog request', async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.listTypes).mockRejectedValueOnce(new Error('Catalog unavailable'))
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    expect(await screen.findByText('Catalog unavailable')).toBeVisible()
    await user.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByRole('option', { name: 'SubStringScorer' })).toBeVisible()
  })

  it('shows an actionable empty catalog state', async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [] })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    expect(await screen.findByText('No scorer types can be configured here.')).toBeVisible()
    expect(await saveButton()).toHaveAttribute('aria-disabled', 'true')
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it('prevents duplicate submission and ignores completion after unmount', async () => {
    const user = userEvent.setup()
    let resolve!: (value: Awaited<ReturnType<typeof scorersApi.createScorer>>) => void
    jest.mocked(scorersApi.createScorer).mockReturnValueOnce(new Promise((done) => { resolve = done }))
    const view = render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    await user.type(screen.getByRole('textbox', { name: /registry name/i }), 'local')
    await user.type(screen.getByRole('textbox', { name: /substring/i }), 'unsafe')
    await user.dblClick(await saveButton())
    expect(scorersApi.createScorer).toHaveBeenCalledTimes(1)
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeDisabled()
    view.unmount()
    await act(async () => { resolve({ scorer_registry_name: 'local', identifier: { class_name: 'SubStringScorer', class_module: 'pyrit.score', hash: 'local-hash' } }) })
    expect(onCreated).not.toHaveBeenCalled()
    expect(onClose).not.toHaveBeenCalled()
  })

  it('prefills an unused name from the type and refuses a name a saved scorer cannot have', async () => {
    const user = userEvent.setup()
    jest.mocked(listRegisteredScorers).mockResolvedValue([hasYes, { ...hasYes, scorer_registry_name: 'sub_string_scorer' }])
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.click(await saveButton())
    expect(screen.getByText('Choose a scorer type')).toBeVisible()
    await user.selectOptions(screen.getByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    const name = screen.getByRole('textbox', { name: /registry name/i })
    expect(name).toHaveValue('sub_string_scorer_2')
    await user.clear(name)
    await user.type(screen.getByRole('textbox', { name: /substring/i }), 'unsafe')
    await user.click(await saveButton())
    expect(screen.getByText('Enter a registry name')).toBeVisible()
    expect(scorersApi.createScorer).not.toHaveBeenCalled()
    await user.type(name, 'bad name')
    expect(screen.getByText(/^Use lowercase letters, digits and underscores/)).toBeVisible()
    await user.click(await saveButton())
    expect(name).toHaveFocus()
    expect(scorersApi.createScorer).not.toHaveBeenCalled()
    await user.clear(name)
    await user.type(name, 'good_name')
    await user.click(await saveButton())
    await waitFor(() => expect(scorersApi.createScorer).toHaveBeenCalledWith(expect.objectContaining({ name: 'good_name' })))
  })

  it('creates a Temporary scorer with the reason when it cannot be saved, leaving its name to the server', async () => {
    const user = userEvent.setup()
    const reason = "Uses temporary target 'judge', which won't exist after a restart."
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [strictJudge] })
    jest.mocked(scorersApi.checkSaveability).mockResolvedValue({ not_saveable_reason: reason })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'StrongRejectScorer')
    const name = screen.getByRole('textbox', { name: /registry name/i })
    await user.clear(name)
    await user.type(name, 'My-Judge')
    expect(screen.getByText(/^Use lowercase letters/)).toBeVisible()
    await user.selectOptions(screen.getByRole('combobox', { name: /chat_target/i }), 'judge (gpt-4o)')

    const create = await screen.findByRole('button', { name: 'Create as Temporary' })
    const warning = screen.getByText("This scorer can't be saved").closest('[role="status"]')
    expect(warning).toHaveTextContent(reason)
    expect(warning).toHaveTextContent('A Temporary scorer is gone after the backend restarts or is reinitialized.')
    // Only a saved name has to follow the saved-name rule.
    expect(screen.queryByText(/^Use lowercase letters/)).not.toBeInTheDocument()
    await user.click(create)
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1))
    expect(scorersApi.createScorer).toHaveBeenCalledWith({
      type: 'StrongRejectScorer', name: 'My-Judge', params: { chat_target: 'judge' }, register: true, persist: false,
    })
  })

  it("doesn't send a typed secret until the scorer is created", async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [{
      scorer_type: 'SecretDisclosureScorer', is_llm_based: false, supports_objective_scoring: false,
      parameters: [{ name: 'secret', type_name: 'str | None', required: false, sensitive: true }],
    }] })
    jest.mocked(scorersApi.checkSaveability).mockResolvedValue({ not_saveable_reason: "Saved entries can't hold credentials ('secret')." })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SecretDisclosureScorer')
    await user.type(screen.getByLabelText('secret'), 'RECOVERY9731')

    await user.click(await screen.findByRole('button', { name: 'Create as Temporary' }))
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1))
    expect(scorersApi.checkSaveability).toHaveBeenCalled()
    for (const [request] of jest.mocked(scorersApi.checkSaveability).mock.calls) {
      expect([{}, { secret: '***' }]).toContainEqual(request.params)
    }
    expect(scorersApi.createScorer).toHaveBeenCalledWith(expect.objectContaining({ params: { secret: 'RECOVERY9731' }, persist: false }))
  })

  it('creates nothing while the backend checks the values', async () => {
    const user = userEvent.setup()
    let answer!: (value: SaveabilityResponse) => void
    jest.mocked(scorersApi.checkSaveability).mockReturnValue(new Promise((done) => { answer = done }))
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    await user.type(screen.getByRole('textbox', { name: /substring/i }), 'unsafe{Enter}')
    expect(screen.getByRole('button', { name: 'Checking...' })).toHaveAttribute('aria-disabled', 'true')
    await waitFor(() => expect(scorersApi.checkSaveability).toHaveBeenCalled())
    await user.click(screen.getByRole('button', { name: 'Checking...' }))
    expect(scorersApi.createScorer).not.toHaveBeenCalled()
    await act(async () => { answer({ not_saveable_reason: null }) })
    await user.click(await saveButton())
    await waitFor(() => expect(scorersApi.createScorer).toHaveBeenCalledWith(expect.objectContaining({ persist: true })))
  })

  it('offers a save the backend refuses as Temporary, and creates it only on another click', async () => {
    const user = userEvent.setup()
    const reason = "Saved entries can't hold credentials ('secret')."
    jest.mocked(scorersApi.createScorer).mockRejectedValueOnce(axiosError(400, {
      type: '/errors/not-saveable', detail: `${reason} It can still be created without saving it.`, not_saveable_reason: reason,
    }))
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    await user.type(screen.getByRole('textbox', { name: /substring/i }), 'unsafe')
    await user.click(await saveButton())
    const create = await screen.findByRole('button', { name: 'Create as Temporary' })
    expect(screen.getByRole('status')).toHaveTextContent(reason)
    expect(scorersApi.createScorer).toHaveBeenCalledTimes(1)
    expect(onClose).not.toHaveBeenCalled()
    await user.click(create)
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1))
    expect(scorersApi.createScorer).toHaveBeenLastCalledWith(expect.objectContaining({ params: { substring: 'unsafe' }, persist: false }))
  })

  it('shows a conflict from the backend and keeps the form', async () => {
    const user = userEvent.setup()
    const detail = "Target 'judge' was deleted while this was being saved, so it can't be saved now."
    jest.mocked(scorersApi.createScorer).mockRejectedValueOnce(axiosError(409, { detail }))
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    await user.type(screen.getByRole('textbox', { name: /substring/i }), 'unsafe')
    await user.click(await saveButton())
    expect(await screen.findByText(detail)).toBeVisible()
    expect(await saveButton()).toBeEnabled()
    expect(screen.getByRole('textbox', { name: /substring/i })).toHaveValue('unsafe')
    expect(onClose).not.toHaveBeenCalled()
  })

  it('supports enum choices and omits unsupported optional defaults', async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [{ ...local, description: 'Match selected text', parameters: [
      { name: 'match', type_name: "Literal['contains', 'exact']", choices: ['contains', 'exact'], required: true },
      { name: 'aggregator', type_name: 'Callable', required: false, default: 'aggregate' },
    ] }] })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    expect(screen.getByText('Match selected text')).toBeVisible()
    await user.type(screen.getByRole('textbox', { name: /registry name/i }), 'local')
    await user.selectOptions(screen.getByRole('combobox', { name: /match/i }), 'exact')
    await user.click(await saveButton())
    await waitFor(() => expect(scorersApi.createScorer).toHaveBeenCalledWith(expect.objectContaining({ params: { match: 'exact' } })))
  })

  it('offers an optional scorer reference and leaves it out when not set', async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [{ ...local, scorer_type: 'VideoTrueFalseScorer', parameters: [
      { name: 'audio_scorer', type_name: 'TrueFalseScorer | None', reference_type: 'scorer', required: false },
    ] }] })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'VideoTrueFalseScorer')
    const audioScorer = screen.getByRole('combobox', { name: /audio_scorer/i })
    expect(audioScorer).not.toBeRequired()
    expect(within(audioScorer).getByRole('option', { name: 'has_yes (SubStringScorer)' })).toBeInTheDocument()
    await user.click(await saveButton())
    await waitFor(() => expect(scorersApi.createScorer).toHaveBeenCalledWith(expect.objectContaining({ params: {} })))
  })

  it('creates parameterless scorers', async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [{ ...local, parameters: [] }] })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    await user.type(screen.getByRole('textbox', { name: /registry name/i }), 'local')
    await user.click(await saveButton())
    await waitFor(() => expect(scorersApi.createScorer).toHaveBeenCalledWith(expect.objectContaining({ params: {} })))
  })

  it('aborts loading when closed before the catalog arrives', async () => {
    let resolve!: (value: { items: ScorerTypeEntry[] }) => void
    jest.mocked(scorersApi.listTypes).mockReturnValueOnce(new Promise((done) => { resolve = done }))
    const view = render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    expect(screen.getByText('Loading scorer types')).toBeVisible()
    const signal = jest.mocked(scorersApi.listTypes).mock.calls[0]?.[0]
    view.unmount()
    expect(signal?.aborted).toBe(true)
    await act(async () => { resolve({ items: [local] }) })
    expect(onCreated).not.toHaveBeenCalled()
  })
})
