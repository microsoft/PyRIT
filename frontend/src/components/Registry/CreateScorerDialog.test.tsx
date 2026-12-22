import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { scorersApi } from '@/services/api'
import { listRegisteredScorers } from '@/services/scorerRegistry'
import { listRegisteredTargets } from '@/services/targetRegistry'
import { makeTarget } from '@/test-utils/targetFixtures'
import type { ScorerInstance, ScorerTypeEntry } from '@/types'

import CreateScorerDialog from './CreateScorerDialog'
import ScorerRegistry from './ScorerRegistry'

jest.mock('@/services/api', () => ({ scorersApi: { listTypes: jest.fn(), createScorer: jest.fn() } }))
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

describe('CreateScorerDialog', () => {
  const onClose = jest.fn()
  const onCreated = jest.fn()
  beforeEach(() => {
    jest.clearAllMocks()
    jest.mocked(listRegisteredTargets).mockResolvedValue([judgeTarget])
    jest.mocked(listRegisteredScorers).mockResolvedValue([hasYes])
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [local] })
    jest.mocked(scorersApi.createScorer).mockResolvedValue({ scorer_registry_name: 'local', identifier: { class_name: 'SubStringScorer', class_module: 'pyrit.score', hash: 'local-hash' } })
  })

  it('creates a local scorer from an empty registry and refreshes the list', async () => {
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
    await user.click(screen.getByRole('button', { name: 'Create' }))
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1))
    expect(scorersApi.createScorer).toHaveBeenCalledWith({ type: 'SubStringScorer', name: 'sub_string_scorer', params: { substring: 'unsafe', categories: ['harm', 'risk'] }, register: true, persist: false })
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(screen.getByRole('button', { name: 'New Scorer' })).toHaveFocus()
  })

  it('sends text parameters exactly as entered', async () => {
    const user = userEvent.setup()
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    await user.type(screen.getByRole('textbox', { name: /registry name/i }), 'local')
    await user.type(screen.getByRole('textbox', { name: /substring/i }), ' no ')
    await user.click(screen.getByRole('button', { name: 'Create' }))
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
    await user.click(screen.getByRole('button', { name: 'Create' }))
    expect(await screen.findByText('Required')).toBeVisible()
    expect(scorersApi.createScorer).not.toHaveBeenCalled()
    await user.selectOptions(screen.getByRole('combobox', { name: /chat_target/i }), 'judge (gpt-4o)')
    await user.click(screen.getByRole('button', { name: 'Create' }))
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1))
    expect(scorersApi.createScorer).toHaveBeenCalledWith({
      type: 'StrongRejectScorer', name: 'strong_reject_scorer', params: { chat_target: 'judge' }, register: true, persist: false,
    })
  })

  it('leaves an optional target to the backend and shows its error', async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [judge] })
    jest.mocked(scorersApi.createScorer).mockRejectedValueOnce(new Error('A chat_target must be provided.'))
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SelfAskRefusalScorer')
    expect(screen.queryByRole('combobox', { name: /trace_source/i })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Create' }))
    expect(await screen.findByText('A chat_target must be provided.')).toBeVisible()
    expect(scorersApi.createScorer).toHaveBeenCalledWith(expect.objectContaining({ params: {} }))
    expect(screen.queryByText('Required')).not.toBeInTheDocument()
    await user.selectOptions(screen.getByRole('combobox', { name: /chat_target/i }), 'judge (gpt-4o)')
    await user.click(screen.getByRole('button', { name: 'Create' }))
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1))
    expect(scorersApi.createScorer).toHaveBeenLastCalledWith(expect.objectContaining({ params: { chat_target: 'judge' } }))
  })

  it('creates a wrapper scorer around a registered scorer', async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [local, inverter] })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'TrueFalseInverterScorer')
    await user.click(screen.getByRole('button', { name: 'Create' }))
    expect(await screen.findByText('Required')).toBeVisible()
    expect(scorersApi.createScorer).not.toHaveBeenCalled()
    await user.selectOptions(screen.getByRole('combobox', { name: /^scorer(?! type)/i }), 'has_yes (SubStringScorer)')
    await user.click(screen.getByRole('button', { name: 'Create' }))
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1))
    expect(scorersApi.createScorer).toHaveBeenCalledWith({
      type: 'TrueFalseInverterScorer', name: 'true_false_inverter_scorer', params: { scorer: 'has_yes' }, register: true, persist: false,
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
    await user.click(screen.getByRole('button', { name: 'Create' }))
    expect(await screen.findByText('Required')).toBeVisible()
    expect(screen.getByRole('textbox', { name: /substring/i })).toHaveAttribute('aria-invalid', 'true')
    expect(scorersApi.createScorer).not.toHaveBeenCalled()
    await user.type(screen.getByRole('textbox', { name: /substring/i }), ' ')
    await user.click(screen.getByRole('button', { name: 'Create' }))
    expect(scorersApi.createScorer).not.toHaveBeenCalled()
    await user.clear(screen.getByRole('textbox', { name: /substring/i }))
    await user.type(screen.getByRole('textbox', { name: /substring/i }), 'unsafe')
    await user.click(screen.getByRole('button', { name: 'Create' }))
    expect(await screen.findByText('Name already registered')).toBeVisible()
    expect(screen.getByRole('textbox', { name: /substring/i })).toHaveValue('unsafe')
    expect(onClose).not.toHaveBeenCalled()
    await user.click(screen.getByRole('button', { name: 'Create' }))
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
    await user.click(screen.getByRole('button', { name: 'Create' }))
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
    expect(screen.getByRole('button', { name: 'Create' })).toBeDisabled()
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
    await user.dblClick(screen.getByRole('button', { name: 'Create' }))
    expect(scorersApi.createScorer).toHaveBeenCalledTimes(1)
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeDisabled()
    view.unmount()
    await act(async () => { resolve({ scorer_registry_name: 'local', identifier: { class_name: 'SubStringScorer', class_module: 'pyrit.score', hash: 'local-hash' } }) })
    expect(onCreated).not.toHaveBeenCalled()
    expect(onClose).not.toHaveBeenCalled()
  })

  it('prefills an unused name from the type, shows field errors and leaves the name rule to the server', async () => {
    const user = userEvent.setup()
    jest.mocked(listRegisteredScorers).mockResolvedValue([hasYes, { ...hasYes, scorer_registry_name: 'sub_string_scorer' }])
    jest.mocked(scorersApi.createScorer).mockRejectedValueOnce(new Error('Invalid registry name'))
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.click(await screen.findByRole('button', { name: 'Create' }))
    expect(screen.getByText('Choose a scorer type')).toBeVisible()
    await user.selectOptions(screen.getByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    const name = screen.getByRole('textbox', { name: /registry name/i })
    expect(name).toHaveValue('sub_string_scorer_2')
    await user.clear(name)
    await user.type(screen.getByRole('textbox', { name: /substring/i }), 'unsafe')
    await user.click(screen.getByRole('button', { name: 'Create' }))
    expect(screen.getByText('Enter a registry name')).toBeVisible()
    expect(scorersApi.createScorer).not.toHaveBeenCalled()
    await user.type(name, 'bad name')
    await user.click(screen.getByRole('button', { name: 'Create' }))
    expect(await screen.findByText('Invalid registry name')).toBeVisible()
    expect(scorersApi.createScorer).toHaveBeenCalledWith(expect.objectContaining({ name: 'bad name' }))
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
    await user.click(screen.getByRole('button', { name: 'Create' }))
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
    await user.click(screen.getByRole('button', { name: 'Create' }))
    await waitFor(() => expect(scorersApi.createScorer).toHaveBeenCalledWith(expect.objectContaining({ params: {} })))
  })

  it('creates parameterless scorers', async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [{ ...local, parameters: [] }] })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    await user.type(screen.getByRole('textbox', { name: /registry name/i }), 'local')
    await user.click(screen.getByRole('button', { name: 'Create' }))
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
