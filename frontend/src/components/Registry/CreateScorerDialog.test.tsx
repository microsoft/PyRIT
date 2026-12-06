import { act, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { scorersApi } from '@/services/api'
import type { ScorerTypeEntry } from '@/types'

import CreateScorerDialog from './CreateScorerDialog'
import ScorerRegistry from './ScorerRegistry'

jest.mock('@/services/api', () => ({ scorersApi: { listTypes: jest.fn(), createScorer: jest.fn() } }))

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

describe('CreateScorerDialog', () => {
  const onClose = jest.fn()
  const onCreated = jest.fn()
  beforeEach(() => {
    jest.clearAllMocks()
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [local] })
    jest.mocked(scorersApi.createScorer).mockResolvedValue({ scorer_registry_name: 'local', identifier: { class_name: 'SubStringScorer', class_module: 'pyrit.score', hash: 'local-hash' } })
  })

  it('creates a local scorer from an empty registry and refreshes the list', async () => {
    const user = userEvent.setup()
    render(<TestWrapper><UserPreferencesProvider accountKey="alice">
      <ScorerRegistry scorers={[]} loading={false} error={null} onRefresh={onCreated} />
    </UserPreferencesProvider></TestWrapper>)
    await user.click(screen.getByRole('button', { name: 'Create your first scorer' }))
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    await user.type(screen.getByRole('textbox', { name: /substring/i }), 'unsafe')
    expect(screen.getByRole('textbox', { name: /registry name/i })).toHaveValue('SubStringScorer')
    expect(screen.queryByRole('textbox', { name: /validator/i })).not.toBeInTheDocument()
    expect(screen.queryByRole('checkbox', { name: /empty list/i })).not.toBeInTheDocument()
    await user.type(screen.getByRole('textbox', { name: /categories/i }), 'harm, risk')
    await user.click(screen.getByRole('button', { name: 'Create' }))
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1))
    expect(scorersApi.createScorer).toHaveBeenCalledWith({ type: 'SubStringScorer', name: 'SubStringScorer', params: { substring: 'unsafe', categories: ['harm', 'risk'] }, register: true, persist: false })
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(screen.getByRole('button', { name: 'Create scorer' })).toHaveFocus()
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

  it('hides LLM scorers and types with required unsupported parameters', async () => {
    jest.mocked(scorersApi.listTypes).mockResolvedValue({ items: [local,
      { ...local, scorer_type: 'LlmJudge', is_llm_based: true },
      { ...local, scorer_type: 'Wrapper', parameters: [{ name: 'scorer', type_name: 'Scorer', required: true, reference_type: 'scorer' }] },
      { ...local, scorer_type: 'Validator', parameters: [{ name: 'validator', type_name: 'ScorerValidator', required: true }] },
      { ...local, scorer_type: 'Nested', parameters: [{ name: 'condition', type_name: 'Condition', required: true, variants: {} }] },
    ] })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await screen.findByRole('option', { name: 'SubStringScorer' })
    for (const name of ['LlmJudge', 'Wrapper', 'Validator', 'Nested']) {
      expect(screen.queryByRole('option', { name })).not.toBeInTheDocument()
    }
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
    expect(await screen.findByText('No local scorer types can be configured here.')).toBeVisible()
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

  it('prefills the name from the type, shows field errors and leaves the name rule to the server', async () => {
    const user = userEvent.setup()
    jest.mocked(scorersApi.createScorer).mockRejectedValueOnce(new Error('Invalid registry name'))
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.click(await screen.findByRole('button', { name: 'Create' }))
    expect(screen.getByText('Choose a scorer type')).toBeVisible()
    await user.selectOptions(screen.getByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    const name = screen.getByRole('textbox', { name: /registry name/i })
    expect(name).toHaveValue('SubStringScorer')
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
      { name: 'scorer', type_name: 'Scorer | None', reference_type: 'scorer', required: false },
    ] }] })
    render(<TestWrapper><CreateScorerDialog onClose={onClose} onCreated={onCreated} /></TestWrapper>)
    await user.selectOptions(await screen.findByRole('combobox', { name: /scorer type/i }), 'SubStringScorer')
    expect(screen.getByText('Match selected text')).toBeVisible()
    await user.type(screen.getByRole('textbox', { name: /registry name/i }), 'local')
    await user.selectOptions(screen.getByRole('combobox', { name: /match/i }), 'exact')
    await user.click(screen.getByRole('button', { name: 'Create' }))
    await waitFor(() => expect(scorersApi.createScorer).toHaveBeenCalledWith(expect.objectContaining({ params: { match: 'exact' } })))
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
