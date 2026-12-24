import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router'

import { makeScenario } from '@/test-utils/scenarioFixtures'
import { makeRunSize } from '@/test-utils/scenarioSuiteFixtures'
import type { RegisteredScenario, ScenarioRunSizeEstimateResponse } from '@/types'

import ScenarioModuleCard from './ScenarioModuleCard'
import type { ScenarioModuleGroup } from './scenarioModules'

function garakScenario(name: string, overrides: Partial<RegisteredScenario> = {}): RegisteredScenario {
  return makeScenario({ scenario_name: `garak.${name}`, module: 'garak', ...overrides })
}

function garakGroup(scenarios: RegisteredScenario[]): ScenarioModuleGroup {
  return { key: 'garak', title: 'Garak', description: 'Ports of garak probes.', scenarios }
}

function ConfigurePage() {
  const location = useLocation()
  return <output aria-label="Configure page">{`${location.pathname} ${JSON.stringify(location.state)}`}</output>
}

interface RenderOptions {
  scenarios?: RegisteredScenario[]
  open?: boolean
  estimatesLoading?: boolean
  onOpenChange?: (open: boolean) => void
}

function renderCard(group: ScenarioModuleGroup, options: RenderOptions = {}) {
  render(
    <FluentProvider theme={webLightTheme}>
      <MemoryRouter initialEntries={['/scanner/launch?open=garak']}>
        <Routes>
          <Route
            path="/scanner/launch"
            element={(
              <ScenarioModuleCard
                group={group}
                scenarios={options.scenarios ?? group.scenarios}
                open={options.open ?? true}
                onOpenChange={options.onOpenChange ?? jest.fn()}
                estimatesLoading={options.estimatesLoading ?? false}
                linkState={{ launchSearch: '?open=garak' }}
              />
            )}
          />
          <Route path="/scanner/launch/:scenarioName" element={<ConfigurePage />} />
        </Routes>
      </MemoryRouter>
    </FluentProvider>,
  )
}

function renderRow(scenario: RegisteredScenario, options: RenderOptions = {}): HTMLElement {
  renderCard(garakGroup([scenario]), options)
  return screen.getByTestId(`scenario-card-${scenario.scenario_name}`)
}

function withRunSize(runSize: Partial<ScenarioRunSizeEstimateResponse>): Partial<RegisteredScenario> {
  return { default_run_size: { ...makeRunSize(0), ...runSize } }
}

describe('ScenarioModuleCard', () => {
  beforeEach(() => {
    jest.clearAllMocks()
  })

  it('names the module, its scenario count, and its description while collapsed', async () => {
    const user = userEvent.setup()
    const onOpenChange = jest.fn()
    renderCard(garakGroup([garakScenario('encoding'), garakScenario('doctor')]), { open: false, onOpenChange })

    const toggle = screen.getByRole('button', { name: 'Garak 2 scenarios' })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(screen.getByRole('heading', { level: 3, name: 'Garak 2 scenarios' })).toBeInTheDocument()
    expect(screen.getByText('Ports of garak probes.')).toBeInTheDocument()
    expect(screen.queryByRole('table')).not.toBeInTheDocument()

    await user.click(toggle)
    expect(onOpenChange).toHaveBeenCalledWith(true)
  })

  it('counts a single scenario and the matches out of the module total', () => {
    const encoding = garakScenario('encoding')
    renderCard(garakGroup([encoding, garakScenario('doctor'), garakScenario('divergence')]), { scenarios: [encoding] })

    expect(screen.getByRole('button', { name: 'Garak 1 of 3 scenarios' })).toBeInTheDocument()
    expect(within(screen.getByRole('table', { name: 'Scenarios in Garak' })).getAllByRole('row')).toHaveLength(2)
  })

  it('renders the launch columns in order with the shared cell spacing', () => {
    const row = renderRow(garakScenario('encoding'))

    const headers = within(screen.getByRole('table', { name: 'Scenarios in Garak' })).getAllByRole('columnheader')
    expect(headers.map((header) => header.textContent)).toEqual([
      'Scenario / purpose',
      'Requirements',
      'Default datasets',
      'Default techniques',
    ])
    const cells = within(row).getAllByRole('cell')
    expect([...headers, ...cells].every((cell) => cell.classList.contains('scenario-catalog-cell-padding'))).toBe(true)
  })

  it('shows each scenario without its module prefix and the full id on hover', () => {
    const row = renderRow(garakScenario('encoding'))

    const link = within(row).getByRole('link', { name: 'encoding' })
    expect(link).toHaveAttribute('title', 'garak.encoding')
    expect(link).toHaveAttribute('href', '/scanner/launch/garak.encoding')
  })

  it('opens the encoded configure route carrying the Launch view', async () => {
    const user = userEvent.setup()
    renderCard({ key: 'other-scenarios', title: 'Other scenarios', description: '', scenarios: [
      makeScenario({ scenario_name: 'foundry/red_team_agent', module: null }),
    ] })

    await user.click(screen.getByRole('link', { name: 'foundry/red_team_agent' }))

    expect(screen.getByRole('status', { name: 'Configure page' })).toHaveTextContent(
      '/scanner/launch/foundry%2Fred_team_agent {"launchSearch":"?open=garak"}',
    )
  })

  it('renders Markdown descriptions and lets users expand long previews', async () => {
    const user = userEvent.setup()
    jest.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(60)
    jest.spyOn(HTMLElement.prototype, 'scrollHeight', 'get').mockReturnValue(120)
    const row = renderRow(garakScenario('markdown', { description_markdown: 'Tests **formatted text** and `code`.' }))

    expect(within(row).getByText('formatted text').tagName).toBe('STRONG')
    const expand = within(row).getByRole('button', { name: 'Expand row details for markdown' })
    await user.click(expand)
    expect(within(row).getByRole('button', { name: 'Collapse row details for markdown' }))
      .toHaveAttribute('aria-expanded', 'true')
    jest.restoreAllMocks()
  })

  it('does not show an expand control for a fully visible description', () => {
    jest.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(60)
    jest.spyOn(HTMLElement.prototype, 'scrollHeight', 'get').mockReturnValue(61)
    const row = renderRow(garakScenario('short'))

    expect(within(row).getByText('Red teams a target.')).toBeInTheDocument()
    expect(within(row).queryByRole('button', { name: /row details for short/ })).not.toBeInTheDocument()
    jest.restoreAllMocks()
  })

  it('lists only the dataset names while default estimates are calculated', () => {
    const scenario = garakScenario('pending', {
      default_datasets: ['population-a'],
      ...withRunSize({ dataset_size: { kind: 'indeterminate', detail: 'Population configuration is not available.' } }),
    })
    const row = renderRow(scenario, { estimatesLoading: true })

    expect(within(row).getByText('population-a')).toBeInTheDocument()
    expect(within(row).queryByText('Population configuration is not available.')).not.toBeInTheDocument()
  })

  it('waits for the estimate before saying a scenario has no default datasets', () => {
    const row = renderRow(garakScenario('undeclared', {
      default_datasets: [],
      ...withRunSize({ status: 'unavailable' }),
    }), { estimatesLoading: true })

    expect(within(row).getByText('Calculating...')).toBeInTheDocument()
    expect(within(row).queryByText('No default datasets')).not.toBeInTheDocument()
  })

  it('says default datasets are unavailable without an estimate', () => {
    const row = renderRow(garakScenario('undeclared', {
      default_datasets: [],
      ...withRunSize({ status: 'unavailable' }),
    }))

    expect(within(row).getByText('Default datasets unavailable')).toBeInTheDocument()
    expect(within(row).queryByText('No default datasets')).not.toBeInTheDocument()
  })

  it.each([true, false])('needs no estimate for a scenario that requires a dataset selection (loading: %s)', (loading) => {
    const row = renderRow(garakScenario('selected', {
      default_datasets: [],
      dataset_options: {
        mode: 'any', allowed_names: [], min_selected: 1, max_selected: null, per_dataset_limit: true, total_limit: true,
        supports_overrides: true, filters: false,
      },
      ...withRunSize({ status: 'unavailable' }),
    }), { estimatesLoading: loading })

    expect(within(row).getByText('No default datasets')).toBeInTheDocument()
  })

  it('lists the datasets only the estimate knows', () => {
    const row = renderRow(garakScenario('generated', {
      default_datasets: [],
      ...withRunSize({
        datasets: [{
          name: 'inline',
          kind: 'dataset',
          logical_seed_group_count: 1,
          selected_seed_group_count: 1,
          configured_caps: [],
          selection_note: null,
        }],
      }),
    }))

    expect(within(row).getByText('inline')).toBeInTheDocument()
  })

  it('shows configured limits and declared datasets rather than population counts', () => {
    const row = renderRow(garakScenario('compound', {
      default_datasets: ['population-a', 'population-b'],
      ...withRunSize({
        status: 'conditional',
        estimated_attack_count: null,
        components: [],
        dataset_size: { kind: 'bounded', value: 10 },
        datasets: [{
          name: 'population-a',
          kind: 'dataset',
          logical_seed_group_count: 100,
          selected_seed_group_count: 4,
          configured_caps: [],
          selection_note: null,
        }],
      }),
    }))

    expect(within(row).getByText('Up to 10 objectives')).toBeInTheDocument()
    expect(within(row).getByText('population-a · population-b')).toBeInTheDocument()
  })

  it('lists default techniques the way it lists datasets, without a run size', () => {
    const row = renderRow(garakScenario('jailbreak', {
      default_techniques: ['prompt_sending', 'jailbreak_system_prompt'],
      ...withRunSize({ estimated_attack_count: 42 }),
    }))

    expect(within(row).getByText('2 techniques')).toBeInTheDocument()
    expect(within(row).getByText('prompt_sending · jailbreak_system_prompt')).toBeInTheDocument()
    expect(within(row).queryByText(/42/)).not.toBeInTheDocument()
  })

  it('says when a scenario has no default techniques or datasets', () => {
    const row = renderRow(garakScenario('bare', { default_techniques: [], default_datasets: [] }))

    expect(within(row).getByText('No default techniques')).toBeInTheDocument()
    expect(within(row).getByText('No default datasets')).toBeInTheDocument()
  })

  it("lists what each part of a run requires and leaves out the baseline's requirements", () => {
    const requirement = (description: string) => ({ name: description, description })
    const row = renderRow(garakScenario('needy', {
      requirements: {
        seed_group: [requirement('ASSERT generation metadata'), requirement('policy taxonomy')],
        baseline_seed_group: [requirement('a stored user prompt')],
        objective_target: [requirement('multi-turn conversations')],
        objective_scorer: [requirement('true/false verdicts')],
        adversarial_chat: [requirement('editable history'), requirement('system prompts'), requirement('json output')],
        required_techniques: [requirement("the 'prompt_sending' technique")],
      },
    }))

    const requirements = within(row).getAllByRole('cell')[1]!
    expect(requirements).toHaveTextContent(new RegExp([
      '^Requirements',
      'Objective target', 'multi-turn conversations',
      'Datasets', 'ASSERT generation metadata; policy taxonomy',
      'Objective scorer', 'true/false verdicts',
      'Adversarial chat \\(may depend on techniques\\)', 'editable history; system prompts; json output',
      'Techniques', "the 'prompt_sending' technique$",
    ].join('')))
  })

  it.each([
    ['no summary', {}],
    ['only baseline requirements', {
      requirements: {
        seed_group: [], objective_target: [], objective_scorer: [], adversarial_chat: [], required_techniques: [],
        baseline_seed_group: [{ name: 'required_user_prompt', description: 'a stored user prompt' }],
      },
    }],
  ])('says a scenario with %s has none of its own', (_case, overrides) => {
    const row = renderRow(garakScenario('free', overrides))
    expect(within(row).getAllByRole('cell')[1]).toHaveTextContent(/^RequirementsNone of its own$/)
  })
})
