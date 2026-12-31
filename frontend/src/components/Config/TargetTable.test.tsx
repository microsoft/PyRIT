import { act, render, screen, fireEvent, within, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { useTargetCapabilityDetection } from '@/hooks/useTargetCapabilityDetection'
import { targetsApi } from '@/services/api'
import { CREDENTIALS_REJECTED, HEALTHY, makeTarget, NOT_FOUND, UNREACHABLE } from '@/test-utils/targetFixtures'
import type { TargetCapabilities, TargetHealth, TargetInstance } from '@/types'
import {
  DEFAULT_USER_PREFERENCES,
  readUserPreferences,
  userPreferencesStorageKey,
  writeUserPreferences,
} from '@/utils/userPreferences'
import { CAPABILITIES } from './targetFilters'
import TargetTableView from './TargetTable'

function TargetTable({
  onTargetDetected,
  visible = true,
  ...props
}: Omit<React.ComponentProps<typeof TargetTableView>, 'detection'> & {
  onTargetDetected?: (updated: TargetInstance, previous: TargetInstance) => void
  visible?: boolean
}) {
  const detection = useTargetCapabilityDetection({ generation: props.generation ?? '', onTargetDetected })
  return visible ? <TargetTableView {...props} detection={detection} /> : null
}

jest.mock('@/services/api', () => ({
  targetsApi: { detectCapabilities: jest.fn(), listTargets: jest.fn() },
}))

const detectCapabilities = jest.mocked(targetsApi.detectCapabilities)
const listTargets = jest.mocked(targetsApi.listTargets)

jest.mock('./TargetTable.styles', () => ({
  useTargetTableStyles: () => new Proxy({}, { get: () => '' }),
}))

const TestWrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <UserPreferencesProvider accountKey="local">
    <FluentProvider theme={webLightTheme}>{children}</FluentProvider>
  </UserPreferencesProvider>
)

function makeCapabilities(inputs: string[], outputs: string[]): TargetCapabilities {
  return {
    supports_multi_turn: true,
    supports_json_schema: false,
    supports_json_output: false,
    supports_system_prompt: false,
    supported_input_modalities: inputs,
    supported_output_modalities: outputs,
  }
}

function makeModalityTarget(
  name: string,
  inputs: string[],
  outputs: string[],
  flags: Partial<TargetCapabilities> = {},
): TargetInstance {
  return makeTarget({
    target_registry_name: name,
    target_type: 'OpenAIChatTarget',
    capabilities: { ...makeCapabilities(inputs, outputs), ...flags },
  })
}

const sampleTargets: TargetInstance[] = [
  makeTarget({
    target_registry_name: 'openai_chat_gpt4',
    target_type: 'OpenAIChatTarget',
    endpoint: 'https://api.openai.com',
    model_name: 'gpt-4',
    capabilities: {
      supports_multi_turn: true,
      supports_multi_message_pieces: true,
      supports_json_schema: true,
      supports_json_output: true,
      supports_editable_history: true,
      supports_system_prompt: true,
      supported_input_modalities: ['text', 'image_path'],
      supported_output_modalities: ['text'],
    },
  }),
  makeTarget({
    target_registry_name: 'azure_image_dalle',
    target_type: 'AzureImageTarget',
    endpoint: 'https://azure.openai.com',
    model_name: 'dall-e-3',
    capabilities: {
      supports_multi_turn: false,
      supports_multi_message_pieces: false,
      supports_json_schema: false,
      supports_json_output: false,
      supports_editable_history: false,
      supports_system_prompt: false,
      supported_input_modalities: ['text'],
      supported_output_modalities: ['image_path'],
    },
  }),
  makeTarget({
    target_registry_name: 'text_target_basic',
    target_type: 'TextTarget',
    endpoint: null,
    model_name: null,
  }),
]

/** The target as the server returns it once it has been checked. */
const detected = (target: TargetInstance): TargetInstance => ({ ...target, capabilities_detected: true })

/** Open a filter and toggle one of its choices, as a user would. */
async function pickFilterOption(user: ReturnType<typeof userEvent.setup>, filterName: string, optionName: string) {
  await user.click(screen.getByRole('combobox', { name: filterName }))
  await user.click(await screen.findByRole('menuitemcheckbox', { name: optionName }))
  await user.keyboard('{Escape}')
}

describe('TargetTable', () => {
  const defaultProps = {
    targets: sampleTargets,
    defaultAdversarialTarget: null as TargetInstance | null,
    onSetDefaultAdversarialTarget: jest.fn(),
  }

  beforeEach(() => {
    jest.clearAllMocks()
    detectCapabilities.mockReset()
    window.localStorage.clear()
  })

  it('should reveal all-selected checkboxes only after entering detection and cancel without requests', async () => {
    const user = userEvent.setup()
    render(<TestWrapper><TargetTable {...defaultProps} /></TestWrapper>)
    const controls = screen.getByRole('toolbar', { name: 'Target controls' })
    expect(within(controls).getByRole('button', { name: 'Show hidden targets (0)' })).toBeDisabled()
    expect(within(controls).getByRole('button', { name: 'Auto-detect capabilities' })).toBeEnabled()
    expect(screen.queryAllByRole('checkbox')).toHaveLength(0)
    expect(screen.queryByRole('checkbox', { name: 'Select all shown targets' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Auto-detect capabilities' }))
    expect(screen.getByRole('checkbox', { name: 'Select all shown targets' })).toBeChecked()
    for (const target of sampleTargets) {
      expect(screen.getByRole('checkbox', { name: `Select ${target.target_registry_name}` })).toBeChecked()
    }
    expect(screen.getByRole('button', { name: 'Begin capability detection' })).toBeEnabled()
    expect(screen.getByText('Checks may incur provider charges.')).toBeVisible()
    expect(screen.queryByRole('button', { name: 'Select all' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Select none' })).not.toBeInTheDocument()
    expect(detectCapabilities).not.toHaveBeenCalled()
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByRole('checkbox', { name: 'Select all shown targets' })).not.toBeInTheDocument()
    expect(screen.queryByText('Checks may incur provider charges.')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Auto-detect capabilities' })).toBeEnabled()
    expect(detectCapabilities).not.toHaveBeenCalled()
  })

  it('should use the header checkbox for all, none, and a subset without a selected-count label', async () => {
    const user = userEvent.setup()
    detectCapabilities.mockResolvedValue(detected(sampleTargets[1]))
    const onTargetDetected = jest.fn()
    render(<TestWrapper><TargetTable {...defaultProps} onTargetDetected={onTargetDetected} /></TestWrapper>)
    await user.click(screen.getByRole('button', { name: 'Auto-detect capabilities' }))
    await user.click(screen.getByRole('checkbox', { name: 'Select all shown targets' }))
    expect(screen.getByRole('button', { name: 'Begin capability detection' })).toBeDisabled()
    for (const target of sampleTargets) {
      expect(screen.getByRole('checkbox', { name: `Select ${target.target_registry_name}` })).not.toBeChecked()
    }
    await user.click(screen.getByRole('checkbox', { name: 'Select all shown targets' }))
    expect(screen.getByRole('checkbox', { name: 'Select all shown targets' })).toBeChecked()
    for (const target of sampleTargets) {
      expect(screen.getByRole('checkbox', { name: `Select ${target.target_registry_name}` })).toBeChecked()
    }
    await user.click(screen.getByRole('checkbox', { name: 'Select all shown targets' }))
    await user.click(screen.getByRole('checkbox', { name: `Select ${sampleTargets[1].target_registry_name}` }))
    expect(screen.getByRole('checkbox', { name: 'Select all shown targets' })).toBePartiallyChecked()
    expect(screen.queryByText(/shown targets selected/)).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Begin capability detection' }))
    expect(await screen.findByText('Saved')).toBeInTheDocument()
    expect(detectCapabilities).toHaveBeenCalledTimes(1)
    expect(detectCapabilities).toHaveBeenCalledWith(sampleTargets[1])
    expect(onTargetDetected).toHaveBeenCalledWith(detected(sampleTargets[1]), sampleTargets[1], true)
  })

  it('should detect only selected shown targets after hiding and filtering rows', async () => {
    const user = userEvent.setup()
    detectCapabilities.mockResolvedValue(detected(sampleTargets[1]))
    render(<TestWrapper><TargetTable {...defaultProps} /></TestWrapper>)
    await user.click(screen.getByRole('button', { name: 'Hide openai_chat_gpt4' }))
    await user.click(screen.getByRole('button', { name: 'Auto-detect capabilities' }))
    await pickFilterOption(user, 'Filter by type:', 'AzureImageTarget')
    await user.click(screen.getByRole('button', { name: 'Begin capability detection' }))
    expect(await screen.findByText('Saved')).toBeInTheDocument()
    expect(detectCapabilities).toHaveBeenCalledTimes(1)
    expect(detectCapabilities).toHaveBeenCalledWith(sampleTargets[1])
  })

  it('should keep a fixed batch while filters change and continue after an error', async () => {
    const user = userEvent.setup()
    let rejectFirst: (error: Error) => void = () => {}
    detectCapabilities
      .mockImplementationOnce(() => new Promise((_, reject) => { rejectFirst = reject }))
      .mockImplementation((target) => Promise.resolve(detected(target)))
    const onTargetDetected = jest.fn()
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} onTargetDetected={onTargetDetected} />
      </TestWrapper>,
    )
    await user.click(screen.getByRole('button', { name: 'Auto-detect capabilities' }))
    await user.click(screen.getByRole('button', { name: 'Begin capability detection' }))
    expect(await screen.findAllByText('Waiting')).toHaveLength(3)
    expect(screen.getByRole('button', { name: 'Detecting capabilities...' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeDisabled()
    await pickFilterOption(user, 'Filter by type:', 'AzureImageTarget')
    await act(async () => { rejectFirst(new Error('Endpoint unavailable')) })
    expect(await screen.findByText(/openai_chat_gpt4: Endpoint unavailable/)).toBeInTheDocument()
    await waitFor(() => expect(detectCapabilities).toHaveBeenCalledTimes(3))
    expect(detectCapabilities.mock.calls.map(([target]) => target.target_registry_name))
      .toEqual(sampleTargets.map((target: TargetInstance) => target.target_registry_name))
    expect(onTargetDetected).toHaveBeenCalledTimes(2)
    expect(screen.getByRole('button', { name: 'Auto-detect capabilities' })).toBeEnabled()
  })

  it('should use the latest parent callback when detection completes', async () => {
    const user = userEvent.setup()
    let finish: (target: TargetInstance) => void = () => {}
    detectCapabilities.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve }))
    const firstCallback = jest.fn()
    const latestCallback = jest.fn()
    const props = { ...defaultProps, targets: [sampleTargets[0]] }
    const { rerender } = render(
      <TestWrapper><TargetTable {...props} onTargetDetected={firstCallback} /></TestWrapper>,
    )
    await user.click(screen.getByRole('button', { name: 'Auto-detect capabilities' }))
    await user.click(screen.getByRole('button', { name: 'Begin capability detection' }))
    rerender(<TestWrapper><TargetTable {...props} onTargetDetected={latestCallback} /></TestWrapper>)
    await act(async () => { finish(detected(sampleTargets[0])) })
    expect(firstCallback).not.toHaveBeenCalled()
    expect(latestCallback).toHaveBeenCalledWith(detected(sampleTargets[0]), sampleTargets[0], true)
  })

  it('should restore progress and the original selection when the table remounts during detection', async () => {
    const user = userEvent.setup()
    let finish!: (target: TargetInstance) => void
    detectCapabilities.mockResolvedValueOnce({ ...sampleTargets[1], capability_detection_state: 'checking' })
    listTargets.mockImplementationOnce(() => new Promise((resolve) => {
      finish = (target) => resolve({ items: [target], pagination: { limit: 200, has_more: false } })
    }))
    const onTargetDetected = jest.fn()
    const props = { ...defaultProps, onTargetDetected }
    const { rerender } = render(<TestWrapper><TargetTable {...props} /></TestWrapper>)
    await user.click(screen.getByRole('button', { name: 'Auto-detect capabilities' }))
    await user.click(screen.getByRole('checkbox', { name: 'Select all shown targets' }))
    await user.click(screen.getByRole('checkbox', { name: `Select ${sampleTargets[1].target_registry_name}` }))
    await user.click(screen.getByRole('button', { name: 'Begin capability detection' }))
    rerender(<TestWrapper><TargetTable {...props} visible={false} /></TestWrapper>)
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
    rerender(<TestWrapper><TargetTable {...props} /></TestWrapper>)
    expect(screen.getByText('Checking...')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Detecting capabilities...' })).toBeDisabled()
    expect(screen.getByRole('checkbox', { name: 'Select all shown targets' })).toBePartiallyChecked()
    expect(screen.getByRole('checkbox', { name: `Select ${sampleTargets[1].target_registry_name}` })).toBeChecked()
    for (const target of [sampleTargets[0], sampleTargets[2]]) {
      expect(screen.getByRole('checkbox', { name: `Select ${target.target_registry_name}` })).not.toBeChecked()
    }
    await act(async () => finish(detected(sampleTargets[1])))
    expect(screen.getByText('Saved')).toBeInTheDocument()
    expect(onTargetDetected).toHaveBeenCalledWith(detected(sampleTargets[1]), sampleTargets[1], true)
    expect(detectCapabilities).toHaveBeenCalledTimes(1)
  })

  it('should show a detection that startup runs without locking the table', async () => {
    const running: TargetInstance = { ...sampleTargets[0], capability_detection_state: 'checking' }
    const detection = {
      running: false,
      results: {
        openai_chat_gpt4: { state: 'Checking...' as const, requested: false },
      },
      detectedTargets: {},
      start: jest.fn(),
      follow: jest.fn(),
    }
    render(
      <TestWrapper>
        <TargetTableView {...defaultProps} targets={[running, ...sampleTargets.slice(1)]} detection={detection} />
      </TestWrapper>,
    )

    expect(screen.getByText('Checking...')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Auto-detect capabilities' })).toBeEnabled()
    expect(screen.queryByRole('checkbox', { name: 'Select all shown targets' })).not.toBeInTheDocument()
  })

  it('should check only the boxes of targets whose detection was started here', () => {
    const detection = {
      running: true,
      results: {
        openai_chat_gpt4: { state: 'Checking...' as const, requested: false },
        azure_image_dalle: { state: 'Waiting' as const, requested: true },
      },
      detectedTargets: {},
      start: jest.fn(),
      follow: jest.fn(),
    }
    render(<TestWrapper><TargetTableView {...defaultProps} detection={detection} /></TestWrapper>)

    expect(screen.getByRole('checkbox', { name: 'Select azure_image_dalle' })).toBeChecked()
    expect(screen.getByRole('checkbox', { name: 'Select openai_chat_gpt4' })).not.toBeChecked()
    expect(screen.getByRole('checkbox', { name: 'Select text_target_basic' })).not.toBeChecked()
  })

  it('should discard an old runtime batch without resetting table filters', async () => {
    const user = userEvent.setup()
    let finish: (target: TargetInstance) => void = () => {}
    detectCapabilities.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve }))
    const onTargetDetected = jest.fn()
    const { rerender } = render(
      <TestWrapper><TargetTable {...defaultProps} generation="first" onTargetDetected={onTargetDetected} /></TestWrapper>,
    )
    await user.click(screen.getByRole('button', { name: 'Auto-detect capabilities' }))
    await user.click(screen.getByRole('button', { name: 'Begin capability detection' }))
    await pickFilterOption(user, 'Filter by type:', 'AzureImageTarget')
    rerender(
      <TestWrapper><TargetTable {...defaultProps} generation="second" onTargetDetected={onTargetDetected} /></TestWrapper>,
    )
    await act(async () => { finish(detected(sampleTargets[0])) })
    expect(onTargetDetected).not.toHaveBeenCalled()
    expect(detectCapabilities).toHaveBeenCalledTimes(1)
    expect(screen.getByRole('button', { name: 'Auto-detect capabilities' })).toBeEnabled()
    expect(screen.getByRole('combobox', { name: 'Filter by type:' })).toHaveValue('Type: AzureImageTarget')
  })

  it('should render a flat table with all targets visible', () => {
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    expect(screen.getByRole('table')).toBeInTheDocument()
    expect(screen.getByText('gpt-4')).toBeInTheDocument()
    expect(screen.getByText('dall-e-3')).toBeInTheDocument()
    expect(screen.getAllByText('OpenAIChatTarget').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText('AzureImageTarget').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText('TextTarget').length).toBeGreaterThanOrEqual(1)
  })

  it('should inspect each target identity independently and preserve defaults and visibility', async () => {
    const user = userEvent.setup()
    const first = makeTarget({
      target_registry_name: 'target_one',
      target_type: 'OpenAIChatTarget',
      identifier: {
        constructor_params: { temperature: 0.4 },
        __children__: { target: { class_name: 'InnerTarget', hash: 'inner-hash' } },
      },
    })
    const second = makeTarget({
      target_registry_name: 'target_two',
      target_type: 'TextTarget',
      identifier: { constructor_params: { prefix: 'two' } },
    })
    const updatedFirst = makeTarget({
      ...first,
      identifier: { ...first.identifier, constructor_params: { temperature: 0.8 } },
    })
    const { rerender } = render(
      <TestWrapper>
        <TargetTable
          {...defaultProps}
          targets={[first, second]}
          defaultAdversarialTarget={first}
        />
      </TestWrapper>
    )
    const firstToggle = screen.getByRole('button', { name: 'Identity for target_one' })
    const secondToggle = screen.getByRole('button', { name: 'Identity for target_two' })
    expect(firstToggle).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('region', { name: 'Identity for target_one' })).not.toBeInTheDocument()

    await user.click(firstToggle)
    await user.click(secondToggle)
    const firstDetails = screen.getByRole('region', { name: 'Identity for target_one' })
    const secondDetails = screen.getByRole('region', { name: 'Identity for target_two' })
    expect(JSON.parse(firstDetails.textContent ?? '')).toEqual(first.identifier)
    expect(JSON.parse(secondDetails.textContent ?? '')).toEqual(second.identifier)
    expect(firstToggle).toHaveAttribute('aria-controls', firstDetails.id)
    expect(secondToggle).toHaveAttribute('aria-controls', secondDetails.id)
    expect(firstDetails.id).not.toBe(secondDetails.id)
    expect(within(screen.getByRole('table')).getByLabelText('Default adversarial target')).toHaveTextContent('Adversarial')
    expect(defaultProps.onSetDefaultAdversarialTarget).not.toHaveBeenCalled()

    rerender(
      <TestWrapper>
        <TargetTable
          {...defaultProps}
          targets={[updatedFirst, second]}
          defaultAdversarialTarget={updatedFirst}
        />
      </TestWrapper>
    )
    expect(screen.getByRole('region', { name: 'Identity for target_one' })).toHaveTextContent('"temperature": 0.8')
    expect(screen.getByRole('region', { name: 'Identity for target_two' })).toBeVisible()

    await user.click(screen.getByRole('button', { name: 'Hide target_one' }))
    expect(screen.queryByRole('button', { name: 'Identity for target_one' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Show hidden targets (1)' })).toBeInTheDocument()
    expect(defaultProps.onSetDefaultAdversarialTarget).not.toHaveBeenCalled()
    await user.click(screen.getByRole('button', { name: 'Show hidden targets (1)' }))
    expect(screen.getByRole('region', { name: 'Identity for target_one' })).toBeVisible()
  })

  it('should expand target identity independently from composite members and span all columns', async () => {
    const user = userEvent.setup()
    const roundRobin = makeTarget({
      target_registry_name: 'rr_target',
      target_type: 'RoundRobinTarget',
      target_specific_params: { weights: [0.6, 0.4] },
      identifier: {
        constructor_params: { weights: [0.6, 0.4] },
        __children__: {
          targets: [
            { class_name: 'OpenAIChatTarget', hash: 'first-child' },
            { class_name: 'OpenAIChatTarget', hash: 'second-child' },
          ],
        },
      },
      inner_targets: [
        { target_registry_name: 'inner_a', target_type: 'OpenAIChatTarget', endpoint: 'https://a.example.test' },
        { target_registry_name: 'inner_b', target_type: 'OpenAIChatTarget', endpoint: 'https://b.example.test' },
      ],
    })
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[roundRobin]} />
      </TestWrapper>
    )

    const identityToggle = screen.getByRole('button', { name: 'Identity for rr_target' })
    await user.click(identityToggle)
    const details = screen.getByRole('region', { name: 'Identity for rr_target' })
    expect(JSON.parse(details.textContent ?? '')).toEqual(roundRobin.identifier)
    expect(details.closest('td')).toHaveAttribute('colspan', String(screen.getAllByRole('columnheader').length))

    await user.click(screen.getByRole('button', { name: 'Expand inner targets' }))
    expect(screen.getByText('https://a.example.test')).toBeInTheDocument()
    expect(screen.getByText('https://b.example.test')).toBeInTheDocument()
    expect(screen.getByText('weight: 0.6')).toBeInTheDocument()
    await user.click(identityToggle)
    expect(screen.queryByRole('region', { name: 'Identity for rr_target' })).not.toBeInTheDocument()
    expect(screen.getByText('https://a.example.test')).toBeInTheDocument()

    await user.click(identityToggle)
    await user.click(screen.getByRole('button', { name: 'Collapse inner targets' }))
    expect(screen.getByRole('region', { name: 'Identity for rr_target' })).toBeVisible()
    expect(screen.queryByText('https://a.example.test')).not.toBeInTheDocument()
  })

  it('should display Registry Name, Type, Model, Endpoint, Inputs, Outputs, Capabilities and Actions last', () => {
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    expect(screen.getByText('Registry Name')).toBeInTheDocument()
    expect(screen.getByText('openai_chat_gpt4')).toBeInTheDocument()
    expect(screen.getByText('Type')).toBeInTheDocument()
    expect(screen.getByText('Model')).toBeInTheDocument()
    expect(screen.getByText('Endpoint')).toBeInTheDocument()
    expect(screen.getByText('Inputs')).toBeInTheDocument()
    expect(screen.getByText('Outputs')).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: 'Capabilities' })).toBeInTheDocument()
    // Parameters stay in each target's identity JSON, so they have no column; Hide is the last column.
    expect(screen.queryByText('Parameters')).not.toBeInTheDocument()
    const headers = screen.getAllByRole('columnheader')
    expect(headers[0]).toHaveTextContent('Registry Name')
    expect(headers[headers.length - 1]).toHaveTextContent('Actions')
    const cells = within(screen.getByTestId('target-row-openai_chat_gpt4')).getAllByRole('cell')
    expect(within(cells[cells.length - 1] as HTMLElement).getByRole('button', { name: 'Hide openai_chat_gpt4' }))
      .toBeInTheDocument()
  })

  it('should offer only the supported adversarial default, without an objective default', () => {
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    const summary = screen.getByRole('region', { name: 'Target defaults' })
    const adversarial = within(summary).getByRole('combobox', { name: 'Default adversarial target' })
    expect(within(summary).getAllByRole('combobox')).toEqual([adversarial])
    expect(screen.queryByRole('combobox', { name: 'Default objective target' })).not.toBeInTheDocument()
    expect(screen.getByRole('separator')).toBeInTheDocument()
    expect(within(adversarial).getByRole('option', { name: 'openai_chat_gpt4 (gpt-4)' })).toHaveValue('openai_chat_gpt4')
    expect(within(adversarial).getAllByRole('option')).toHaveLength(2)
    expect(within(adversarial).queryByRole('option', { name: /azure_image_dalle/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('columnheader', { name: 'Defaults' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Set default' })).not.toBeInTheDocument()
  })

  it('should show the adversarial default badge and a clear action', () => {
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} defaultAdversarialTarget={sampleTargets[0]} />
      </TestWrapper>
    )

    const adversarial = screen.getByRole('combobox', { name: 'Default adversarial target' })
    expect(adversarial).toHaveValue('openai_chat_gpt4')
    expect(within(adversarial).getByRole('option', { name: 'Use server default' })).toHaveValue('')
    expect(within(screen.getByRole('table')).getByLabelText('Default adversarial target')).toHaveTextContent('Adversarial')
  })

  it('should clear the configured adversarial default', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper>
        <TargetTable
          {...defaultProps}
          defaultAdversarialTarget={sampleTargets[0]}
        />
      </TestWrapper>
    )

    const row = screen.getByRole('row', { name: /openai_chat_gpt4/ })
    expect(within(row).queryByText('Objective')).not.toBeInTheDocument()
    expect(within(row).getByText('Adversarial')).toBeInTheDocument()
    const summary = screen.getByRole('region', { name: 'Target defaults' })
    await user.selectOptions(within(summary).getByRole('combobox', { name: 'Default adversarial target' }), '')
    expect(defaultProps.onSetDefaultAdversarialTarget).toHaveBeenCalledWith(null)
  })

  it('should not show default badges when no defaults are selected', () => {
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    expect(within(screen.getByRole('table')).queryByLabelText('Default objective target')).not.toBeInTheDocument()
    expect(within(screen.getByRole('table')).queryByLabelText('Default adversarial target')).not.toBeInTheDocument()
    const defaults = within(screen.getByRole('region', { name: 'Target defaults' }))
    expect(defaults.getByRole('option', { name: 'Use server default' })).toHaveValue('')
  })

  it('should order the toolbar with the detection controls first and Show hidden targets last', () => {
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    const buttons = within(screen.getByRole('toolbar', { name: 'Target controls' })).getAllByRole('button')
    expect(buttons[0]).toHaveTextContent('Auto-detect capabilities')
    expect(buttons[buttons.length - 1]).toHaveAttribute('data-testid', 'show-hidden-targets')
  })

  it('should say in its identity whether each target comes back after a restart, and nothing for inner targets', async () => {
    const user = userEvent.setup()
    const targets = [
      makeTarget({ target_registry_name: 'saved_chat', origin: 'saved' }),
      makeTarget({ target_registry_name: 'startup_chat', origin: 'configuration' }),
      makeTarget({
        target_registry_name: 'temp_pool',
        target_type: 'RoundRobinTarget',
        origin: 'temporary',
        inner_targets: [{ target_registry_name: 'inner_chat', origin: null }],
      }),
      makeTarget({ target_registry_name: 'unknown_chat' }),
    ]
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={targets} onTargetDeleted={jest.fn()} />
      </TestWrapper>
    )

    // Every registered target can be deleted; an inner target is part of its pool, and an unknown one isn't a registry entry.
    expect(screen.getAllByRole('button', { name: /^Delete target/ }).map((button) => button.getAttribute('aria-label')))
      .toEqual(['Delete target saved_chat', 'Delete target startup_chat', 'Delete target temp_pool'])
    const identityOf = async (name: string): Promise<string> => {
      await user.click(screen.getByRole('button', { name: `Identity for ${name}` }))
      return screen.getByRole('region', { name: `Identity for ${name}` }).textContent ?? ''
    }
    expect(await identityOf('saved_chat')).toMatch(/^saved_target\n\{/)
    expect(await identityOf('startup_chat')).toMatch(/^from_configuration\n\{/)
    expect(await identityOf('temp_pool')).toMatch(/^temporary_target\n\{/)
    expect(await identityOf('unknown_chat')).toMatch(/^\{/)
    // The rows themselves carry no origin labels.
    for (const label of ['Saved', 'From configuration', 'Temporary']) {
      expect(screen.queryByText(label)).not.toBeInTheDocument()
    }
    await user.click(screen.getByRole('button', { name: 'Expand inner targets' }))
    expect(within(screen.getByRole('row', { name: /#1 inner_chat/ })).queryByText(/saved_|from_configuration|temporary_/))
      .not.toBeInTheDocument()
  })

  it('should set the supported adversarial role', async () => {
    const user = userEvent.setup()

    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    await user.selectOptions(screen.getByRole('combobox', { name: 'Default adversarial target' }), 'openai_chat_gpt4')
    expect(defaultProps.onSetDefaultAdversarialTarget).toHaveBeenCalledWith(sampleTargets[0])
  })

  it('should handle empty targets list gracefully', () => {
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[]} />
      </TestWrapper>
    )

    expect(screen.getByRole('table')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Set default' })).not.toBeInTheDocument()
  })

  it('should keep the default summary visible when its target is filtered out', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} defaultAdversarialTarget={sampleTargets[0]} />
      </TestWrapper>,
    )
    await pickFilterOption(user, 'Filter by type:', 'AzureImageTarget')
    expect(screen.queryByRole('row', { name: /openai_chat_gpt4/ })).not.toBeInTheDocument()
    const summary = screen.getByRole('region', { name: 'Target defaults' })
    const adversarial = within(summary).getByRole('combobox', { name: 'Default adversarial target' })
    expect(adversarial).toHaveValue('openai_chat_gpt4')
    expect(within(adversarial).getByRole('option', { name: 'openai_chat_gpt4 (gpt-4)' })).toBeInTheDocument()
    await user.selectOptions(adversarial, '')
    expect(defaultProps.onSetDefaultAdversarialTarget).toHaveBeenCalledWith(null)
  })

  it('should keep an existing default selected when its option is selected again', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper><TargetTable {...defaultProps} defaultAdversarialTarget={sampleTargets[0]} /></TestWrapper>,
    )
    await user.selectOptions(screen.getByRole('combobox', { name: 'Default adversarial target' }), 'openai_chat_gpt4')
    expect(defaultProps.onSetDefaultAdversarialTarget).toHaveBeenCalledWith(sampleTargets[0])
  })

  it.each([
    ['a target that answers', HEALTHY, true],
    ['a target with no health', null, true],
    ['a target whose credentials are rejected', CREDENTIALS_REJECTED, false],
    ['a target that is unhealthy for another reason', NOT_FOUND, false],
  ])('should mark failed capability detection for %s only when its health does not explain it', (_, health, shown) => {
    const target = makeTarget({ target_registry_name: 'broken', target_type: 'OpenAIChatTarget', health })
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[{ ...target, capability_detection_error: 'HTTP 500' }]} />
      </TestWrapper>
    )

    expect(screen.queryAllByRole('img', { name: 'Capability detection failed: HTTP 500' })).toHaveLength(shown ? 1 : 0)
  })

  it('should show dash when model_name or endpoint is null', () => {
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[sampleTargets[2]]} />
      </TestWrapper>
    )

    // Dashes for model, endpoint, inputs, outputs, and capabilities (all unknown)
    const dashes = screen.getAllByText('—')
    expect(dashes).toHaveLength(5)
  })

  it('should tag the four most important capabilities the target supports and count the rest', () => {
    const none = Object.fromEntries(CAPABILITIES.map(({ key }) => [key, false]))
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[
          makeModalityTarget('chat', ['text'], ['text'], {
            ...none,
            supports_responses: true,
            supports_web_search: true,
            supports_function_tools: true,
            supports_system_prompt: true,
            supports_multi_turn: true,
          }),
        ]} />
      </TestWrapper>
    )

    const tags = screen.getAllByRole('img', { name: /: supports / })
    expect(tags.map((tag) => tag.textContent)).toEqual(['Multi-turn', 'System Prompt', 'Tools', 'Web Search'])
    expect(screen.getByRole('button', { name: '+1 more: Replies' })).toBeInTheDocument()
  })

  it('should list every capability by name when the pointer reaches the button, and keep the list open on click', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[
          makeModalityTarget('chat', ['text'], ['text'], { supports_responses: true, supports_logprobs: false }),
        ]} />
      </TestWrapper>
    )

    const button = screen.getByRole('button', { name: /^(\+\d+ more: |Capability details)/ })
    await user.hover(button)
    const list = await screen.findByLabelText('All capabilities')
    await user.click(button)

    expect(list).toBeInTheDocument()
    expect(within(list).getAllByRole('listitem')).toHaveLength(CAPABILITIES.length)
    const [supported, unsupported] = within(list).getAllByRole('list')
    expect(supported).toHaveTextContent('Replies:')
    expect(unsupported).toHaveTextContent('Log Probabilities:')
  })

  it('should open the capability list with the keyboard and close it with Escape or by moving on', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[
          makeModalityTarget('chat', ['text'], ['text'], { supports_web_search: true }),
        ]} />
      </TestWrapper>
    )
    const button = screen.getByRole('button', { name: /^(\+\d+ more: |Capability details)/ })
    act(() => button.focus())

    await user.keyboard('{Enter}')
    expect(await screen.findByLabelText('All capabilities')).toBeInTheDocument()
    await user.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByLabelText('All capabilities')).not.toBeInTheDocument())
    expect(button).toHaveFocus()

    await user.keyboard('{Enter}')
    expect(await screen.findByLabelText('All capabilities')).toBeInTheDocument()
    await user.tab()
    await waitFor(() => expect(screen.queryByLabelText('All capabilities')).not.toBeInTheDocument())
  })

  describe('capability list with a pointer', () => {
    const defaultMatchMedia = jest.mocked(window.matchMedia).getMockImplementation()

    /** Render one target on a touch screen or a screen that can hover, and return the button that opens its list. */
    function renderListButton({ touch }: { touch: boolean }): HTMLElement {
      jest.mocked(window.matchMedia).mockImplementation((query: string) => (
        { ...defaultMatchMedia?.(query), matches: touch && query === '(hover: none)' } as MediaQueryList
      ))
      render(
        <TestWrapper>
          <TargetTable {...defaultProps} targets={[makeModalityTarget('chat', ['text'], ['text'])]} />
        </TestWrapper>
      )
      return screen.getByRole('button', { name: 'Capability details' })
    }

    /** Wait longer than the list stays open after the pointer leaves. */
    async function waitPastHoverClose(): Promise<void> {
      await act(async () => { await jest.advanceTimersByTimeAsync(2000) })
    }

    beforeEach(() => {
      jest.useFakeTimers()
    })

    afterEach(() => {
      jest.useRealTimers()
      if (defaultMatchMedia) jest.mocked(window.matchMedia).mockImplementation(defaultMatchMedia)
    })

    it('should close the list after a mouse pointer leaves it', async () => {
      const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
      const button = renderListButton({ touch: false })

      await user.hover(button)
      expect(screen.getByLabelText('All capabilities')).toBeInTheDocument()
      await user.unhover(button)
      await waitPastHoverClose()

      expect(screen.queryByLabelText('All capabilities')).not.toBeInTheDocument()
    })

    it('should keep the list open after a tap on a touch screen until a second tap', async () => {
      const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
      const button = renderListButton({ touch: true })

      // A tap also sends the events of a mouse that reaches, clicks, and leaves the button.
      await user.click(button)
      await user.unhover(button)
      await waitPastHoverClose()
      expect(screen.getByLabelText('All capabilities')).toBeInTheDocument()

      await user.click(button)
      await waitPastHoverClose()
      expect(screen.queryByLabelText('All capabilities')).not.toBeInTheDocument()
    })
  })

  it('should render modality icons with tooltips for inputs and outputs', () => {
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[sampleTargets[0]]} />
      </TestWrapper>
    )

    // Modality tooltips are accessible labels; multiple identical labels can appear
    // (e.g. one "Text" for input and one for output).
    expect(screen.getAllByLabelText('Text').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByLabelText('Image').length).toBeGreaterThanOrEqual(1)
  })

  it('should name accepted file types on the input file icon only', () => {
    const capabilities = {
      supports_multi_turn: true,
      supports_json_schema: false,
      supports_json_output: false,
      supports_system_prompt: false,
      supported_input_modalities: ['text', 'binary_path'],
      supported_output_modalities: ['binary_path'],
    }
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[
          makeTarget({ target_registry_name: 'any_files', capabilities: { ...capabilities, input_file_types: ['*/*'] } }),
          makeTarget({ target_registry_name: 'documents', capabilities: { ...capabilities, input_file_types: ['application/pdf', 'text/*'] } }),
        ]} />
      </TestWrapper>
    )

    expect(screen.getByLabelText('File: any type')).toBeInTheDocument()
    expect(screen.getByLabelText('File: PDF, any text')).toBeInTheDocument()
    expect(screen.getAllByLabelText('File')).toHaveLength(2)
  })

  it('should render modality icons in canonical order: text, image, audio, video, reasoning, function_call, tool_call', () => {
    const target: TargetInstance = makeTarget({
      target_registry_name: 'multi_modal',
      target_type: 'CustomTarget',
      endpoint: null,
      model_name: null,
      capabilities: {
        supports_multi_turn: true,
        supports_multi_message_pieces: true,
        supports_json_schema: false,
        supports_json_output: false,
        supports_editable_history: false,
        supports_system_prompt: false,
        // Backend returns alphabetically sorted; UI must reorder.
        supported_input_modalities: [
          'audio_path',
          'function_call',
          'image_path',
          'reasoning',
          'text',
          'tool_call',
          'video_path',
        ],
        supported_output_modalities: ['text'],
      },
    })
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[target]} />
      </TestWrapper>
    )

    const expectedOrder = ['Text', 'Image', 'Audio', 'Video', 'Reasoning', 'Function call', 'Tool call']
    // The first set of modality icons belongs to the Inputs column.
    const labels = expectedOrder.map((label) => screen.getAllByLabelText(label)[0])
    const positions = labels.map((el) => el.compareDocumentPosition(labels[0]))
    // Each subsequent label should follow (or be) the first; verify monotonic ordering pairwise.
    for (let i = 0; i < labels.length - 1; i += 1) {
      const relation = labels[i].compareDocumentPosition(labels[i + 1])
      expect(relation & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    }
    expect(positions).toBeDefined()
  })

  it('should show target-specific params in the identity rather than a table column', async () => {
    const user = userEvent.setup()
    const params = { reasoning_effort: 'high', max_output_tokens: 4096 }
    const targetWithParams: TargetInstance[] = [
      makeTarget({
        target_registry_name: 'param_target',
        target_type: 'OpenAIResponseTarget',
        endpoint: 'https://api.openai.com',
        model_name: 'o3',
        identifier: params,
        target_specific_params: params,
      }),
    ]

    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={targetWithParams} />
      </TestWrapper>
    )

    expect(screen.queryByText(/reasoning_effort/)).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Identity for param_target' }))
    const identity = screen.getByRole('region', { name: 'Identity for param_target' })
    expect(identity).toHaveTextContent('"reasoning_effort": "high"')
    expect(identity).toHaveTextContent('"max_output_tokens": 4096')
  })

  it('should show tooltip for model with different underlying model', () => {
    const targetWithUnderlying: TargetInstance[] = [
      makeTarget({
        target_registry_name: 'azure_deployment',
        target_type: 'OpenAIChatTarget',
        endpoint: 'https://azure.openai.com',
        model_name: 'my-gpt4o-deployment',
        underlying_model_name: 'gpt-4o',
      }),
    ]

    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={targetWithUnderlying} />
      </TestWrapper>
    )

    const modelText = screen.getByText('my-gpt4o-deployment')
    expect(modelText).toHaveStyle({ textDecoration: 'underline dotted' })
  })

  it('should filter targets by type when filter is selected', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    // All targets visible initially
    expect(screen.getByText('gpt-4')).toBeInTheDocument()
    expect(screen.getByText('dall-e-3')).toBeInTheDocument()

    // Filter to OpenAIChatTarget
    await pickFilterOption(user, 'Filter by type:', 'OpenAIChatTarget')

    expect(screen.getByText('gpt-4')).toBeInTheDocument()
    expect(screen.queryByText('dall-e-3')).not.toBeInTheDocument()
  })

  it('should show all targets when filter is cleared', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    // Filter then clear
    await pickFilterOption(user, 'Filter by type:', 'OpenAIChatTarget')
    expect(screen.queryByText('dall-e-3')).not.toBeInTheDocument()

    await pickFilterOption(user, 'Filter by type:', 'OpenAIChatTarget')
    expect(screen.getByText('dall-e-3')).toBeInTheDocument()
  })

  it('should hide a target and persist the choice across remounts', async () => {
    const user = userEvent.setup()
    const firstRender = render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    await user.click(screen.getByRole('button', { name: 'Hide openai_chat_gpt4' }))

    expect(screen.queryByText('gpt-4')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Show hidden targets (1)' })).toHaveAttribute('aria-pressed', 'false')

    firstRender.unmount()
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    expect(screen.queryByText('gpt-4')).not.toBeInTheDocument()
    expect(screen.getByText('dall-e-3')).toBeInTheDocument()
  })

  it('should show hidden targets and allow restoring them', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    await user.click(screen.getByRole('button', { name: 'Hide azure_image_dalle' }))
    expect(screen.queryByText('dall-e-3')).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Show hidden targets (1)' }))
    expect(screen.getByRole('button', { name: 'Show hidden targets (1)' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByText('dall-e-3')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Show hidden targets (1)' }))
    expect(screen.getByRole('button', { name: 'Show hidden targets (1)' })).toHaveAttribute('aria-pressed', 'false')
    expect(screen.queryByText('dall-e-3')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Show hidden targets (1)' }))
    await user.click(screen.getByRole('button', { name: 'Show azure_image_dalle' }))

    expect(screen.getByText('dall-e-3')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Show hidden targets (0)' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Show hidden targets (0)' })).toHaveAttribute('aria-pressed', 'false')

    await user.click(screen.getByRole('button', { name: 'Hide openai_chat_gpt4' }))

    expect(screen.queryByText('gpt-4')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Show hidden targets (1)' })).toHaveAttribute('aria-pressed', 'false')
  })

  it('should merge a visibility change with the latest stored choices', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    writeUserPreferences('local', {
      ...DEFAULT_USER_PREFERENCES,
      hiddenTargetRegistryNames: ['azure_image_dalle'],
    })
    await user.click(screen.getByRole('button', { name: 'Hide openai_chat_gpt4' }))

    expect(readUserPreferences('local').hiddenTargetRegistryNames).toEqual([
      'azure_image_dalle',
      'openai_chat_gpt4',
    ])
  })

  it('should reset showing hidden targets when synchronized preferences restore the last one', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    await user.click(screen.getByRole('button', { name: 'Hide openai_chat_gpt4' }))
    await user.click(screen.getByRole('button', { name: 'Show hidden targets (1)' }))

    act(() => {
      writeUserPreferences('local', DEFAULT_USER_PREFERENCES)
      window.dispatchEvent(new StorageEvent('storage', {
        key: userPreferencesStorageKey('local'),
        storageArea: window.localStorage,
      }))
    })

    expect(screen.getByRole('button', { name: 'Show hidden targets (0)' })).toBeDisabled()

    await user.click(screen.getByRole('button', { name: 'Hide azure_image_dalle' }))

    expect(screen.queryByText('dall-e-3')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Show hidden targets (1)' })).toHaveAttribute('aria-pressed', 'false')
  })

  it('should hide registry entries independently when they share an identifier', async () => {
    const user = userEvent.setup()
    const duplicateTargets = [
      makeTarget({
        target_registry_name: 'first_registry_name',
        target_type: 'OpenAIChatTarget',
        model_name: 'shared-model',
        identifier_hash: 'shared-identifier-hash',
      }),
      makeTarget({
        target_registry_name: 'second_registry_name',
        target_type: 'OpenAIChatTarget',
        model_name: 'shared-model',
        identifier_hash: 'shared-identifier-hash',
      }),
    ]
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={duplicateTargets} />
      </TestWrapper>
    )

    await user.click(screen.getByRole('button', { name: 'Hide first_registry_name' }))

    expect(screen.queryByText('first_registry_name')).not.toBeInTheDocument()
    expect(screen.getByText('second_registry_name')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Show hidden targets (1)' })).toBeInTheDocument()
  })

  it('should not show filter when only one target type exists', () => {
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[sampleTargets[0]]} />
      </TestWrapper>
    )

    expect(screen.queryByRole('combobox', { name: 'Filter by type:' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reset all filters' })).not.toBeInTheDocument()
  })

  it('should filter targets that include the selected input modality', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    await pickFilterOption(user, 'Filter by input:', 'Image')

    expect(screen.getByRole('row', { name: /openai_chat_gpt4/ })).toBeInTheDocument()
    expect(screen.queryByRole('row', { name: /azure_image_dalle/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('row', { name: /text_target_basic/ })).not.toBeInTheDocument()
  })

  it('should filter targets that include the selected output modality', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    await pickFilterOption(user, 'Filter by output:', 'Image')

    expect(screen.getByRole('row', { name: /azure_image_dalle/ })).toBeInTheDocument()
    expect(screen.queryByRole('row', { name: /openai_chat_gpt4/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('row', { name: /text_target_basic/ })).not.toBeInTheDocument()
  })

  it('should list modality options by display name in canonical order', async () => {
    const user = userEvent.setup()
    const targets = [
      makeModalityTarget('first', ['tool_call', 'text', 'zeta_path'], ['text']),
      makeModalityTarget('second', ['audio_path', 'image_path', 'alpha_path', 'text'], ['text']),
    ]
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={targets} />
      </TestWrapper>
    )

    await user.click(screen.getByRole('combobox', { name: 'Filter by input:' }))
    const options = await screen.findAllByRole('menuitemcheckbox')
    expect(options.map((option) => option.textContent)).toEqual([
      'Text', 'Image', 'Audio', 'Tool call', 'alpha_path', 'zeta_path',
    ])
  })

  it('should combine the type, input, and output filters', async () => {
    const user = userEvent.setup()
    const targets = [
      ...sampleTargets,
      makeModalityTarget('openai_audio_chat', ['text', 'image_path'], ['audio_path']),
    ]
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={targets} />
      </TestWrapper>
    )

    await pickFilterOption(user, 'Filter by type:', 'OpenAIChatTarget')
    await pickFilterOption(user, 'Filter by input:', 'Image')
    expect(screen.getByRole('row', { name: /openai_chat_gpt4/ })).toBeInTheDocument()
    expect(screen.getByRole('row', { name: /openai_audio_chat/ })).toBeInTheDocument()
    // Options come from every target, not only the rows left by the other filters.
    await user.click(screen.getByRole('combobox', { name: 'Filter by output:' }))
    expect(await screen.findByRole('menuitemcheckbox', { name: 'Image' })).toBeInTheDocument()
    await user.keyboard('{Escape}')

    await pickFilterOption(user, 'Filter by output:', 'Audio')
    expect(screen.getByRole('row', { name: /openai_audio_chat/ })).toBeInTheDocument()
    expect(screen.queryByRole('row', { name: /openai_chat_gpt4/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('row', { name: /azure_image_dalle/ })).not.toBeInTheDocument()
  })

  it('should say so when no target matches the filters', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )

    expect(screen.getByRole('status')).toBeEmptyDOMElement()

    await pickFilterOption(user, 'Filter by input:', 'Image')
    await pickFilterOption(user, 'Filter by output:', 'Image')

    expect(screen.getByRole('status')).toHaveTextContent('No targets match the selected filters.')
    expect(screen.getByRole('table', { name: 'Target instances' })).toBeInTheDocument()
    expect(screen.queryByRole('row', { name: /openai_chat_gpt4|azure_image_dalle|text_target_basic/ })).not.toBeInTheDocument()
  })

  it('should reset every filter at once', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} />
      </TestWrapper>
    )
    const resetButton = screen.getByRole('button', { name: 'Reset all filters' })
    expect(resetButton).toHaveAttribute('aria-disabled', 'true')

    await pickFilterOption(user, 'Filter by type:', 'OpenAIChatTarget')
    await pickFilterOption(user, 'Filter by input:', 'Image')
    await pickFilterOption(user, 'Filter by output:', 'Image')
    await pickFilterOption(user, 'Filter by capability:', 'JSON Schema')
    expect(screen.getByRole('status')).toHaveTextContent('No targets match the selected filters.')

    await user.click(resetButton)

    expect(screen.getByRole('combobox', { name: 'Filter by type:' })).toHaveValue('')
    expect(screen.getByRole('combobox', { name: 'Filter by input:' })).toHaveValue('')
    expect(screen.getByRole('combobox', { name: 'Filter by output:' })).toHaveValue('')
    expect(screen.getByRole('combobox', { name: 'Filter by capability:' })).toHaveValue('')
    expect(screen.getAllByRole('row', { name: /openai_chat_gpt4|azure_image_dalle|text_target_basic/ })).toHaveLength(3)
    expect(resetButton).toHaveAttribute('aria-disabled', 'true')
  })

  it('should only show a modality filter that can narrow the targets', () => {
    const targets = [
      makeModalityTarget('first', ['text', 'image_path'], ['text']),
      makeModalityTarget('second', ['text', 'image_path'], ['audio_path']),
    ]
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={targets} />
      </TestWrapper>
    )

    expect(screen.queryByRole('combobox', { name: 'Filter by input:' })).not.toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Filter by output:' })).toBeInTheDocument()
  })

  it('should match any checked input', async () => {
    const user = userEvent.setup()
    const targets = [
      makeModalityTarget('image_chat', ['text', 'image_path'], ['text']),
      makeModalityTarget('audio_chat', ['text', 'audio_path'], ['text']),
      makeModalityTarget('text_chat', ['text'], ['text']),
    ]
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={targets} />
      </TestWrapper>
    )

    await pickFilterOption(user, 'Filter by input:', 'Image')
    await pickFilterOption(user, 'Filter by input:', 'Audio')

    expect(screen.getByRole('row', { name: /image_chat/ })).toBeInTheDocument()
    expect(screen.getByRole('row', { name: /audio_chat/ })).toBeInTheDocument()
    expect(screen.queryByRole('row', { name: /text_chat/ })).not.toBeInTheDocument()
  })

  it('should require every checked capability', async () => {
    const user = userEvent.setup()
    const targets = [
      makeModalityTarget('schema_chat', ['text'], ['text'], { supports_json_schema: true, supports_system_prompt: true }),
      makeModalityTarget('prompt_chat', ['text'], ['text'], { supports_system_prompt: true }),
      makeModalityTarget('plain_chat', ['text'], ['text']),
    ]
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={targets} />
      </TestWrapper>
    )

    await pickFilterOption(user, 'Filter by capability:', 'System Prompt')
    expect(screen.getByRole('row', { name: /prompt_chat/ })).toBeInTheDocument()
    expect(screen.queryByRole('row', { name: /plain_chat/ })).not.toBeInTheDocument()

    await pickFilterOption(user, 'Filter by capability:', 'JSON Schema')
    expect(screen.getByRole('row', { name: /schema_chat/ })).toBeInTheDocument()
    expect(screen.queryByRole('row', { name: /prompt_chat/ })).not.toBeInTheDocument()
  })

  it('should keep filters and expanded rows when the targets reload', async () => {
    const user = userEvent.setup()
    const roundRobin = makeTarget({
      target_registry_name: 'rr_image',
      target_type: 'RoundRobinTarget',
      capabilities: makeCapabilities(['text', 'image_path'], ['text']),
      target_specific_params: { weights: [1, 1] },
      inner_targets: [
        { target_registry_name: 'inner_a', target_type: 'OpenAIChatTarget', endpoint: 'https://a.example.test' },
        { target_registry_name: 'inner_b', target_type: 'OpenAIChatTarget', endpoint: 'https://b.example.test' },
      ],
    })
    const { rerender } = render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[roundRobin, sampleTargets[1]]} />
      </TestWrapper>
    )
    await pickFilterOption(user, 'Filter by input:', 'Image')
    await user.click(screen.getByRole('button', { name: 'Expand inner targets' }))

    rerender(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[{ ...roundRobin }, { ...sampleTargets[1] }]} />
      </TestWrapper>
    )

    expect(screen.getByRole('combobox', { name: 'Filter by input:' })).toHaveValue('Inputs: Image')
    expect(screen.queryByRole('row', { name: /azure_image_dalle/ })).not.toBeInTheDocument()
    expect(screen.getByText('#1 inner_a')).toBeInTheDocument()
  })

  it('should retain a selection when reloaded targets no longer match it', async () => {
    const user = userEvent.setup()
    const imageChat = makeModalityTarget('image_chat', ['text', 'image_path'], ['text'])
    const textChat = makeModalityTarget('text_chat', ['text'], ['text'])
    const { rerender } = render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[imageChat, textChat]} />
      </TestWrapper>
    )
    await pickFilterOption(user, 'Filter by input:', 'Image')
    expect(screen.queryByRole('row', { name: /text_chat/ })).not.toBeInTheDocument()

    rerender(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[textChat, makeModalityTarget('audio_chat', ['text', 'audio_path'], ['text'])]} />
      </TestWrapper>
    )

    expect(screen.queryByRole('row', { name: /text_chat/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('row', { name: /audio_chat/ })).not.toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Filter by input:' })).toHaveValue('Inputs: Image')
    expect(screen.getByRole('button', { name: 'Reset all filters' })).not.toHaveAttribute('aria-disabled', 'true')
    expect(screen.getByRole('status')).toHaveTextContent('No targets match the selected filters.')
    await user.click(screen.getByRole('button', { name: 'Reset all filters' }))
    expect(screen.getByRole('row', { name: /text_chat/ })).toBeInTheDocument()
  })

  it('should keep a selection through disappearance and reappearance of its matching targets', async () => {
    const user = userEvent.setup()
    const imageChat = makeModalityTarget('image_chat', ['text', 'image_path'], ['text'])
    const textChat = makeModalityTarget('text_chat', ['text'], ['text'])
    const audioChat = makeModalityTarget('audio_chat', ['text', 'audio_path'], ['text'])
    const { rerender } = render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[imageChat, textChat]} />
      </TestWrapper>
    )
    await pickFilterOption(user, 'Filter by input:', 'Image')
    const renderWith = (targets: TargetInstance[]) => {
      rerender(
        <TestWrapper>
          <TargetTable {...defaultProps} targets={targets} />
        </TestWrapper>
      )
    }

    renderWith([textChat, audioChat])
    renderWith([imageChat, textChat])

    expect(screen.getByRole('combobox', { name: 'Filter by input:' })).toHaveValue('Inputs: Image')
    expect(screen.queryByRole('row', { name: /text_chat/ })).not.toBeInTheDocument()
    expect(screen.getByRole('row', { name: /image_chat/ })).toBeInTheDocument()
  })

  it('should keep the inner targets of a matching round robin target', async () => {
    const user = userEvent.setup()
    const roundRobin = makeTarget({
      target_registry_name: 'rr_image',
      target_type: 'RoundRobinTarget',
      capabilities: makeCapabilities(['text', 'image_path'], ['text']),
      target_specific_params: { weights: [1, 1] },
      inner_targets: [
        { target_registry_name: 'inner_a', target_type: 'OpenAIChatTarget', endpoint: 'https://a.example.test' },
        { target_registry_name: 'inner_b', target_type: 'OpenAIChatTarget', endpoint: 'https://b.example.test' },
      ],
    })
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[roundRobin, sampleTargets[1]]} />
      </TestWrapper>
    )

    await pickFilterOption(user, 'Filter by input:', 'Image')
    await user.click(screen.getByRole('button', { name: 'Expand inner targets' }))

    expect(screen.queryByRole('row', { name: /azure_image_dalle/ })).not.toBeInTheDocument()
    expect(screen.getByText('#1 inner_a')).toBeInTheDocument()
    expect(screen.getByText('#2 inner_b')).toBeInTheDocument()
  })

  it('should show expand button for RoundRobinTarget with inner targets', () => {
    const rrTarget: TargetInstance = makeTarget({
      target_registry_name: 'rr_gpt4o',
      target_type: 'RoundRobinTarget',
      model_name: 'gpt-4o',
      target_specific_params: { weights: [1, 1] },
      inner_targets: [
        {
          target_registry_name: 'inner_a',
          target_type: 'OpenAIChatTarget',
          endpoint: 'https://a.openai.azure.com',
          model_name: 'gpt-4o',
        },
        {
          target_registry_name: 'inner_b',
          target_type: 'OpenAIChatTarget',
          endpoint: 'https://b.openai.azure.com',
          model_name: 'gpt-4o',
        },
      ],
    })

    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[rrTarget]} />
      </TestWrapper>
    )

    // Expand button should be present
    const expandButton = screen.getByLabelText('Expand inner targets')
    expect(expandButton).toBeInTheDocument()

    // Inner targets are not visible before expanding
    expect(screen.queryByText('https://a.openai.azure.com')).not.toBeInTheDocument()

    // Click to expand
    fireEvent.click(expandButton)

    // Inner targets should now be visible
    expect(screen.getByText('#1 inner_a')).toBeInTheDocument()
    expect(screen.getByText('#2 inner_b')).toBeInTheDocument()
    expect(screen.getByText('https://a.openai.azure.com')).toBeInTheDocument()
    expect(screen.getByText('https://b.openai.azure.com')).toBeInTheDocument()
    const firstInnerRow = screen.getByRole('row', { name: /#1 inner_a/ })
    const firstInnerCells = within(firstInnerRow).getAllByRole('cell')
    expect(firstInnerCells[0]).toHaveTextContent('#1 inner_aweight: 1')
    expect(firstInnerCells[1]).toHaveTextContent('OpenAIChatTarget')
    // Under the parent's Hide column, which an inner target doesn't have.
    expect(firstInnerCells[firstInnerCells.length - 1]).toBeEmptyDOMElement()
  })

  it('should not show expand button for regular targets', () => {
    render(
      <TestWrapper>
        <TargetTable {...defaultProps} targets={[sampleTargets[0]]} />
      </TestWrapper>
    )

    expect(screen.queryByLabelText('Expand inner targets')).not.toBeInTheDocument()
  })

  describe('account', () => {
    // Labels say when the check ran, in the viewer's local time, so an old result doesn't look current.
    const checkedAt = (health: TargetHealth) =>
      new Date(health.observed_at).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
    const REJECTED_REASON = `Credentials rejected (checked ${checkedAt(CREDENTIALS_REJECTED)}): `
      + CREDENTIALS_REJECTED.reason
    const REJECTED_MESSAGE = `${REJECTED_REASON} `
      + 'Update them through the API (PUT /api/targets/my_rejected/credentials) '
      + 'or with pyrit_scan set-target-credential my_rejected.'
    const acceptedTarget = makeTarget({
      target_registry_name: 'my_accepted', private: true, health: HEALTHY,
    })
    const NOT_UPDATABLE_MESSAGE = `${REJECTED_REASON} `
      + "This target doesn't allow credential updates, so ask whoever set it up to update them."
    const rejectedTarget = makeTarget({
      target_registry_name: 'my_rejected', private: true, health: CREDENTIALS_REJECTED, allow_credential_updates: true,
    })
    const accountTargets = [sampleTargets[0], acceptedTarget, rejectedTarget]
    const rowFor = (name: string) => within(screen.getByTestId(`target-row-${name}`))

    it('should explain the Account column with info help', async () => {
      const user = userEvent.setup()
      render(<TestWrapper><TargetTable {...defaultProps} targets={accountTargets} /></TestWrapper>)

      expect(screen.getByRole('columnheader', { name: 'Account' })).toBeInTheDocument()
      await user.click(screen.getByRole('button', { name: /Account.*information/i }))
      expect(await screen.findByRole('note')).toHaveTextContent(
        'Shared targets are available to everyone; yours only to you. The icon shows the last check: a key if it '
          + "worked, a lock if the credentials were rejected, an error if the target can't be used. "
          + 'Point to it for the reason.',
      )
    })

    it.each([
      ['Shared', false, false, true, 'img', 'Credentials accepted'],
      ['Shared', false, true, true, 'button', REJECTED_MESSAGE],
      ['Shared', false, true, false, 'button', NOT_UPDATABLE_MESSAGE],
      ['Yours', true, false, true, 'img', 'Credentials accepted'],
      ['Yours', true, true, true, 'button', REJECTED_MESSAGE],
    ])('should show %s (private: %s) with its credential status (rejected: %s, updatable: %s)', (
      label: string, isPrivate: boolean, credentialsRejected: boolean, updatable: boolean, role: string, name: string,
    ) => {
      const target = makeTarget({
        target_registry_name: 'my_rejected',
        private: isPrivate,
        health: credentialsRejected ? CREDENTIALS_REJECTED : HEALTHY,
        allow_credential_updates: updatable,
      })
      render(<TestWrapper><TargetTable {...defaultProps} targets={[target]} /></TestWrapper>)

      const row = rowFor('my_rejected')
      expect(row.getByText(label)).toBeInTheDocument()
      expect(row.getByRole(role, { name })).toBeInTheDocument()
    })
    it('should show a key labeled Credentials accepted once a request succeeded', async () => {
      const user = userEvent.setup()
      const target = makeTarget({ target_registry_name: 'my_target', private: true, health: HEALTHY })
      render(<TestWrapper><TargetTable {...defaultProps} targets={[target]} /></TestWrapper>)

      const row = rowFor('my_target')
      expect(row.getByText('Yours')).toBeInTheDocument()
      const key = row.getByRole('img', { name: 'Credentials accepted' })
      expect(row.queryByRole('button', { name: /rejected/ })).not.toBeInTheDocument()
      await user.hover(key)
      expect(await screen.findByRole('tooltip')).toHaveTextContent('Credentials accepted')
    })

    it.each([null, undefined])(
      'should show no credential icon before anything checks the target (health: %s)',
      (health: null | undefined) => {
        const target = makeTarget({ target_registry_name: 'my_target', private: true, health })
        render(<TestWrapper><TargetTable {...defaultProps} targets={[target]} /></TestWrapper>)

        const row = rowFor('my_target')
        expect(row.getByText('Yours')).toBeInTheDocument()
        expect(row.queryByRole('img', { name: 'Credentials accepted' })).not.toBeInTheDocument()
        expect(row.queryByRole('button', { name: /rejected/ })).not.toBeInTheDocument()
      },
    )

    const unhealthyLabel = (health: TargetHealth) => `Unhealthy (checked ${checkedAt(health)}): ${health.reason}`

    const MIXED_PROBLEMS: TargetHealth = {
      status: 'unhealthy',
      reason: "Inner target 1: The provider rejected the target's credentials (HTTP 401). "
        + "Inner target 2: The provider has no such model or deployment at the target's endpoint (HTTP 404).",
      observed_at: '2026-01-01T00:00:00Z',
    }

    it.each([
      ['a missing deployment', NOT_FOUND],
      ['an unreachable endpoint', UNREACHABLE],
      ['inner targets with different problems', MIXED_PROBLEMS],
    ])('should show an unhealthy icon labeled with the reason for %s', async (_: string, health: TargetHealth) => {
      const user = userEvent.setup()
      const target = makeTarget({
        target_registry_name: 'my_target', private: true, health, allow_credential_updates: true,
      })
      render(<TestWrapper><TargetTable {...defaultProps} targets={[target]} /></TestWrapper>)

      const row = rowFor('my_target')
      expect(row.getByText('Yours')).toBeInTheDocument()
      const icon = row.getByRole('img', { name: unhealthyLabel(health) })
      expect(row.queryByRole('img', { name: 'Credentials accepted' })).not.toBeInTheDocument()
      expect(row.queryByRole('button', { name: /rejected/ })).not.toBeInTheDocument()
      await user.hover(icon)
      expect(await screen.findByRole('tooltip')).toHaveTextContent(unhealthyLabel(health))
    })

    it('should show the unhealthy reason to a keyboard user who tabs to the icon', async () => {
      const user = userEvent.setup()
      const target = makeTarget({ target_registry_name: 'my_target', private: true, health: NOT_FOUND })
      render(<TestWrapper><TargetTable {...defaultProps} targets={[target]} /></TestWrapper>)

      const icon = rowFor('my_target').getByRole('img', { name: unhealthyLabel(NOT_FOUND) })
      // Tab through the row's earlier controls until focus reaches the icon.
      for (let step = 0; step < 10 && document.activeElement !== icon; step++) {
        await user.tab()
      }
      expect(icon).toHaveFocus()
      expect(await screen.findByRole('tooltip')).toHaveTextContent(unhealthyLabel(NOT_FOUND))
    })

    it('should say when the unhealthy result was observed', () => {
      const target = makeTarget({
        target_registry_name: 'my_target', private: true, health: { ...NOT_FOUND, observed_at: '2026-03-04T15:30:00Z' },
      })
      render(<TestWrapper><TargetTable {...defaultProps} targets={[target]} /></TestWrapper>)

      const icon = rowFor('my_target').getByRole('img', { name: /^Unhealthy \(checked / })
      expect(icon).toHaveAccessibleName(expect.stringMatching(/^Unhealthy \(checked [^)]*2026[^)]*\): The provider has no such/))
    })

    it('should say when and why the credentials were rejected on the lock', () => {
      const health: TargetHealth = {
        ...CREDENTIALS_REJECTED,
        reason: "The provider rejected the target's credentials: PermissionDeniedError (HTTP 403): The principal "
          + 'does not have access to API/Operation.',
        status_code: 403,
        observed_at: '2026-03-04T15:30:00Z',
      }
      const target = makeTarget({ target_registry_name: 'my_target', private: true, health })
      render(<TestWrapper><TargetTable {...defaultProps} targets={[target]} /></TestWrapper>)

      const lock = rowFor('my_target').getByRole('button', { name: /^Credentials rejected \(checked / })
      expect(lock).toHaveAccessibleName(expect.stringMatching(
        /^Credentials rejected \(checked [^)]*2026[^)]*\): The provider rejected .*HTTP 403\): The principal does not have access/,
      ))
    })

    it('should show no icon for an inconclusive check', () => {
      const target = makeTarget({
        target_registry_name: 'my_target',
        private: true,
        health: { status: 'inconclusive', reason: 'The provider is rate limiting requests (HTTP 429).',
          status_code: 429, source: 'probe', observed_at: '2026-01-01T00:00:00Z' },
      })
      render(<TestWrapper><TargetTable {...defaultProps} targets={[target]} /></TestWrapper>)

      expect(rowFor('my_target').queryByRole('img', { name: /Unhealthy|Credentials accepted/ })).not.toBeInTheDocument()
      expect(rowFor('my_target').queryByRole('button', { name: /rejected/ })).not.toBeInTheDocument()
    })

    it('should explain that a target without credential updates needs its owner when the lock is clicked', async () => {
      const user = userEvent.setup()
      const target = makeTarget({
        target_registry_name: 'team_target', health: CREDENTIALS_REJECTED, allow_credential_updates: false,
      })
      render(<TestWrapper><TargetTable {...defaultProps} targets={[target]} /></TestWrapper>)

      await user.click(rowFor('team_target').getByRole('button', { name: NOT_UPDATABLE_MESSAGE }))

      expect(await screen.findByText(/ask whoever set it up/)).toBeInTheDocument()
      expect(screen.queryByText(/set-target-credential/, { selector: 'code' })).not.toBeInTheDocument()
    })

    it('should show a lock button labeled with how to update rejected credentials', async () => {
      const user = userEvent.setup()
      render(<TestWrapper><TargetTable {...defaultProps} targets={accountTargets} /></TestWrapper>)

      const row = rowFor('my_rejected')
      expect(row.getByText('Yours')).toBeInTheDocument()
      expect(row.queryByRole('img', { name: 'Credentials accepted' })).not.toBeInTheDocument()
      const lock = row.getByRole('button', { name: REJECTED_MESSAGE })
      await user.hover(lock)
      expect(await screen.findByRole('tooltip')).toHaveTextContent(REJECTED_MESSAGE)
    })

    it('should explain how to update rejected credentials when the lock is clicked, without an edit dialog', async () => {
      const user = userEvent.setup()
      render(<TestWrapper><TargetTable {...defaultProps} targets={accountTargets} /></TestWrapper>)

      await user.click(rowFor('my_rejected').getByRole('button', { name: REJECTED_MESSAGE }))

      const commands = await screen.findAllByText(/my_rejected/, { selector: 'code' })
      expect(commands.map((command: HTMLElement) => command.textContent)).toEqual([
        'PUT /api/targets/my_rejected/credentials',
        'pyrit_scan set-target-credential my_rejected',
      ])
      expect(commands[0].parentElement).toHaveTextContent(REJECTED_MESSAGE)
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
      expect(screen.queryByRole('textbox')).not.toBeInTheDocument()
    })

    it('should offer no credential row actions', () => {
      render(<TestWrapper><TargetTable {...defaultProps} targets={accountTargets} /></TestWrapper>)

      const cells = rowFor('my_rejected').getAllByRole('cell')
      const actions = within(cells[cells.length - 1] as HTMLElement).getAllByRole('button')
      expect(actions.map((button: HTMLElement) => button.getAttribute('aria-label'))).toEqual(['Hide my_rejected'])
    })

    it('should leave the account of inner targets blank', async () => {
      const user = userEvent.setup()
      const roundRobin = makeTarget({
        target_registry_name: 'rr_mixed',
        target_type: 'RoundRobinTarget',
        target_specific_params: { weights: [1, 1] },
        inner_targets: [
          { target_registry_name: 'inner_shared', target_type: 'OpenAIChatTarget' },
          {
            target_registry_name: 'inner_mine', target_type: 'OpenAIChatTarget',
            private: true, health: CREDENTIALS_REJECTED,
          },
        ],
      })
      render(<TestWrapper><TargetTable {...defaultProps} targets={[roundRobin]} /></TestWrapper>)

      await user.click(screen.getByRole('button', { name: 'Expand inner targets' }))
      const accountColumn = screen.getAllByRole('columnheader')
        .findIndex((header: HTMLElement) => header.getAttribute('aria-label') === 'Account')
      for (const name of [/#1 inner_shared/, /#2 inner_mine/]) {
        const innerRow = screen.getByRole('row', { name })
        expect(within(innerRow).getAllByRole('cell')[accountColumn]).toBeEmptyDOMElement()
        expect(within(innerRow).queryByText(/^(Shared|Yours)$/)).not.toBeInTheDocument()
      }
    })

    it('should filter targets by account', async () => {
      const user = userEvent.setup()
      render(<TestWrapper><TargetTable {...defaultProps} targets={accountTargets} /></TestWrapper>)

      await pickFilterOption(user, 'Filter by account:', 'Yours')
      expect(screen.queryByTestId('target-row-openai_chat_gpt4')).not.toBeInTheDocument()
      expect(screen.getByTestId('target-row-my_accepted')).toBeInTheDocument()
      expect(screen.getByTestId('target-row-my_rejected')).toBeInTheDocument()

      await pickFilterOption(user, 'Filter by account:', 'Yours')
      await pickFilterOption(user, 'Filter by account:', 'Shared')
      expect(screen.getByTestId('target-row-openai_chat_gpt4')).toBeInTheDocument()
      expect(screen.queryByTestId('target-row-my_accepted')).not.toBeInTheDocument()
    })

    it('should not offer the account filter when every target is shared', () => {
      render(<TestWrapper><TargetTable {...defaultProps} /></TestWrapper>)

      expect(screen.queryByRole('combobox', { name: 'Filter by account:' })).not.toBeInTheDocument()
    })
  })
})
