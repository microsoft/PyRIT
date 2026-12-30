import type { ReactElement } from 'react'

import { FluentProvider, useFocusFinders, webLightTheme } from '@fluentui/react-components'
import { act, cleanup, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter, RouterProvider, useLocation, useNavigate } from 'react-router'

import { configurationApi, initializersApi } from '@/services/api'
import { installRouterTestRequest } from '@/test-utils/routerRequest'
import { deferred } from '@/test-utils/deferred'

import Configuration from './Configuration'
import { advanceAutoRefresh, installAutoRefreshTimers } from '@/test-utils/autoRefresh'

installAutoRefreshTimers()

jest.mock('@/services/api', () => ({
  configurationApi: {
    getRuntimeStatus: jest.fn().mockRejectedValue(new Error('Runtime status unavailable')),
    getContent: jest.fn(),
    updateContent: jest.fn(),
    listEnvironmentFiles: jest.fn(),
    getEnvironmentFile: jest.fn(),
    updateEnvironmentFile: jest.fn(),
  },
  initializersApi: {
    getSettings: jest.fn(),
    listRegistered: jest.fn(),
    listCustom: jest.fn(),
    register: jest.fn(),
    unregister: jest.fn(),
  },
}))

const mockedConfigurationApi = jest.mocked(configurationApi)
const mockedInitializersApi = jest.mocked(initializersApi)

function RouterProbe(): ReactElement {
  // Keep Fluent focus management mounted across routes, like the app shell.
  useFocusFinders()
  const location = useLocation()
  const navigate = useNavigate()

  return (
    <>
      <output aria-label="Current URL">{location.pathname}{location.search}</output>
      <button type="button" onClick={() => void navigate(-1)}>Go back</button>
      <button type="button" onClick={() => void navigate('/scanner/launch')}>Go to scanner</button>
    </>
  )
}

function renderPage(
  initialPath = '/config',
  previousEntries: string[] = [],
): ReturnType<typeof createMemoryRouter> {
  const router = createMemoryRouter([
    {
      path: '/config',
      element: (
        <>
          <main>
            <Configuration />
          </main>
          <RouterProbe />
        </>
      ),
    },
    {
      path: '*',
      element: (
        <>
          <h1>Other page</h1>
          <RouterProbe />
        </>
      ),
    },
  ], {
    initialEntries: [...previousEntries, initialPath],
    initialIndex: previousEntries.length,
  })

  render(
    <FluentProvider theme={webLightTheme}>
      <RouterProvider router={router} />
    </FluentProvider>,
  )
  return router
}

async function rejectConfigurationSave(status = 409): Promise<{
  user: ReturnType<typeof userEvent.setup>
  editor: HTMLElement
}> {
  const user = userEvent.setup()
  mockedConfigurationApi.updateContent.mockRejectedValueOnce({
    isAxiosError: true, response: { status, data: { detail: 'Configuration save failed.' } },
  })
  renderPage()
  const editor = await screen.findByRole('textbox', { name: 'Configuration YAML' })
  expect(screen.queryByRole('button', { name: 'Reload from disk' })).not.toBeInTheDocument()
  await user.type(editor, '# draft')
  await user.click(screen.getByRole('button', { name: 'Save' }))
  await screen.findByText('Configuration save failed.')
  return { user, editor }
}

async function leavePendingConfigurationSave(user: ReturnType<typeof userEvent.setup>): Promise<void> {
  const editor = await screen.findByLabelText('Configuration YAML')
  await user.clear(editor)
  await user.type(editor, '# retained draft')
  await user.click(screen.getByRole('button', { name: 'Save' }))
  await user.click(screen.getByRole('tab', { name: 'Environment & Secrets' }))
  await user.click(await screen.findByRole('button', { name: 'Leave' }))
  await screen.findByLabelText('Environment file contents')
}

describe('Configuration', () => {
  let restoreRequest: () => void
  beforeAll(() => {
    restoreRequest = installRouterTestRequest()
  })

  afterAll(() => { restoreRequest() })

  beforeEach(() => {
    jest.clearAllMocks()
    mockedConfigurationApi.getContent.mockResolvedValue({
      content: 'operator: alice\n',
      source: 'C:/Users/test/.pyrit/config.yaml',
      version: 'config-v1',
      live_reinitialization_enabled: false,
    })
    mockedConfigurationApi.listEnvironmentFiles.mockResolvedValue({
      items: [
        { id: '0', name: '.env', path: 'C:/Users/test/.pyrit/.env', content: '', exists: true, version: 'v1' },
        { id: '1', name: '.env.local', path: 'C:/Users/test/.pyrit/.env.local', content: '', exists: false, version: 'v1' },
      ],
    })
    mockedConfigurationApi.getEnvironmentFile.mockResolvedValue({
      id: '0',
      name: '.env',
      path: 'C:/Users/test/.pyrit/.env',
      content: 'API_KEY=value\n',
      exists: true,
      version: 'v1',
    })
    mockedInitializersApi.listCustom.mockResolvedValue({
      source: 'C:/Users/test/.pyrit/custom_initializers',
      items: [{
        initializer_name: 'custom_target',
        script_content: 'class CustomTargetInitializer: pass',
        source: 'C:/Users/test/.pyrit/custom_initializers/custom_target.py',
      }],
    })
    mockedInitializersApi.register.mockResolvedValue()
    mockedInitializersApi.unregister.mockResolvedValue()
    mockedInitializersApi.getSettings.mockResolvedValue({
      configured: [
        { initializer_name: 'target', parameters: { tags: ['default'] }, background: false, order_index: 0 },
      ],
    })
    mockedInitializersApi.listRegistered.mockResolvedValue({
      items: [{
        initializer_name: 'target',
        initializer_type: 'TargetInitializer',
        description: 'Registers targets.',
        required_env_vars: [],
        supported_parameters: [],
      }],
      pagination: { limit: 200, has_more: false },
    })
  })

  it('should load and display configuration content', async () => {
    renderPage()

    expect(screen.getAllByRole('main')).toHaveLength(1)
    expect(screen.getByRole('heading', { level: 1, name: 'Configuration' })).toBeInTheDocument()
    expect(await screen.findByLabelText('Configuration YAML')).toHaveValue('operator: alice\n')
    expect(screen.getByRole('navigation', { name: 'Configuration files' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /\.pyrit_conf/i })).toHaveAttribute('aria-current', 'page')
    expect(screen.getByText('C:/Users/test/.pyrit/config.yaml', { selector: 'label' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Copy YAML source' })).toBeInTheDocument()
    expect(screen.getByTestId('yaml-highlight').innerHTML).toContain('token key atrule')
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled()
  })

  it('should save edited configuration content', async () => {
    const user = userEvent.setup()
    mockedConfigurationApi.updateContent.mockResolvedValue({
      content: 'operator: bob\n',
      source: 'C:/Users/test/.pyrit/config.yaml',
      version: 'config-v2',
      live_reinitialization_enabled: true,
    })
    renderPage()

    const editor = await screen.findByLabelText('Configuration YAML')
    await user.clear(editor)
    await user.type(editor, 'operator: bob\n')
    await user.click(screen.getByRole('button', { name: 'Save' }))

    expect(mockedConfigurationApi.updateContent).toHaveBeenCalledWith({
      content: 'operator: bob\n',
      version: 'config-v1',
    })
    expect(await screen.findByText(/Configuration saved. Reinitialize PyRIT/i)).toBeInTheDocument()
    await advanceAutoRefresh()
    expect(screen.getByText(/Configuration saved. Reinitialize PyRIT/i)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Dismiss notification' }))
    expect(screen.queryByText(/Configuration saved. Reinitialize PyRIT/i)).not.toBeInTheDocument()
    const reads = mockedConfigurationApi.getContent.mock.calls.length
    await advanceAutoRefresh()
    expect(mockedConfigurationApi.getContent).toHaveBeenCalledTimes(reads + 1)
    expect(screen.queryByText(/Configuration saved. Reinitialize PyRIT/i)).not.toBeInTheDocument()
  })

  it('should show a load error', async () => {
    mockedConfigurationApi.getContent.mockRejectedValue(new Error('Configuration unavailable'))
    renderPage()

    expect(await screen.findByText('Configuration unavailable')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Dismiss notification' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reload from disk' })).not.toBeInTheDocument()
  })

  it.each([400, 403, 500])('should not offer disk recovery for a non-conflict save error: %s', async (status: number) => {
    await rejectConfigurationSave(status)
    expect(screen.queryByRole('button', { name: 'Reload from disk' })).not.toBeInTheDocument()
  })

  it('should not expose conflict recovery for a failed configuration read with HTTP 409', async () => {
    mockedConfigurationApi.getContent.mockRejectedValueOnce({
      isAxiosError: true, response: { status: 409, data: { detail: 'Configuration read conflict.' } },
    })
    renderPage()
    expect(await screen.findByText('Configuration read conflict.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reload from disk' })).not.toBeInTheDocument()
  })

  it('should retain the configuration draft and save version when recovery is cancelled', async () => {
    const { user, editor } = await rejectConfigurationSave()
    await user.click(screen.getByRole('button', { name: 'Reload from disk' }))
    const confirmation = await screen.findByRole('dialog', { name: 'Reload from disk?' })
    await user.click(within(confirmation).getByRole('button', { name: 'Keep editing' }))
    await screen.findByRole('textbox', { name: 'Configuration YAML' })
    expect(editor).toHaveValue('operator: alice\n# draft')
    expect(mockedConfigurationApi.getContent).toHaveBeenCalledTimes(1)
    mockedConfigurationApi.updateContent.mockResolvedValueOnce({
      content: 'operator: alice\n# draft', source: 'review.yaml', version: 'saved-v2',
      live_reinitialization_enabled: false,
    })
    await user.click(screen.getByRole('button', { name: 'Save' }))
    expect(mockedConfigurationApi.updateContent).toHaveBeenLastCalledWith({
      content: 'operator: alice\n# draft', version: 'config-v1',
    })
  })

  it('should adopt fresh configuration content and version only after confirmed recovery succeeds', async () => {
    const { user, editor } = await rejectConfigurationSave()
    const read = deferred<Awaited<ReturnType<typeof configurationApi.getContent>>>()
    mockedConfigurationApi.getContent.mockReturnValueOnce(read.promise)
    await user.click(screen.getByRole('button', { name: 'Reload from disk' }))
    await user.click(await screen.findByRole('button', { name: 'Discard and reload' }))
    await waitFor(() => expect(editor).toBeDisabled())
    await advanceAutoRefresh()
    expect(mockedConfigurationApi.getContent).toHaveBeenCalledTimes(2)
    expect(mockedConfigurationApi.updateContent).toHaveBeenCalledTimes(1)
    await act(async () => { read.resolve({
      content: 'operator: disk\n', source: 'review.yaml', version: 'disk-v2',
      live_reinitialization_enabled: false,
    }) })
    await waitFor(() => expect(editor).toHaveValue('operator: disk\n'))
    expect(screen.getByRole('textbox', { name: 'Configuration YAML' })).toBe(editor)
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(/^\/config$/)
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled()
    expect(screen.queryByRole('button', { name: 'Reload from disk' })).not.toBeInTheDocument()
    await user.type(editor, '# edit')
    mockedConfigurationApi.updateContent.mockResolvedValueOnce({
      content: 'operator: disk\n# edit', source: 'review.yaml', version: 'saved-v3',
      live_reinitialization_enabled: false,
    })
    await user.click(screen.getByRole('button', { name: 'Save' }))
    expect(mockedConfigurationApi.updateContent).toHaveBeenLastCalledWith({
      content: 'operator: disk\n# edit', version: 'disk-v2',
    })
  })

  it('should retain the configuration draft and version when a confirmed recovery read fails', async () => {
    const { user, editor } = await rejectConfigurationSave()
    mockedConfigurationApi.getContent.mockRejectedValueOnce(new Error('Recovery read failed.'))
    await user.click(screen.getByRole('button', { name: 'Reload from disk' }))
    await user.click(await screen.findByRole('button', { name: 'Discard and reload' }))
    expect(await screen.findByText('Recovery read failed.')).toBeInTheDocument()
    expect(editor).toHaveValue('operator: alice\n# draft')
    expect(await screen.findByRole('button', { name: 'Reload from disk' })).toBeEnabled()
    mockedConfigurationApi.updateContent.mockResolvedValueOnce({
      content: 'operator: alice\n# draft', source: 'review.yaml', version: 'saved-v2',
      live_reinitialization_enabled: false,
    })
    await user.click(screen.getByRole('button', { name: 'Save' }))
    expect(mockedConfigurationApi.updateContent).toHaveBeenLastCalledWith({
      content: 'operator: alice\n# draft', version: 'config-v1',
    })
  })

  it('should edit and save a selected environment file with dotenv highlighting', async () => {
    const user = userEvent.setup()
    mockedConfigurationApi.updateEnvironmentFile.mockResolvedValue({
      id: '0',
      name: '.env',
      path: 'C:/Users/test/.pyrit/.env',
      content: 'API_KEY=updated\n',
      exists: true,
      version: 'v2',
    })
    renderPage()

    await user.click(screen.getByRole('tab', { name: 'Environment & Secrets' }))
    const editor = await screen.findByLabelText('Environment file contents')
    expect(screen.getByText('C:/Users/test/.pyrit/.env', { selector: 'label' })).toBeInTheDocument()
    expect(screen.getByTitle('C:/Users/test/.pyrit/.env')).toBeInTheDocument()
    expect(editor).toHaveValue('API_KEY=value\n')
    expect(screen.getByTestId('dotenv-highlight').innerHTML).toContain('token key atrule')
    expect(screen.getByRole('button', { name: 'Copy dotenv source' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /\.env\.local/i })).toHaveTextContent('(new)')

    await user.clear(editor)
    await user.type(editor, 'API_KEY=updated\n')
    await user.click(screen.getByRole('button', { name: 'Save' }))

    expect(mockedConfigurationApi.updateEnvironmentFile).toHaveBeenCalledWith('0', {
      content: 'API_KEY=updated\n',
      version: 'v1',
    })
  })

  it('should display and update an AKV environment source', async () => {
    const user = userEvent.setup()
    const secretUrl = 'https://vault.vault.azure.net/secrets/bootstrap'
    mockedConfigurationApi.listEnvironmentFiles.mockResolvedValue({
      items: [
        { id: 'akv:0', name: 'AKV: bootstrap', path: secretUrl, content: '', exists: true, version: 'v1' },
      ],
    })
    mockedConfigurationApi.getEnvironmentFile.mockResolvedValue({
      id: 'akv:0',
      name: 'AKV: bootstrap',
      path: secretUrl,
      content: 'API_KEY=before\n',
      exists: true,
      version: 'v1',
    })
    mockedConfigurationApi.updateEnvironmentFile.mockResolvedValue({
      id: 'akv:0',
      name: 'AKV: bootstrap',
      path: secretUrl,
      content: 'API_KEY=after\n',
      exists: true,
      version: 'v2',
    })
    renderPage()

    await user.click(screen.getByRole('tab', { name: 'Environment & Secrets' }))
    expect(await screen.findByRole('button', { name: /AKV: bootstrap/i })).toBeInTheDocument()
    expect(screen.getByTitle(secretUrl)).toBeInTheDocument()
    const editor = await screen.findByLabelText('Environment file contents')
    expect(screen.getByText(secretUrl, { selector: 'label' })).toBeInTheDocument()
    await user.clear(editor)
    await user.type(editor, 'API_KEY=after\n')
    await user.click(screen.getByRole('button', { name: 'Save' }))

    expect(mockedConfigurationApi.updateEnvironmentFile).toHaveBeenCalledWith('akv:0', {
      content: 'API_KEY=after\n',
      version: 'v1',
    })
  })

  it('should list and register custom initializers', async () => {
    const user = userEvent.setup()
    renderPage()

    await user.click(screen.getByRole('tab', { name: 'Custom Initializers' }))
    expect(await screen.findByText(
      'C:/Users/test/.pyrit/custom_initializers/custom_target.py',
      { selector: 'label' },
    )).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Add initializer' }))
    const dialog = await screen.findByRole('dialog', { name: 'Add custom initializer' })
    const nameInput = within(dialog).getByRole('textbox', { name: /Initializer name/ })
    await user.type(nameInput, 'new_custom')
    await user.type(within(dialog).getByRole('textbox', { name: 'Python source' }), 'class NewCustom: pass')
    await user.click(within(dialog).getByRole('button', { name: 'Add' }))

    await waitFor(() => {
      expect(mockedInitializersApi.register).toHaveBeenCalledWith({
        name: 'new_custom',
        script_content: 'class NewCustom: pass',
      })
    })
  })

  it('should keep the add initializer dialog accessible after modal housekeeping', async () => {
    jest.useFakeTimers()
    try {
      const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
      renderPage()

      await user.click(screen.getByRole('tab', { name: 'Custom Initializers' }))
      expect(await screen.findByText(
        'C:/Users/test/.pyrit/custom_initializers/custom_target.py',
        { selector: 'label' },
      )).toBeInTheDocument()
      await user.click(screen.getByRole('button', { name: 'Add initializer' }))

      // Tabster defers its modal aria-hidden update by 250 ms.
      await act(async () => {
        jest.advanceTimersByTime(250)
      })

      const dialog = screen.getByRole('dialog', { name: 'Add custom initializer' })
      expect(within(dialog).getByRole('textbox', { name: /Initializer name/ })).toHaveFocus()
      expect(within(dialog).getByRole('button', { name: 'Add' })).toBeDisabled()
      await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
      expect(screen.queryByRole('dialog', { name: 'Add custom initializer' })).not.toBeInTheDocument()
    } finally {
      cleanup()
      jest.runOnlyPendingTimers()
      jest.useRealTimers()
    }
  })

  it('should show configured initializers without a runtime apply action', async () => {
    const user = userEvent.setup()
    renderPage()

    await user.click(screen.getByRole('tab', { name: 'Initializers' }))

    expect(await screen.findByTestId('configured-initializer-row-0')).toHaveTextContent('Registers targets.')
    expect(screen.queryByRole('button', { name: 'Apply now' })).not.toBeInTheDocument()
  })

  it('should restore a linked tab and preserve unrelated query parameters', async () => {
    const user = userEvent.setup()
    renderPage('/config?source=docs&tab=environment')

    expect(screen.getByRole('tab', { name: 'Environment & Secrets', selected: true })).toBeInTheDocument()
    expect(await screen.findByLabelText('Environment file contents')).toBeInTheDocument()

    await user.click(screen.getByRole('tab', { name: 'Initializers' }))
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(/^\/config\?source=docs&tab=initializers$/)

    await user.click(screen.getByRole('tab', { name: 'PyRIT Configuration' }))
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(/^\/config\?source=docs$/)
  })

  it('should restore the previous tab through browser history', async () => {
    const user = userEvent.setup()
    renderPage()

    await user.click(screen.getByRole('tab', { name: 'Environment & Secrets' }))
    await user.click(screen.getByRole('tab', { name: 'Initializers' }))
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(/^\/config\?tab=initializers$/)

    await user.click(screen.getByRole('button', { name: 'Go back' }))
    expect(screen.getByRole('tab', { name: 'Environment & Secrets', selected: true })).toBeInTheDocument()
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(/^\/config\?tab=environment$/)
  })

  it('should fall back to the configuration tab for an unknown URL value', async () => {
    renderPage('/config?tab=unknown')

    expect(screen.getByRole('tab', { name: 'PyRIT Configuration', selected: true })).toBeInTheDocument()
    expect(await screen.findByLabelText('Configuration YAML')).toBeInTheDocument()
  })

  it('should keep configuration edits when tab navigation is cancelled and discard them when confirmed', async () => {
    const user = userEvent.setup()
    renderPage()

    const editor = await screen.findByLabelText('Configuration YAML')
    await user.clear(editor)
    await user.type(editor, 'operator: unsaved\n')
    await user.click(screen.getByRole('tab', { name: 'Environment & Secrets' }))

    expect(await screen.findByRole('dialog', { name: 'Discard unsaved changes?' })).toBeInTheDocument()
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(/^\/config$/)
    await user.click(screen.getByRole('button', { name: 'Keep editing' }))
    expect(screen.getByLabelText('Configuration YAML')).toHaveValue('operator: unsaved\n')

    await user.click(await screen.findByRole('tab', { name: 'Environment & Secrets' }))
    await user.click(await screen.findByRole('button', { name: 'Discard changes' }))
    expect(await screen.findByLabelText('Environment file contents')).toBeInTheDocument()

    await user.click(await screen.findByRole('tab', { name: 'PyRIT Configuration' }))
    expect(await screen.findByLabelText('Configuration YAML')).toHaveValue('operator: alice\n')
  })

  it('should guard environment edits when changing configuration tabs', async () => {
    const user = userEvent.setup()
    renderPage('/config?tab=environment')

    const editor = await screen.findByLabelText('Environment file contents')
    await user.clear(editor)
    await user.type(editor, 'API_KEY=unsaved\n')
    await user.click(screen.getByRole('tab', { name: 'Initializers' }))

    expect(await screen.findByRole('dialog', { name: 'Discard unsaved changes?' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Keep editing' }))
    expect(screen.getByLabelText('Environment file contents')).toHaveValue('API_KEY=unsaved\n')

    await user.click(await screen.findByRole('tab', { name: 'Initializers' }))
    await user.click(await screen.findByRole('button', { name: 'Discard changes' }))
    expect(await screen.findByTestId('configured-initializer-row-0')).toBeInTheDocument()
  })

  it('should let PyRIT be reinitialized after environment edits are discarded by leaving the tab', async () => {
    const user = userEvent.setup()
    renderPage('/config?tab=environment')

    const warning = 'Save or explicitly discard unsaved edits before reinitializing.'
    const editor = await screen.findByLabelText('Environment file contents')
    await user.clear(editor)
    await user.type(editor, 'API_KEY=unsaved\n')
    expect(screen.getByText(warning)).toBeInTheDocument()

    await user.click(screen.getByRole('tab', { name: 'Initializers' }))
    await user.click(await screen.findByRole('button', { name: 'Discard changes' }))
    expect(await screen.findByTestId('configured-initializer-row-0')).toBeInTheDocument()

    // The edits were discarded on purpose, and the editor that held them is closed.
    await waitFor(() => expect(screen.queryByText(warning)).not.toBeInTheDocument())
  })

  it('should refresh the configuration again after environment edits are discarded by leaving the tab', async () => {
    const user = userEvent.setup()
    renderPage('/config?tab=environment')

    const editor = await screen.findByLabelText('Environment file contents')
    await user.clear(editor)
    await user.type(editor, 'API_KEY=unsaved\n')
    await user.click(screen.getByRole('tab', { name: 'Initializers' }))
    await user.click(await screen.findByRole('button', { name: 'Discard changes' }))
    expect(await screen.findByTestId('configured-initializer-row-0')).toBeInTheDocument()

    await user.click(await screen.findByRole('tab', { name: 'PyRIT Configuration' }))
    expect(await screen.findByLabelText('Configuration YAML')).toBeInTheDocument()
    const reads = mockedConfigurationApi.getContent.mock.calls.length
    await advanceAutoRefresh()
    expect(mockedConfigurationApi.getContent).toHaveBeenCalledTimes(reads + 1)
  })

  it('should guard application navigation and browser history', async () => {
    const user = userEvent.setup()
    renderPage('/config', ['/'])

    const editor = await screen.findByLabelText('Configuration YAML')
    await user.type(editor, '# unsaved')
    await user.click(screen.getByRole('button', { name: 'Go to scanner' }))

    expect(await screen.findByRole('dialog', { name: 'Discard unsaved changes?' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Keep editing' }))
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(/^\/config$/)

    await user.click(await screen.findByRole('button', { name: 'Go back' }))
    expect(await screen.findByRole('dialog', { name: 'Discard unsaved changes?' })).toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'Discard changes' }))
    expect(await screen.findByRole('heading', { name: 'Other page' })).toBeInTheDocument()
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(/^\/$/)
  })

  it('should describe a save in progress instead of offering to discard it', async () => {
    const user = userEvent.setup()
    const saving = deferred<Awaited<ReturnType<typeof configurationApi.updateContent>>>()
    mockedConfigurationApi.updateContent.mockReturnValueOnce(saving.promise)
    renderPage()

    const editor = await screen.findByLabelText('Configuration YAML')
    await user.type(editor, '# draft')
    await user.click(screen.getByRole('button', { name: 'Save' }))
    expect(screen.getByRole('button', { name: 'Saving...' })).toBeDisabled()
    await user.click(screen.getByRole('button', { name: 'Go to scanner' }))

    // The request is already on its way, so nothing can be discarded from here on.
    const dialog = await screen.findByRole('dialog')
    expect(dialog).toHaveAccessibleName('Leave while saving?')
    expect(dialog).toHaveTextContent('failure on the PyRIT Configuration tab')
    expect(dialog).not.toHaveTextContent(/will be lost/)
    expect(screen.getByRole('button', { name: 'Stay' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Discard changes' })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Stay' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(await screen.findByLabelText('Current URL')).toHaveTextContent(/^\/config$/)

    await user.click(await screen.findByRole('button', { name: 'Go to scanner' }))
    await user.click(await screen.findByRole('button', { name: 'Leave' }))
    expect(await screen.findByRole('heading', { name: 'Other page' })).toBeInTheDocument()
    expect(mockedConfigurationApi.updateContent).toHaveBeenCalledTimes(1)
    await act(async () => {
      saving.resolve({
        content: '# draft', source: 'C:/Users/test/.pyrit/config.yaml',
        version: 'config-v2', live_reinitialization_enabled: false,
      })
    })
  })

  it('should keep the configuration draft when a save fails after the operator left during it', async () => {
    const user = userEvent.setup()
    const saving = deferred<Awaited<ReturnType<typeof configurationApi.updateContent>>>()
    mockedConfigurationApi.updateContent.mockReturnValueOnce(saving.promise)
    renderPage()

    const editor = await screen.findByLabelText('Configuration YAML')
    await user.clear(editor)
    await user.type(editor, '# draft')
    await user.click(screen.getByRole('button', { name: 'Save' }))
    await user.click(screen.getByRole('tab', { name: 'Environment & Secrets' }))
    await user.click(await screen.findByRole('button', { name: 'Leave' }))
    expect(await screen.findByLabelText('Environment file contents')).toBeInTheDocument()

    await act(async () => {
      saving.reject({ isAxiosError: true, response: { status: 409, data: { detail: 'Configuration save failed.' } } })
    })

    await user.click(await screen.findByRole('tab', { name: 'PyRIT Configuration' }))
    expect(await screen.findByText('Configuration save failed.')).toBeInTheDocument()
    expect(screen.getByLabelText('Configuration YAML')).toHaveValue('# draft')

    // Leaving promised that the save continues, so the draft stays protected until it has.
    const event = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(event)
    expect(event.defaultPrevented).toBe(true)
  })

  it('should protect a retained configuration draft while another tab is selected', async () => {
    const user = userEvent.setup()
    const saving = deferred<Awaited<ReturnType<typeof configurationApi.updateContent>>>()
    mockedConfigurationApi.updateContent.mockReturnValueOnce(saving.promise)
    renderPage()
    await leavePendingConfigurationSave(user)
    await act(async () => { saving.reject(new Error('Configuration save failed.')) })

    const event = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(event)
    expect(event.defaultPrevented).toBe(true)
    await user.click(screen.getByRole('button', { name: 'Go to scanner' }))
    expect(await screen.findByRole('dialog', { name: 'Discard unsaved changes?' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Keep editing' }))

    await user.click(await screen.findByRole('tab', { name: 'PyRIT Configuration' }))
    expect(await screen.findByLabelText('Configuration YAML')).toHaveValue('# retained draft')
    expect(screen.getByText('Configuration save failed.')).toBeInTheDocument()
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it('should keep a retained configuration draft when discarding a different editor', async () => {
    const user = userEvent.setup()
    const saving = deferred<Awaited<ReturnType<typeof configurationApi.updateContent>>>()
    mockedConfigurationApi.updateContent.mockReturnValueOnce(saving.promise)
    renderPage()
    await leavePendingConfigurationSave(user)
    await act(async () => { saving.reject(new Error('Configuration save failed.')) })
    await user.type(screen.getByLabelText('Environment file contents'), '# environment draft')

    await user.click(screen.getByRole('tab', { name: 'PyRIT Configuration' }))
    await user.click(await screen.findByRole('button', { name: 'Discard changes' }))
    expect(await screen.findByLabelText('Configuration YAML')).toHaveValue('# retained draft')
    expect(screen.getByText('Configuration save failed.')).toBeInTheDocument()
  })

  it.each(['tab', 'application'] as const)(
    'should warn about an unsent environment draft during a background save on %s navigation',
    async (destination: 'tab' | 'application') => {
      const user = userEvent.setup()
      const saving = deferred<Awaited<ReturnType<typeof configurationApi.updateContent>>>()
      mockedConfigurationApi.updateContent.mockReturnValueOnce(saving.promise)
      renderPage()
      await leavePendingConfigurationSave(user)
      await user.type(screen.getByLabelText('Environment file contents'), '# environment draft')

      await user.click(destination === 'tab'
        ? screen.getByRole('tab', { name: 'PyRIT Configuration' })
        : screen.getByRole('button', { name: 'Go to scanner' }))
      const dialog = await screen.findByRole('dialog', { name: 'Discard unsaved changes?' })
      expect(dialog).toHaveTextContent('will be lost')
      expect(dialog).not.toHaveTextContent('The save is still running')
      expect(mockedConfigurationApi.updateEnvironmentFile).not.toHaveBeenCalled()
      await user.click(screen.getByRole('button', { name: 'Keep editing' }))
      expect(await screen.findByLabelText('Environment file contents')).toHaveValue('API_KEY=value\n# environment draft')
      await act(async () => {
        saving.resolve({
          content: '# retained draft', source: 'C:/Users/test/.pyrit/config.yaml',
          version: 'config-v2', live_reinitialization_enabled: false,
        })
      })
    },
  )

  it('should describe a background save on page exit and dismiss its warning when it finishes', async () => {
    const user = userEvent.setup()
    const saving = deferred<Awaited<ReturnType<typeof configurationApi.updateContent>>>()
    mockedConfigurationApi.updateContent.mockReturnValueOnce(saving.promise)
    renderPage()
    await leavePendingConfigurationSave(user)

    await user.click(screen.getByRole('button', { name: 'Go to scanner' }))
    const dialog = await screen.findByRole('dialog', { name: 'Leave while saving?' })
    expect(dialog).toHaveTextContent('failure on the PyRIT Configuration tab')
    await act(async () => {
      saving.resolve({
        content: '# retained draft', source: 'C:/Users/test/.pyrit/config.yaml',
        version: 'config-v2', live_reinitialization_enabled: false,
      })
    })
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(/^\/config\?tab=environment$/)
    const event = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(event)
    expect(event.defaultPrevented).toBe(false)
  })

  it('should describe an environment file save in progress instead of offering to discard it', async () => {
    const user = userEvent.setup()
    const saving = deferred<Awaited<ReturnType<typeof configurationApi.updateEnvironmentFile>>>()
    mockedConfigurationApi.updateEnvironmentFile.mockReturnValueOnce(saving.promise)
    renderPage('/config?tab=environment')

    const editor = await screen.findByLabelText('Environment file contents')
    await user.clear(editor)
    await user.type(editor, '# draft')
    await user.click(screen.getByRole('button', { name: 'Save' }))
    expect(screen.getByRole('button', { name: 'Saving...' })).toBeDisabled()
    await user.click(screen.getByRole('button', { name: 'Go to scanner' }))

    // Leaving closes this editor, so a failure would be reported nowhere and the draft would not stay.
    const dialog = await screen.findByRole('dialog')
    expect(dialog).toHaveAccessibleName('Leave while saving?')
    expect(dialog).not.toHaveTextContent(/will be lost/)
    expect(dialog).toHaveTextContent('the draft does not stay on this tab')

    await user.click(screen.getByRole('button', { name: 'Leave' }))
    expect(await screen.findByRole('heading', { name: 'Other page' })).toBeInTheDocument()
    expect(mockedConfigurationApi.updateEnvironmentFile).toHaveBeenCalledTimes(1)
    await act(async () => {
      saving.resolve({
        id: '0', name: '.env', path: 'C:/Users/test/.pyrit/.env', content: '# draft', exists: true, version: 'v2',
      })
    })
  })

  it('should stop describing a save once the environment editor has closed', async () => {
    const user = userEvent.setup()
    const saving = deferred<Awaited<ReturnType<typeof configurationApi.updateEnvironmentFile>>>()
    mockedConfigurationApi.updateEnvironmentFile.mockReturnValueOnce(saving.promise)
    renderPage('/config?tab=environment')

    const editor = await screen.findByLabelText('Environment file contents')
    await user.clear(editor)
    await user.type(editor, '# draft')
    await user.click(screen.getByRole('button', { name: 'Save' }))
    await user.click(screen.getByRole('tab', { name: 'PyRIT Configuration' }))
    await user.click(await screen.findByRole('button', { name: 'Leave' }))
    const configuration = await screen.findByLabelText('Configuration YAML')
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())

    // That editor is gone, so an ordinary unsaved edit gets the ordinary prompt again.
    await user.type(configuration, '# draft')
    await user.click(await screen.findByRole('button', { name: 'Go to scanner' }))
    expect(await screen.findByRole('dialog', { name: 'Discard unsaved changes?' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Keep editing' }))
  })

  it('should request browser confirmation before unloading unsaved changes', async () => {
    const user = userEvent.setup()
    renderPage()

    const editor = await screen.findByLabelText('Configuration YAML')
    await user.type(editor, '# unsaved')
    const event = new Event('beforeunload', { cancelable: true })

    expect(window.dispatchEvent(event)).toBe(false)
    expect(event.defaultPrevented).toBe(true)
  })

  it('should update clean configuration without replacing the editor or moving focus', async () => {
    renderPage()
    const editor = await screen.findByLabelText('Configuration YAML')
    editor.focus()
    mockedConfigurationApi.getContent.mockResolvedValueOnce({
      content: 'operator: remote\n', source: 'review.yaml', version: 'config-v2',
      live_reinitialization_enabled: false,
    })
    await advanceAutoRefresh()
    await waitFor(() => expect(editor).toHaveValue('operator: remote\n'))
    expect(screen.getByLabelText('Configuration YAML')).toBe(editor)
    expect(editor).toHaveFocus()
  })

  it('should not let an in-flight automatic read overwrite a new draft or its save version', async () => {
    const user = userEvent.setup()
    renderPage()
    const editor = await screen.findByLabelText('Configuration YAML')
    const pending = deferred<Awaited<ReturnType<typeof configurationApi.getContent>>>()
    mockedConfigurationApi.getContent.mockReturnValueOnce(pending.promise)
    await advanceAutoRefresh()
    await waitFor(() => expect(mockedConfigurationApi.getContent).toHaveBeenCalledTimes(2))
    await user.type(editor, '# keep draft')
    await act(async () => { pending.resolve({
      content: 'operator: remote\n', source: 'review.yaml', version: 'config-v2',
      live_reinitialization_enabled: false,
    }) })
    expect(editor).toHaveValue('operator: alice\n# keep draft')
    mockedConfigurationApi.updateContent.mockResolvedValueOnce({
      content: 'operator: alice\n# keep draft', source: 'review.yaml', version: 'config-v3',
      live_reinitialization_enabled: false,
    })
    await user.click(screen.getByRole('button', { name: 'Save' }))
    expect(mockedConfigurationApi.updateContent).toHaveBeenCalledWith({
      content: 'operator: alice\n# keep draft', version: 'config-v1',
    })
  })

  it('should skip automatic reads while configuration has unsaved content', async () => {
    const user = userEvent.setup()
    renderPage()

    const editor = await screen.findByLabelText('Configuration YAML')
    await user.type(editor, '# unsaved')
    await advanceAutoRefresh()
    expect(screen.queryByRole('button', { name: 'Reload file' })).not.toBeInTheDocument()
    expect(screen.queryByRole('dialog', { name: 'Discard unsaved changes?' })).not.toBeInTheDocument()
    expect(screen.getByLabelText('Configuration YAML')).toHaveValue('operator: alice\n# unsaved')
    expect(mockedConfigurationApi.getContent).toHaveBeenCalledTimes(1)
  })

  it('should skip automatic reads while an environment file has unsaved content', async () => {
    const user = userEvent.setup()
    renderPage('/config?tab=environment')

    const editor = await screen.findByLabelText('Environment file contents')
    await user.type(editor, '# unsaved')
    await advanceAutoRefresh()
    expect(screen.queryByRole('button', { name: 'Reload file' })).not.toBeInTheDocument()
    expect(screen.queryByRole('dialog', { name: 'Discard unsaved changes?' })).not.toBeInTheDocument()
    expect(screen.getByLabelText('Environment file contents')).toHaveValue('API_KEY=value\n# unsaved')
    expect(mockedConfigurationApi.listEnvironmentFiles).toHaveBeenCalledTimes(1)
  })

})
