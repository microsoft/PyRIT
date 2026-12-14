import type { ReactNode } from 'react'

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { act, cleanup, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import { configurationApi, savedEntriesApi } from '@/services/api'
import type { RuntimeStatus } from '@/types'

import Reinitialize from './Reinitialize'

jest.mock('@/services/api', () => ({
  configurationApi: {
    getRuntimeStatus: jest.fn(),
    reinitialize: jest.fn(),
  },
  savedEntriesApi: { delete: jest.fn() },
}))

function TestWrapper({ children }: { children: ReactNode }) {
  return <FluentProvider theme={webLightTheme}>{children}</FluentProvider>
}

const ready: RuntimeStatus = {
  state: 'ready',
  generation: 'old',
  version: 'saved-v1',
  enabled: true,
  applying: false,
  outcome: 'success',
  message: 'PyRIT is ready.',
}
const POLL_INTERVAL_MS = 1_000
const SLOW_RESPONSE_MS = 2_500
const api = jest.mocked(configurationApi)

describe('Reinitialize', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    api.getRuntimeStatus.mockResolvedValue(ready)
    api.reinitialize.mockResolvedValue({ ...ready, state: 'initializing', applying: true })
  })

  it('protects unsaved edits without applying', async () => {
    render(
      <TestWrapper>
        <Reinitialize version="saved-v1" hasUnsavedChanges liveReinitializationEnabled />
      </TestWrapper>,
    )
    await waitFor(() => expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeDisabled())
    expect(api.reinitialize).not.toHaveBeenCalled()
    expect(screen.getByText(/Save or explicitly discard/)).toBeInTheDocument()
  })

  it('requires an explicit saved configuration opt-in', async () => {
    render(
      <TestWrapper>
        <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled={false} />
      </TestWrapper>,
    )
    await waitFor(() => expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeDisabled())
    expect(screen.getByText(/enable_live_reinitialization: true/)).toBeInTheDocument()
  })

  it('explains the multi-worker safety restriction', async () => {
    api.getRuntimeStatus.mockResolvedValue({ ...ready, enabled: false })
    render(
      <TestWrapper>
        <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
      </TestWrapper>,
    )
    await screen.findByText(/Reinitialization requires one backend worker and one replica/)
    expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeDisabled()
  })

  it('confirms the idle-only contract and sends only the saved version', async () => {
    const user = userEvent.setup()
    render(
      <TestWrapper>
        <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
      </TestWrapper>,
    )
    await waitFor(() => expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeEnabled())
    await user.click(screen.getByRole('button', { name: 'Reinitialize PyRIT' }))
    const dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByText(/runtime must be idle/i)).toBeInTheDocument()
    expect(within(dialog).getByText(/restart the backend/i)).toBeInTheDocument()
    expect(within(dialog).queryByRole('table')).not.toBeInTheDocument()
    expect(api.reinitialize).not.toHaveBeenCalled()
    await user.click(within(dialog).getByRole('button', { name: 'Reinitialize PyRIT' }))
    await waitFor(() => expect(api.reinitialize).toHaveBeenCalledWith('saved-v1'))
  })

  it('reports active work without stopping it', async () => {
    const user = userEvent.setup()
    api.reinitialize.mockResolvedValue({
      ...ready,
      outcome: 'busy',
      message: 'Wait for active work to finish, then retry.',
    })
    render(
      <TestWrapper>
        <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
      </TestWrapper>,
    )
    await waitFor(() => expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeEnabled())
    await user.click(screen.getByRole('button', { name: 'Reinitialize PyRIT' }))
    await user.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Reinitialize PyRIT' }))
    expect(await screen.findByText(/Wait for active work to finish, then retry/)).toBeInTheDocument()
  })

  it('requires a backend restart after a mutation failure', async () => {
    api.getRuntimeStatus.mockResolvedValue({
      ...ready,
      state: 'restart-required',
      outcome: 'restart-required',
      message: 'Restart the backend.',
    })
    render(
      <TestWrapper>
        <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
      </TestWrapper>,
    )
    expect(await screen.findByText(/Restart the backend/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeDisabled()
  })

  it('should let a failed restore be retried by reinitializing', async () => {
    const user = userEvent.setup()
    api.getRuntimeStatus.mockResolvedValue({
      ...ready,
      state: 'failed',
      outcome: 'restore-failed',
      message: "1 saved registry entry couldn't be restored.",
    })
    render(
      <TestWrapper>
        <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
      </TestWrapper>,
    )
    expect(await screen.findByText(/Runtime: failed\. 1 saved registry entry/)).toBeInTheDocument()
    await waitFor(() => expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeEnabled())
    await user.click(screen.getByRole('button', { name: 'Reinitialize PyRIT' }))
    await user.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Reinitialize PyRIT' }))
    await waitFor(() => expect(api.reinitialize).toHaveBeenCalledWith('saved-v1'))
  })

  it('should list the saved entries that could not be restored', async () => {
    api.getRuntimeStatus.mockResolvedValue({
      ...ready,
      state: 'failed',
      outcome: 'restore-failed',
      message: "3 saved registry entries couldn't be restored.",
      restore_failures: [
        {
          kind: 'targets',
          name: 'pool',
          reason: 'missing_dependency',
          message: "Uses target 'gone', which doesn't exist.",
          version: 'v1',
          dependency: { kind: 'targets', name: 'gone' },
        },
        {
          kind: 'scorers',
          name: 'refusal',
          reason: 'failed_dependency',
          message: "It uses an entry that couldn't be restored.",
          version: 'v2',
          dependency: { kind: 'targets', name: 'pool' },
        },
        {
          kind: 'converters',
          name: null,
          reason: 'unreadable_storage',
          message: "The saved converters couldn't be listed: permission denied",
          version: null,
          dependency: null,
        },
      ],
    })
    render(
      <TestWrapper>
        <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
      </TestWrapper>,
    )

    const region = await screen.findByRole('region', { name: "Saved entries that couldn't be restored" })
    expect(within(region).getByText("Target pool: Uses target 'gone', which doesn't exist.")).toBeInTheDocument()
    expect(within(region).getByText("Scorer refusal: It uses an entry that couldn't be restored. (target pool)"))
      .toBeInTheDocument()
    expect(within(region).getByText("Saved converters: The saved converters couldn't be listed: permission denied"))
      .toBeInTheDocument()
    expect(region).toHaveAttribute('tabindex', '0')
  })

  it('should let an administrator delete a saved entry that could not be restored', async () => {
    const user = userEvent.setup()
    const ghost = {
      kind: 'targets' as const,
      name: 'ghost',
      reason: 'unknown_class',
      message: "'Nope' is not a registered target class.",
      version: 'v1',
      dependency: null,
    }
    const folder = {
      kind: 'converters' as const,
      name: null,
      reason: 'unreadable_storage',
      message: "The saved converters couldn't be listed: permission denied",
      version: null,
      dependency: null,
    }
    api.getRuntimeStatus.mockResolvedValue({
      ...ready,
      state: 'failed',
      outcome: 'restore-failed',
      message: "2 saved registry entries couldn't be restored.",
      restore_failures: [ghost, folder],
    })
    jest.mocked(savedEntriesApi.delete).mockResolvedValue()
    render(
      <TestWrapper>
        <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
      </TestWrapper>,
    )

    const region = await screen.findByRole('region', { name: "Saved entries that couldn't be restored" })
    // A folder that couldn't be read isn't one saved entry, so it has nothing to delete.
    expect(within(region).getAllByRole('button').map((button) => button.getAttribute('aria-label'))).toEqual([
      'Delete target ghost',
    ])
    await user.click(within(region).getByRole('button', { name: 'Delete target ghost' }))
    const dialog = await screen.findByRole('dialog', { name: "Delete target 'ghost'?" })
    expect(within(dialog).getByText("'Nope' is not a registered target class.")).toBeInTheDocument()
    expect(within(dialog).getByText("Deleting removes its saved file, so it can't be restored later.")).toBeInTheDocument()
    api.getRuntimeStatus.mockResolvedValue({ ...ready, state: 'failed', restore_failures: [folder] })
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(savedEntriesApi.delete).toHaveBeenCalledWith('targets', 'ghost', 'v1')
    await waitFor(() => expect(within(region).queryByText(/Target ghost/)).not.toBeInTheDocument())
  })

  function failedTarget(name: string) {
    return {
      kind: 'targets' as const,
      name,
      reason: 'unknown_class',
      message: `'${name}' is not a registered target class.`,
      version: 'v1',
      dependency: null,
    }
  }

  async function deleteFailedTarget(user: ReturnType<typeof userEvent.setup>, name: string) {
    const region = await screen.findByRole('region', { name: "Saved entries that couldn't be restored" })
    await user.click(within(region).getByRole('button', { name: `Delete target ${name}` }))
    const dialog = await screen.findByRole('dialog', { name: `Delete target '${name}'?` })
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
  }

  it.each([
    ['the next entry', 'ghost', 'Delete target spirit'],
    ['the entry before it when it was the last one', 'spirit', 'Delete target ghost'],
  ])('should move the keyboard to %s after an entry that could not be restored is deleted', async (_case, deleted, next) => {
    const user = userEvent.setup()
    api.getRuntimeStatus.mockResolvedValue({
      ...ready, state: 'failed', restore_failures: [failedTarget('ghost'), failedTarget('spirit')],
    })
    jest.mocked(savedEntriesApi.delete).mockResolvedValue()
    render(
      <TestWrapper>
        <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
      </TestWrapper>,
    )

    await deleteFailedTarget(user, deleted)

    expect(screen.getByRole('button', { name: next })).toHaveFocus()
  })

  it.each([
    ['Reinitialize PyRIT', false, 'button'],
    ['the Reinitialize section while unsaved edits keep Reinitialize PyRIT disabled', true, 'region'],
  ] as const)('should move the keyboard to %s once no entry that could not be restored is left to delete', async (
    _case, hasUnsavedChanges, role,
  ) => {
    const user = userEvent.setup()
    api.getRuntimeStatus.mockResolvedValue({ ...ready, state: 'failed', restore_failures: [failedTarget('ghost')] })
    jest.mocked(savedEntriesApi.delete).mockResolvedValue()
    render(
      <TestWrapper>
        <Reinitialize version="saved-v1" hasUnsavedChanges={hasUnsavedChanges} liveReinitializationEnabled />
      </TestWrapper>,
    )

    await deleteFailedTarget(user, 'ghost')

    expect(screen.getByRole(role, { name: 'Reinitialize PyRIT' })).toHaveFocus()
  })

  it('should show no list when every saved entry was restored', async () => {
    api.getRuntimeStatus.mockResolvedValue({ ...ready, restore_failures: [] })
    render(
      <TestWrapper>
        <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
      </TestWrapper>,
    )

    await waitFor(() => expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeEnabled())
    expect(screen.queryByRole('region', { name: "Saved entries that couldn't be restored" })).not.toBeInTheDocument()
  })

  describe('runtime status polling', () => {
    beforeEach(() => {
      jest.useFakeTimers()
    })

    afterEach(() => {
      cleanup()
      jest.runOnlyPendingTimers()
      jest.useRealTimers()
      api.getRuntimeStatus.mockReset()
      api.reinitialize.mockReset()
    })

    it('should clear a mounted status-request error after three successful polls', async () => {
      const detail = 'Runtime status temporarily unavailable.'
      render(
        <TestWrapper>
          <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
        </TestWrapper>,
      )
      await waitFor(() => expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeEnabled())
      api.getRuntimeStatus.mockRejectedValueOnce({
        isAxiosError: true,
        response: { status: 503, data: { detail } },
      })

      await act(async () => { jest.advanceTimersByTime(POLL_INTERVAL_MS) })
      expect(screen.getByText(detail)).toBeInTheDocument()

      for (let poll = 0; poll < 3; poll++) {
        await act(async () => { jest.advanceTimersByTime(POLL_INTERVAL_MS) })
      }

      expect(api.getRuntimeStatus).toHaveBeenCalledTimes(5)
      expect(screen.queryByText(detail)).not.toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeEnabled()
    })

    it('should preserve an apply error while a simultaneous poll error recovers', async () => {
      const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
      const applyDetail = 'The saved configuration could not be applied.'
      const pollDetail = 'Runtime status temporarily unavailable.'
      api.reinitialize.mockRejectedValueOnce(new Error(applyDetail))
      render(
        <TestWrapper>
          <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
        </TestWrapper>,
      )
      await waitFor(() => expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeEnabled())
      await user.click(screen.getByRole('button', { name: 'Reinitialize PyRIT' }))
      await user.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Reinitialize PyRIT' }))
      expect(await screen.findByText(applyDetail)).toBeInTheDocument()
      api.getRuntimeStatus.mockRejectedValueOnce(new Error(pollDetail))

      await act(async () => { jest.advanceTimersByTime(POLL_INTERVAL_MS) })
      expect(screen.getByText(pollDetail)).toBeInTheDocument()
      expect(screen.getByText(applyDetail)).toBeInTheDocument()

      await act(async () => { jest.advanceTimersByTime(POLL_INTERVAL_MS) })
      expect(screen.queryByText(pollDetail)).not.toBeInTheDocument()
      expect(screen.getByText(applyDetail)).toBeInTheDocument()
    })

    it('should preserve a poll error when applying is accepted', async () => {
      const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
      const detail = 'Runtime status temporarily unavailable.'
      render(
        <TestWrapper>
          <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
        </TestWrapper>,
      )
      await waitFor(() => expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeEnabled())
      api.getRuntimeStatus.mockRejectedValueOnce(new Error(detail))
      await act(async () => { jest.advanceTimersByTime(POLL_INTERVAL_MS) })
      expect(screen.getByText(detail)).toBeInTheDocument()
      api.getRuntimeStatus.mockImplementation(() => new Promise<RuntimeStatus>((resolve: (status: RuntimeStatus) => void) => {
        setTimeout(() => { resolve(ready) }, 10_000)
      }))

      await user.click(screen.getByRole('button', { name: 'Reinitialize PyRIT' }))
      await user.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Reinitialize PyRIT' }))

      expect(await screen.findByText(/Runtime: initializing/)).toBeInTheDocument()
      expect(screen.getByText(detail)).toBeInTheDocument()
    })

    it('should retain a real restart-required status after a poll error recovers', async () => {
      const detail = 'Runtime status temporarily unavailable.'
      api.getRuntimeStatus.mockResolvedValue({
        ...ready,
        state: 'restart-required',
        outcome: 'restart-required',
        message: 'Restart the backend.',
      })
      render(
        <TestWrapper>
          <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
        </TestWrapper>,
      )
      expect(await screen.findByText(/Restart the backend/)).toBeInTheDocument()
      api.getRuntimeStatus.mockRejectedValueOnce(new Error(detail))
      await act(async () => { jest.advanceTimersByTime(POLL_INTERVAL_MS) })
      expect(screen.getByText(detail)).toBeInTheDocument()

      await act(async () => { jest.advanceTimersByTime(POLL_INTERVAL_MS) })

      expect(screen.queryByText(detail)).not.toBeInTheDocument()
      expect(screen.getByText(/Runtime: restart-required/)).toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeDisabled()
    })

    it('should accept a slow poll before starting another and keep the next failure visible', async () => {
      const detail = 'The next runtime status request failed.'
      api.getRuntimeStatus.mockImplementationOnce(() => new Promise<RuntimeStatus>((resolve: (status: RuntimeStatus) => void) => {
        setTimeout(() => { resolve(ready) }, SLOW_RESPONSE_MS)
      }))
      render(
        <TestWrapper>
          <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
        </TestWrapper>,
      )

      await act(async () => { jest.advanceTimersByTime(POLL_INTERVAL_MS) })
      expect(api.getRuntimeStatus).toHaveBeenCalledTimes(1)
      expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeDisabled()

      await act(async () => { jest.advanceTimersByTime(1_500) })
      expect(api.getRuntimeStatus).toHaveBeenCalledTimes(1)
      expect(screen.getByRole('button', { name: 'Reinitialize PyRIT' })).toBeEnabled()
      api.getRuntimeStatus.mockRejectedValueOnce(new Error(detail))

      await act(async () => { jest.advanceTimersByTime(500) })
      expect(api.getRuntimeStatus).toHaveBeenCalledTimes(2)
      expect(screen.getByText(detail)).toBeInTheDocument()
    })

    it('should stop polling after unmount while a slow request settles', async () => {
      api.getRuntimeStatus.mockImplementationOnce(() => new Promise<RuntimeStatus>((resolve: (status: RuntimeStatus) => void) => {
        setTimeout(() => { resolve(ready) }, SLOW_RESPONSE_MS)
      }))
      const { unmount } = render(
        <TestWrapper>
          <Reinitialize version="saved-v1" hasUnsavedChanges={false} liveReinitializationEnabled />
        </TestWrapper>,
      )
      await act(async () => { jest.advanceTimersByTime(POLL_INTERVAL_MS) })

      unmount()
      await act(async () => { jest.advanceTimersByTime(5_000) })

      expect(api.getRuntimeStatus).toHaveBeenCalledTimes(1)
      expect(screen.queryByRole('region', { name: 'Reinitialize PyRIT' })).not.toBeInTheDocument()
    })
  })
})
