import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { AxiosError, AxiosHeaders } from 'axios'

import { convertersApi, savedEntriesApi, scorersApi } from '@/services/api'
import type { RegistryEntryOrigin, RegistryRecipeKind, RestoreFailure } from '@/types'

import DeleteEntryButton from './DeleteEntryButton'

jest.mock('@/services/api', () => ({
  convertersApi: { getConverter: jest.fn(), deleteConverter: jest.fn() },
  scorersApi: { getScorer: jest.fn(), deleteScorer: jest.fn() },
  targetsApi: { getTarget: jest.fn(), deleteTarget: jest.fn() },
  techniquesApi: { getTechnique: jest.fn(), deleteTechnique: jest.fn() },
  savedEntriesApi: { delete: jest.fn() },
}))

const mockedConverters = jest.mocked(convertersApi)
const mockedScorers = jest.mocked(scorersApi)
const mockedSavedEntries = jest.mocked(savedEntriesApi)

// The dialog reads only an entry's origin and identity.
function entry(origin: RegistryEntryOrigin, hash = 'h1'): never {
  return { origin, identifier: { hash } } as never
}

function apiError(status: number, detail: string, type?: string): AxiosError {
  const headers = new AxiosHeaders()
  return new AxiosError('Request failed', 'ERR_BAD_REQUEST', { headers }, null, {
    status, statusText: '', headers: {}, config: { headers }, data: type ? { detail, type } : { detail },
  })
}

async function openDialog({
  kind = 'converters', restoreFailure, onDeleted = jest.fn(),
}: { kind?: RegistryRecipeKind, restoreFailure?: RestoreFailure, onDeleted?: jest.Mock } = {}) {
  const user = userEvent.setup()
  const singular = kind.slice(0, -1)
  render(
    <FluentProvider theme={webLightTheme}>
      <DeleteEntryButton kind={kind} name="cat_replace" restoreFailure={restoreFailure} onDeleted={onDeleted} />
    </FluentProvider>,
  )
  await user.click(screen.getByRole('button', { name: `Delete ${singular} cat_replace` }))
  const dialog = await screen.findByRole('dialog', { name: `Delete ${singular} 'cat_replace'?` })
  return { user, dialog, onDeleted }
}

describe('DeleteEntryButton', () => {
  beforeEach(() => { jest.clearAllMocks() })

  it('should delete the entry it showed, by its identity', async () => {
    mockedConverters.getConverter.mockResolvedValue(entry('saved'))
    mockedConverters.deleteConverter.mockResolvedValue()
    const { user, dialog, onDeleted } = await openDialog()

    expect(await within(dialog).findByText(/deleted for everyone and doesn't come back after the backend restarts/))
      .toBeInTheDocument()
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(mockedConverters.deleteConverter).toHaveBeenCalledWith('cat_replace', 'h1')
    await waitFor(() => expect(onDeleted).toHaveBeenCalledTimes(1))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it.each([
    ['configuration', /comes back when PyRIT is reinitialized or the backend restarts/],
    ['temporary', /It's temporary, so it's removed for everyone who can use it/],
  ] as const)('should say what deleting a %s entry does', async (origin, warning) => {
    mockedScorers.getScorer.mockResolvedValue(entry(origin))
    mockedScorers.deleteScorer.mockResolvedValue()
    const { user, dialog } = await openDialog({ kind: 'scorers' })

    expect(await within(dialog).findByText(warning)).toBeInTheDocument()
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(mockedScorers.deleteScorer).toHaveBeenCalledWith('cat_replace', 'h1')
  })

  it('should show why a delete was refused, with the keyboard on the reason, and keep the dialog open', async () => {
    mockedConverters.getConverter.mockResolvedValue(entry('configuration'))
    const detail = "Converter 'cat_replace' is used by saved technique 'formal_send'. Delete or change it first."
    mockedConverters.deleteConverter.mockRejectedValue(apiError(409, detail))
    const { user, dialog, onDeleted } = await openDialog()
    await within(dialog).findByText(/removed for everyone/)

    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    const reason = await within(dialog).findByRole('alert')
    expect(reason).toHaveTextContent(detail)
    // Delete was disabled while the request ran, which drops the keyboard to the page behind the dialog.
    await waitFor(() => expect(reason).toHaveFocus())
    expect(onDeleted).not.toHaveBeenCalled()
    expect(within(dialog).queryByRole('button', { name: 'Look again' })).not.toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Delete' })).toBeEnabled()
  })

  it("should not offer to look again for a refusal that isn't typed as a changed entry", async () => {
    mockedConverters.getConverter.mockResolvedValue(entry('saved'))
    mockedConverters.deleteConverter.mockRejectedValue(apiError(409, 'It changed since it was read, says the text.'))
    const { user, dialog } = await openDialog()
    await within(dialog).findByText(/deleted for everyone/)

    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    await within(dialog).findByRole('alert')
    expect(within(dialog).queryByRole('button', { name: 'Look again' })).not.toBeInTheDocument()
  })

  it('should look at an entry again after it changed, and delete what it then shows', async () => {
    mockedConverters.getConverter
      .mockResolvedValueOnce(entry('saved'))
      .mockResolvedValueOnce(entry('temporary', 'h2'))
    mockedConverters.deleteConverter
      .mockRejectedValueOnce(apiError(409, 'Someone else changed it.', '/errors/entry-changed'))
      .mockResolvedValueOnce()
    const { user, dialog, onDeleted } = await openDialog()
    await within(dialog).findByText(/deleted for everyone/)

    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))
    const lookAgain = await within(dialog).findByRole('button', { name: 'Look again' })
    // What it showed is stale, so it can't be deleted until it's looked at again.
    expect(within(dialog).getByRole('button', { name: 'Delete' })).toHaveAttribute('aria-disabled', 'true')
    await user.click(lookAgain)
    // Look again goes away with the refusal, so the keyboard stays in the dialog on Cancel.
    expect(within(dialog).getByRole('button', { name: 'Cancel' })).toHaveFocus()
    expect(await within(dialog).findByText(/It's temporary/)).toBeInTheDocument()
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(mockedConverters.deleteConverter).toHaveBeenLastCalledWith('cat_replace', 'h2')
    await waitFor(() => expect(onDeleted).toHaveBeenCalledTimes(1))
  })

  it("should not delete what it couldn't look up", async () => {
    mockedConverters.getConverter.mockRejectedValue(apiError(404, "Converter 'cat_replace' not found"))
    const { dialog } = await openDialog()

    expect(await within(dialog).findByRole('alert')).toHaveTextContent("Converter 'cat_replace' not found")
    expect(within(dialog).getByRole('button', { name: 'Delete' })).toHaveAttribute('aria-disabled', 'true')
  })

  it("should delete a saved file that couldn't be restored at the version the runtime listed", async () => {
    mockedSavedEntries.delete.mockResolvedValue()
    const failure: RestoreFailure = {
      kind: 'converters', name: 'cat_replace', reason: 'unreadable_recipe', message: 'Bad file.', version: 'v1', dependency: null,
    }
    const { user, dialog, onDeleted } = await openDialog({ restoreFailure: failure })

    // Nobody could use it, so the dialog says only what deleting it does.
    expect(within(dialog).getByText("Its saved file couldn't be loaded. Deleting removes the file, so you can't fix it later."))
      .toBeInTheDocument()
    expect(within(dialog).queryByText(/deleted for everyone/)).not.toBeInTheDocument()
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(mockedSavedEntries.delete).toHaveBeenCalledWith('converters', 'cat_replace', 'v1')
    expect(mockedConverters.getConverter).not.toHaveBeenCalled()
    await waitFor(() => expect(onDeleted).toHaveBeenCalledTimes(1))
  })
})
