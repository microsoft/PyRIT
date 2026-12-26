import { act, renderHook, waitFor } from '@testing-library/react'

import { savedRecipesApi } from '@/services/api'
import type { ComponentRecipe, SavedEntryFile } from '@/types'

import { type SavedEntryRefusal, useSavedEntryEdit } from './useSavedEntryEdit'

jest.mock('@/services/api', () => ({ savedRecipesApi: { read: jest.fn(), replace: jest.fn() } }))

const mockedApi = jest.mocked(savedRecipesApi)

function recipe(params: Record<string, unknown>): ComponentRecipe {
  return { schema_version: 1, class_module: 'pyrit.converter', class_name: 'CaesarConverter', params }
}

function file(params: Record<string, unknown>, version: string): SavedEntryFile<ComponentRecipe> {
  return { version, problem: null, recipe: recipe(params) }
}

function axiosError(status: number, data: Record<string, unknown>): Error {
  return Object.assign(new Error('Request failed'), { isAxiosError: true, response: { status, data } })
}

async function renderReadEntry() {
  const { result } = renderHook(() => useSavedEntryEdit<ComponentRecipe>('converters', 'caesar'))
  await waitFor(() => { expect(result.current.reading).not.toBeNull() })
  return result
}

describe('useSavedEntryEdit', () => {
  beforeEach(() => {
    mockedApi.read.mockReset()
    mockedApi.replace.mockReset()
    mockedApi.read.mockResolvedValue(file({ offset: 1 }, 'v1'))
    mockedApi.replace.mockResolvedValue(undefined)
  })

  it("reads the entry's file and saves in place of the version it read", async () => {
    const result = await renderReadEntry()
    expect(result.current.reading).toEqual({
      saved: recipe({ offset: 1 }), draft: recipe({ offset: 1 }), version: 'v1', alsoChanged: null,
    })

    let refusal: SavedEntryRefusal | null = { message: 'not called' }
    await act(async () => { refusal = await result.current.save(recipe({ offset: 2 })) })

    expect(refusal).toBeNull()
    expect(mockedApi.replace).toHaveBeenCalledWith('converters', 'caesar', 'v1', recipe({ offset: 2 }))
  })

  it("says why a file can't be used, and reads it again on a retry", async () => {
    mockedApi.read.mockResolvedValueOnce({ version: 'v1', problem: 'unsupported_credential', recipe: null })
    const { result } = renderHook(() => useSavedEntryEdit<ComponentRecipe>('converters', 'caesar'))
    await waitFor(() => { expect(result.current.unavailable).toBe("Its saved file can't be used: it holds a credential.") })
    expect(result.current.reading).toBeNull()

    act(() => { result.current.retry() })

    await waitFor(() => { expect(result.current.reading?.version).toBe('v1') })
    expect(result.current.unavailable).toBeNull()
  })

  it("gives the reason an edit can't be saved, without offering to create the entry unsaved", async () => {
    mockedApi.replace.mockRejectedValue(axiosError(400, {
      type: '/errors/not-saveable',
      detail: "Uses temporary target 'chat', which won't exist after a restart. It can still be created without saving it.",
      not_saveable_reason: "Uses temporary target 'chat', which won't exist after a restart.",
    }))
    const result = await renderReadEntry()

    let refusal: SavedEntryRefusal | null = null
    await act(async () => { refusal = await result.current.save(recipe({ offset: 2 })) })

    expect(refusal).toEqual({ message: "Uses temporary target 'chat', which won't exist after a restart." })
    expect(result.current.outdated).toBe(false)
  })

  it('puts the changes on top of a file that changed since, then saves over its version', async () => {
    mockedApi.replace.mockRejectedValueOnce(axiosError(409, { type: '/errors/entry-changed', detail: 'It changed.' }))
    const result = await renderReadEntry()
    await act(async () => { await result.current.save(recipe({ offset: 2 })) })
    expect(result.current.outdated).toBe(true)

    // Reading it can fail too, which leaves everything as it was.
    mockedApi.read.mockRejectedValueOnce(axiosError(503, { detail: "Saved entries can't be read." }))
    let failure: SavedEntryRefusal | null = null
    await act(async () => { failure = await result.current.lookAgain(recipe({ offset: 2 })) })
    expect(failure).toEqual({ message: "Saved entries can't be read." })
    expect(result.current.outdated).toBe(true)

    mockedApi.read.mockResolvedValueOnce(file({ offset: 3, suffix: '!' }, 'v2'))
    await act(async () => { await result.current.lookAgain(recipe({ offset: 2 })) })
    expect(result.current.outdated).toBe(false)
    expect(result.current.reading).toEqual({
      saved: recipe({ offset: 3, suffix: '!' }),
      draft: recipe({ offset: 2, suffix: '!' }),
      version: 'v2',
      alsoChanged: ['offset'],
    })
    await act(async () => { await result.current.save(recipe({ offset: 2, suffix: '!' })) })
    expect(mockedApi.replace).toHaveBeenLastCalledWith('converters', 'caesar', 'v2', recipe({ offset: 2, suffix: '!' }))
  })

  it.each([
    ['another type', { class_name: 'AsciiArtConverter' }],
    ['a copy', { source: 'original' }],
  ])("doesn't put the changes on %s that was saved under the name since", async (_label, other) => {
    mockedApi.replace.mockRejectedValue(axiosError(409, { type: '/errors/entry-changed', detail: 'It changed.' }))
    const result = await renderReadEntry()
    await act(async () => { await result.current.save(recipe({ offset: 2 })) })
    const { reading } = result.current

    mockedApi.read.mockResolvedValueOnce({ version: 'v2', problem: null, recipe: { ...recipe({ offset: 1 }), ...other } })
    let refusal: SavedEntryRefusal | null = null
    await act(async () => { refusal = await result.current.lookAgain(recipe({ offset: 2 })) })

    expect(refusal).toEqual({
      message: "'caesar' was deleted, and another one was saved under its name. Close this and edit that one.",
    })
    expect(result.current.reading).toBe(reading)
    expect(result.current.outdated).toBe(true)
  })

  it("doesn't try to save an entry again once it's gone", async () => {
    mockedApi.replace.mockRejectedValue(axiosError(404, { detail: "No saved converter is named 'caesar'." }))
    const result = await renderReadEntry()

    await act(async () => { await result.current.save(recipe({ offset: 2 })) })

    expect(result.current.outdated).toBe(true)
  })

  it('treats another conflict as a refusal, not as a changed file', async () => {
    mockedApi.replace.mockRejectedValue(axiosError(409, { detail: "A newer PyRIT saved 'caesar'." }))
    const result = await renderReadEntry()

    let refusal: SavedEntryRefusal | null = null
    await act(async () => { refusal = await result.current.save(recipe({ offset: 2 })) })

    expect(refusal).toEqual({ message: "A newer PyRIT saved 'caesar'." })
    expect(result.current.outdated).toBe(false)
  })
})
