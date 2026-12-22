import { useCallback, useEffect, useState } from 'react'

import { savedRecipesApi } from '@/services/api'
import {
  apiErrorMessage, isEntryChangedError, isIdentityChangeError, notSaveableReason, toApiError,
} from '@/services/errors'
import type { RegistryRecipeKind } from '@/types'
import { isSameEntry, LINKED_SETTINGS, rebaseRecipe, type RecipeSettings } from '@/utils/savedRecipe'

/** Why a running entry's file can't be used, by the backend's reason, to end "Its saved file can't be used: ". */
const FILE_PROBLEMS: Readonly<Record<string, string>> = {
  unreadable_recipe: "it can't be read.",
  invalid_recipe: "it isn't a valid saved entry.",
  newer_schema_version: 'a newer PyRIT saved it.',
  unknown_class: "its type isn't registered.",
  unsupported_class: "its type can't be saved.",
  unsupported_credential: 'it holds a credential.',
}

/** One reading of a saved entry's file. Every reading is a new one, so the form is filled from it again. */
export interface SavedEntryReading<Recipe> {
  /** What the file holds, which the next save replaces. */
  readonly saved: Recipe
  /** What the form starts from: the same, or after Look again, with the user's changes on top. */
  readonly draft: Recipe
  readonly version: string
  /** After Look again, the settings that both the user and someone else changed. */
  readonly alsoChanged: readonly string[] | null
}

/** Why a save was refused, or the file couldn't be read again. */
export interface SavedEntryRefusal {
  readonly message: string
  /** Whether a target would get a different identity, which the user can confirm. */
  readonly identityChange?: boolean
}

export interface SavedEntryEdit<Recipe> {
  /** The latest reading, or null until the file is read, or when it can't be changed. */
  readonly reading: SavedEntryReading<Recipe> | null
  /** Why the entry can't be changed: its file can't be read or used, or it's gone. */
  readonly unavailable: string | null
  /** Whether the file changed or is gone since it was read, so it has to be looked at again before it can be saved. */
  readonly outdated: boolean
  /** Reads the file again after it couldn't be read. */
  readonly retry: () => void
  /**
   * Saves the recipe in place of the one read. Resolves to why it was refused, or null once it's saved. A target can
   * be required to keep its identity, which existing chats are tied to.
   */
  readonly save: (recipe: Recipe, requireSameIdentity?: boolean) => Promise<SavedEntryRefusal | null>
  /** Reads the file again and puts the user's changes on top. Resolves to why it couldn't be read, or null. */
  readonly lookAgain: (edited: Recipe) => Promise<SavedEntryRefusal | null>
}

/**
 * Reads and changes one saved registry entry for an edit dialog, which only fills its form and builds the new recipe.
 *
 * A save replaces the file it was read from. If someone else changed the file meanwhile, the save is refused and
 * `lookAgain` puts the user's changes on top of the newer file, for the user to check and save.
 */
export function useSavedEntryEdit<Recipe extends RecipeSettings>(
  kind: RegistryRecipeKind, name: string | null,
): SavedEntryEdit<Recipe> {
  const [reading, setReading] = useState<SavedEntryReading<Recipe> | null>(null)
  const [unavailable, setUnavailable] = useState<string | null>(null)
  const [outdated, setOutdated] = useState(false)
  const [attempt, setAttempt] = useState(0)

  const read = useCallback(async (entryName: string): Promise<{ recipe: Recipe; version: string }> => {
    const { recipe, version, problem } = await savedRecipesApi.read<Recipe>(kind, entryName)
    if (recipe === null || version === null) {
      throw new Error(`Its saved file can't be used: ${FILE_PROBLEMS[problem ?? ''] ?? "it isn't a valid saved entry."}`)
    }
    return { recipe, version }
  }, [kind])

  useEffect(() => {
    if (name === null) return
    let ignore = false
    read(name)
      .then(({ recipe, version }) => {
        if (!ignore) setReading({ saved: recipe, draft: recipe, version, alsoChanged: null })
      })
      .catch((error: unknown) => { if (!ignore) setUnavailable(toApiError(error).detail) })
    return () => { ignore = true }
  }, [name, read, attempt])

  return {
    reading,
    unavailable,
    outdated,
    retry: () => {
      setUnavailable(null)
      setAttempt((current) => current + 1)
    },
    save: async (recipe, requireSameIdentity) => {
      if (name === null || reading === null) return null
      try {
        await savedRecipesApi.replace(kind, name, reading.version, recipe, requireSameIdentity)
        return null
      } catch (error) {
        const apiError = toApiError(error)
        setOutdated(isEntryChangedError(apiError) || apiError.status === 404)
        return {
          message: notSaveableReason(apiError) ?? apiErrorMessage(apiError),
          identityChange: isIdentityChangeError(apiError),
        }
      }
    },
    lookAgain: async (edited) => {
      if (name === null || reading === null) return null
      try {
        const latest = await read(name)
        if (!isSameEntry(reading.saved, latest.recipe)) {
          return { message: `'${name}' was deleted, and another one was saved under its name. Close this and edit that one.` }
        }
        const { recipe, alsoChanged } = rebaseRecipe(reading.saved, edited, latest.recipe, LINKED_SETTINGS)
        setReading({ saved: latest.recipe, draft: recipe, version: latest.version, alsoChanged })
        setOutdated(false)
        return null
      } catch (error) {
        return { message: toApiError(error).detail }
      }
    },
  }
}
