import { useState } from 'react'

import { unsendableReason } from '@/components/Parameters/parameterForm'
import { rebaseRecipe, type RecipeSettings } from '@/utils/savedRecipe'

import type { SavedEntryReading } from './useSavedEntryEdit'

interface SavedEntryFormOptions<Recipe extends RecipeSettings> {
  readonly reading: SavedEntryReading<Recipe> | null
  /** Whether the form knows which settings the entry's type has, so it can be filled. */
  readonly ready: boolean
  /** Puts a recipe in the form. */
  readonly fill: (recipe: Recipe) => void
  /** What creating the entry would send for the form as it is now, as `buildEachParameter` gives each parameter. */
  readonly settings: Partial<Recipe> & RecipeSettings
}

export interface SavedEntryForm<Recipe> {
  /** The saved recipe with only what the user changed, or null until the form is filled. */
  readonly recipe: Recipe | null
  /** Whether saving that recipe would change the file. */
  readonly changed: boolean
  /** Why something the user changed can't be sent, so the recipe can't be saved. */
  readonly error: string | null
}

/**
 * Fills a saved entry's edit form from each reading of its file, and gives the recipe to save for the form.
 *
 * What the user changed is what the form would send now, compared with what it would have sent once it was filled. So a
 * setting the form doesn't show, would send in another way, or can't send, stays as it was saved until the user changes
 * it.
 */
export function useSavedEntryForm<Recipe extends RecipeSettings>({
  reading, ready, fill, settings,
}: SavedEntryFormOptions<Recipe>): SavedEntryForm<Recipe> {
  const [filled, setFilled] = useState<{
    reading: SavedEntryReading<Recipe>
    settings: SavedEntryFormOptions<Recipe>['settings'] | null
  } | null>(null)
  if (reading && ready && filled?.reading !== reading) {
    setFilled({ reading, settings: null })
    fill(reading.draft)
  } else if (filled && filled.settings === null) {
    setFilled({ reading: filled.reading, settings })
  }
  if (!reading || filled?.reading !== reading || filled.settings === null) {
    return { recipe: null, changed: false, error: null }
  }
  const { recipe } = rebaseRecipe(filled.settings, settings, reading.draft)
  return {
    recipe,
    changed: JSON.stringify(recipe) !== JSON.stringify(reading.saved),
    error: unsendableReason(recipe),
  }
}
