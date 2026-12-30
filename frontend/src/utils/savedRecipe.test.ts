import { LINKED_SETTINGS, rebaseRecipe, type RecipeSettings } from './savedRecipe'

interface Entry extends RecipeSettings {
  readonly description: string
  readonly tags: string[]
}

describe('rebaseRecipe', () => {
  const opened: Entry = { description: 'first', tags: ['a'], params: { offset: 1, suffix: '!', words: ['x'] } }

  it("keeps the user's changes and someone else's changes to other settings", () => {
    const edited = { ...opened, params: { ...opened.params, offset: 2 } }
    const latest: Entry = { ...opened, description: 'second', params: { ...opened.params, words: ['x', 'y'] } }

    expect(rebaseRecipe(opened, edited, latest)).toEqual({
      recipe: { description: 'second', tags: ['a'], params: { offset: 2, suffix: '!', words: ['x', 'y'] } },
      alsoChanged: [],
    })
  })

  it("keeps the user's value for a setting both changed, and names it", () => {
    const edited = { ...opened, tags: ['b'], params: { offset: 2, words: ['x'] } }
    const latest: Entry = { ...opened, tags: ['c'], params: { offset: 3, suffix: '?', words: ['x'] } }

    expect(rebaseRecipe(opened, edited, latest)).toEqual({
      recipe: { description: 'first', tags: ['b'], params: { offset: 2, words: ['x'] } },
      alsoChanged: ['tags', 'offset', 'suffix'],
    })
  })

  it("has nothing to change or name for a setting both changed to the same value", () => {
    const changed: Entry = { ...opened, params: { ...opened.params, offset: 2 } }
    const { recipe, alsoChanged } = rebaseRecipe(opened, changed, changed)

    expect(JSON.stringify(recipe)).toBe(JSON.stringify(changed))
    expect(alsoChanged).toEqual([])
  })

  it('leaves the settings the user did not change as they were saved, whatever the form would send for them', () => {
    const saved: RecipeSettings = {
      params: { kept: ' padded ', none: null, mode: { type: 'words', parameters: { words: ['a, b'], strict: true } } },
    }
    const sent = (strict: boolean) => ({
      params: { kept: 'padded', mode: { type: 'words', parameters: { words: ['a', 'b'], strict } } },
    })

    expect(rebaseRecipe(sent(true), sent(false), saved).recipe).toEqual({
      params: { ...saved.params, mode: { type: 'words', parameters: { words: ['a, b'], strict: false } } },
    })
  })

  it('replaces a dictionary that only looks like a structured setting', () => {
    const options = (enabled: boolean) => ({ params: { body: { type: 'search', parameters: { limit: 1 }, enabled } } })

    expect(rebaseRecipe(options(false), options(true), options(false)).recipe).toEqual(options(true))
  })

  it('changes a setting that is named params, as any other one', () => {
    const settings = (params: string, suffix: string) => ({ params: { params, suffix } })

    expect(rebaseRecipe(settings('old', '!'), settings('new', '?'), settings('old', '!')).recipe)
      .toEqual(settings('new', '?'))
  })

  it("replaces a structured setting whose type changed, and names a part of one that both changed", () => {
    const mode = (type: string, limit: number, strict = true) => ({ params: { mode: { type, parameters: { limit, strict } } } })

    expect(rebaseRecipe(mode('words', 1), mode('lines', 2), mode('words', 3)))
      .toEqual({ recipe: mode('lines', 2), alsoChanged: ['mode'] })
    expect(rebaseRecipe(mode('words', 1), mode('words', 2), mode('lines', 3)))
      .toEqual({ recipe: mode('words', 2), alsoChanged: ['mode'] })
    expect(rebaseRecipe(mode('words', 1), mode('words', 2), mode('words', 3, false)))
      .toEqual({ recipe: mode('words', 2, false), alsoChanged: ['limit'] })
  })

  it("keeps a round robin's weights with the targets they were given for", () => {
    const pool = (targets: string[], weights: number[]) => ({ params: { targets, weights } })

    expect(rebaseRecipe(pool(['a', 'b'], [1, 1]), pool(['a', 'b'], [1, 5]), pool(['a', 'c'], [1, 1]), LINKED_SETTINGS))
      .toEqual({ recipe: pool(['a', 'b'], [1, 5]), alsoChanged: ['targets'] })
  })

  it("keeps a target's address with the way it signs in there", () => {
    const local = (endpoint: string, model: string) => ({ auth_mode: 'none', params: { endpoint, model_name: model } })
    const listed = { auth_mode: 'api_key', server_credential: 'contoso', params: { endpoint: 'https://contoso', model_name: 'b' } }

    expect(rebaseRecipe(local('http://one', 'a'), local('http://two', 'a'), listed, LINKED_SETTINGS))
      .toEqual({ recipe: local('http://two', 'b'), alsoChanged: ['auth_mode', 'server_credential', 'endpoint'] })
    expect(rebaseRecipe(local('http://one', 'a'), local('http://one', 'c'), listed, LINKED_SETTINGS))
      .toEqual({ recipe: { ...listed, params: { ...listed.params, model_name: 'c' } }, alsoChanged: ['model_name'] })
  })
})
