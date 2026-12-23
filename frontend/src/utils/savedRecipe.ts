/** A saved entry's recipe: fields of its own, and the settings its component or attack is built with. */
export interface RecipeSettings {
  readonly params: Record<string, unknown>
}

/** A setting that is only a type, and settings of its own for that type. */
interface StructuredSetting {
  readonly type: string
  readonly parameters: object
}

/** Settings that only make sense together: whoever changed one keeps their own value of each after Look again. */
export const LINKED_SETTINGS: ReadonlyArray<readonly string[]> = [
  // A round robin's weights are in the order of its targets.
  ['targets', 'weights'],
  // Where a target sends its requests, and how it signs in there.
  ['endpoint', 'auth_mode', 'server_credential', 'api_key_header'],
]

/** Whether two settings are saved alike. */
export function sameJson(left: unknown, right: unknown): boolean {
  return JSON.stringify(left) === JSON.stringify(right)
}

function isStructured(value: unknown): value is StructuredSetting {
  return typeof value === 'object' && value !== null && Object.keys(value).length === 2
    && 'type' in value && typeof value.type === 'string'
    && 'parameters' in value && typeof value.parameters === 'object' && value.parameters !== null
}

/**
 * Whether two recipes can be of one entry. An edit can't change its class, attack type or source, but the class can have
 * moved to another module.
 */
export function isSameEntry(left: RecipeSettings, right: RecipeSettings): boolean {
  const [before, after] = [new Map<string, unknown>(Object.entries(left)), new Map<string, unknown>(Object.entries(right))]
  return ['class_name', 'type', 'source'].every((field) => before.get(field) === after.get(field))
}

/**
 * Puts one user's changes to a recipe on top of a newer one, so saving doesn't undo what someone else changed.
 *
 * `opened` is the recipe the user started from and `edited` is that recipe with their changes; a setting they removed
 * is left out. Everything else stays as the newer recipe has it, each part of a structured setting included.
 * `alsoChanged` names what the newer recipe changed too, to something else; the user's value is kept, for them to check.
 * A change to one of `linked` settings keeps the user's value of all of them, which takes whole recipes.
 */
export function rebaseRecipe<Recipe extends RecipeSettings>(
  opened: Partial<Recipe> & RecipeSettings, edited: Partial<Recipe> & RecipeSettings, latest: Recipe,
  linked: ReadonlyArray<readonly string[]> = [],
): { recipe: Recipe; alsoChanged: string[] } {
  const alsoChanged: string[] = []
  const [openedSettings, editedSettings] = [opened, edited].map(({ params, ...fields }) =>
    new Map<string, unknown>(Object.entries({ ...params, ...fields })))
  const kept = new Set(linked.filter((names) => names.some((name) =>
    !sameJson(openedSettings?.get(name), editedSettings?.get(name)))).flat())
  const rebase = <Settings extends object>(from: object, to: object, onto: Settings): Settings => {
    const before = new Map<string, unknown>(Object.entries(from))
    const after = new Map<string, unknown>(Object.entries(to))
    const result = new Map<string, unknown>(Object.entries(onto))
    for (const name of new Set([...before.keys(), ...after.keys(), ...kept])) {
      const [was, wanted, now] = [before.get(name), after.get(name), result.get(name)]
      if ((sameJson(was, wanted) && !kept.has(name)) || sameJson(wanted, now)) continue
      if (isStructured(was) && isStructured(wanted) && isStructured(now)
        && was.type === wanted.type && now.type === wanted.type) {
        result.set(name, { ...now, parameters: rebase(was.parameters, wanted.parameters, now.parameters) })
        continue
      }
      if (!sameJson(was, now)) alsoChanged.push(name)
      if (wanted === undefined) result.delete(name)
      else result.set(name, wanted)
    }
    return Object.fromEntries(result) as Settings
  }
  const { params: openedParams, ...openedFields } = opened
  const { params: editedParams, ...editedFields } = edited
  const recipe = {
    ...rebase(openedFields, editedFields, latest), params: rebase(openedParams, editedParams, latest.params),
  }
  return { recipe, alsoChanged }
}
