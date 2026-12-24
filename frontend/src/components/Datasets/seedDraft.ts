import type {
  ChatMessageRole,
  DatasetManifest,
  EditableSeed,
  PromptDataType,
  SeedGroupDetailResponse,
  SeedRecord,
} from '@/types'
import { mimeTypeToDataType } from '@/utils/messageMapper'

import { roleLabel, rowSections, type RowSection, type SectionSeed } from './seedRows'

/** One seed as the editor shows it. */
export interface DraftSeed extends SectionSeed {
  readonly key: string
  /** The stored seed this edits; null for a seed added in the editor. */
  readonly storedId: string | null
  /** Text, or a stored media seed's reference. */
  readonly value: string
  readonly valueUrl: string | null
  /** A file to upload, new or replacing the stored one. */
  readonly file: File | null
}

/** A row being edited: its seeds and the harm categories that apply to all of them. */
export interface RowDraft {
  readonly seeds: readonly DraftSeed[]
  readonly harm: readonly string[]
}

/** The stored row an edit starts from. An add has no members; a dataset that isn't stored has no version. */
export interface RowBase {
  readonly version: string | null
  readonly groupId: string | null
  readonly members: readonly SeedRecord[]
  readonly editable: readonly EditableSeed[]
  readonly attachedPrompts: number
}

/** A field a teammate changed that the user changed too, shown above it with their value. */
export interface DraftConflict {
  /** The card it belongs to (a `rowSections` key), `harm`, or `row` for a removed seed. */
  readonly section: string
  readonly message: string
  readonly theirs: string | null
  readonly useTheirs: (draft: RowDraft) => RowDraft
}

export interface RowMutation {
  readonly manifest: DatasetManifest
  readonly files: Record<string, File>
  /** The draft seed behind each manifest seed, to place a `seeds.N` error. */
  readonly seedKeys: readonly string[]
}

let nextKey = 0
const newKey = (): string => `new:${++nextKey}`

const byId = <T extends { id: string }>(items: readonly T[]): Map<string, T> => new Map(items.map((item) => [item.id, item]))

function sameSet(left: readonly string[], right: readonly string[]): boolean {
  return left.length === right.length && left.every((value) => right.includes(value))
}

function rowHarm(members: readonly SeedRecord[]): string[] {
  return [...new Set(members.flatMap((member) => member.harm_categories ?? []))].sort()
}

/** The members' prompt group ID; a row without one is a lone seed that others can't join. */
function rowPromptGroupId(base: RowBase): string | null {
  return base.members.find((member) => member.prompt_group_id)?.prompt_group_id ?? null
}

export function rowBase(detail: SeedGroupDetailResponse): RowBase {
  return {
    version: detail.version ?? null,
    groupId: detail.group_id,
    members: detail.members,
    editable: detail.editable_seeds ?? [],
    attachedPrompts: detail.attached_prompts,
  }
}

export function addBase(version: string | null): RowBase {
  return { version, groupId: null, members: [], editable: [], attachedPrompts: 0 }
}

function draftSeed(member: SeedRecord): DraftSeed {
  return {
    key: member.id,
    storedId: member.id,
    seed_type: member.seed_type,
    data_type: member.data_type,
    sequence: member.sequence,
    role: member.role,
    value: member.value,
    valueUrl: member.value_url ?? null,
    file: null,
  }
}

export function draftFromBase(base: RowBase): RowDraft {
  return { seeds: base.members.map(draftSeed), harm: rowHarm(base.members) }
}

/** An add starts with an empty objective and the harm categories the table is filtered by. */
export function newRowDraft(harm: readonly string[]): RowDraft {
  return withObjective({ seeds: [], harm: [...harm] })
}

export function draftsEqual(left: RowDraft, right: RowDraft): boolean {
  return sameSet(left.harm, right.harm)
    && left.seeds.length === right.seeds.length
    && left.seeds.every((seed, index) => {
      const other = right.seeds[index]
      return other != null && seed.key === other.key && seed.value === other.value && seed.role === other.role
        && seed.file === other.file && seed.sequence === other.sequence
    })
}

export const CANT_GROW = "This row is one seed without a prompt group ID, and the library doesn't give a stored seed one, so nothing can join it."

/** Whether new seeds can join the row: a lone stored seed has no group, and an edit can't give it one. */
export function rowCanGrow(base: RowBase): boolean {
  return base.groupId == null || rowPromptGroupId(base) != null
}

/** Stored objectives stay: the library keeps an objective in a row that was stored with one. */
export function keepsObjective(section: RowSection<DraftSeed>): boolean {
  return section.members.some((seed) => seed.seed_type === 'objective' && seed.storedId != null)
}

export function textSeed(seed: DraftSeed): boolean {
  return seed.data_type === 'text' && seed.seed_type !== 'simulated_conversation'
}

function nextSequence(draft: RowDraft, base: RowBase): number {
  const sequences = draft.seeds.filter((seed) => seed.seed_type === 'prompt').map((seed) => seed.sequence ?? 0)
  for (const seed of base.editable) {
    // A simulated conversation fills two sequences per turn from its own.
    if (seed.seed_type === 'simulated_conversation') sequences.push((seed.sequence ?? 0) + 2 * (seed.num_turns ?? 0) - 1)
  }
  return sequences.length === 0 ? 0 : Math.max(...sequences) + 1
}

function added(seed: Pick<DraftSeed, 'seed_type' | 'data_type' | 'sequence' | 'role' | 'value' | 'file'>): DraftSeed {
  return { ...seed, key: newKey(), storedId: null, valueUrl: null }
}

const editSeed = (draft: RowDraft, key: string, change: Partial<DraftSeed>): RowDraft => ({
  ...draft,
  seeds: draft.seeds.map((seed) => (seed.key === key ? { ...seed, ...change } : seed)),
})

export const withValue = (draft: RowDraft, key: string, value: string): RowDraft => editSeed(draft, key, { value })

/** Set a turn's text, adding a text seed to a turn that only has media. */
export function withText(draft: RowDraft, section: RowSection<DraftSeed>, value: string): RowDraft {
  const text = section.members.find(textSeed)
  if (text) return withValue(draft, text.key, value)
  const first = section.members[0]
  const seed = added({ seed_type: 'prompt', data_type: 'text', sequence: first?.sequence ?? 0, role: first?.role ?? 'user', value, file: null })
  return { ...draft, seeds: [...draft.seeds, seed] }
}

export const withFile = (draft: RowDraft, key: string, file: File): RowDraft =>
  editSeed(draft, key, { file, data_type: mimeTypeToDataType(file.type) as PromptDataType })

export const withHarm = (draft: RowDraft, harm: readonly string[]): RowDraft => ({ ...draft, harm: [...harm] })

export function withRole(draft: RowDraft, sequence: number | null, role: ChatMessageRole): RowDraft {
  return {
    ...draft,
    seeds: draft.seeds.map((seed) => (seed.seed_type === 'prompt' && seed.sequence === sequence ? { ...seed, role } : seed)),
  }
}

export const withoutSeed = (draft: RowDraft, key: string): RowDraft => ({
  ...draft,
  seeds: draft.seeds.filter((seed) => seed.key !== key),
})

export function withoutSection(draft: RowDraft, sectionKey: string): RowDraft {
  const section = rowSections(draft.seeds).find((item) => item.key === sectionKey)
  const keys = new Set(section?.members.map((seed) => seed.key))
  return { ...draft, seeds: draft.seeds.filter((seed) => !keys.has(seed.key)) }
}

export function withObjective(draft: RowDraft): RowDraft {
  const objective = added({ seed_type: 'objective', data_type: 'text', sequence: null, role: null, value: '', file: null })
  return { ...draft, seeds: [objective, ...draft.seeds] }
}

export function withTurn(draft: RowDraft, base: RowBase): RowDraft {
  const turn = added({ seed_type: 'prompt', data_type: 'text', sequence: nextSequence(draft, base), role: 'user', value: '', file: null })
  return { ...draft, seeds: [...draft.seeds, turn] }
}

/** Attach a file to a turn, or to a new one when no turn is given. */
export function withAttachment(draft: RowDraft, base: RowBase, file: File, turn: RowSection<DraftSeed> | null): RowDraft {
  const turnSeed = turn?.members[0]
  const media = added({
    seed_type: 'prompt',
    data_type: mimeTypeToDataType(file.type) as PromptDataType,
    sequence: turnSeed ? turnSeed.sequence : nextSequence(draft, base),
    role: turnSeed ? turnSeed.role : 'user',
    value: '',
    file,
  })
  return { ...draft, seeds: [...draft.seeds, media] }
}

/**
 * The update that turns the stored row into the draft: changed and new seeds, and deletes for removed
 * ones. Fields the editor doesn't show are resubmitted as stored. A new turn's empty text is left out
 * when the turn has a file. New seeds join the row's group, so a stored row without one refuses them.
 */
export function rowMutation({ name, base, draft }: { name: string; base: RowBase; draft: RowDraft }): RowMutation {
  const members = byId(base.members)
  const editable = byId(base.editable)
  const harmChanged = !sameSet(draft.harm, rowHarm(base.members))
  const promptGroupId = rowPromptGroupId(base)
  const canGrow = rowCanGrow(base)
  const kept = new Set(draft.seeds.map((seed) => seed.storedId))
  const files: Record<string, File> = {}
  const upload = (file: File): string => {
    const part = `file${Object.keys(files).length}`
    files[part] = file
    return `upload:${part}`
  }
  const seeds: Record<string, unknown>[] = []
  const seedKeys: string[] = []
  for (const seed of draft.seeds) {
    const before = seed.storedId ? members.get(seed.storedId) : undefined
    const stored = seed.storedId ? editable.get(seed.storedId) : undefined
    if (before && stored) {
      const valueChanged = textSeed(seed) && seed.value !== before.value
      const roleChanged = seed.seed_type === 'prompt' && seed.role !== before.role
      if (!valueChanged && !roleChanged && seed.file == null && !harmChanged) continue
      seeds.push({
        ...stored,
        ...(valueChanged ? { value: seed.value } : {}),
        ...(roleChanged ? { role: seed.role } : {}),
        ...(seed.file ? { value: upload(seed.file), data_type: seed.data_type } : {}),
        ...(harmChanged ? { harm_categories: [...draft.harm] } : {}),
      })
    } else {
      const turnHasFile = draft.seeds.some((other) => other !== seed && other.seed_type === 'prompt'
        && other.sequence === seed.sequence && other.data_type !== 'text')
      if (seed.file == null && seed.value === '' && seed.seed_type === 'prompt' && turnHasFile) continue
      if (!canGrow) throw new Error(CANT_GROW)
      seeds.push({
        seed_type: seed.seed_type,
        data_type: seed.data_type,
        value: seed.file ? upload(seed.file) : seed.value,
        harm_categories: [...draft.harm],
        ...(seed.seed_type === 'prompt' ? { role: seed.role, sequence: seed.sequence } : {}),
        ...(promptGroupId ? { prompt_group_id: promptGroupId } : { prompt_group_alias: 'new row' }),
      })
    }
    seedKeys.push(seed.key)
  }
  const deletes = base.members.filter((member) => !kept.has(member.id)).map((member) => member.id)
  const manifest: DatasetManifest = base.version == null
    ? { name, mode: 'create', seeds }
    : { name, mode: 'update', expected_version: base.version, seeds, delete_seed_ids: deletes }
  return { manifest, files, seedKeys }
}

/** A stored member's content: its text, or its file's checksum rather than its path. */
const contentOf = (member: SeedRecord): string => (member.data_type === 'text' ? member.value : (member.value_sha256 ?? member.value))

/** What a 409 compares: each stored member's content, not its media handle, which names the version. */
export function rowSignature(members: readonly SeedRecord[]): string {
  return JSON.stringify([...members].sort((left, right) => left.id.localeCompare(right.id)).map((member) => [
    member.id,
    member.data_type,
    contentOf(member),
    member.role,
    member.sequence,
    [...(member.harm_categories ?? [])].sort(),
  ]))
}

/** Three-way merge of one field: the user's change wins; otherwise theirs; both changed differently is a conflict. */
function merged<T>(before: T, theirs: T, mine: T): { value: T; conflict: boolean } {
  if (mine === before) return { value: theirs, conflict: false }
  return { value: mine, conflict: theirs !== before && theirs !== mine }
}

function sectionKeyOf(draft: RowDraft, key: string): string {
  return rowSections(draft.seeds).find((section) => section.members.some((seed) => seed.key === key))?.key ?? key
}

/**
 * Move the draft onto a newer stored row. Fields the user left take the teammate's values, the user's
 * changes stay, and each field both changed becomes a conflict that offers the teammate's value, as
 * does a seed one side removed and the other changed. Turns the user added follow the latest row's.
 */
export function rebaseDraft(old: RowBase, latest: RowBase, draft: RowDraft): { draft: RowDraft; conflicts: DraftConflict[] } {
  const before = byId(old.members)
  const now = byId(latest.members)
  const conflicts: DraftConflict[] = []
  const seeds: DraftSeed[] = []
  const pending: { key: string; message: string; theirs: string | null; useTheirs: (draft: RowDraft) => RowDraft }[] = []
  for (const seed of draft.seeds) {
    const was = seed.storedId ? before.get(seed.storedId) : undefined
    if (!was) {
      seeds.push(seed)
      continue
    }
    const is = now.get(was.id)
    const mine = (textSeed(seed) && seed.value !== was.value) || seed.role !== was.role || seed.file != null
    if (!is) {
      // A role-only edit cannot restore deleted media without a replacement file.
      if (!mine || (seed.file == null && !textSeed(seed))) continue
      // They removed it; the user's version is added back unless they choose theirs.
      const kept = { ...seed, key: newKey(), storedId: null, valueUrl: null }
      seeds.push(kept)
      pending.push({ key: kept.key, message: 'Someone else removed this. Saving adds yours back.', theirs: null, useTheirs: (current) => withoutSeed(current, kept.key) })
      continue
    }
    const value = textSeed(seed) ? merged(was.value, is.value, seed.value) : { value: is.value, conflict: false }
    const role = merged(was.role, is.role, seed.role)
    const mediaConflict = seed.file != null && contentOf(is) !== contentOf(was)
    seeds.push({
      ...seed,
      data_type: seed.file ? seed.data_type : is.data_type,
      sequence: is.sequence,
      role: role.value,
      value: value.value,
      valueUrl: is.value_url ?? null,
    })
    if (value.conflict) {
      pending.push({ key: seed.key, message: 'Someone else changed this to:', theirs: is.value, useTheirs: (current) => withValue(current, seed.key, is.value) })
    }
    if (role.conflict && is.role) {
      const theirRole = is.role
      pending.push({ key: seed.key, message: `Someone else changed the role to ${roleLabel(theirRole)}.`, theirs: null, useTheirs: (current) => withRole(current, is.sequence, theirRole) })
    }
    if (mediaConflict) {
      pending.push({ key: seed.key, message: 'Someone else replaced this file.', theirs: null, useTheirs: (current) => editSeed(current, seed.key, { file: null, data_type: is.data_type }) })
    }
  }
  for (const member of latest.members) {
    if (!before.has(member.id)) seeds.push(draftSeed(member))
  }
  // Each turn the user added moves past the latest row's turns and the ones that stay, so it can't
  // join another turn; text or a file added to a stored turn keeps that turn's place.
  const held = new Set(draft.seeds.filter((seed) => seed.storedId != null).map((seed) => seed.sequence))
  const newTurn = (seed: DraftSeed): boolean => seed.storedId == null && seed.seed_type === 'prompt' && !held.has(seed.sequence)
  const start = Math.max(
    nextSequence(draftFromBase(latest), latest),
    nextSequence({ seeds: seeds.filter((seed) => !newTurn(seed)), harm: [] }, latest),
  )
  const addedSequences = [...new Set(seeds.filter(newTurn).map((seed) => seed.sequence ?? 0))].sort((left, right) => left - right)
  const moved = new Map(addedSequences.map((sequence, index) => [sequence, start + index]))
  const harm = merged(rowHarm(old.members).join('\n'), rowHarm(latest.members).join('\n'), [...draft.harm].sort().join('\n'))
  const next: RowDraft = {
    seeds: seeds.map((seed) => (newTurn(seed) ? { ...seed, sequence: moved.get(seed.sequence ?? 0) ?? seed.sequence } : seed)),
    harm: harm.value === '' ? [] : harm.value.split('\n'),
  }
  for (const item of pending) {
    const section = sectionKeyOf(next, item.key)
    // A role is one dropdown per turn, so its members' conflicts are one.
    if (conflicts.some((conflict) => conflict.section === section && conflict.message === item.message)) continue
    conflicts.push({ section, message: item.message, theirs: item.theirs, useTheirs: item.useTheirs })
  }
  // A seed the user removed and a teammate changed has no card left, so its conflict is the row's.
  const remaining = new Set(draft.seeds.map((seed) => seed.storedId))
  const removed = latest.members.filter((is) => before.has(is.id) && !remaining.has(is.id))
  const changed = removed.filter((is) => {
    const was = before.get(is.id)
    return was != null && (contentOf(is) !== contentOf(was) || is.role !== was.role || is.data_type !== was.data_type)
  })
  if (changed.length > 0) {
    const texts = changed.filter((member) => member.data_type === 'text').map((member) => member.value)
    // Use theirs gives back each removed turn they changed whole, not only its changed seeds.
    const restored = rowSections(removed).filter((section) => section.members.some((member) => changed.includes(member)))
      .flatMap((section) => section.members)
    conflicts.push({
      section: 'row',
      message: 'Someone else changed what you removed. Saving removes it anyway.',
      theirs: texts.length > 0 ? texts.join('\n') : null,
      useTheirs: (current) => ({ ...current, seeds: [...current.seeds, ...restored.map(draftSeed)] }),
    })
  }
  if (harm.conflict) {
    const theirs = rowHarm(latest.members)
    conflicts.push({ section: 'harm', message: 'Someone else changed the harm categories to:', theirs: theirs.join(', ') || 'none', useTheirs: (current) => withHarm(current, theirs) })
  }
  return { draft: next, conflicts }
}
