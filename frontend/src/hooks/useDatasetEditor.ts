import { useRef, useState } from 'react'

import {
  addBase,
  draftFromBase,
  draftsEqual,
  newRowDraft,
  rebaseDraft,
  rowBase,
  rowMutation,
  rowSignature,
  type DraftConflict,
  type RowBase,
  type RowDraft,
} from '@/components/Datasets/seedDraft'
import { datasetsApi } from '@/services/api'
import { apiErrorMessage, toApiError } from '@/services/errors'
import type { DatasetMutationResponse } from '@/types'

/** The edit drawer: the stored row it started from, the user's draft, and how saving went. */
export interface RowEditorState {
  readonly mode: 'edit' | 'add'
  readonly groupId: string | null
  /** What the table names the row, so its Delete names it alike; empty for an add. */
  readonly label: string
  /** Null until the stored row loads. */
  readonly base: RowBase | null
  readonly draft: RowDraft | null
  readonly dirty: boolean
  readonly saving: boolean
  readonly loadError: string | null
  readonly formError: string | null
  /** Errors from the library, by draft seed key. */
  readonly fieldErrors: Readonly<Record<string, string>>
  readonly conflicts: readonly DraftConflict[]
}

/** A delete waiting for the user to confirm, with the stored row it would remove. */
export interface RowDeleteState {
  readonly groupId: string
  readonly label: string
  readonly base: RowBase | null
  /** The row changed after the dialog opened, so the user is asked again. */
  readonly changed: boolean
  readonly busy: boolean
  readonly error: string | null
}

/** A committed save, add, or delete, which the page shows by reading the dataset again. */
export interface SavedChange {
  readonly kind: 'edit' | 'add' | 'delete'
  readonly groupId: string | null
  readonly datasetExists: boolean
}

/** Saved changes so far, so the page reads them: a count, the count each edited or deleted row last changed at, and the last add or delete. */
export interface RowChanges {
  readonly revision: number
  readonly rows: Readonly<Record<string, number>>
  readonly added: string | null
  readonly deleted: string | null
}

const ROW_GONE = 'This row is no longer in the dataset.'
const ROW_EMPTIED = 'Someone else removed the rest of this row. Use Delete to remove it.'
const SEED_FIELD = /(?:^|\.)seeds\.(\d+)$/

async function loadRow(name: string, groupId: string): Promise<RowBase | null> {
  try {
    return rowBase(await datasetsApi.getSeedGroupDetail(groupId, name, undefined, { editable: true }))
  } catch (error) {
    if (toApiError(error).status === 404) return null
    throw error
  }
}

/** The dataset's version for an add, or null when it isn't stored, so the add creates it. */
async function loadVersion(name: string): Promise<string | null> {
  try {
    return (await datasetsApi.listSeedGroups({ dataset_name: name, limit: 1, editable: true })).version ?? null
  } catch (error) {
    if (toApiError(error).status === 404) return null
    throw error
  }
}

function deleteManifest(name: string, base: RowBase) {
  return {
    name,
    mode: 'update' as const,
    expected_version: base.version ?? '',
    seeds: [],
    delete_seed_ids: base.members.map((member) => member.id),
  }
}

interface DatasetEditorOptions {
  /** The named dataset's name, which both reads and saves use. */
  readonly name: string
  readonly onSaved: (change: SavedChange) => void
}

/**
 * Edits, adds, and deletes one dataset's rows through `POST /api/datasets`. Each save names the
 * version it started from. On a 409 an add saves again, and an edit reads the row again: changes only a
 * teammate made are kept and the edit saves again; a field both changed, or a seed one side removed and
 * the other changed, waits for the user. A row is removed only through Delete.
 */
export function useDatasetEditor({ name, onSaved }: DatasetEditorOptions) {
  const [editor, setEditor] = useState<RowEditorState | null>(null)
  const [deletion, setDeletion] = useState<RowDeleteState | null>(null)
  const [changes, setChanges] = useState<RowChanges>({ revision: 0, rows: {}, added: null, deleted: null })
  // Each open drawer or dialog gets a session; answers for a closed one are dropped.
  const session = useRef(0)
  const initial = useRef<RowDraft | null>(null)

  const record = (change: SavedChange): void => {
    setChanges((current) => {
      const revision = current.revision + 1
      return {
        revision,
        rows: change.kind !== 'add' && change.groupId != null ? { ...current.rows, [change.groupId]: revision } : current.rows,
        added: change.kind === 'add' ? change.groupId : null,
        deleted: change.kind === 'delete' ? change.groupId : null,
      }
    })
    onSaved(change)
  }

  // A running delete's answer lands in its own dialog, so the dialog stays until it comes.
  const cancelDelete = (): void => { setDeletion((state) => (state?.busy && state.base ? state : null)) }

  /** The whole dataset was replaced, so the page reads its rows again, and a delete not yet confirmed has no row. */
  const rowsReplaced = (): void => {
    cancelDelete()
    setChanges((current) => ({ revision: current.revision + 1, rows: {}, added: null, deleted: null }))
  }

  const update = (current: number, change: (state: RowEditorState) => RowEditorState): void => {
    if (session.current !== current) return
    setEditor((state) => (state ? change(state) : state))
  }

  const begin = (mode: 'edit' | 'add', groupId: string | null, label: string): number => {
    session.current += 1
    setEditor({
      mode, groupId, label, base: null, draft: null, dirty: false, saving: false,
      loadError: null, formError: null, fieldErrors: {}, conflicts: [],
    })
    return session.current
  }

  const loaded = (current: number, base: RowBase, draft: RowDraft): void => {
    if (session.current !== current) return
    initial.current = draft
    update(current, (state) => ({ ...state, base, draft, dirty: false }))
  }

  const openEdit = (groupId: string, label: string): void => {
    const current = begin('edit', groupId, label)
    loadRow(name, groupId).then(
      (base) => {
        if (base) loaded(current, base, draftFromBase(base))
        else update(current, (state) => ({ ...state, loadError: ROW_GONE }))
      },
      (error: unknown) => { update(current, (state) => ({ ...state, loadError: toApiError(error).detail })) },
    )
  }

  const openAdd = (harm: readonly string[]): void => {
    loaded(begin('add', null, ''), addBase(null), newRowDraft(harm))
  }

  const change = (draft: RowDraft): void => {
    setEditor((state) => {
      if (!state?.draft) return state
      const previous = new Map(state.draft.seeds.map((seed) => [seed.key, seed.value]))
      // An error stays on its field until the field changes.
      const fieldErrors = Object.fromEntries(Object.entries(state.fieldErrors).filter(([key]) => (
        draft.seeds.find((seed) => seed.key === key)?.value === previous.get(key)
      )))
      const dirty = initial.current == null || !draftsEqual(draft, initial.current)
      return { ...state, draft, dirty, fieldErrors }
    })
  }

  const resolve = (conflict: DraftConflict, useTheirs: boolean): void => {
    if (useTheirs && editor?.draft) change(conflict.useTheirs(editor.draft))
    setEditor((state) => (state ? { ...state, conflicts: state.conflicts.filter((item) => item !== conflict) } : state))
  }

  const failed = (current: number, error: unknown, seedKeys: readonly string[]): void => {
    const apiError = toApiError(error)
    const fieldErrors: Record<string, string> = {}
    const other = apiError.fieldErrors.filter((item) => {
      const key = seedKeys[Number(SEED_FIELD.exec(item.field)?.[1] ?? NaN)]
      if (key != null) fieldErrors[key] = item.message
      return key == null
    })
    const formError = other.length > 0 || Object.keys(fieldErrors).length === 0
      ? apiErrorMessage({ ...apiError, fieldErrors: other })
      : null
    update(current, (state) => ({ ...state, saving: false, fieldErrors, formError }))
  }

  const saved = (
    current: number, mode: 'edit' | 'add', groupId: string | null,
    result: Pick<DatasetMutationResponse, 'seeds' | 'dataset_exists'>,
  ): void => {
    if (session.current !== current) return
    setEditor(null)
    const added = result.seeds?.find((seed) => seed.operation === 'added')?.group_id ?? null
    record({ kind: mode, groupId: mode === 'add' ? added : groupId, datasetExists: result.dataset_exists !== false })
  }

  const save = (): void => {
    if (!editor?.base || !editor.draft) return
    const { mode, groupId, draft: edited } = editor
    const current = session.current
    update(current, (state) => ({ ...state, saving: true, formError: null, fieldErrors: {} }))
    const attempt = async (base: RowBase, draft: RowDraft, retried: boolean): Promise<void> => {
      // A row goes only through Delete, which confirms first.
      if (draft.seeds.length === 0) {
        update(current, (state) => ({ ...state, saving: false, formError: ROW_EMPTIED }))
        return
      }
      const mutation = rowMutation({ name, base, draft })
      if (mutation.manifest.seeds.length === 0 && (mutation.manifest.delete_seed_ids ?? []).length === 0) {
        // The stored row already matches the draft, as when a teammate saved the same change.
        saved(current, mode, groupId, { dataset_exists: true })
        return
      }
      try {
        const result = await datasetsApi.updateDataset(mutation.manifest, mutation.files)
        saved(current, mode, groupId, result)
      } catch (error) {
        if (toApiError(error).status !== 409 || retried) {
          failed(current, error, mutation.seedKeys)
          return
        }
        if (mode === 'add') {
          await attempt(addBase(await loadVersion(name)), draft, true)
          return
        }
        const latest = await loadRow(name, groupId ?? '')
        if (session.current !== current) return
        if (latest == null) {
          update(current, (state) => ({ ...state, saving: false, formError: 'Someone else deleted this row, so your changes were not saved.' }))
          return
        }
        // Changes only one side made merge and save again; a change on both sides waits for the user.
        const rebased = rebaseDraft(base, latest, draft)
        initial.current = draftFromBase(latest)
        const saving = rebased.conflicts.length === 0
        update(current, (state) => ({ ...state, base: latest, draft: rebased.draft, conflicts: rebased.conflicts, dirty: true, saving }))
        if (saving) await attempt(latest, rebased.draft, true)
      }
    }
    const start = mode === 'add' ? loadVersion(name).then(addBase) : Promise.resolve(editor.base)
    start.then((base) => attempt(base, edited, false)).catch((error: unknown) => { failed(current, error, []) })
  }

  const close = (): void => {
    session.current += 1
    setEditor(null)
  }

  const requestDelete = (groupId: string, label: string): void => {
    const known = editor?.groupId === groupId ? editor.base : null
    setDeletion({ groupId, label, base: known, changed: false, busy: known == null, error: null })
    if (known) return
    loadRow(name, groupId).then(
      (base) => {
        setDeletion((state) => (state?.groupId === groupId
          ? { ...state, base, busy: false, error: base ? null : ROW_GONE }
          : state))
      },
      (error: unknown) => {
        setDeletion((state) => (state?.groupId === groupId ? { ...state, busy: false, error: apiErrorMessage(toApiError(error)) } : state))
      },
    )
  }

  const confirmDelete = (): void => {
    if (!deletion?.base) return
    const { groupId, label } = deletion
    setDeletion({ ...deletion, busy: true, error: null })
    const finish = (datasetExists: boolean): void => {
      setDeletion(null)
      if (editor?.groupId === groupId) close()
      record({ kind: 'delete', groupId, datasetExists })
    }
    const attempt = async (base: RowBase, retried: boolean): Promise<void> => {
      try {
        const result = await datasetsApi.updateDataset(deleteManifest(name, base))
        finish(result.dataset_exists !== false)
      } catch (error) {
        if (toApiError(error).status !== 409 || retried) throw error
        const latest = await loadRow(name, groupId)
        if (latest == null) finish(true)
        else if (rowSignature(latest.members) === rowSignature(base.members)) await attempt(latest, true)
        else setDeletion({ groupId, label, base: latest, changed: true, busy: false, error: null })
      }
    }
    attempt(deletion.base, false).catch((error: unknown) => {
      setDeletion((state) => (state ? { ...state, busy: false, error: apiErrorMessage(toApiError(error)) } : state))
    })
  }

  return {
    editor,
    deletion,
    changes,
    rowsReplaced,
    openEdit,
    openAdd,
    change,
    resolve,
    save,
    close,
    requestDelete,
    confirmDelete,
    cancelDelete,
  }
}
