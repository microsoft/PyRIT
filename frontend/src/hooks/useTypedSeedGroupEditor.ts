import { useState } from 'react'

import { addBase, newRowDraft, textSeed, type DraftSeed, type RowDraft } from '@/components/Datasets/seedDraft'
import { rowSections } from '@/components/Datasets/seedRows'
import { toApiError } from '@/services/errors'
import type { SeedGroupInput, SeedGroupInputTurn } from '@/types'
import { uploadedFileValue } from '@/utils/messageMapper'

import type { RowEditorState } from './useDatasetEditor'

/** What keeps the draft from being a seed group, by draft seed key. */
function draftErrors(draft: RowDraft): Record<string, string> {
  const errors: Record<string, string> = {}
  for (const { kind, members } of rowSections(draft.seeds)) {
    for (const seed of members) {
      const blank = seed.file === null && seed.value.trim() === ''
      if (seed.file && seed.data_type !== 'image_path' && seed.data_type !== 'audio_path') {
        errors[seed.key] = 'Attach an image or audio file.'
      } else if (kind === 'objective' && blank) {
        errors[seed.key] = 'Enter an objective.'
      } else if (blank && members.length === 1) {
        errors[seed.key] = 'Enter text or attach a file.'
      }
    }
  }
  return errors
}

async function seedGroupTurn(seeds: readonly DraftSeed[], retryUploads: boolean): Promise<SeedGroupInputTurn> {
  const media: NonNullable<SeedGroupInputTurn['media']> = []
  for (const { file, data_type } of seeds) {
    if (file) media.push({ data_type, value: await uploadedFileValue(file, retryUploads), mime_type: file.type })
  }
  // The drawer offers a typed turn only these roles.
  const role = (seeds[0]?.role ?? 'user') as NonNullable<SeedGroupInputTurn['role']>
  return { role, text: seeds.find(textSeed)?.value || null, media }
}

/** The seed group the draft describes, once its files are uploaded. A second Add uploads a failed file again. */
async function seedGroupInput(draft: RowDraft, retryUploads: boolean): Promise<SeedGroupInput> {
  const sections = rowSections(draft.seeds)
  const objective = sections.find((section) => section.kind === 'objective')?.members[0]
  const turns = sections.filter((section) => section.kind === 'turn')
    .map((section) => seedGroupTurn(section.members, retryUploads))
  return { objective: objective?.value ?? '', harm_categories: [...draft.harm], turns: await Promise.all(turns) }
}

/** Types a new seed group for one scan in `SeedEditDrawer`. Nothing is stored in a dataset. */
export function useTypedSeedGroupEditor(onAdd: (seedGroup: SeedGroupInput) => void) {
  const [editor, setEditor] = useState<RowEditorState | null>(null)
  const update = (change: Partial<RowEditorState>): void => { setEditor((state) => (state ? { ...state, ...change } : state)) }

  const open = (): void => {
    setEditor({
      mode: 'add', groupId: null, label: '', base: addBase(null), draft: newRowDraft([]), dirty: false, saving: false,
      loadError: null, formError: null, fieldErrors: {}, conflicts: [],
    })
  }

  const save = async (): Promise<void> => {
    const draft = editor?.draft
    if (!draft) return
    const fieldErrors = draftErrors(draft)
    const formError = draft.seeds.some((seed) => seed.seed_type === 'objective') ? null : 'Add an objective.'
    if (formError !== null || Object.keys(fieldErrors).length > 0) {
      update({ formError, fieldErrors })
      return
    }
    const retryUploads = editor.formError !== null
    update({ saving: true, formError: null, fieldErrors: {} })
    try {
      onAdd(await seedGroupInput(draft, retryUploads))
      setEditor(null)
    } catch (error) {
      update({ saving: false, formError: toApiError(error).detail })
    }
  }

  return {
    editor,
    open,
    change: (draft: RowDraft): void => { update({ draft, dirty: true, formError: null, fieldErrors: {} }) },
    save: (): void => { void save() },
    close: (): void => { setEditor(null) },
  }
}
