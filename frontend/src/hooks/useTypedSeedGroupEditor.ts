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

async function seedGroupTurn(
  seeds: readonly DraftSeed[], previews: Map<string, string>,
): Promise<SeedGroupInputTurn> {
  const media: NonNullable<SeedGroupInputTurn['media']> = []
  for (const { file, data_type } of seeds) {
    // Pressing Add again is how a person retries, so a file whose upload failed is uploaded again.
    if (file) {
      const value = await uploadedFileValue(file, true)
      media.push({ data_type, value, mime_type: file.type })
      // Only the staged reference is sent, so the file itself is kept here to show it back.
      previews.set(value, URL.createObjectURL(file))
    }
  }
  // The drawer offers a typed turn only these roles.
  const role = (seeds[0]?.role ?? 'user') as NonNullable<SeedGroupInputTurn['role']>
  return { role, text: seeds.find(textSeed)?.value || null, media }
}

/**
 * The seed group the draft describes, once its files are uploaded. A second Add uploads a failed file again.
 *
 * @returns The seed group, and a URL for each of its files so the list can show them back.
 */
async function seedGroupInput(draft: RowDraft): Promise<{ input: SeedGroupInput, previews: Map<string, string> }> {
  const sections = rowSections(draft.seeds)
  const objective = sections.find((section) => section.kind === 'objective')?.members[0]
  const previews = new Map<string, string>()
  const turns = await Promise.allSettled(sections.filter((section) => section.kind === 'turn')
    .map((section) => seedGroupTurn(section.members, previews)))
  const failed = turns.find((turn): turn is PromiseRejectedResult => turn.status === 'rejected')
  if (failed) {
    // One file's upload can fail after others were read, and nothing else can free their URLs.
    for (const url of previews.values()) URL.revokeObjectURL(url)
    previews.clear()
    throw failed.reason
  }
  return {
    input: {
      objective: objective?.value ?? '',
      harm_categories: [...draft.harm],
      turns: turns.map((turn) => (turn as PromiseFulfilledResult<SeedGroupInputTurn>).value),
    },
    previews,
  }
}

/** Types a new seed group for one scan in `SeedEditDrawer`. Nothing is stored in a dataset. */
export function useTypedSeedGroupEditor(
  onAdd: (seedGroup: SeedGroupInput, previews: ReadonlyMap<string, string>) => void,
) {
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
    update({ saving: true, formError: null, fieldErrors: {} })
    try {
      const { input, previews } = await seedGroupInput(draft)
      onAdd(input, previews)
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
