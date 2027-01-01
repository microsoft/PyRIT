import { useEffect, useId, useRef, useState } from 'react'

import {
  Button,
  DrawerBody,
  DrawerFooter,
  DrawerHeader,
  DrawerHeaderTitle,
  Dropdown,
  Field,
  MessageBar,
  MessageBarBody,
  Option,
  OverlayDrawer,
  Spinner,
  Textarea,
} from '@fluentui/react-components'
import { AddRegular, AttachRegular, DeleteRegular, DismissRegular } from '@fluentui/react-icons'

import ConfirmDialog from '@/components/ConfirmDialog'
import SearchableMultiCombobox from '@/components/SearchableMultiCombobox'
import type { RowEditorState } from '@/hooks/useDatasetEditor'
import { useReturnFocus } from '@/hooks/useReturnFocus'
import type { ChatMessageRole } from '@/types'

import {
  CANT_GROW,
  keepsObjective,
  rowCanGrow,
  textSeed,
  withAttachment,
  withFile,
  withHarm,
  withObjective,
  withoutSection,
  withoutSeed,
  withRole,
  withText,
  withTurn,
  withValue,
  type DraftConflict,
  type DraftSeed,
  type RowBase,
  type RowDraft,
} from './seedDraft'
import { SEED_TYPE_DESCRIPTIONS } from './seedGroupQuery'
import { roleLabel, rowSections, type RowSection } from './seedRows'
import SeedMedia from './SeedMedia'
import { useSeedEditDrawerStyles } from './SeedEditDrawer.styles'

const ROLES: readonly ChatMessageRole[] = ['user', 'assistant', 'system', 'developer', 'tool', 'simulated_assistant', 'simulated_tool']
/** What a seed group typed for one scan takes (`SeedGroupInput`). */
const TYPED_ROLES: readonly ChatMessageRole[] = ['user', 'assistant', 'system']
const TYPED_FILES = 'image/*,audio/*'
const MEDIA_KINDS: Partial<Record<string, string>> = { image_path: 'image', audio_path: 'audio', video_path: 'video' }
const KEEPS_OBJECTIVE = "A stored group keeps its one objective, so this card can't be removed; edit its text instead."

interface SeedEditDrawerProps {
  /** The row's dataset; left out for a seed group typed for one scan. */
  readonly dataset?: {
    readonly name: string
    /** Whether the dataset has stored rows; an add to one that hasn't creates it. */
    readonly stored: boolean
    /** Whether a provider could load the dataset, which an add that creates it gives up. */
    readonly providerAvailable: boolean
  }
  /** The open editor; null when closed. */
  readonly state: RowEditorState | null
  /** Harm categories the dataset already uses. */
  readonly harmCategories: readonly string[]
  readonly onChange: (draft: RowDraft) => void
  readonly onResolve?: (conflict: DraftConflict, useTheirs: boolean) => void
  readonly onSave: () => void
  readonly onClose: () => void
  readonly onDelete?: () => void
}

function sectionTitle(section: RowSection<DraftSeed>): string {
  if (section.kind === 'objective') return 'Objective'
  if (section.kind === 'simulated') return 'Simulated conversation'
  return section.turn != null ? `Turn ${section.turn}` : 'Prompt'
}

function Conflicts(
  { conflicts, saving, onResolve }:
  { conflicts: readonly DraftConflict[]; saving: boolean; onResolve?: SeedEditDrawerProps['onResolve'] },
) {
  const styles = useSeedEditDrawerStyles()
  return conflicts.map((conflict) => (
    <div key={conflict.message} className={styles.conflict} role="status">
      <strong>{conflict.message}</strong>
      {conflict.theirs != null ? <p className={styles.conflictValue}>{conflict.theirs}</p> : null}
      <div className={styles.actions}>
        <Button className={styles.touchTarget} size="small" disabled={saving}
          onClick={() => { onResolve?.(conflict, true) }}>Use theirs</Button>
        <Button className={styles.touchTarget} size="small" appearance="subtle" disabled={saving}
          onClick={() => { onResolve?.(conflict, false) }}>Keep mine</Button>
      </div>
    </div>
  ))
}

/**
 * Edits one row, or a new one: a card per objective, simulated conversation, or turn, then the
 * harm categories that apply to every seed in it. The row's state comes from `useDatasetEditor`.
 */
export default function SeedEditDrawer({
  dataset,
  state,
  harmCategories,
  onChange,
  onResolve,
  onSave,
  onClose,
  onDelete,
}: SeedEditDrawerProps) {
  const styles = useSeedEditDrawerStyles()
  const [confirmDiscard, setConfirmDiscard] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)
  const pickFile = useRef<((file: File) => void) | null>(null)
  const fields = useRef(new Map<string, HTMLElement>())
  const reasonId = useId()
  const open = state != null
  useReturnFocus(open)

  const saving = state?.saving ?? false
  const wasSaving = useRef(saving)
  const seeds = state?.draft?.seeds
  const fieldErrors = state?.fieldErrors
  useEffect(() => {
    // When a save ends with fields the library rejected, focus the first; edits after that don't move focus.
    const finished = wasSaving.current && !saving
    wasSaving.current = saving
    const key = finished ? seeds?.find((seed) => fieldErrors?.[seed.key] != null)?.key : undefined
    if (key) fields.current.get(key)?.focus()
  }, [saving, seeds, fieldErrors])

  const register = (key: string) => (node: HTMLElement | null): void => {
    if (node) fields.current.set(key, node)
    else fields.current.delete(key)
  }
  const requestClose = (): void => {
    // A save finishes in the drawer that started it, so its result is shown.
    if (saving) return
    if (state?.dirty) setConfirmDiscard(true)
    else onClose()
  }
  const choose = (onPick: (file: File) => void): void => {
    pickFile.current = onPick
    fileInput.current?.click()
  }

  const base = state?.base ?? null
  const draft = state?.draft ?? null
  const sections = draft ? rowSections(draft.seeds) : []
  const canGrow = base != null && rowCanGrow(base)
  // Disabled buttons stay focusable and point at their reason, so a screen reader hears why.
  const growProps = canGrow ? {} : { disabledFocusable: true, 'aria-describedby': reasonId }
  const conflictsFor = (section: string): DraftConflict[] => state?.conflicts.filter((item) => item.section === section) ?? []
  const hasObjective = sections.some((section) => section.kind === 'objective')
  let title = dataset ? `Add to ${dataset.name}` : 'New seed group'
  if (state?.mode === 'edit') title = hasObjective || !draft ? 'Edit objective' : 'Edit prompt'

  const mediaSeed = (row: RowDraft, seed: DraftSeed) => {
    const kind = MEDIA_KINDS[seed.data_type] ?? 'file'
    return (
      <div key={seed.key} className={styles.media}>
        {seed.file ? (
          <p className={styles.note}>{`New ${kind}: ${seed.file.name}`}</p>
        ) : (
          <SeedMedia dataType={seed.data_type} value={seed.value} valueUrl={seed.valueUrl} label={`Current ${kind}`} />
        )}
        <Button
          ref={register(seed.key)}
          className={styles.touchTarget}
          size="small"
          icon={<AttachRegular />}
          disabled={saving}
          onClick={() => { choose((file) => { onChange(withFile(row, seed.key, file)) }) }}
        >
          Replace file
        </Button>
        {/* A row's last seed goes with Delete, which confirms first. */}
        {row.seeds.length > 1 ? (
          <Button className={styles.touchTarget} size="small" appearance="subtle" icon={<DeleteRegular />}
            disabled={saving} onClick={() => { onChange(withoutSeed(row, seed.key)) }}>
            {`Remove ${kind}`}
          </Button>
        ) : null}
        {state?.fieldErrors[seed.key] ? <p className={styles.note} role="alert">{state.fieldErrors[seed.key]}</p> : null}
      </div>
    )
  }

  const card = (row: RowDraft, rowBase: RowBase, section: RowSection<DraftSeed>) => {
    const name = sectionTitle(section)
    const role = section.members.find((seed) => seed.role != null)?.role ?? null
    const text = section.members.find(textSeed)
    let content
    if (section.kind === 'simulated') {
      content = <p className={styles.note}>{SEED_TYPE_DESCRIPTIONS.simulated_conversation} It isn&apos;t edited here.</p>
    } else if (section.kind === 'objective') {
      content = section.members.map((seed) => (
        <Field key={seed.key} validationMessage={state?.fieldErrors[seed.key] ?? null}>
          <Textarea
            ref={register(seed.key)}
            aria-label="Objective text"
            disabled={saving}
            resize="vertical"
            rows={3}
            value={seed.value}
            onChange={(_event, data) => { onChange(withValue(row, seed.key, data.value)) }}
          />
        </Field>
      ))
    } else {
      content = (
        <>
          {section.members.filter((seed) => !textSeed(seed)).map((seed) => mediaSeed(row, seed))}
          {/* Text for a media-only turn is a new seed, which a row that can't grow can't take. */}
          {text || canGrow ? (
            <Field validationMessage={text ? state?.fieldErrors[text.key] ?? null : null}>
              <Textarea
                aria-label={`${name} text`}
                {...(text ? { ref: register(text.key) } : {})}
                disabled={saving}
                resize="vertical"
                rows={3}
                value={text?.value ?? ''}
                onChange={(_event, data) => { onChange(withText(row, section, data.value)) }}
              />
            </Field>
          ) : null}
        </>
      )
    }
    const keptObjective = keepsObjective(section)
    const keptId = `${reasonId}-${section.key}`
    return (
      <section key={section.key} className={styles.card} aria-label={name}>
        <div className={styles.cardHeader}>
          <h3 className={styles.cardTitle}>{name}</h3>
          {(section.kind === 'turn' || section.kind === 'prompt') ? (
            <Dropdown
              size="small"
              aria-label={`${name} role`}
              disabled={saving}
              placeholder="No role"
              value={role ? roleLabel(role) : ''}
              selectedOptions={role ? [role] : []}
              onOptionSelect={(_event, data) => {
                const sequence = section.members[0]?.sequence ?? null
                if (data.optionValue) onChange(withRole(row, sequence, data.optionValue as ChatMessageRole))
              }}
            >
              {(dataset ? ROLES : TYPED_ROLES).map((item) => <Option key={item} value={item}>{roleLabel(item)}</Option>)}
            </Dropdown>
          ) : null}
          {section.kind === 'turn' ? (
            <Button
              className={styles.touchTarget}
              size="small"
              appearance="subtle"
              icon={<AttachRegular />}
              aria-label={`Attach file to ${name.toLowerCase()}`}
              disabled={saving}
              {...growProps}
              onClick={() => { choose((file) => { onChange(withAttachment(row, rowBase, file, section)) }) }}
            >
              Attach file
            </Button>
          ) : null}
          {/* The last card goes with Delete, which confirms first. */}
          {sections.length > 1 ? (
            <Button
              className={styles.cardRemove}
              size="small"
              appearance="subtle"
              icon={<DeleteRegular />}
              aria-label={`Remove ${name.toLowerCase()}`}
              disabled={saving}
              disabledFocusable={keptObjective}
              aria-describedby={keptObjective ? keptId : undefined}
              onClick={() => { onChange(withoutSection(row, section.key)) }}
            />
          ) : null}
        </div>
        <Conflicts conflicts={conflictsFor(section.key)} saving={saving} onResolve={onResolve} />
        {content}
        {keptObjective && sections.length > 1 ? <p id={keptId} className={styles.note}>{KEEPS_OBJECTIVE}</p> : null}
      </section>
    )
  }

  let body
  if (state?.loadError) {
    body = <MessageBar intent="error"><MessageBarBody>{state.loadError}</MessageBarBody></MessageBar>
  } else if (!base || !draft) {
    body = <Spinner label="Loading the row…" />
  } else {
    const harmOptions = [...new Set([...harmCategories, ...draft.harm])].sort().map((value) => ({ value, label: value }))
    body = (
      <>
        {state?.mode === 'add' && dataset?.stored === false ? (
          <MessageBar intent="info" layout="multiline">
            <MessageBarBody>
              {`${dataset.name} isn't stored yet, so this row creates it.`}
              {dataset.providerAvailable ? " Once stored, Load dataset no longer applies, so the source's rows won't load here; load it first to keep them." : ''}
            </MessageBarBody>
          </MessageBar>
        ) : null}
        {state?.conflicts.length ? (
          <MessageBar intent="warning" layout="multiline">
            <MessageBarBody>
              Someone else saved changes to this row after you opened it. Their version is shown above each field
              you both changed. Your edits are kept; save again to apply them.
            </MessageBarBody>
          </MessageBar>
        ) : null}
        {state?.formError ? <MessageBar intent="error" layout="multiline"><MessageBarBody>{state.formError}</MessageBarBody></MessageBar> : null}
        <Conflicts conflicts={conflictsFor('row')} saving={saving} onResolve={onResolve} />
        {sections.map((section) => card(draft, base, section))}
        <div className={styles.actions}>
          {hasObjective ? null : (
            <Button icon={<AddRegular />} disabled={saving} {...growProps}
              onClick={() => { onChange(withObjective(draft)) }}>Add objective</Button>
          )}
          <Button icon={<AddRegular />} disabled={saving} {...growProps}
            onClick={() => { onChange(withTurn(draft, base)) }}>Add turn</Button>
          {/* Each turn attaches its own files; a row without turns starts one. */}
          {sections.some((section) => section.kind === 'turn') ? null : (
            <Button icon={<AttachRegular />} disabled={saving} {...growProps}
              onClick={() => { choose((file) => { onChange(withAttachment(draft, base, file, null)) }) }}>
              Attach file
            </Button>
          )}
        </div>
        {canGrow ? null : <p id={reasonId} className={styles.note}>{CANT_GROW}</p>}
        <Conflicts conflicts={conflictsFor('harm')} saving={saving} onResolve={onResolve} />
        <Field label="Harm categories" hint="Applies to every seed in this row. Type to add a new one.">
          <SearchableMultiCombobox
            options={harmOptions}
            selectedOptions={[...draft.harm]}
            disabled={saving}
            onSelect={(selected) => { onChange(withHarm(draft, selected)) }}
            placeholder="No harm categories"
            testId="edit-harm-categories"
            ariaLabel="Harm categories"
            allowNew
          />
        </Field>
        <input
          ref={fileInput}
          type="file"
          accept={dataset ? undefined : TYPED_FILES}
          hidden
          aria-hidden
          tabIndex={-1}
          onChange={(event) => {
            const file = event.target.files?.[0]
            event.target.value = ''
            if (file) pickFile.current?.(file)
          }}
        />
      </>
    )
  }

  return (
    <>
      <OverlayDrawer
        className={styles.drawer}
        position="end"
        open={open}
        onOpenChange={(_event, data) => { if (!data.open) requestClose() }}
      >
        <DrawerHeader>
          <DrawerHeaderTitle
            action={<Button appearance="subtle" aria-label="Close" icon={<DismissRegular />} disabled={saving} onClick={requestClose} />}
          >
            {title}
          </DrawerHeaderTitle>
        </DrawerHeader>
        <DrawerBody className={styles.body}>{body}</DrawerBody>
        <DrawerFooter className={styles.footer}>
          <Button appearance="primary" disabled={!state?.dirty || state.saving} onClick={onSave}>
            {state?.saving ? 'Saving…' : state?.mode === 'add' ? 'Add' : 'Save'}
          </Button>
          <Button disabled={saving} onClick={requestClose}>Cancel</Button>
          {state?.mode === 'edit' && base ? (
            <Button className={styles.footerDelete} appearance="subtle" icon={<DeleteRegular />} disabled={saving} onClick={onDelete}>
              Delete
            </Button>
          ) : null}
        </DrawerFooter>
      </OverlayDrawer>
      <ConfirmDialog
        open={confirmDiscard}
        title="Discard your changes?"
        confirmLabel="Discard"
        cancelLabel="Keep editing"
        destructive
        onConfirm={() => { setConfirmDiscard(false); onClose() }}
        onCancel={() => { setConfirmDiscard(false) }}
      >
        Your changes to this row haven&apos;t been saved.
      </ConfirmDialog>
    </>
  )
}
