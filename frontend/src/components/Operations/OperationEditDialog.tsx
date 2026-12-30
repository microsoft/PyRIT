import { useRef, useState } from 'react'
import {
  Button, Dialog, DialogBody, DialogContent, DialogSurface, DialogTitle, DialogTrigger,
  Field, Input, MessageBar, MessageBarBody, Textarea,
} from '@fluentui/react-components'
import { EditRegular } from '@fluentui/react-icons'

import { operationsApi } from '@/services/api'
import { conflictingOperation, toApiError } from '@/services/errors'
import type { Operation, OperationUpdate } from '@/types'
import { useOperationsStyles } from './Operations.styles'

interface OperationEditDialogProps {
  operation: Operation
  onSaved: (operation: Operation) => void
}

type OperationDraft = Required<OperationUpdate>

function draftOf(operation: Operation): OperationDraft {
  return { name: operation.name, description: operation.description ?? '', summary: operation.summary ?? '' }
}

export default function OperationEditDialog({ operation, onSaved }: OperationEditDialogProps) {
  const styles = useOperationsStyles()
  const [open, setOpen] = useState(false)
  const [draft, setDraft] = useState<OperationDraft>(() => draftOf(operation))
  const [initial, setInitial] = useState<OperationDraft>(draft)
  const [error, setError] = useState('')
  const [existing, setExisting] = useState<Operation | null>(null)
  const [saving, setSaving] = useState(false)
  const submitting = useRef(false)

  const edit = (edits: OperationUpdate): void => { setDraft((current: OperationDraft) => ({ ...current, ...edits })) }
  // Sending only edited fields keeps a stale page from undoing someone else's change to another field.
  const changes: OperationUpdate = {
    ...(draft.name !== initial.name ? { name: draft.name } : {}),
    ...(draft.description !== initial.description ? { description: draft.description } : {}),
    ...(draft.summary !== initial.summary ? { summary: draft.summary } : {}),
  }
  const edited = Object.keys(changes).length > 0

  const save = async (): Promise<void> => {
    if (submitting.current) return
    submitting.current = true
    setSaving(true)
    setError('')
    setExisting(null)
    try {
      onSaved(await operationsApi.update(operation.id, changes))
      setOpen(false)
    } catch (cause: unknown) {
      const conflict = conflictingOperation(cause)
      if (conflict) setExisting(conflict)
      else setError(toApiError(cause).detail)
    } finally {
      submitting.current = false
      setSaving(false)
    }
  }

  return (
    <Dialog open={open} onOpenChange={(_, data) => {
      if (saving) return
      // A stray click or Escape must not discard typed text. Cancel still does.
      if (edited && (data.type === 'backdropClick' || data.type === 'escapeKeyDown')) return
      if (data.open) {
        setDraft(draftOf(operation))
        // Diff baseline is what the dialog opened with: the operation prop can
        // refresh while the dialog is open, and diffing against the fresh prop
        // would send every untouched field and revert concurrent changes.
        setInitial(draftOf(operation))
        setError('')
        setExisting(null)
      }
      setOpen(data.open)
    }}>
      <DialogTrigger disableButtonEnhancement>
        <Button className={styles.button} icon={<EditRegular />}>Edit</Button>
      </DialogTrigger>
      <DialogSurface>
        <DialogBody>
          <DialogTitle>Edit operation</DialogTitle>
          <DialogContent>
            <form className={styles.form} onSubmit={event => { event.preventDefault(); void save() }}>
              {error && <MessageBar intent="error" aria-live="polite"><MessageBarBody>
                Could not save operation: {error}
              </MessageBarBody></MessageBar>}
              {existing && <MessageBar intent="warning" aria-live="polite"><MessageBarBody>
                Another operation is already named “{existing.name}”. Choose a different name.
              </MessageBarBody></MessageBar>}
              <Field label="Name" required hint="Unique, ignoring case.">
                <Input className={styles.input} value={draft.name} disabled={saving} maxLength={128}
                  name="operation-name" autoComplete="off"
                  onChange={(_, data) => { edit({ name: data.value }); setExisting(null) }} />
              </Field>
              <Field label="Description"
                hint="The engagement's purpose and scope. Supports Markdown. Leave empty to remove it.">
                <Textarea value={draft.description} disabled={saving} resize="vertical" rows={5}
                  name="operation-description" autoComplete="off"
                  onChange={(_, data) => { edit({ description: data.value }) }} />
              </Field>
              <Field label="Summary"
                hint="The results in your own words. Supports Markdown. The page adds charts of the findings and attacks, and the scenarios run.">
                <Textarea value={draft.summary} disabled={saving} resize="vertical" rows={8}
                  name="operation-summary" autoComplete="off"
                  onChange={(_, data) => { edit({ summary: data.value }) }} />
              </Field>
              <div className={styles.actions}>
                <DialogTrigger disableButtonEnhancement>
                  <Button className={styles.button} disabled={saving}>Cancel</Button>
                </DialogTrigger>
                <Button type="submit" appearance="primary" className={styles.button}
                  disabledFocusable={saving} disabled={!draft.name.trim()}>
                  {saving ? 'Saving…' : 'Save operation'}
                </Button>
              </div>
            </form>
          </DialogContent>
        </DialogBody>
      </DialogSurface>
    </Dialog>
  )
}
