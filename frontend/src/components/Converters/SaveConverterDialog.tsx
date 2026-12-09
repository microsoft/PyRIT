import { useEffect, useId, useRef, useState } from 'react'

import {
  Button, Dialog, DialogActions, DialogBody, DialogContent, DialogSurface, DialogTitle,
  Input, MessageBar, MessageBarBody, MessageBarTitle, Text,
} from '@fluentui/react-components'

import HelpField from '@/components/HelpField'
import { convertersApi } from '@/services/api'
import { isNotSaveableError, notSaveableReason, toApiError } from '@/services/errors'
import type { ConverterInstance, SourceInstanceSpec } from '@/types'
import { validateRegistryName } from '@/utils/registryName'

import { useSaveConverterDialogStyles } from './SaveConverterDialog.styles'
import { fluentRef } from '@/utils/fluentRef'

const NAME_HELP = 'A unique name used to select this converter in chats and techniques.'
// A saved converter's name is also its file name, so it follows the saved-entry rule.
const SAVED_NAME_HELP = 'A unique name used to select this converter in chats and techniques: lowercase letters, digits, '
  + 'and underscores, starting with a letter.'

interface SaveConverterDialogProps {
  converterType: string
  source: SourceInstanceSpec
  onClose: () => void
  onSaved: (converter: ConverterInstance, isCurrentOpening: boolean) => void
}

/** Saves the stage's applied settings without exposing or editing source inputs. */
export default function SaveConverterDialog({
  converterType, source, onClose, onSaved,
}: SaveConverterDialogProps) {
  const styles = useSaveConverterDialogStyles()
  const formId = useId()
  const [name, setName] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [showValidation, setShowValidation] = useState(false)
  const [error, setError] = useState<string>()
  // A refusal comes from the converter being copied or the changes, so a new name doesn't lift it.
  const [refusal, setRefusal] = useState<string | null>(null)
  const [nameConflict, setNameConflict] = useState<{ name: string, detail: string } | null>(null)
  const active = useRef(true)
  const pending = useRef(false)
  const errorRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    active.current = true
    return () => { active.current = false }
  }, [])
  useEffect(() => { errorRef.current?.focus() }, [error])

  const close = (): void => {
    active.current = false
    onClose()
  }
  const persist = refusal === null
  const trimmed = name.trim()
  const nameMessage = nameConflict?.name === trimmed ? nameConflict.detail
    : !trimmed ? 'Enter a registry name'
      : persist ? validateRegistryName(trimmed) : null
  const save = async (): Promise<void> => {
    if (pending.current) return
    if (nameMessage !== null) {
      setShowValidation(true)
      return
    }
    pending.current = true
    setSubmitting(true)
    setError(undefined)
    try {
      const converter = await convertersApi.createConverter({ name: trimmed, type: converterType, source, persist })
      onSaved(converter, active.current)
    } catch (err: unknown) {
      if (active.current) {
        const apiError = toApiError(err)
        if (persist && isNotSaveableError(apiError)) {
          setRefusal(notSaveableReason(apiError) ?? apiError.detail)
        } else if (apiError.status === 409 && apiError.type === undefined) {
          setNameConflict({ name: trimmed, detail: apiError.detail })
          setShowValidation(true)
        } else {
          setError(apiError.detail)
        }
      }
    } finally {
      pending.current = false
      if (active.current) setSubmitting(false)
    }
  }

  return <Dialog open onOpenChange={(_, data) => { if (!data.open) close() }}>
    <DialogSurface>
      <DialogBody>
        <DialogTitle>Add to registry</DialogTitle>
        <DialogContent>
          <form id={formId} noValidate className={styles.content} onSubmit={(event) => {
            event.preventDefault()
            void save()
          }}>
            <Text>Add these settings under a new name. The original converter stays unchanged.{persist
              ? ' The new converter comes back after the backend restarts or is reinitialized, rebuilt from the original'
                + ' with these changes.'
              : null}</Text>
            {refusal !== null && <MessageBar intent="warning" role="status">
              <MessageBarBody>
                <MessageBarTitle>This converter can&apos;t be saved</MessageBarTitle>
                {refusal}
              </MessageBarBody>
            </MessageBar>}
            {error && <MessageBar intent="error">
              <MessageBarBody ref={fluentRef(errorRef)} tabIndex={-1} role="alert">{error}</MessageBarBody>
            </MessageBar>}
            <HelpField label="Registry name" required
              help={persist ? SAVED_NAME_HELP : NAME_HELP}
              validationMessage={showValidation && nameMessage !== null ? nameMessage : null}>
              <Input value={name} disabled={submitting} onChange={(_, data) => setName(data.value)} />
            </HelpField>
          </form>
        </DialogContent>
        <DialogActions>
          <Button onClick={close}>Cancel</Button>
          <Button appearance="primary" type="submit" form={formId}
            disabled={submitting} disabledFocusable={submitting}>
            {submitting ? (persist ? 'Saving...' : 'Creating...') : persist ? 'Save' : 'Create as Temporary'}
          </Button>
        </DialogActions>
      </DialogBody>
    </DialogSurface>
  </Dialog>
}
