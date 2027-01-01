import { useEffect, useId, useRef, useState } from 'react'

import {
  Button, Dialog, DialogActions, DialogBody, DialogContent, DialogSurface, DialogTitle,
  Input, MessageBar, MessageBarBody, Text,
} from '@fluentui/react-components'

import HelpField from '@/components/HelpField'
import { convertersApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { ConverterInstance, SourceInstanceSpec } from '@/types'

import { useSaveConverterDialogStyles } from './SaveConverterDialog.styles'
import { fluentRef } from '@/utils/fluentRef'

interface SaveConverterDialogProps {
  converterType: string
  source: SourceInstanceSpec
  onClose: () => void
  onSaved: (converter: ConverterInstance, isCurrentOpening: boolean) => void
}

/** Registers the stage's applied settings as a Temporary converter, without exposing or editing source inputs. */
export default function SaveConverterDialog({
  converterType, source, onClose, onSaved,
}: SaveConverterDialogProps) {
  const styles = useSaveConverterDialogStyles()
  const formId = useId()
  const [name, setName] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [showValidation, setShowValidation] = useState(false)
  const [error, setError] = useState<string>()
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
  const trimmed = name.trim()
  const nameMessage = nameConflict?.name === trimmed ? nameConflict.detail
    : !trimmed ? 'Enter a registry name' : null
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
      const converter = await convertersApi.createConverter({ name: trimmed, type: converterType, source })
      onSaved(converter, active.current)
    } catch (err: unknown) {
      if (active.current) {
        const apiError = toApiError(err)
        if (apiError.status === 409 && apiError.type === undefined) {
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
            <Text>Add these settings under a new name. The original converter stays unchanged.
              The new converter is Temporary: it&apos;s gone after the backend restarts or is reinitialized.
              To keep a converter, create it with New Converter.</Text>
            {error && <MessageBar intent="error">
              <MessageBarBody ref={fluentRef(errorRef)} tabIndex={-1} role="alert">{error}</MessageBarBody>
            </MessageBar>}
            <HelpField label="Registry name" required
              help="A unique name used to select this converter in chats and techniques."
              validationMessage={showValidation && nameMessage !== null ? nameMessage : null}>
              <Input value={name} disabled={submitting} onChange={(_, data) => setName(data.value)} />
            </HelpField>
          </form>
        </DialogContent>
        <DialogActions>
          <Button onClick={close}>Cancel</Button>
          <Button appearance="primary" type="submit" form={formId}
            disabled={submitting} disabledFocusable={submitting}>
            {submitting ? 'Adding...' : 'Add'}
          </Button>
        </DialogActions>
      </DialogBody>
    </DialogSurface>
  </Dialog>
}
