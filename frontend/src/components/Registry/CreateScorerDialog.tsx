import { useEffect, useId, useRef, useState, type FormEvent } from 'react'

import {
  Button, Dialog, DialogActions, DialogBody, DialogContent, DialogSurface,
  DialogTitle, Field, Input, MessageBar, MessageBarBody, Select, Spinner, Text,
} from '@fluentui/react-components'

import ParameterField from '@/components/Parameters/ParameterField'
import { buildParametersFromForm, nonNullableTypeName, type ParameterFormValue } from '@/components/Parameters/parameterForm'
import { scorersApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { Parameter, ScorerTypeEntry } from '@/types'

import { useCreateScorerDialogStyles } from './CreateScorerDialog.styles'

interface CreateScorerDialogProps {
  onClose: () => void
  onCreated: () => void
}

function canRenderParameter(parameter: Parameter): boolean {
  if (parameter.reference_type || parameter.variants) return false
  const type = nonNullableTypeName(parameter.type_name)
  return /^(str|int|float|bool|Path)$/.test(type)
    || /^list\[(str|int|float|bool)\]$/.test(type)
    || Boolean(parameter.choices?.length)
}

export default function CreateScorerDialog({ onClose, onCreated }: CreateScorerDialogProps) {
  const styles = useCreateScorerDialogStyles()
  const formId = useId()
  const [types, setTypes] = useState<ScorerTypeEntry[]>([])
  const [loading, setLoading] = useState(true)
  const [loadAttempt, setLoadAttempt] = useState(0)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [type, setType] = useState('')
  const [name, setName] = useState('')
  const [values, setValues] = useState<Record<string, ParameterFormValue>>({})
  const [submitting, setSubmitting] = useState(false)
  const saving = useRef(false)
  const active = useRef(true)
  const selectedType = types.find((entry: ScorerTypeEntry) => entry.scorer_type === type)
  const parameters = selectedType?.parameters.filter(canRenderParameter) ?? []

  useEffect(() => {
    active.current = true
    return () => { active.current = false }
  }, [])

  useEffect(() => {
    let ignore = false
    const controller = new AbortController()
    scorersApi.listTypes(controller.signal).then((response: { items: ScorerTypeEntry[] }) => {
      if (ignore) return
      setTypes(response.items.filter((entry: ScorerTypeEntry) =>
        entry.is_llm_based === false
        && entry.parameters.every((parameter: Parameter) => !parameter.required || canRenderParameter(parameter))))
    }).catch((cause: unknown) => {
      if (!ignore) setLoadError(toApiError(cause).detail)
    }).finally(() => {
      if (!ignore) setLoading(false)
    })
    return () => { ignore = true; controller.abort() }
  }, [loadAttempt])

  async function handleSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    if (saving.current || !selectedType) return
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(name.trim())) {
      setError('Use a name of 1 to 64 letters, numbers, dots, underscores or hyphens, starting with a letter or number.')
      return
    }
    const result = buildParametersFromForm(parameters, values)
    if (!result.ok) { setError(result.error); return }
    saving.current = true
    setSubmitting(true)
    setError(null)
    try {
      await scorersApi.createScorer({ type, name: name.trim(), params: result.parameters ?? {}, register: true, persist: false })
      if (active.current) { onCreated(); onClose() }
    } catch (cause: unknown) {
      if (active.current) setError(toApiError(cause).detail)
    } finally {
      saving.current = false
      if (active.current) setSubmitting(false)
    }
  }

  return (
    <Dialog open onOpenChange={(_event, data) => { if (!data.open && !saving.current) onClose() }}>
      <DialogSurface className={styles.surface}>
        <DialogBody>
          <DialogTitle>Create scorer</DialogTitle>
          <DialogContent>
            {loading ? <Spinner label="Loading scorer types" /> : loadError ? (
              <MessageBar intent="error"><MessageBarBody>{loadError}
                <Button onClick={() => {
                  setLoading(true)
                  setLoadError(null)
                  setLoadAttempt((attempt: number) => attempt + 1)
                }}>Retry</Button>
              </MessageBarBody></MessageBar>
            ) : types.length === 0 ? (
              <Text>No local scorer types can be configured here.</Text>
            ) : (
              <form id={formId} noValidate className={styles.form} onSubmit={(event: FormEvent<HTMLFormElement>) => { void handleSubmit(event) }}>
                <Text>Local scorers do not need an LLM target. Created scorers are shared with this instance and last until the backend restarts.</Text>
                {error && <MessageBar intent="error"><MessageBarBody>{error}</MessageBarBody></MessageBar>}
                <Field label="Scorer type" required>
                  <Select value={type} disabled={submitting} onChange={(_event, data) => {
                    setType(data.value); setValues({}); setError(null)
                  }}>
                    <option value="">Select a scorer type</option>
                    {types.map((entry: ScorerTypeEntry) => <option key={entry.scorer_type} value={entry.scorer_type}>{entry.scorer_type}</option>)}
                  </Select>
                </Field>
                {selectedType?.description && <Text>{selectedType.description}</Text>}
                <Field label="Registry name" required>
                  <Input value={name} disabled={submitting} maxLength={64} onChange={(_event, data) => setName(data.value)} />
                </Field>
                {parameters.map((parameter: Parameter) => (
                  <ParameterField key={parameter.name} parameter={parameter} value={values[parameter.name] ?? ''}
                    disabled={submitting} showDefaultHint allowEmptyList
                    onChange={(key: string, value: ParameterFormValue) => setValues((current) => ({ ...current, [key]: value }))} />
                ))}
              </form>
            )}
          </DialogContent>
          <DialogActions>
            <Button disabled={submitting} onClick={onClose}>Cancel</Button>
            <Button appearance="primary" type="submit" form={formId} disabled={loading || submitting || !selectedType || !name.trim()}>
              {submitting ? 'Creating...' : 'Create'}
            </Button>
          </DialogActions>
        </DialogBody>
      </DialogSurface>
    </Dialog>
  )
}
