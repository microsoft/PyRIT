import { useEffect, useId, useRef, useState, type FormEvent } from 'react'

import {
  Button, Dialog, DialogActions, DialogBody, DialogContent, DialogSurface,
  DialogTitle, Field, Input, MessageBar, MessageBarBody, Select, Spinner, Text,
} from '@fluentui/react-components'

import HelpField from '@/components/HelpField'
import ParameterField from '@/components/Parameters/ParameterField'
import {
  buildParametersFromForm, getParameterControlKind, nonNullableTypeName, type ParameterFormValue,
} from '@/components/Parameters/parameterForm'
import { scorersApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import { listRegisteredTargets } from '@/services/targetRegistry'
import type { Parameter, ScorerTypeEntry, TargetInstance } from '@/types'
import { targetOptionLabel } from '@/utils/targetIdentity'

import { useCreateConverterDialogStyles } from './Registry.styles'

interface CreateScorerDialogProps {
  onClose: () => void
  onCreated: () => void
}

// An LLM scorer names the registered target it judges with, such as its chat_target.
function isTargetReference(parameter: Parameter): boolean {
  return parameter.reference_type === 'target'
}

function canRenderParameter(parameter: Parameter): boolean {
  if (isTargetReference(parameter)) return true
  if (parameter.reference_type || parameter.variants) return false
  const type = nonNullableTypeName(parameter.type_name)
  return /^(str|int|float|bool|Path)$/.test(type)
    || /^list\[(str|int|float|bool)\]$/.test(type)
    || Boolean(parameter.choices?.length)
}

// Text goes to the API exactly as entered, as in the converter dialog: surrounding
// whitespace can be part of a substring or reference text. Other controls are
// converted to the JSON type their parameter describes.
function sendsVerbatim(parameter: Parameter): boolean {
  if (isTargetReference(parameter)) return true
  const kind = getParameterControlKind(parameter)
  return kind === 'text' || kind === 'multiline'
}

function formValueIsSet(value: ParameterFormValue | undefined): boolean {
  if (typeof value === 'string') return Boolean(value.trim())
  return Array.isArray(value) && value.length > 0
}

function stringValue(value: ParameterFormValue | undefined): string {
  return typeof value === 'string' ? value : ''
}

// Scorers that list their target as optional still refuse to build without one, so the form asks for it.
function isRequired(parameter: Parameter): boolean {
  return parameter.required || isTargetReference(parameter)
}

export default function CreateScorerDialog({ onClose, onCreated }: CreateScorerDialogProps) {
  // Share the converter dialog's sizing so both registry dialogs keep their actions in view.
  const styles = useCreateConverterDialogStyles()
  const formId = useId()
  const [types, setTypes] = useState<ScorerTypeEntry[]>([])
  const [targets, setTargets] = useState<TargetInstance[]>([])
  const [loading, setLoading] = useState(true)
  const [loadAttempt, setLoadAttempt] = useState(0)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [type, setType] = useState('')
  const [name, setName] = useState('')
  const [nameEdited, setNameEdited] = useState(false)
  const [values, setValues] = useState<Record<string, ParameterFormValue>>({})
  const [showValidation, setShowValidation] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const saving = useRef(false)
  const active = useRef(true)
  const selectedType = types.find((entry: ScorerTypeEntry) => entry.scorer_type === type)
  const parameters = selectedType?.parameters.filter(canRenderParameter) ?? []
  const isMissing = (parameter: Parameter): boolean => isRequired(parameter) && !formValueIsSet(values[parameter.name])

  useEffect(() => {
    active.current = true
    return () => { active.current = false }
  }, [])

  useEffect(() => {
    let ignore = false
    const controller = new AbortController()
    Promise.all([scorersApi.listTypes(controller.signal), listRegisteredTargets()]).then(([response, registered]) => {
      if (ignore) return
      setTypes(response.items.filter((entry: ScorerTypeEntry) =>
        entry.parameters.every((parameter: Parameter) => !parameter.required || canRenderParameter(parameter))))
      setTargets(registered)
    }).catch((cause: unknown) => {
      if (!ignore) setLoadError(toApiError(cause).detail)
    }).finally(() => {
      if (!ignore) setLoading(false)
    })
    return () => { ignore = true; controller.abort() }
  }, [loadAttempt])

  async function handleSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    if (saving.current) return
    if (!selectedType || !name.trim() || parameters.some(isMissing)) {
      setShowValidation(true)
      return
    }
    const typed = buildParametersFromForm(parameters.filter((parameter: Parameter) => !sendsVerbatim(parameter)), values)
    if (!typed.ok) { setError(typed.error); return }
    const params: Record<string, unknown> = { ...typed.parameters }
    for (const parameter of parameters.filter(sendsVerbatim)) {
      const value = values[parameter.name]
      if (typeof value === 'string' && value.length > 0) params[parameter.name] = value
    }
    saving.current = true
    setSubmitting(true)
    setError(null)
    try {
      await scorersApi.createScorer({ type, name: name.trim(), params, register: true, persist: false })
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
          <DialogContent className={styles.content}>
            {loading ? <Spinner label="Loading scorer types" /> : loadError ? (
              <MessageBar intent="error"><MessageBarBody>{loadError}
                <Button onClick={() => {
                  setLoading(true)
                  setLoadError(null)
                  setLoadAttempt((attempt: number) => attempt + 1)
                }}>Retry</Button>
              </MessageBarBody></MessageBar>
            ) : types.length === 0 ? (
              <Text>No scorer types can be configured here.</Text>
            ) : (
              <form id={formId} noValidate className={styles.form} onSubmit={(event: FormEvent<HTMLFormElement>) => { void handleSubmit(event) }}>
                <Text>Created scorers last until the backend restarts.</Text>
                {error && <MessageBar intent="error"><MessageBarBody>{error}</MessageBarBody></MessageBar>}
                <Field label="Scorer type" required
                  validationMessage={showValidation && !selectedType ? 'Choose a scorer type' : null}>
                  <Select value={type} disabled={submitting} onChange={(_event, data) => {
                    setType(data.value); setValues({}); setError(null); setShowValidation(false)
                    if (!nameEdited) setName(data.value)
                  }}>
                    <option value="">Select a scorer type</option>
                    {types.map((entry: ScorerTypeEntry) => <option key={entry.scorer_type} value={entry.scorer_type}>{entry.scorer_type}</option>)}
                  </Select>
                </Field>
                {selectedType?.description && <Text>{selectedType.description}</Text>}
                <Field label="Registry name" required
                  validationMessage={showValidation && !name.trim() ? 'Enter a registry name' : null}>
                  <Input value={name} disabled={submitting} maxLength={64}
                    onChange={(_event, data) => { setName(data.value); setNameEdited(true) }} />
                </Field>
                {parameters.map((parameter: Parameter) => isTargetReference(parameter) ? (
                  <HelpField key={parameter.name} label={parameter.name} required
                    help={parameter.description?.trim() || 'The registered target this scorer asks to judge each response.'}
                    hint={targets.length === 0 ? 'No targets are registered. Add one on the Targets tab first.' : undefined}
                    validationMessage={showValidation && isMissing(parameter) ? 'Required' : undefined}>
                    <Select value={stringValue(values[parameter.name])} disabled={submitting}
                      onChange={(_event, data) => setValues((current) => ({ ...current, [parameter.name]: data.value }))}>
                      <option value="">Select a registered target</option>
                      {targets.map((target: TargetInstance) => (
                        <option key={target.target_registry_name} value={target.target_registry_name}>
                          {targetOptionLabel(target)}
                        </option>
                      ))}
                    </Select>
                  </HelpField>
                ) : (
                  <ParameterField key={parameter.name} parameter={parameter} value={values[parameter.name] ?? ''}
                    disabled={submitting} showDefaultHint
                    validationMessage={showValidation && isMissing(parameter) ? 'Required' : undefined}
                    onChange={(key: string, value: ParameterFormValue) => setValues((current) => ({ ...current, [key]: value }))} />
                ))}
              </form>
            )}
          </DialogContent>
          <DialogActions>
            <Button disabled={submitting} onClick={onClose}>Cancel</Button>
            <Button appearance="primary" type="submit" form={formId} disabled={loading || submitting || types.length === 0}>
              {submitting ? 'Creating...' : 'Create'}
            </Button>
          </DialogActions>
        </DialogBody>
      </DialogSurface>
    </Dialog>
  )
}
