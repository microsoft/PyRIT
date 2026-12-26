import { useEffect, useId, useRef, useState, type ReactElement, type SubmitEvent } from 'react'

import {
  Button, Dialog, DialogActions, DialogBody, DialogContent, DialogSurface,
  DialogTitle, Field, Input, MessageBar, MessageBarBody, MessageBarTitle, Select, Spinner, Text,
} from '@fluentui/react-components'

import TargetSelect from '@/components/Config/TargetSelect'
import ParameterField from '@/components/Parameters/ParameterField'
import ReferenceField from '@/components/Parameters/ReferenceField'
import {
  buildParametersFromForm, getParameterControlKind, nonNullableTypeName, type ParameterFormValue,
} from '@/components/Parameters/parameterForm'
import { useSaveOrTemporary } from '@/hooks/useSaveOrTemporary'
import { scorersApi } from '@/services/api'
import { isNotSaveableError, notSaveableReason, toApiError } from '@/services/errors'
import { listRegisteredScorers } from '@/services/scorerRegistry'
import { listRegisteredTargets } from '@/services/targetRegistry'
import type { Parameter, RegistryReferenceOption, ScorerInstance, ScorerTypeEntry, TargetInstance } from '@/types'
import { fluentRef } from '@/utils/fluentRef'
import { suggestRegistryName, validateRegistryName } from '@/utils/registryName'

import { useCreateConverterDialogStyles } from './Registry.styles'

const TEMPORARY_SCORER_NOTE = 'A Temporary scorer is gone after the backend restarts or is reinitialized.'

interface CreateScorerDialogProps {
  onClose: () => void
  onCreated: () => void
}

// An LLM scorer names the registered target it judges with, such as its chat_target.
function isTargetReference(parameter: Parameter): boolean {
  return parameter.reference_type === 'target'
}

// A wrapper scorer names the one registered scorer it wraps, such as an inverter's scorer.
function isScorerReference(parameter: Parameter): boolean {
  return parameter.reference_type === 'scorer' && !parameter.is_list
}

function isRegistryReference(parameter: Parameter): boolean {
  return isTargetReference(parameter) || isScorerReference(parameter)
}

function canRenderParameter(parameter: Parameter): boolean {
  if (isRegistryReference(parameter)) return true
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
  if (isRegistryReference(parameter)) return true
  const kind = getParameterControlKind(parameter)
  return kind === 'text' || kind === 'multiline'
}

/** The parameters a create request sends for the form's values, or why the form can't give them. */
function buildScorerParams(
  parameters: Parameter[], values: Record<string, ParameterFormValue>,
): { ok: true; params: Record<string, unknown> } | { ok: false; error: string } {
  const typed = buildParametersFromForm(parameters.filter((parameter: Parameter) => !sendsVerbatim(parameter)), values)
  if (!typed.ok) return typed
  const params: Record<string, unknown> = { ...typed.parameters }
  for (const parameter of parameters.filter(sendsVerbatim)) {
    const value = values[parameter.name]
    if (typeof value === 'string' && value.length > 0) params[parameter.name] = value
  }
  return { ok: true, params }
}

/** What the save check gets: it only needs to know that a key or secret is set, so what was typed isn't sent yet. */
function maskSensitive(parameters: Parameter[], params: Record<string, unknown>): Record<string, unknown> {
  const typed = parameters.filter(({ name, sensitive }) => sensitive && formValueIsSet(stringValue(params[name])))
  return { ...params, ...Object.fromEntries(typed.map(({ name }) => [name, '***'])) }
}

function formValueIsSet(value: ParameterFormValue | undefined): boolean {
  if (typeof value === 'string') return Boolean(value.trim())
  return Array.isArray(value) && value.length > 0
}

function stringValue(value: unknown): string {
  return typeof value === 'string' ? value : ''
}

export default function CreateScorerDialog({ onClose, onCreated }: CreateScorerDialogProps) {
  // Share the converter dialog's sizing so both registry dialogs keep their actions in view.
  const styles = useCreateConverterDialogStyles()
  const formId = useId()
  const [types, setTypes] = useState<ScorerTypeEntry[]>([])
  const [targets, setTargets] = useState<TargetInstance[]>([])
  const [scorers, setScorers] = useState<ScorerInstance[]>([])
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
  const nameInput = useRef<HTMLInputElement>(null)
  const selectedType = types.find((entry: ScorerTypeEntry) => entry.scorer_type === type)
  const parameters = selectedType?.parameters.filter(canRenderParameter) ?? []
  const isMissing = (parameter: Parameter): boolean => parameter.required && !formValueIsSet(values[parameter.name])
  const scorerOptions: RegistryReferenceOption[] = scorers.map((scorer: ScorerInstance) => ({
    name: scorer.scorer_registry_name, type: scorer.display_type ?? scorer.identifier.class_name,
  }))
  const takenNames = new Set(scorers.map((scorer: ScorerInstance) => scorer.scorer_registry_name))
  const formParams = selectedType && !parameters.some(isMissing) ? buildScorerParams(parameters, values) : null
  const { temporaryReason, warningReason, persist, recordRefusal } = useSaveOrTemporary({
    request: formParams?.ok ? { type, params: maskSensitive(parameters, formParams.params) } : null,
    check: scorersApi.checkSaveability,
    formKey: () => JSON.stringify([type, values]),
    scope: type,
  })
  // Only a saved scorer needs a name restore accepts. While values are checked again, the last answer decides.
  const nameMessage = nameEdited && name && warningReason === null ? validateRegistryName(name.trim()) : null

  useEffect(() => {
    active.current = true
    return () => { active.current = false }
  }, [])

  useEffect(() => {
    let ignore = false
    const controller = new AbortController()
    Promise.all([
      scorersApi.listTypes(controller.signal), listRegisteredTargets(), listRegisteredScorers(),
    ]).then(([response, registeredTargets, registeredScorers]) => {
      if (ignore) return
      setTypes(response.items.filter((entry: ScorerTypeEntry) =>
        entry.parameters.every((parameter: Parameter) => !parameter.required || canRenderParameter(parameter))))
      setTargets(registeredTargets)
      setScorers(registeredScorers)
    }).catch((cause: unknown) => {
      if (!ignore) setLoadError(toApiError(cause).detail)
    }).finally(() => {
      if (!ignore) setLoading(false)
    })
    return () => { ignore = true; controller.abort() }
  }, [loadAttempt])

  const setValue = (key: string, value: ParameterFormValue): void => setValues((current) => ({ ...current, [key]: value }))
  const requiredMessage = (parameter: Parameter): string | undefined =>
    showValidation && isMissing(parameter) ? 'Required' : undefined

  function renderParameter(parameter: Parameter): ReactElement {
    if (isTargetReference(parameter)) {
      return (
        <TargetSelect key={parameter.name} label={parameter.name} targets={targets}
          value={stringValue(values[parameter.name])} disabled={submitting} required={parameter.required}
          placeholder="Select a registered target"
          help={parameter.description?.trim() || 'The registered target this scorer asks to judge each response.'}
          {...(targets.length === 0 ? { hint: 'No targets are registered. Add one on the Targets tab first.' } : {})}
          validationMessage={requiredMessage(parameter)}
          onChange={(target: TargetInstance | null) => setValue(parameter.name, target?.target_registry_name ?? '')} />
      )
    }
    if (isScorerReference(parameter)) {
      return (
        <ReferenceField key={parameter.name} label={parameter.name} options={scorerOptions}
          value={stringValue(values[parameter.name])} disabled={submitting} required={parameter.required}
          placeholder="Select a registered scorer"
          help={parameter.description?.trim() || 'The registered scorer this scorer wraps.'}
          {...(scorers.length === 0 ? { hint: 'No scorers are registered. Create one first.' } : {})}
          validationMessage={requiredMessage(parameter)}
          onChange={(value: string | string[]) => setValue(parameter.name, value)} />
      )
    }
    return (
      <ParameterField key={parameter.name} parameter={parameter} value={values[parameter.name] ?? ''}
        disabled={submitting} validationMessage={requiredMessage(parameter)} onChange={setValue} />
    )
  }

  async function handleSubmit(event: SubmitEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    if (saving.current) return
    if (!selectedType || !name.trim() || parameters.some(isMissing)) {
      setShowValidation(true)
      return
    }
    const built = buildScorerParams(parameters, values)
    if (!built.ok) { setError(built.error); return }
    if (nameMessage) { nameInput.current?.focus(); return }
    // Enter in a field submits the form while the values are checked too, and nothing is created until the answer.
    if (persist === null) return
    saving.current = true
    setSubmitting(true)
    setError(null)
    try {
      await scorersApi.createScorer({ type, name: name.trim(), params: built.params, register: true, persist })
      if (active.current) { onCreated(); onClose() }
    } catch (cause: unknown) {
      if (!active.current) return
      const apiError = toApiError(cause)
      if (persist && isNotSaveableError(apiError)) recordRefusal(notSaveableReason(apiError) ?? apiError.detail)
      else setError(apiError.detail)
    } finally {
      saving.current = false
      if (active.current) setSubmitting(false)
    }
  }

  return (
    <Dialog open onOpenChange={(_event, data) => { if (!data.open && !saving.current) onClose() }}>
      <DialogSurface className={styles.surface}>
        <DialogBody>
          <DialogTitle>Add Scorer</DialogTitle>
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
              <form id={formId} noValidate className={styles.form} onSubmit={(event: SubmitEvent<HTMLFormElement>) => { void handleSubmit(event) }}>
                {error && <MessageBar intent="error"><MessageBarBody>{error}</MessageBarBody></MessageBar>}
                <Field label="Scorer type" required
                  validationMessage={showValidation && !selectedType ? 'Choose a scorer type' : null}>
                  <Select value={type} disabled={submitting} onChange={(_event, data) => {
                    setType(data.value); setValues({}); setError(null); setShowValidation(false)
                    if (!nameEdited) setName(data.value ? suggestRegistryName(data.value, takenNames) : '')
                  }}>
                    <option value="">Select a scorer type</option>
                    {types.map((entry: ScorerTypeEntry) => <option key={entry.scorer_type} value={entry.scorer_type}>{entry.scorer_type}</option>)}
                  </Select>
                </Field>
                {selectedType?.description && <Text>{selectedType.description}</Text>}
                <Field label="Registry name" required
                  validationMessage={showValidation && !name.trim() ? 'Enter a registry name' : nameMessage}>
                  <Input ref={fluentRef(nameInput)} value={name} disabled={submitting} maxLength={64}
                    onChange={(_event, data) => { setName(data.value); setNameEdited(true) }} />
                </Field>
                {parameters.map(renderParameter)}
              </form>
            )}
          </DialogContent>
          {warningReason && (
            <MessageBar intent="warning" className={styles.temporaryWarning} role="status">
              <MessageBarBody>
                <MessageBarTitle>
                  {temporaryReason ? "This scorer can't be saved" : 'Checking whether this scorer can be saved...'}
                </MessageBarTitle>
                {warningReason} {TEMPORARY_SCORER_NOTE}
              </MessageBarBody>
            </MessageBar>
          )}
          <DialogActions className={warningReason ? styles.actionsBelowWarning : undefined}>
            <Button disabled={submitting} onClick={onClose}>Cancel</Button>
            <Button appearance="primary" type="submit" form={formId}
              disabledFocusable={loading || submitting || types.length === 0 || persist === null}>
              {submitting ? 'Creating...' : persist === null ? 'Checking...' : persist ? 'Save Scorer' : 'Create as Temporary'}
            </Button>
          </DialogActions>
        </DialogBody>
      </DialogSurface>
    </Dialog>
  )
}
