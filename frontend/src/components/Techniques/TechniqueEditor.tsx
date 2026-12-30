import { type Dispatch, Fragment, type SetStateAction, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import {
  Button, Dialog, DialogActions, DialogBody, DialogContent, DialogSurface, DialogTitle,
  Input, MessageBar, MessageBarBody, MessageBarTitle, Select, Spinner, Text, Textarea,
} from '@fluentui/react-components'

import ContextualHelpLabel from '@/components/ContextualHelpLabel'
import HelpField from '@/components/HelpField'
import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import ParameterField from '@/components/Parameters/ParameterField'
import SavedEntryEditNotice from '@/components/Registry/SavedEntryEditNotice'
import ConverterChainField from '@/components/Converters/ConverterChainField'
import ReferenceField from '@/components/Parameters/ReferenceField'
import {
  buildEachParameter, buildParametersFromForm, getInitialFormValues, nonNullableTypeName, type ParameterFormValue,
  unsendableReason,
} from '@/components/Parameters/parameterForm'
import { useSavedEntryEdit } from '@/hooks/useSavedEntryEdit'
import { useSavedEntryForm } from '@/hooks/useSavedEntryForm'
import { useSaveOrTemporary } from '@/hooks/useSaveOrTemporary'
import { convertersApi, techniquesApi } from '@/services/api'
import { isNotSaveableError, notSaveableReason, toApiError } from '@/services/errors'
import { listRegisteredTargets } from '@/services/targetRegistry'
import { validateRegistryName } from '@/utils/registryName'
import type {
  CreateTechniqueRequest, Parameter, RegistryReferenceOption, TechniqueTypeEntry,
  TechniqueConfiguration, TechniqueChanges, TechniqueEditResponse, SimulationChanges,
  ConverterInstance, ConverterSelection, TechniqueSaveabilityRequest,
  EditableAdversarialPromptField, TargetInstance, TechniqueRecipe,
} from '@/types'

import { useTechniqueEditorStyles } from './TechniqueEditor.styles'
import { fluentRef } from '@/utils/fluentRef'

const SCALAR_TYPES = new Set(['str', 'int', 'float', 'bool', 'list[str]', 'list[int]', 'list[float]', 'list[bool]'])
const VALIDATION_DELAY_MS = 300
const PROMPT_LABELS: Record<EditableAdversarialPromptField, string> = {
  adversarial_system_prompt: 'Adversarial system prompt',
  adversarial_seed_prompt: 'Adversarial seed prompt',
  adversarial_prompt_template: 'Adversarial per-turn prompt',
}
/** What the form calls a setting of a saved technique. An attack parameter goes by its own name. */
const SETTING_LABELS: Readonly<Record<string, string>> = {
  description: 'Description',
  tags: 'Tags',
  request_converters: 'Request converters',
  response_converters: 'Response converters',
  adversarial_chat: 'Adversarial target',
  ...PROMPT_LABELS,
}
const SAVED_TECHNIQUE_REACH = 'Scans use your changes from now on, except scans already running. A scan that changed '
  + "this technique's settings for one run can't be resumed or run again as it was."
const TEMPORARY_TECHNIQUE_NOTE = 'A Temporary technique is gone after the backend restarts or is reinitialized.'

type TechniqueReferences = Pick<CreateTechniqueRequest, 'request_converters' | 'response_converters' | 'adversarial_chat'>

/** The converters and adversarial target a new technique sends, as its attack type supports them. */
function techniqueReferences(
  selected: TechniqueTypeEntry,
  requestConverters: ConverterSelection[],
  responseConverters: ConverterSelection[],
  adversarialTarget: string,
): TechniqueReferences {
  const references: TechniqueReferences = {}
  if (selected.supports_converters && (requestConverters.length || responseConverters.length)) {
    references.request_converters = requestConverters.filter((entry): entry is string => typeof entry === 'string')
    references.response_converters = responseConverters.filter((entry): entry is string => typeof entry === 'string')
  }
  if (selected.supports_adversarial && adversarialTarget) references.adversarial_chat = adversarialTarget
  return references
}

function canConfigure(parameter: Parameter, allowStructured = true): boolean {
  if (parameter.reference_type) return false
  if (parameter.variants) {
    return allowStructured && !parameter.is_list && Object.values(parameter.variants).some((parameters) =>
      parameters.every((nested) => !nested.required || canConfigure(nested, false)))
  }
  return SCALAR_TYPES.has(nonNullableTypeName(parameter.type_name)) || Boolean(parameter.choices?.length)
}

function guiParameters(parameters: Parameter[], allowStructured = true): Parameter[] {
  return parameters.filter((parameter) => canConfigure(parameter, allowStructured)).map((parameter) => parameter.variants ? {
    ...parameter,
    variants: Object.fromEntries(Object.entries(parameter.variants)
      .filter(([, nested]) => nested.every((entry) => !entry.required || canConfigure(entry, false)))
      .map(([name, nested]) => [name, guiParameters(nested, false)])),
  } : parameter)
}

function toReferenceOptions(targets: TargetInstance[]): RegistryReferenceOption[] {
  return targets.map((entry) => ({ name: entry.target_registry_name, type: entry.identifier.class_name }))
}

function getAttackParameters(type?: TechniqueTypeEntry): Parameter[] {
  return type?.parameters.filter((parameter) => parameter.name !== 'attack_converter_config') ?? []
}

function editorValues(configuration: TechniqueConfiguration): Record<string, ParameterFormValue> {
  const values = getInitialFormValues(configuration.parameters, configuration.settings.params)
  for (const parameter of configuration.parameters) {
    const source = configuration.settings.params?.[parameter.name]
    if (parameter.reference_type && parameter.is_list && Array.isArray(source)) {
      values[parameter.name] = source.filter((item): item is string => typeof item === 'string')
    }
  }
  return values
}

function referenceValue(value: ParameterFormValue | undefined): string | string[] {
  return typeof value === 'string' || Array.isArray(value) ? value : ''
}

function promptValue(configuration: TechniqueConfiguration | undefined, field: EditableAdversarialPromptField): string {
  return configuration?.prompt_templates?.[field]?.value ?? configuration?.settings[field] ?? ''
}

function isPromptField(field: string): field is EditableAdversarialPromptField {
  return Object.prototype.hasOwnProperty.call(PROMPT_LABELS, field)
}

/** Server errors the API attributes to a prompt, keyed by that prompt. */
function serverPromptErrors(err: unknown): Partial<Record<EditableAdversarialPromptField, string>> {
  const result: Partial<Record<EditableAdversarialPromptField, string>> = {}
  for (const { field, message } of toApiError(err).fieldErrors) {
    const name = field.startsWith('changes.') ? field.slice('changes.'.length)
      : field.startsWith('body.') ? field.slice('body.'.length) : ''
    if (isPromptField(name)) result[name] = message
  }
  return result
}

interface RunTechniqueJob {
  kind: 'run'
  /** Both configurations remain source-pinned. The initial value can include applied run-local edits. */
  original: TechniqueConfiguration
  initial?: TechniqueConfiguration | undefined
  onApplied: (result: TechniqueEditResponse) => void
  autoApply?: boolean
  onPending?: () => void
  onInvalid?: () => void
  disabled?: boolean
}

/** What the editor is opened for: a new technique, a registered one's settings for one run, or a change to a saved one. */
type TechniqueEditorJob =
  | { kind: 'create'; onCreated: () => void }
  | RunTechniqueJob
  | { kind: 'saved'; name: string; onSaved: () => void }

const NOT_A_RUN: Partial<RunTechniqueJob> = {}

interface TechniqueEditorProps {
  job: TechniqueEditorJob
  onClose?: () => void
}

/** Shared creation, saved-technique, and run-local editor. A run-local edit never registers a technique. */
export default function TechniqueEditor({ job, onClose }: TechniqueEditorProps) {
  const styles = useTechniqueEditorStyles()
  const {
    original, initial, onApplied, autoApply = false, onPending, onInvalid, disabled = false,
  } = job.kind === 'run' ? job : NOT_A_RUN
  const savedEdit = useSavedEntryEdit<TechniqueRecipe>('techniques', job.kind === 'saved' ? job.name : null)
  const editing = job.kind === 'run'
  const changingSaved = job.kind === 'saved'
  const creating = job.kind === 'create'
  const configuration = initial ?? original
  const [types, setTypes] = useState<TechniqueTypeEntry[]>([])
  const [targetOptions, setTargetOptions] = useState<RegistryReferenceOption[]>([])
  const [converters, setConverters] = useState<ConverterInstance[]>([])
  const converterOptions = converters.map((entry) => ({ name: entry.converter_id, type: entry.identifier.class_name }))
  const [selectedType, setSelectedType] = useState(configuration?.attack_type ?? '')
  const [name, setName] = useState(job.kind === 'saved' ? job.name : configuration?.source_name ?? '')
  const [description, setDescription] = useState(configuration?.settings.description ?? '')
  const [tags, setTags] = useState('')
  const [values, setValues] = useState<Record<string, ParameterFormValue>>(() =>
    configuration ? editorValues(configuration) : {})
  const [requestConverters, setRequestConverters] = useState<ConverterSelection[]>(configuration?.settings.request_converters ?? [])
  const [responseConverters, setResponseConverters] = useState<ConverterSelection[]>(configuration?.settings.response_converters ?? [])
  const [adversarialTarget, setAdversarialTarget] = useState(configuration?.settings.adversarial_chat ?? '')
  const [systemPrompt, setSystemPrompt] = useState(promptValue(configuration, 'adversarial_system_prompt'))
  const [seedPrompt, setSeedPrompt] = useState(promptValue(configuration, 'adversarial_seed_prompt'))
  const [turnPrompt, setTurnPrompt] = useState(promptValue(configuration, 'adversarial_prompt_template'))
  const [simulation, setSimulation] = useState<SimulationChanges>(configuration?.settings.simulation ?? {})
  const [numTurns, setNumTurns] = useState(String(configuration?.settings.simulation?.num_turns ?? ''))
  const [loading, setLoading] = useState(true)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [retry, setRetry] = useState(0)
  const active = useRef(true)
  const errorRef = useRef<HTMLDivElement>(null)
  const cancelRef = useRef<HTMLButtonElement>(null)
  const [revision, setRevision] = useState(0)
  const [validating, setValidating] = useState(false)
  const [apiPromptErrors, setApiPromptErrors] = useState<Partial<Record<EditableAdversarialPromptField, string>>>({})
  const promptInputs = useRef<Partial<Record<EditableAdversarialPromptField, HTMLTextAreaElement | null>>>({})
  const [focusRequest, setFocusRequest] = useState<{ field: EditableAdversarialPromptField | undefined } | null>(null)
  const [selectorConflict, setSelectorConflict] = useState<{
    name: string, tags: string, field: 'name' | 'tags', detail: string,
  } | null>(null)

  function update<Value>(setter: Dispatch<SetStateAction<Value>>, value: Value): void {
    if (Object.keys(apiPromptErrors).length) {
      // A server prompt rejection describes the previous draft.
      setApiPromptErrors({})
      setError(null)
    }
    if (autoApply) {
      onPending?.()
      setValidating(true)
      setError(null)
      setRevision((current) => current + 1)
    }
    setter(value)
  }

  useEffect(() => {
    active.current = true
    return () => { active.current = false }
  }, [])

  useEffect(() => {
    let ignore = false
    void Promise.resolve().then(async () => {
      if (ignore) return
      setLoading(true)
      setError(null)
      try {
        const [metadata, targets, converters] = await Promise.all([
          original ? Promise.resolve({ items: [{
            attack_type: original.attack_type, description: '', parameters: original.parameters,
            supports_converters: original.editable_fields.some((field) => field.endsWith('_converters')),
            supports_adversarial: original.editable_fields.some(isPromptField),
            adversarial_prompt_fields: original.editable_fields.filter(isPromptField),
          }] }) : techniquesApi.listTypes(),
          listRegisteredTargets(),
          convertersApi.listConverters(),
        ])
        // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- the effect cleanup sets ignore during the await; TS narrowing cannot see assignments from other closures
        if (ignore) return
        // A saved technique keeps a required setting that can't be configured here, so its type stays.
        setTypes(creating ? metadata.items.filter((entry) =>
          getAttackParameters(entry).every((parameter) => !parameter.required || canConfigure(parameter))) : metadata.items)
        setTargetOptions(toReferenceOptions(targets))
        setConverters(converters.items)
      } catch (err) {
        // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- the effect cleanup sets ignore during the await; TS narrowing cannot see assignments from other closures
        if (!ignore) setError(toApiError(err).detail)
      } finally {
        // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- the effect cleanup sets ignore during the await; TS narrowing cannot see assignments from other closures
        if (!ignore) setLoading(false)
      }
    })
    return () => { ignore = true }
  }, [retry, original, creating])

  useEffect(() => {
    if (!focusRequest) return
    if (focusRequest.field) promptInputs.current[focusRequest.field]?.focus()
    else errorRef.current?.focus()
  }, [focusRequest])

  useLayoutEffect(() => {
    for (const field of Object.keys(PROMPT_LABELS) as EditableAdversarialPromptField[]) {
      const input = promptInputs.current[field]
      if (input && original?.prompt_templates?.[field]) {
        input.style.height = 'auto'
        input.style.height = `${input.scrollHeight}px`
      }
    }
  }, [systemPrompt, seedPrompt, turnPrompt, original, loading])

  const selected = types.find((entry) => entry.attack_type === selectedType)
  const parameters = useMemo(
    () => original ? original.parameters : guiParameters(getAttackParameters(selected)),
    [original, selected],
  )
  const editable = (field: string): boolean => !original || original.editable_fields.includes(field)
  const promptDrafts = [
    ['adversarial_system_prompt', systemPrompt], ['adversarial_seed_prompt', seedPrompt],
    ['adversarial_prompt_template', turnPrompt],
  ] as const

  /** What a create request sends for the form, without the technique's name. */
  const buildSettings = (type: TechniqueTypeEntry): TechniqueRecipe => {
    const settings: TechniqueRecipe = {
      ...(description && { description }),
      tags: tags.split(',').map((tag) => tag.trim()).filter(Boolean),
      type: type.attack_type,
      params: buildEachParameter(parameters, values),
      ...techniqueReferences(type, requestConverters, responseConverters, adversarialTarget),
    }
    // A prompt typed before switching to an attack that doesn't use it stays hidden and unsent.
    for (const [field, prompt] of promptDrafts) {
      if (prompt && type.adversarial_prompt_fields.includes(field)) settings[field] = prompt
    }
    return settings
  }

  const buildSavedSettings = (type: TechniqueTypeEntry): TechniqueRecipe => {
    const { request_converters: request, response_converters: response, ...settings } = buildSettings(type)
    // Create sends both lists when either has a converter, but a saved technique's lists change on their own.
    return {
      ...settings,
      ...(request?.length ? { request_converters: request } : {}),
      ...(response?.length ? { response_converters: response } : {}),
    }
  }
  const savedForm = useSavedEntryForm<TechniqueRecipe>({
    reading: savedEdit.reading,
    ready: !loading && types.length > 0,
    fill: (recipe) => {
      const type = types.find((entry) => entry.attack_type === recipe.type)
      setSelectedType(recipe.type)
      setDescription(recipe.description ?? '')
      setTags(recipe.tags.join(', '))
      setValues(getInitialFormValues(
        guiParameters(getAttackParameters(type)), recipe.params, { prefillDefaults: false, keepLists: true },
      ))
      setRequestConverters(recipe.request_converters ?? [])
      setResponseConverters(recipe.response_converters ?? [])
      setAdversarialTarget(recipe.adversarial_chat ?? '')
      setSystemPrompt(recipe.adversarial_system_prompt ?? '')
      setSeedPrompt(recipe.adversarial_seed_prompt ?? '')
      setTurnPrompt(recipe.adversarial_prompt_template ?? '')
    },
    settings: changingSaved && selected ? buildSavedSettings(selected) : { params: {} },
  })

  // A new technique is saved unless the backend says restore couldn't bring it back.
  const saveabilityRequest = useMemo((): TechniqueSaveabilityRequest | null => {
    if (!creating || !selected) return null
    const result = buildParametersFromForm(parameters, values)
    if (!result.ok) return null
    return {
      type: selected.attack_type,
      params: result.parameters ?? {},
      ...techniqueReferences(selected, requestConverters, responseConverters, adversarialTarget),
    }
  }, [creating, selected, parameters, values, requestConverters, responseConverters, adversarialTarget])
  const saveDecision = useSaveOrTemporary({
    request: saveabilityRequest,
    check: techniquesApi.checkSaveability,
    formKey: () => JSON.stringify([selectedType, values, requestConverters, responseConverters, adversarialTarget]),
    scope: selectedType,
  })
  const temporaryReason = editing ? null : saveDecision.temporaryReason
  const warningReason = editing ? null : saveDecision.warningReason
  // Null while the values are checked, so neither the label nor the saved-name rule is decided before the answer.
  const persist = editing ? false : saveDecision.persist
  // A taken name or tag only applies to the name and tags it was refused for, so changing either lets the user retry.
  const conflict = selectorConflict?.name === name && selectorConflict.tags === tags ? selectorConflict : null
  const nameMessage = editing ? null
    : (conflict?.field === 'name' ? conflict.detail : null)
      ?? (persist === true && name ? validateRegistryName(name) : null)
  const tagsMessage = conflict?.field === 'tags' ? conflict.detail : null

  const editChanges = (): TechniqueChanges => {
    if (!original) throw new Error('A source technique is required for editing.')
    const originalValues = editorValues(original)
    const changedParameters = parameters.filter((parameter) =>
      JSON.stringify(values[parameter.name]) !== JSON.stringify(originalValues[parameter.name]))
    const result = buildParametersFromForm(changedParameters, values)
    if (!result.ok) throw new Error(result.error)
    const changes: TechniqueChanges = {}
    if (changedParameters.length) {
      changes.params = { ...result.parameters }
      for (const parameter of changedParameters) {
        if (!Object.prototype.hasOwnProperty.call(changes.params, parameter.name)) {
          changes.params[parameter.name] = nonNullableTypeName(parameter.type_name) === 'str' && !parameter.choices?.length
            && !parameter.reference_type ? '' : null
        }
      }
    }
    for (const [key, next] of [
      ['request_converters', requestConverters], ['response_converters', responseConverters],
    ] as const) {
      if (editable(key) && JSON.stringify(next) !== JSON.stringify(original.settings[key] ?? [])) changes[key] = next
    }
    if (editable('adversarial_chat') && adversarialTarget !== (original.settings.adversarial_chat ?? '')) {
      changes.adversarial_chat = adversarialTarget || null
    }
    for (const [key, next] of promptDrafts) {
      if (!editable(key) || next === promptValue(original, key)) continue
      // A reloaded null clear displays the built-in prompt; keep the clear until that text changes.
      changes[key] = initial?.settings[key] === null && original.settings[key] != null
        && next === promptValue(initial, key) ? null : next
    }
    if (original.settings.simulation) {
      const turns = Number(numTurns)
      if (!Number.isInteger(turns) || turns < 1) throw new Error('Turn count must be a positive integer.')
      const simulationChanges: SimulationChanges = {}
      if (turns !== original.settings.simulation.num_turns) simulationChanges.num_turns = turns
      for (const key of [
        'adversarial_chat_system_prompt', 'simulated_target_system_prompt',
        'next_message_system_prompt', 'final_user_message',
      ] as const) {
        if (simulation[key] !== original.settings.simulation[key]) simulationChanges[key] = simulation[key]
      }
      if (Object.keys(simulationChanges).length) changes.simulation = simulationChanges
    }
    return changes
  }

  let changes: TechniqueChanges | undefined
  let editError: string | undefined
  if (original) {
    try {
      changes = editChanges()
    } catch (err) {
      editError = toApiError(err).detail
    }
  }
  const changesJson = changes === undefined ? undefined : JSON.stringify(changes)

  useEffect(() => {
    if (!autoApply || !original || revision === 0) return
    if (editError || changesJson === undefined) {
      onInvalid?.()
      return
    }
    let ignore = false
    const timer = window.setTimeout(() => {
      void techniquesApi.validateEdit({
        source_name: original.source_name, source_identity: original.source_identity,
        changes: JSON.parse(changesJson) as TechniqueChanges, dependencies: {},
      }).then((response) => {
        if (!ignore) onApplied?.(response)
      }).catch((err: unknown) => {
        if (ignore) return
        setError(toApiError(err).detail)
        setApiPromptErrors(serverPromptErrors(err))
        onInvalid?.()
      }).finally(() => {
        if (!ignore) setValidating(false)
      })
    }, VALIDATION_DELAY_MS)
    return () => { ignore = true; window.clearTimeout(timer) }
  }, [autoApply, original, revision, changesJson, editError, onApplied, onInvalid])

  const fail = (message: string, field?: EditableAdversarialPromptField): void => {
    setError(message)
    setFocusRequest({ field })
  }

  const saveChanges = async (onSaved: () => void): Promise<void> => {
    if (savedForm.error !== null) { fail(savedForm.error); return }
    if (savedEdit.outdated || !savedForm.recipe || !savedForm.changed) return
    setSubmitting(true)
    setError(null)
    const refusal = await savedEdit.save(savedForm.recipe)
    // The dialog can be gone by now, and another one open.
    if (!active.current) return
    setSubmitting(false)
    if (refusal) fail(refusal.message)
    else onSaved()
  }

  const lookAgain = async (): Promise<void> => {
    if (savedForm.error !== null) { fail(savedForm.error); return }
    if (!savedForm.recipe) return
    // Look again goes away once the file is read, so the keyboard moves to Cancel first.
    cancelRef.current?.focus()
    setSubmitting(true)
    let failure: string | null
    try {
      // The newer file can use something registered since.
      const [targets, latest] = await Promise.all([listRegisteredTargets(), convertersApi.listConverters()])
      setTargetOptions(toReferenceOptions(targets))
      setConverters(latest.items)
      failure = (await savedEdit.lookAgain(savedForm.recipe))?.message ?? null
    } catch (err) {
      failure = toApiError(err).detail
    }
    setSubmitting(false)
    if (failure === null) setError(null)
    else fail(failure)
  }

  const submit = async (): Promise<void> => {
    if (!selected) { fail('Select an attack type.'); return }
    const settings = buildSettings(selected)
    const invalid = unsendableReason(settings)
    if (!original && invalid !== null) { fail(invalid); return }
    if (persist === null) return
    setSubmitting(true)
    setError(null)
    setApiPromptErrors({})
    try {
      if (original) {
        if (editError || changes === undefined) throw new Error(editError ?? 'Technique settings are invalid.')
        const response = await techniquesApi.validateEdit({
          source_name: original.source_name, source_identity: original.source_identity, changes, dependencies: {},
        })
        if (active.current) onApplied?.(response)
      } else {
        await techniquesApi.createTechnique({ name, ...settings, persist })
        if (active.current && job.kind === 'create') job.onCreated()
      }
    } catch (err) {
      if (active.current) {
        const apiError = toApiError(err)
        if (!original && persist && isNotSaveableError(apiError)) {
          saveDecision.recordRefusal(notSaveableReason(apiError) ?? apiError.detail)
        } else if (!original && apiError.status === 409 && apiError.type === undefined
          && apiError.fieldErrors.some((fieldError) => fieldError.field === 'body.name' || fieldError.field === 'body.tags')) {
          // A taken name or tag is a 409 without a problem type that says which field is taken.
          const field = apiError.fieldErrors.some((fieldError) => fieldError.field === 'body.tags') ? 'tags' : 'name'
          setSelectorConflict({ name, tags, field, detail: apiError.detail })
        } else {
          const rejected = serverPromptErrors(err)
          setApiPromptErrors(rejected)
          fail(apiError.detail, (Object.keys(rejected) as EditableAdversarialPromptField[])
            .find((key) => rejected[key] === apiError.detail))
        }
      }
    } finally {
      if (active.current) setSubmitting(false)
    }
  }

  const inputsDisabled = disabled || submitting
  const shownError = autoApply && revision > 0 ? editError ?? error : error
  const fieldErrors = apiPromptErrors
  // Prompt text errors are shown on their own field.
  const displayedError = shownError && !Object.values(fieldErrors).includes(shownError) ? shownError : null
  const content = (
            // eslint-disable-next-line jsx-a11y/no-static-element-interactions -- only keeps Enter in a field from submitting the form
            <div className={styles.form} onKeyDown={(event) => {
              if (autoApply && event.key === 'Enter' && event.target instanceof HTMLInputElement
                && event.currentTarget.contains(event.target)) event.preventDefault()
            }}>
              {loading && <Spinner label="Loading technique types..." />}
              {displayedError && <MessageBar intent="error" role="alert" ref={fluentRef(errorRef)} tabIndex={-1}><MessageBarBody>{displayedError}</MessageBarBody></MessageBar>}
              {changingSaved && <SavedEntryEditNotice edit={savedEdit} singular="technique"
                settingLabel={(setting) => SETTING_LABELS[setting] ?? setting} reach={SAVED_TECHNIQUE_REACH} />}
              {!loading && types.length === 0 && <Button onClick={() => setRetry(retry + 1)}>Retry metadata</Button>}
              {!loading && types.length > 0 && (!changingSaved || selected) && (
                <>
                  {creating && <HelpField label="Registry name" required
                    help="A unique name used to find and reuse this technique. Adding a technique does not run an attack."
                    validationMessage={nameMessage ?? undefined}>
                    <Input value={name} disabled={submitting} onChange={(_, data) => setName(data.value)} />
                  </HelpField>}
                  {editing
                    ? description && <Text>{description}</Text>
                    : <HelpField label="Description" help="A short note about the technique's purpose or setup, to help you choose it later.">
                      <Textarea value={description} disabled={inputsDisabled} onChange={(_, data) => setDescription(data.value)} />
                    </HelpField>}
                  {original?.settings.simulation && (
                    <div className={styles.section}>
                      <ContextualHelpLabel term="Simulated conversation">
                        Generated messages added before the final prompt. These are sample exchanges, not replies from the objective target.
                      </ContextualHelpLabel>
                      <HelpField label="Turn count" required
                        help="Number of turns generated for the sample conversation before the final prompt. These are preparation turns, not live turns with the objective target.">
                        <Input type="number" min={1} step={1} value={numTurns}
                          disabled={inputsDisabled} onChange={(_, data) => update(setNumTurns, data.value)} />
                      </HelpField>
                      {([
                        ['adversarial_chat_system_prompt', 'Simulated user system prompt',
                          'Instructions for the model that writes the user side of the sample conversation. {{ objective }} inserts the test objective.'],
                        ['simulated_target_system_prompt', 'Simulated assistant system prompt',
                          'Instructions for the model that writes the assistant side of the sample conversation. These generated replies do not come from the objective target.'],
                        ['next_message_system_prompt', 'Next-message system prompt',
                          'Instructions for writing the final user message after the sample conversation. {{ conversation_context }} inserts the generated history.'],
                        ['final_user_message', 'Fixed final user message',
                          'A specific final user message sent after the sample conversation, instead of a model-generated final message.'],
                      ] as const).filter(([key]) => original.settings.simulation?.[key] != null).map(([key, label, help]) => (
                        <HelpField key={key} label={label} help={help}>
                          <Textarea className={styles.prompt} resize="vertical" value={simulation[key] ?? ''}
                            disabled={inputsDisabled} onChange={(_, data) => update(setSimulation, { ...simulation, [key]: data.value })} />
                        </HelpField>
                      ))}
                    </div>
                  )}
                  {!editing && <><HelpField label="Tags" hint="Comma-separated tags."
                    help="Labels used to find and group techniques, such as single_turn or simulation. Tags do not change the attack algorithm."
                    validationMessage={tagsMessage ?? undefined}>
                    <Input value={tags} disabled={inputsDisabled} onChange={(_, data) => setTags(data.value)} />
                  </HelpField>
                  <HelpField label="Attack type" required help="The algorithm this technique configures. It manages how prompts are sent and how the attack conversation proceeds.">
                    <Select className={styles.select} value={selectedType} disabled={submitting || changingSaved} onChange={(_, data) => {
                      setSelectedType(data.value)
                      setValues(getInitialFormValues(
                        guiParameters(getAttackParameters(types.find((entry) => entry.attack_type === data.value))),
                        null, { prefillDefaults: false },
                      ))
                    }}>
                      <option value="">Select an attack</option>
                      {types.map((entry) => <option key={entry.attack_type} value={entry.attack_type}>{entry.attack_type}</option>)}
                    </Select>
                  </HelpField></>}
                  {parameters.map((parameter) => parameter.reference_type ? (
                    <ReferenceField key={parameter.name} label={parameter.name} help={parameter.description ?? undefined}
                      options={parameter.reference_type === 'target' ? targetOptions : converterOptions}
                      value={referenceValue(values[parameter.name])} multiple={parameter.is_list} disabled={inputsDisabled}
                      onChange={(next) => update(setValues, { ...values, [parameter.name]: next })} />
                  ) : <ParameterField key={parameter.name} parameter={parameter} value={values[parameter.name] ?? ''}
                      disabled={inputsDisabled} allowEmptyList
                      onChange={(key, value) => update(setValues, { ...values, [key]: value })} />
                  )}
                  {selected?.supports_converters && (
                    <>
                      {editable('request_converters') && <ConverterChainField label="Request converters" converters={converters}
                        help={HELP_DEFINITIONS.requestConverters}
                        value={requestConverters} disabled={inputsDisabled} allowTemporary={editing}
                        onChange={(next) => update(setRequestConverters, next)} onConvertersChanged={setConverters} />}
                      {editable('response_converters') && <ConverterChainField label="Response converters" converters={converters}
                        help={HELP_DEFINITIONS.responseConverters}
                        value={responseConverters} disabled={inputsDisabled} allowTemporary={editing}
                        onChange={(next) => update(setResponseConverters, next)} onConvertersChanged={setConverters} />}
                    </>
                  )}
                  {(selected?.supports_adversarial || original?.editable_fields.includes('adversarial_chat')) && (
                    <>{!editing && <ReferenceField label="Adversarial target" options={targetOptions} value={adversarialTarget} disabled={inputsDisabled}
                        help={HELP_DEFINITIONS.adversarialTarget}
                        onChange={(next) => { if (typeof next === 'string') update(setAdversarialTarget, next) }} />}
                      {selected?.supports_adversarial && <>
                      {([
                        ['adversarial_system_prompt', systemPrompt, setSystemPrompt,
                          'Instructions that guide the adversarial model.'],
                        ['adversarial_seed_prompt', seedPrompt, setSeedPrompt,
                          'The starting message for the adversarial model, used to prepare its first attack prompt.'],
                        ['adversarial_prompt_template', turnPrompt, setTurnPrompt,
                          'Instructions used to request the next attack prompt on each turn. The attack supplies the current conversation context.'],
                      ] as const).map(([field, value, setter, help]) => {
                        if (!editable(field) || !selected.adversarial_prompt_fields.includes(field)) return null
                        const label = PROMPT_LABELS[field]
                        const template = original?.prompt_templates?.[field]
                        const customized = value !== promptValue(original, field)
                        // In the hint, the variables are in the textarea's description and below its error.
                        const variables = template && template.parameters.length > 0 ? <>
                          Template variables: {template.parameters.map((parameter, index) => <Fragment key={parameter}>
                            {index > 0 && ', '}<span className={styles.templateVariable}>{`{{ ${parameter} }}`}</span>
                          </Fragment>)}
                        </> : undefined
                        return <HelpField key={field} label={label} help={help} hint={variables}
                          validationState={fieldErrors[field] ? 'error' : undefined} validationMessage={fieldErrors[field]}>
                          {template && <div className={styles.promptControls}>
                            {customized && <Text size={200} className={styles.edited}>Edited</Text>}
                            <Button className={styles.action} size="small" appearance="subtle" disabled={inputsDisabled || !customized}
                              aria-label={`Reset to default: ${label}`}
                              onClick={() => {
                                update(setter, promptValue(original, field))
                                // The button disables itself, so keep focus on the prompt it reset.
                                promptInputs.current[field]?.focus()
                              }}>Reset to default</Button>
                          </div>}
                          <Textarea className={styles.prompt} resize="vertical" value={value}
                            textarea={{ className: template ? styles.adversarialPrompt : undefined }}
                            ref={(element) => { promptInputs.current[field] = element }}
                            disabled={inputsDisabled} onChange={(_, data) => update(setter, data.value)} />
                        </HelpField>
                      })}
                      </>}
                    </>
                  )}
                </>
              )}
              {autoApply && validating && !editError && <Spinner size="tiny" label="Validating technique settings..." />}
              {autoApply && !validating && revision > 0 && !shownError && <Text role="status">Technique settings applied to this run.</Text>}
            </div>
  )

  if (autoApply) return content
  return (
    <Dialog open onOpenChange={(_, data) => { if (!data.open && !(changingSaved && submitting)) onClose?.() }}>
      <DialogSurface className={styles.surface}>
        <DialogBody className={styles.body}>
          <DialogTitle>
            {job.kind === 'saved' ? `Edit technique '${job.name}'` : editing ? 'Edit technique' : 'New technique'}
          </DialogTitle>
          <DialogContent className={styles.content}>
            {content}
          </DialogContent>
          {/* Outside the scrolling form, so it shows next to the button it explains without moving the fields. */}
          {/* While edited values are checked again, the last answer stays here as a pending check. */}
          {warningReason && (
            <MessageBar intent="warning" className={styles.temporaryWarning} role="status">
              <MessageBarBody>
                <MessageBarTitle>
                  {temporaryReason ? "This technique can't be saved" : 'Checking whether this technique can be saved...'}
                </MessageBarTitle>
                {warningReason} {TEMPORARY_TECHNIQUE_NOTE}
              </MessageBarBody>
            </MessageBar>
          )}
          <DialogActions className={warningReason ? styles.actionsBelowWarning : changingSaved ? styles.wideActions : undefined}>
            {savedEdit.outdated && (
              <Button className={styles.action} disabledFocusable={submitting} onClick={() => { void lookAgain() }}>Look again</Button>
            )}
            <Button ref={fluentRef(cancelRef)} className={styles.action} disabledFocusable={changingSaved && submitting}
              onClick={onClose}>Cancel</Button>
            <Button className={styles.action} appearance="primary"
              disabled={loading || submitting || !name.trim() || !selected || nameMessage !== null || tagsMessage !== null
                || persist === null
                || (changingSaved && (savedEdit.outdated || !savedForm.changed))}
              disabledFocusable={persist === null || (changingSaved && submitting)}
              onClick={() => { void (job.kind === 'saved' ? saveChanges(job.onSaved) : submit()) }}>
              {submitting
                ? editing ? 'Applying...' : persist ? 'Saving...' : 'Adding...'
                : changingSaved ? 'Save changes'
                  : editing ? 'Apply to run' : persist === null ? 'Checking...' : persist ? 'Save technique' : 'Create as Temporary'}
            </Button>
          </DialogActions>
        </DialogBody>
      </DialogSurface>
    </Dialog>
  )
}
