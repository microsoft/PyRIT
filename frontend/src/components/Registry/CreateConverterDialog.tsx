import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import {
  Button,
  Combobox,
  Dialog,
  DialogActions,
  DialogBody,
  DialogContent,
  DialogSurface,
  DialogTitle,
  Input,
  MessageBar,
  MessageBarBody,
  MessageBarTitle,
  Option,
  OptionGroup,
  Select,
  Spinner,
  Switch,
  Text,
  type FieldControlProps,
} from '@fluentui/react-components'

import HelpField from '@/components/HelpField'
import { convertersApi } from '@/services/api'
import { isNotSaveableError, notSaveableReason, toApiError } from '@/services/errors'
import { listRegisteredTargets } from '@/services/targetRegistry'
import { useSaveOrTemporary } from '@/hooks/useSaveOrTemporary'
import { useSavedEntryEdit } from '@/hooks/useSavedEntryEdit'
import { useSavedEntryForm } from '@/hooks/useSavedEntryForm'
import { useTargetPreferences } from '@/hooks/useTargetPreferences'
import { resolveDefaultAdversarialTarget } from '@/utils/targetIdentity'
import { mapMediaUrl } from '@/utils/media'
import { formatFileSize } from '@/utils/formatFileSize'
import { suggestRegistryName, validateRegistryName } from '@/utils/registryName'
import { ORIGIN_LABELS } from '@/utils/registryOrigin'
import type {
  ComponentRecipe, ConverterInstance, ConverterSaveabilityRequest, ConverterTypeEntry, Parameter, TargetInstance,
  SourceInstanceSpec, ConverterIdentifier,
} from '@/types'
import ParameterField from '@/components/Parameters/ParameterField'
import FileDropZone from '@/components/Media/FileDropZone'
import MediaPreview from '@/components/Media/MediaPreview'
import {
  buildEachParameter,
  buildParametersFromForm,
  getInitialFormValues,
  getParameterControlKind,
  isStructuredParameterFormValue,
  nonNullableTypeName,
  sameFormValue,
  type ParameterControlKind,
  type ParameterFormValue,
  UnsendableValue,
} from '@/components/Parameters/parameterForm'

import { useCreateConverterDialogStyles } from './Registry.styles'
import SavedEntryEditNotice from './SavedEntryEditNotice'
import { fluentRef } from '@/utils/fluentRef'

const EDITABLE_PARAMETER_TYPES = new Set([
  'str', 'int', 'float', 'bool', 'Path', 'list[str]', 'list[int]', 'list[float]', 'list[bool]',
])

const TEMPORARY_CONVERTER_NOTE = 'A Temporary converter is gone after the backend restarts or is reinitialized.'

/** A label for a converter class that splits a digit run from the next word, so "Base64Converter" reads "base64 converter". */
function getConverterNameLabel(converterType: string): string {
  return converterType.replace(/([0-9])([A-Z])/g, '$1_$2')
}

/** Whether callers send the parameter as an uploaded file, as the backend's upload parameters are typed. */
function isUploadParameter(parameter: Parameter): boolean {
  const typeName = nonNullableTypeName(parameter.type_name)
  return typeName === 'Path' || typeName === 'Path | str'
}

function formatDataType(dataType: string): string {
  const value = dataType.replace('_path', '').replace(/_/g, ' ')
  return value.charAt(0).toUpperCase() + value.slice(1)
}

function getModalityLabel(converterType: ConverterTypeEntry): string {
  const inputs = converterType.supported_input_types.length > 0
    ? converterType.supported_input_types.map(formatDataType).join(', ')
    : 'Any'
  const outputs = converterType.supported_output_types.length > 0
    ? converterType.supported_output_types.map(formatDataType).join(', ')
    : 'Any'
  return `${inputs} to ${outputs}`
}

// Where a message came from decides whether it takes the keyboard: a failed
// submission answers something the user just did, while a metadata-loading
// failure arrives unprompted and must not pull focus out of the form.
interface DialogError {
  message: string
  fromSubmit: boolean
  fileReadParameter?: string
}

interface CreateConverterDialogProps {
  open: boolean
  onClose: () => void
  onCreated: (converterId: string, isCurrentOpening: boolean) => void
  editing?: { converter: ConverterInstance; spec?: SourceInstanceSpec | undefined }
  onTemporary?: (spec: SourceInstanceSpec, identifier: ConverterIdentifier) => void
  allowUploads?: boolean
  /** The saved converter to change, instead of creating one or changing one run's settings. */
  savedName?: string
  /** Called once the saved converter is changed. */
  onSaved?: () => void
}

/** What a saved copy's edit starts from: the form's values, and its source's settings with the form values for them. */
interface CopyValues {
  readonly filled: Record<string, ParameterFormValue>
  readonly source: Record<string, ParameterFormValue>
  readonly sourceSettings: Record<string, unknown>
}

/** A name the backend said is taken. */
interface NameConflict {
  readonly name: string
  readonly detail: string
}

interface ParameterInputProps {
  parameter: Parameter
  referenceOptions: Array<{ name: string; type: string; isDefault?: boolean; isTemporary?: boolean }>
  value: string
  showError: boolean
  onChange: (value: string) => void
  onBrowse: () => void
  onFiles: (files: File[], onReadSuccess?: () => void) => void
  allowUploads: boolean
  /** Whether this changes a saved converter, which keeps the settings that can't be changed here. */
  changingSaved: boolean
  disabled?: boolean
  selectedFile?: SelectedFile | undefined
}

interface SelectedFile {
  readonly value: string
  readonly name: string
  readonly size: number
}

function isEditableParameter(parameter: Parameter): boolean {
  if (parameter.reference_type) {
    return parameter.reference_type === 'target' || parameter.reference_type === 'converter'
  }
  if (parameter.choices?.length) return true
  const typeName = nonNullableTypeName(parameter.type_name)
  if (parameter.is_list) {
    const element = /^list\[(.+)\]$/.exec(typeName)?.[1]
    return element !== undefined && EDITABLE_PARAMETER_TYPES.has(`list[${nonNullableTypeName(element)}]`)
  }

  const members: string[] = []
  let member = ''
  let depth = 0
  for (const character of typeName) {
    if (character === '|' && depth === 0) {
      members.push(member.trim())
      member = ''
      continue
    }
    if (character === '[') depth++
    else if (character === ']') depth--
    member += character
  }
  members.push(member.trim())

  // Mixed unions can use the text input only when they explicitly accept strings.
  return members.some((type) => EDITABLE_PARAMETER_TYPES.has(type) && (members.length === 1 || type === 'str'))
}

function canConfigureParameter(parameter: Parameter): boolean {
  if (parameter.variants) {
    const variants = Object.values(parameter.variants)
    return variants.length > 0
      && variants.every((parameters) =>
        parameters.every((nested) => !nested.required || canConfigureParameter(nested)))
  }
  return isEditableParameter(parameter)
}

function canConfigureConverterType(converterType: ConverterTypeEntry): boolean {
  return converterType.parameters.every(
    (parameter) => !parameter.required || canConfigureParameter(parameter),
  )
}

// Text, JSON, and multiselect values go to the API exactly as entered: whitespace can be the
// value (a replacement, for one), and this dialog shows those parameters as text or a single
// select. The other controls are converted to the JSON type their parameter describes.
const TYPED_CONTROL_KINDS = new Set<ParameterControlKind>(['structured', 'boolean', 'select', 'list', 'number'])

function sendsTypedValue(parameter: Parameter): boolean {
  return TYPED_CONTROL_KINDS.has(getParameterControlKind(parameter))
}

/** The registered name of a target or converter an identifier embeds; undefined when the value isn't one. */
function embeddedReferenceName(
  parameter: Parameter, reference: unknown, targets: TargetInstance[], converters: ConverterInstance[],
): string | undefined {
  if (!reference || typeof reference !== 'object' || !('hash' in reference)) return undefined
  if (parameter.reference_type === 'target') {
    return targets.find((target) => target.identifier.hash === reference.hash)?.target_registry_name ?? ''
  }
  if (parameter.reference_type === 'converter') {
    return converters.find((converter) => converter.identifier.hash === reference.hash)?.converter_id ?? ''
  }
  return undefined
}

/** A registered converter's own settings, as its identifier and its editable parameters give them. */
function registeredSettings(converter: ConverterInstance): Record<string, unknown> {
  return {
    ...converter.identifier,
    ...Object.fromEntries((converter.parameters ?? []).map((parameter) => [parameter.name, parameter.default])),
  }
}

function parameterDefaultValue(parameter: Parameter): string {
  if (Array.isArray(parameter.default)) {
    return parameter.default.join(', ')
  }
  return parameter.default ?? ''
}

function formValueIsSet(value: ParameterFormValue | undefined): boolean {
  if (isStructuredParameterFormValue(value)) {
    return Boolean(value.type)
  }
  return typeof value === 'string' ? Boolean(value.trim()) : Boolean(value?.length)
}

function acceptsEmptySearchReplaceValue(converterType: string | undefined, parameterName: string): boolean {
  return converterType === 'SearchReplaceConverter'
    && (parameterName === 'pattern' || parameterName === 'replace')
}

type FormParams = { ok: true, params: Record<string, unknown> } | { ok: false, error: string }

/** The parameters create sends for these form values, or why they can't be sent. */
function buildFormParams(
  converterType: string,
  parameters: Parameter[],
  values: Record<string, ParameterFormValue>,
  editing: boolean,
): FormParams {
  const params: Record<string, unknown> = Object.fromEntries(
    parameters
      .filter((parameter) => !sendsTypedValue(parameter))
      .flatMap((parameter) => {
        const value = values[parameter.name]
        // A file removed from a new converter means no file. Settings still send the empty value, since leaving it
        // out would keep the source converter's file.
        if (typeof value === 'string') {
          return value === '' && !editing && isUploadParameter(parameter) ? [] : [[parameter.name, value]]
        }
        return acceptsEmptySearchReplaceValue(converterType, parameter.name)
          ? [[parameter.name, '']]
          : []
      }),
  )
  const typed = buildParametersFromForm(parameters.filter(sendsTypedValue), values)
  if (!typed.ok) return { ok: false, error: typed.error }
  return { ok: true, params: { ...params, ...typed.parameters } }
}

function stringFormValue(value: ParameterFormValue | undefined): string {
  return typeof value === 'string' ? value : ''
}

function ParameterInput({
  parameter,
  referenceOptions,
  value,
  showError,
  onChange,
  onBrowse,
  onFiles,
  allowUploads,
  changingSaved,
  disabled = false,
  selectedFile,
}: ParameterInputProps) {
  const styles = useCreateConverterDialogStyles()
  const pathInputRef = useRef<HTMLInputElement>(null)
  const focusPathInput = useRef(false)
  const focusReplaceButton = useRef(false)
  const replaceButtonRef = useRef<HTMLButtonElement>(null)
  const [manualValue, setManualValue] = useState<string | null>(null)
  const label = `${parameter.name}${parameter.required ? ' *' : ''}`
  const help = parameter.description?.trim()
  const typeName = nonNullableTypeName(parameter.type_name)
  const uploadsDisabled = disabled || !allowUploads

  useLayoutEffect(() => {
    if (focusPathInput.current && pathInputRef.current) {
      focusPathInput.current = false
      pathInputRef.current.focus()
      return
    }
    if (focusReplaceButton.current) {
      focusReplaceButton.current = false
      replaceButtonRef.current?.focus()
    }
  }, [value, selectedFile])

  const handleFiles = (files: File[]): void => {
    onFiles(files, () => {
      focusReplaceButton.current = document.activeElement === pathInputRef.current
    })
  }

  if (parameter.reference_type) {
    return (
      <HelpField
        label={label}
        help={parameter.reference_type === 'target'
          ? `${parameter.name} is the target used by the converter to convert or rewrite the prompt. It uses the default adversarial target when available. You can select a different target.`
          : `Select a registered ${parameter.reference_type}.`}
        validationMessage={showError ? 'Required' : undefined}
      >
        <Select disabled={disabled} value={value} onChange={(_, data) => onChange(data.value)}>
          <option value="">Select a registered {parameter.reference_type}</option>
          {referenceOptions.map((option) => (
            <option key={option.name} value={option.name}>
              {option.name} ({option.type}){option.isDefault ? ' (default)' : ''}
              {option.isTemporary ? ` · ${ORIGIN_LABELS.temporary}` : ''}
            </option>
          ))}
        </Select>
      </HelpField>
    )
  }

  if (typeName === 'bool') {
    const checked = (value || parameterDefaultValue(parameter) || 'false').toLowerCase() === 'true'
    return (
      <HelpField label={label} help={help} validationMessage={showError ? 'Required' : undefined}>
        <Switch
          disabled={disabled}
          checked={checked}
          label={checked ? 'True' : 'False'}
          onChange={(_, data) => onChange(data.checked ? 'true' : 'false')}
        />
      </HelpField>
    )
  }

  if (parameter.choices?.length) {
    return (
      <HelpField label={label} help={help} validationMessage={showError ? 'Required' : undefined}>
        <Select disabled={disabled} value={value || parameterDefaultValue(parameter)} onChange={(_, data) => onChange(data.value)}>
          {parameter.required && !parameter.default && <option value="">Select a value</option>}
          {parameter.choices.map((choice) => (
            <option key={choice} value={choice}>{choice}</option>
          ))}
        </Select>
      </HelpField>
    )
  }

  if (!isEditableParameter(parameter)) {
    return (
      <HelpField label={label} help={help} hint={changingSaved
        ? "This setting can't be changed here, so it stays as saved."
        : 'This parameter cannot be configured here. Omit it to use the converter default.'}>
        <Input disabled value="" />
      </HelpField>
    )
  }

  // A saved converter's text that only mentions a file, such as a virtual file name, can still be typed.
  const isFile = isUploadParameter(parameter)
    || (!changingSaved && (/path|file/i.test(parameter.name) || /path|file/i.test(parameter.description ?? '')))
  const mappedImage = isFile && value.startsWith('data:')
    ? mapMediaUrl({ dataType: 'image_path', value }) : null
  const imagePreview = mappedImage?.status === 'preview' && mappedImage.kind === 'image' ? mappedImage.url : null
  const fileDetails = selectedFile?.value === value ? selectedFile : undefined
  const hasFileValue = isFile && value.startsWith('data:') && (Boolean(fileDetails) || manualValue !== value)
  const defaultValue = parameterDefaultValue(parameter)
  const pathPlaceholder = typeName === 'Path | str'
    ? 'Upload a file or enter a URL' : 'Upload a file or enter a server path'

  return (
    <HelpField
      label={label}
      help={help}
      hint={isFile && !allowUploads
        ? changingSaved
          ? "Saved converters can't keep uploaded files, so this can't be changed here."
          : 'To change this file, create a registered converter with the new upload.'
        : undefined}
      validationMessage={showError ? 'Required' : undefined}
    >
      {(controlProps: FieldControlProps) => isFile ? (
        <FileDropZone disabled={uploadsDisabled}
          label="Drop file" onFiles={handleFiles}>
          <div {...(hasFileValue ? controlProps : {})} role={hasFileValue ? 'group' : undefined} className={styles.fileRow}>
            {hasFileValue ? <div className={styles.filePreview}>
              {imagePreview && <MediaPreview key={imagePreview} type="image" src={imagePreview} alt={`Preview for ${parameter.name}`}
                className={styles.fileThumbnail} containerClassName={styles.fileThumbnailContainer} />}
              <div className={styles.fileDetails}>
                <Text size={200} className={styles.fileName} title={fileDetails?.name}>
                  {fileDetails?.name ?? (imagePreview ? 'Image value' : 'File value')}
                </Text>
                {fileDetails && <Text size={100}>{formatFileSize(fileDetails.size)}</Text>}
              </div>
            </div> : <Input
              input={{ ref: pathInputRef }}
              disabled={uploadsDisabled}
              className={styles.fileInput}
              value={value}
              placeholder={defaultValue && !defaultValue.startsWith('data:') ? defaultValue : pathPlaceholder}
              onChange={(_, data) => {
                setManualValue(data.value)
                onChange(data.value)
              }}
            />}
            <Button ref={fluentRef(replaceButtonRef)} type="button" className={styles.fileButton} disabled={uploadsDisabled} onClick={onBrowse}>
              {hasFileValue ? 'Replace' : 'Upload'}
            </Button>
            {hasFileValue && <Button type="button" className={styles.fileButton} disabled={uploadsDisabled}
              aria-label={`Remove ${imagePreview ? 'image' : 'file'} for ${parameter.name}`} onClick={() => {
                focusPathInput.current = true
                onChange('')
              }}>Remove</Button>}
          </div>
        </FileDropZone>
      ) : (
        <Input
          // Read-only, not disabled: a disabled input drops focus to <body>
          // when the form is submitted with Enter, and Escape stops closing the dialog.
          readOnly={disabled}
          type={parameter.sensitive ? 'password' : 'text'}
          value={value}
          placeholder={parameterDefaultValue(parameter) || undefined}
          onChange={(_, data) => onChange(data.value)}
        />
      )}
    </HelpField>
  )
}

export default function CreateConverterDialog({
  open,
  onClose,
  onCreated,
  editing,
  onTemporary,
  allowUploads = true,
  savedName,
  onSaved,
}: CreateConverterDialogProps) {
  const styles = useCreateConverterDialogStyles()
  const savedEdit = useSavedEntryEdit<ComponentRecipe>('converters', savedName ?? null)
  const changingSaved = savedName !== undefined
  const creating = !editing && !changingSaved
  const [copyValues, setCopyValues] = useState<CopyValues | null>(null)
  const [converterTypes, setConverterTypes] = useState<ConverterTypeEntry[]>([])
  const [searchText, setSearchText] = useState<string | null>(null)
  const [targets, setTargets] = useState<TargetInstance[]>([])
  const { adversarialTarget, preferences } = useTargetPreferences(targets)
  const [converters, setConverters] = useState<ConverterInstance[]>([])
  const [selectedType, setSelectedType] = useState('')
  const [registryName, setRegistryName] = useState('')
  const [nameEdited, setNameEdited] = useState(false)
  const [parameterValues, setParameterValues] = useState<Record<string, ParameterFormValue>>({})
  const [changedParameters, setChangedParameters] = useState<Set<string>>(new Set())
  const [loading, setLoading] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [showValidation, setShowValidation] = useState(false)
  const [error, setError] = useState<DialogError | null>(null)
  const [fileNotice, setFileNotice] = useState<string | null>(null)
  const [selectedFiles, setSelectedFiles] = useState<Record<string, SelectedFile>>({})
  // The name of each file still being read, by parameter. Sending the form before a read lands would leave its file out.
  const [readingFiles, setReadingFiles] = useState<Readonly<Record<string, string>>>({})
  // A read belongs to the opening it started in, and its result is ignored once that opening ends.
  const [readingOpening, setReadingOpening] = useState({ open, editing })
  if (readingOpening.open !== open || readingOpening.editing !== editing) {
    setReadingOpening({ open, editing })
    setReadingFiles({})
  }
  const [nameConflict, setNameConflict] = useState<NameConflict | null>(null)
  const errorRef = useRef<HTMLDivElement>(null)
  const nameInputRef = useRef<HTMLInputElement>(null)
  const cancelRef = useRef<HTMLButtonElement>(null)
  // The dialog instance is reused across openings, so a create response can
  // land after the opening that started it has gone.
  const openEpochRef = useRef(0)
  const fileReads = useRef(new Map<string, symbol>())
  // Read when the dialog loads, so a preference saved meanwhile, such as from another tab, doesn't reload the dialog
  // and drop the values and files the user is entering.
  const latestPreferences = useRef(preferences)
  useEffect(() => {
    latestPreferences.current = preferences
  })

  useEffect(() => {
    // Every change of `open` or `editing` ends the opening before it, so a
    // response from the previous one leaves this opening's own state alone.
    openEpochRef.current += 1
    fileReads.current.clear()
    if (!open) return
    let cancelled = false
    Promise.resolve()
      .then(() => {
        if (cancelled) return null
        setLoading(true)
        setError(null)
        setFileNotice(null)
        setSelectedFiles({})
        // A request from the previous opening keeps its own "Adding..." state, so
        // clear it here rather than letting that response clear it for this one.
        setSubmitting(false)
        return Promise.all([
          convertersApi.listConverterTypes(),
          listRegisteredTargets(),
          convertersApi.listConverters(),
        ])
      })
      .then((responses) => {
        if (!responses) return
        const [response, targetResponse, converterResponse] = responses
        if (!cancelled) {
          setConverterTypes(creating ? response.items.filter(canConfigureConverterType) : response.items)
          setTargets(targetResponse)
          setConverters(converterResponse.items)
          if (editing) {
            const entry = response.items.find((item) => item.converter_type === editing.converter.identifier.class_name)
            setSelectedType(editing.converter.identifier.class_name)
            const params = { ...registeredSettings(editing.converter), ...editing.spec?.params }
            const defaultTarget = resolveDefaultAdversarialTarget(latestPreferences.current, targetResponse)
            const defaultedParameters = new Set<string>()
            for (const parameter of entry?.parameters ?? []) {
              const reference = params[parameter.name]
              if (parameter.reference_type === 'target' && (reference == null || reference === '') && defaultTarget) {
                params[parameter.name] = defaultTarget.target_registry_name
                defaultedParameters.add(parameter.name)
              }
              const registeredName = embeddedReferenceName(parameter, reference, targetResponse, converterResponse.items)
              if (registeredName !== undefined) params[parameter.name] = registeredName
            }
            setParameterValues(getInitialFormValues(entry?.parameters ?? [], params, { prefillDefaults: false }))
            setChangedParameters(defaultedParameters)
          }
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setConverterTypes([])
          setTargets([])
          setConverters([])
          setError({ message: toApiError(err).detail, fromSubmit: false })
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => { cancelled = true; openEpochRef.current += 1 }
  }, [open, editing, creating])

  const fillFromSaved = ({ class_name: className, params, source }: ComponentRecipe): void => {
    const copied = converters.find((item) => item.converter_id === source)
    if (source !== undefined && !copied) {
      setConverterTypes([])
      setError({ message: `It's a copy of '${source}', which isn't registered now, so it can't be changed.`, fromSubmit: false })
      return
    }
    const parameters = converterTypes.find((item) => item.converter_type === className)?.parameters ?? []
    const formValues = (settings: Record<string, unknown>) =>
      getInitialFormValues(parameters, settings, { prefillDefaults: false })
    // A copy keeps its source's value for each setting it doesn't change, so that's what the form shows.
    const copiedSettings = copied ? registeredSettings(copied) : {}
    for (const parameter of parameters) {
      const registeredName = embeddedReferenceName(parameter, copiedSettings[parameter.name], targets, converters)
      if (registeredName !== undefined) copiedSettings[parameter.name] = registeredName
    }
    const filled = formValues({ ...copiedSettings, ...params })
    setSelectedType(className)
    setParameterValues(filled)
    setCopyValues(source === undefined ? null : {
      filled,
      source: formValues(copiedSettings),
      sourceSettings: Object.fromEntries(parameters.map(({ name }) => [name, copiedSettings[name]])),
    })
  }

  // Hand the keyboard to the failure once React has committed it. A frame
  // callback can run before the render that adds the message bar, and focusing
  // from there finds no node and silently does nothing, leaving the keyboard on
  // the primary action where the request left it.
  useEffect(() => {
    if (!error?.fromSubmit) return
    errorRef.current?.focus()
  }, [error])

  const selectedConverterType = useMemo(
    () => converterTypes.find((item) => item.converter_type === selectedType),
    [converterTypes, selectedType],
  )
  const copiedName = savedEdit.reading?.draft.source
  // A copy can't move to a different endpoint or credential, and a saved converter can't hold a key.
  const isCopy = Boolean(editing) || copiedName !== undefined
  const lockedParameterNames = useMemo(
    () => new Set((selectedConverterType?.parameters ?? [])
      .filter((parameter) => (isCopy && parameter.copy_locked) || (changingSaved && parameter.sensitive))
      .map((parameter) => parameter.name)),
    [selectedConverterType, isCopy, changingSaved],
  )
  const editableParameters = useMemo(
    () => (selectedConverterType?.parameters ?? []).filter((parameter) => !lockedParameterNames.has(parameter.name)),
    [selectedConverterType, lockedParameterNames],
  )
  const keepsSourceConnection = isCopy && lockedParameterNames.size > 0
  const groupedConverterTypes = useMemo(() => {
    const query = (searchText ?? '').trim().toLowerCase()

    const filteredConverters = converterTypes.filter(converter =>
      converter.converter_type.toLowerCase().includes(query) ||
      (converter.description ?? '').toLowerCase().includes(query)
    )
    const groups = new Map<string, ConverterTypeEntry[]>()
    for (const converterType of filteredConverters) {
      const label = getModalityLabel(converterType)
      groups.set(label, [...(groups.get(label) ?? []), converterType])
    }
    return [...groups.entries()]
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([label, items]) => ({
        label,
        items: [...items].sort((left, right) =>
          left.converter_type.localeCompare(right.converter_type)),
      }))
  }, [converterTypes, searchText])

  const referenceOptions = (
    parameter: Parameter,
  ): Array<{ name: string; type: string; isDefault?: boolean; isTemporary?: boolean }> => {
    if (parameter.reference_type === 'target') {
      return targets.map((target) => ({
        name: target.target_registry_name,
        type: target.identifier.class_name,
        isDefault: target.target_registry_name === adversarialTarget?.target_registry_name,
        isTemporary: target.origin === 'temporary',
      }))
    }
    if (parameter.reference_type === 'converter') {
      return converters.map((converter) => ({
        name: converter.converter_id,
        type: converter.identifier.class_name,
      }))
    }
    return []
  }

  const takenNames = useMemo(() => new Set(converters.map((converter) => converter.converter_id)), [converters])
  // Until edited, the name follows the type. Its `_converter` ending leaves names such as `base64` to the startup
  // initializers, whose converter would otherwise stop a saved one of that name restoring.
  const suggestedName = selectedType ? suggestRegistryName(getConverterNameLabel(selectedType), takenNames) : ''
  const nameValue = nameEdited ? registryName : suggestedName
  // The server stays authoritative; this only catches names already in the list the dialog has.
  const nameTaken = takenNames.has(nameValue)
  // A conflict applies only to the name it was reported for, so editing the name lets the user save again.
  const nameConflictDetail = nameConflict?.name === nameValue ? nameConflict.detail : null
  const nameMessage = nameConflictDetail
    ?? (nameTaken ? `A converter named '${nameValue}' already exists.` : null)
    // After Save, an empty name is flagged with the other required fields rather than only once a type is chosen.
    ?? (nameEdited || showValidation ? validateRegistryName(nameValue) : null)
  const nameBlocked = nameConflictDetail !== null || nameTaken || validateRegistryName(nameValue) !== null
  // The catalog says when no converter of the type can be saved; otherwise the backend checks these values.
  const typeTemporaryReason = creating ? selectedConverterType?.not_saveable_reason ?? null : null
  const saveabilityRequest = useMemo((): ConverterSaveabilityRequest | null => {
    if (!open || !creating || !selectedConverterType || typeTemporaryReason !== null) return null
    const formParams = buildFormParams(selectedConverterType.converter_type, editableParameters, parameterValues, false)
    return formParams.ok ? { type: selectedConverterType.converter_type, params: formParams.params } : null
  }, [open, creating, selectedConverterType, typeTemporaryReason, editableParameters, parameterValues])
  const saveDecision = useSaveOrTemporary({
    request: saveabilityRequest,
    check: convertersApi.checkSaveability,
    formKey: () => JSON.stringify([selectedType, parameterValues]),
    scope: selectedType,
    knownReason: typeTemporaryReason,
  })
  const temporaryReason = creating ? saveDecision.temporaryReason : null
  const warningReason = creating ? saveDecision.warningReason : null
  // Null while the values are checked, so the dialog doesn't decide how to create them before the answer.
  const persist = creating ? saveDecision.persist : false
  const readingFile = Object.keys(readingFiles).length > 0

  const isMissing = (parameter: Parameter): boolean => parameter.required
    && !parameter.default
    && !acceptsEmptySearchReplaceValue(selectedType, parameter.name)
    && !formValueIsSet(parameterValues[parameter.name])
  /** What create would send for each setting, without one that goes back to its default or follows its source again. */
  const buildSavedParams = (): Record<string, unknown> => Object.fromEntries(editableParameters.map((parameter) => {
    const { name } = parameter
    const value = parameterValues[name]
    if (isMissing(parameter)) return [name, new UnsendableValue(value, `${name} is required.`)]
    // A copy's own value can be its source's too, so only a change to it follows the source.
    if (copyValues && !sameFormValue(value, copyValues.filled[name]) && sameFormValue(value, copyValues.source[name])) {
      return [name, undefined]
    }
    if (sendsTypedValue(parameter)) return [name, buildEachParameter([parameter], parameterValues)[name]]
    // Text left out of a copy would follow its source, so there it's sent empty.
    const emptied = value === '' && !isCopy && !acceptsEmptySearchReplaceValue(selectedType, name)
    return [name, emptied ? undefined : value]
  }))
  const savedForm = useSavedEntryForm<ComponentRecipe>({
    reading: savedEdit.reading,
    ready: !loading && converterTypes.length > 0,
    fill: fillFromSaved,
    settings: { params: changingSaved ? buildSavedParams() : {} },
    inherited: copyValues?.sourceSettings,
  })

  /** The recipe to save, or null when something the user changed can't be sent, which the form then says. */
  const checkedRecipe = (): ComponentRecipe | null => {
    if (savedForm.error === null) return savedForm.recipe
    setShowValidation(true)
    setError({ message: savedForm.error, fromSubmit: true })
    return null
  }

  const saveChanges = async (): Promise<void> => {
    const recipe = checkedRecipe()
    if (!recipe) return
    setSubmitting(true)
    setError(null)
    const refusal = await savedEdit.save(recipe)
    setSubmitting(false)
    if (refusal) setError({ message: refusal.message, fromSubmit: true })
    else onSaved?.()
  }

  const lookAgain = async (): Promise<void> => {
    const recipe = checkedRecipe()
    if (!recipe) return
    // Look again goes away once the file is read, so the keyboard moves to Cancel first.
    cancelRef.current?.focus()
    setSubmitting(true)
    let failure: string | null
    try {
      // The newer file can use something registered since, and a copy shows its source's settings, which can change too.
      const [latestTargets, latestConverters] = await Promise.all([listRegisteredTargets(), convertersApi.listConverters()])
      setTargets(latestTargets)
      setConverters(latestConverters.items)
      failure = (await savedEdit.lookAgain(recipe))?.message ?? null
    } catch (err) {
      failure = toApiError(err).detail
    }
    setSubmitting(false)
    setError(failure === null ? null : { message: failure, fromSubmit: true })
  }

  const forgetFileRead = (parameterName: string): void => {
    fileReads.current.delete(parameterName)
    setReadingFiles((current) => (parameterName in current
      ? Object.fromEntries(Object.entries(current).filter(([key]) => key !== parameterName))
      : current))
  }

  const forgetFileReads = (): void => {
    fileReads.current.clear()
    setReadingFiles({})
  }

  const reset = () => {
    forgetFileReads()
    saveDecision.reset()
    setSelectedType('')
    setSearchText(null)
    setRegistryName('')
    setNameEdited(false)
    setParameterValues({})
    setChangedParameters(new Set())
    setShowValidation(false)
    setError(null)
    setFileNotice(null)
    setSelectedFiles({})
    setNameConflict(null)
  }

  const close = () => {
    reset()
    onClose()
  }

  const selectType = (converterType: string) => {
    forgetFileReads()
    setSelectedType(converterType)
    const typeEntry = converterTypes.find((item) => item.converter_type === converterType)
    const parameters = typeEntry?.parameters ?? []
    setParameterValues({
      ...getInitialFormValues(parameters.filter((parameter) => parameter.variants)),
      ...Object.fromEntries(
        parameters
          .filter((parameter) => !parameter.variants
            && isEditableParameter(parameter) && parameter.default != null)
          .map((parameter) => [parameter.name, parameterDefaultValue(parameter)]),
      ),
      ...(adversarialTarget ? Object.fromEntries(
        parameters
          .filter((parameter: Parameter) => !parameter.variants
            && parameter.reference_type === 'target')
          .map((parameter: Parameter) => [parameter.name, adversarialTarget.target_registry_name]),
      ) : {}),
    })
    setShowValidation(false)
    setError(null)
    setFileNotice(null)
    setSelectedFiles({})
  }

  const readFiles = (parameterName: string, files: File[], onReadSuccess?: () => void): void => {
    const file = files[0]
    if (!allowUploads || !file) return
    const extraCount = files.length - 1
    setFileNotice(extraCount > 0
      ? `${parameterName}: ignored ${extraCount} extra ${extraCount === 1 ? 'file' : 'files'}. This field uses only the first file.`
      : null)
    const epoch = openEpochRef.current
    const selection = Symbol(parameterName)
    fileReads.current.set(parameterName, selection)
    setReadingFiles((current) => ({ ...current, [parameterName]: file.name }))
    const isCurrentSelection = (): boolean =>
      openEpochRef.current === epoch && fileReads.current.get(parameterName) === selection
    const reader = new FileReader()
    reader.onload = () => {
      if (!isCurrentSelection()) return
      forgetFileRead(parameterName)
      const value = typeof reader.result === 'string' ? reader.result : ''
      onReadSuccess?.()
      setError((current) => current?.fileReadParameter === parameterName ? null : current)
      setChangedParameters((current) => new Set([...current, parameterName]))
      setParameterValues((current) => ({
        ...current,
        [parameterName]: value,
      }))
      setSelectedFiles((current) => ({
        ...current, [parameterName]: { value, name: file.name, size: file.size },
      }))
    }
    const reportReadFailure = (): void => {
      if (!isCurrentSelection()) return
      forgetFileRead(parameterName)
      setError({
        message: `Could not read "${file.name}". Select a file you can open and try again.`,
        fromSubmit: false,
        fileReadParameter: parameterName,
      })
    }
    reader.onerror = reportReadFailure
    reader.onabort = reportReadFailure
    reader.readAsDataURL(file)
  }

  const browse = (parameterName: string) => {
    const epoch = openEpochRef.current
    const input = document.createElement('input')
    input.type = 'file'
    input.onchange = () => {
      if (openEpochRef.current !== epoch) return
      if (input.files) readFiles(parameterName, Array.from(input.files))
    }
    input.click()
  }

  const handleCreateError = (err: unknown, persist: boolean) => {
    const apiError = toApiError(err)
    if (persist && isNotSaveableError(apiError)) {
      saveDecision.recordRefusal(notSaveableReason(apiError) ?? apiError.detail)
      return
    }
    // A taken name is a 409 without a problem type; a typed 409 is the build-identity mismatch the client handles.
    if (!editing && apiError.status === 409 && apiError.type === undefined) {
      setNameConflict({ name: nameValue, detail: apiError.detail })
      nameInputRef.current?.focus()
      return
    }
    setError({ message: apiError.detail, fromSubmit: true })
  }

  const submit = async () => {
    // Enter in a field submits the form even while the button is disabled.
    if (readingFile) return
    if (changingSaved) {
      if (!submitDisabled) await saveChanges()
      return
    }
    if (!selectedType || (!editing && editableParameters.some(isMissing))) {
      setShowValidation(true)
      return
    }
    if (!editing && nameBlocked) {
      // Keep the name shown, a suggestion included, so its message stays with it, and move there so it's read out.
      setRegistryName(nameValue)
      setNameEdited(true)
      nameInputRef.current?.focus()
      return
    }

    const parameters = editableParameters.filter(
      (parameter) => !editing || changedParameters.has(parameter.name),
    )
    const formParams = buildFormParams(selectedType, parameters, parameterValues, Boolean(editing))
    if (!formParams.ok) {
      // Not tagged as a submission failure: nothing was disabled, so the keyboard
      // is still on the primary action and has nothing to be restored from.
      setError({ message: formParams.error, fromSubmit: false })
      return
    }
    const { params } = formParams
    // Enter in a field submits the form while the values are checked too, and nothing is created until the answer.
    if (persist === null) return

    const epoch = openEpochRef.current
    setSubmitting(true)
    setError(null)
    try {
      if (editing) {
        if (!onTemporary) throw new Error('Temporary converter settings need an apply handler.')
        const spec: SourceInstanceSpec = {
          source_name: editing.spec?.source_name ?? editing.converter.converter_id,
          source_hash: editing.spec?.source_hash ?? editing.converter.identifier.hash,
          params: {
            // Settings applied before copies kept their source's connection would now be refused.
            ...Object.fromEntries(Object.entries(editing.spec?.params ?? {})
              .filter(([name]: [string, unknown]) => !changedParameters.has(name) && !lockedParameterNames.has(name))),
            ...params,
          },
        }
        const response = await convertersApi.buildConverter(selectedType, spec)
        if (openEpochRef.current === epoch) onTemporary(spec, response.identifier)
        return
      }
      const response = await convertersApi.createConverter({ name: nameValue, type: selectedType, params, persist })
      // Only the opening this request was submitted from is cleared: a response
      // that outlived its opening must not wipe the form the user is filling in
      // now. onCreated stays ungated so a late success still refreshes the list.
      if (openEpochRef.current === epoch) {
        reset()
      }
      onCreated(response.converter_id, openEpochRef.current === epoch)
    } catch (err) {
      // A failure from an opening the user has already left stays out of the
      // one in front of them, and out of its focus.
      if (openEpochRef.current === epoch) {
        handleCreateError(err, persist)
      }
    } finally {
      if (openEpochRef.current === epoch) {
        setSubmitting(false)
      }
    }
  }

  // Disabled, but still focusable: a browser runs the unfocusing steps when the
  // primary action is disabled for the request, which drops focus to <body> and
  // out of the open dialog, and Escape then stops dismissing it because Tabster
  // handles that key on the dialog surface. aria-disabled still blocks a second
  // submit, because Fluent drops the click and key handlers instead.
  const submitDisabled = loading || submitting || readingFile || converterTypes.length === 0 || persist === null
    || (changingSaved && (!savedForm.changed || savedEdit.outdated))

  return (
    <Dialog open={open} onOpenChange={(_, data) => { if (!data.open && !(changingSaved && submitting)) close() }}>
      <DialogSurface className={styles.surface}>
        <DialogBody className={styles.body}>
          <DialogTitle>
            {changingSaved ? `Edit converter '${savedName}'` : editing ? 'Converter Settings' : 'Add Converter'}
          </DialogTitle>
          <DialogContent className={styles.content}>
            <form
              className={styles.form}
              onSubmit={(event) => {
                event.preventDefault()
                void submit()
              }}
            >
              {error && (
                <MessageBar intent="error">
                  <MessageBarBody ref={fluentRef(errorRef)} tabIndex={-1} role="alert">{error.message}</MessageBarBody>
                </MessageBar>
              )}
              {fileNotice && <MessageBar intent="info">
                <MessageBarBody role="status">{fileNotice}</MessageBarBody>
              </MessageBar>}
              {changingSaved && <SavedEntryEditNotice edit={savedEdit} singular="converter" />}
              {loading && (!changingSaved || savedEdit.reading) && <Spinner label="Loading converter types..." />}
              {!loading && converterTypes.length === 0 && !error && (!changingSaved || savedEdit.reading) && (
                <Text>No converter types are available.</Text>
              )}
              {!loading && converterTypes.length > 0 && (!changingSaved || selectedType) && (
                <>
                  <HelpField
                    label="Converter type"
                    help="The transformation to apply. Types are grouped by the content they accept and produce, such as text to text or text to image."
                    required
                    validationMessage={showValidation && !selectedType ? 'Select a converter type' : undefined}
                  >
                    <Combobox
                      disabled={!creating || submitting}
                      aria-label="Converter type"
                      className={styles.typeDropdown}
                      listbox={{ className: styles.typeListbox }}
                      placeholder="Select a converter type"
                      positioning={{
                        align: 'start',
                        autoSize: 'height',
                        fallbackPositions: ['above-start'],
                        matchTargetSize: 'width',
                        overflowBoundary: 'window',
                        position: 'below',
                      }}
                      selectedOptions={selectedType ? [selectedType] : []}
                      value={searchText ?? selectedType}
                      onChange={(event) => setSearchText(event.target.value)}
                      onFocus={(event) => event.target.select()}
                      onBlur={(event) => {
                        if (event.relatedTarget !== null) {
                          setSearchText(null)
                        }
                      }}
                      onOptionSelect={(_, data) => {
                        if (data.optionValue) {
                          if (data.optionValue !== selectedType) {
                            selectType(data.optionValue)
                          }
                          setSearchText(null)
                        }
                      }}
                    >
                      {searchText?.trim() && groupedConverterTypes.length === 0 && (
                        <Option disabled value="no-results">
                          No converters found
                        </Option>
                      )}
                      {groupedConverterTypes.map((group) => (
                        <OptionGroup key={group.label} label={group.label}>
                          {group.items.map((item) => {
                            const description = item.description || 'No description is available.'
                            const accessibleDescription = [
                              item.converter_type,
                              description,
                              group.label,
                              item.is_llm_based ? 'LLM' : undefined,
                            ].filter((value): value is string => Boolean(value)).join('. ')

                            return (
                              <Option
                                aria-label={accessibleDescription}
                                key={item.converter_type}
                                text={item.converter_type}
                                value={item.converter_type}
                                data-testid={`converter-type-option-${item.converter_type}`}
                              >
                                <div className={styles.typeOption}>
                                  <div className={styles.typeOptionHeader}>
                                    <Text weight="semibold">{item.converter_type}</Text>
                                    {item.is_llm_based && <span className={styles.llmBadge}>LLM</span>}
                                  </div>
                                  <Text size={200} className={styles.typeDescription}>
                                    {description}
                                  </Text>
                                </div>
                              </Option>
                            )
                          })}
                        </OptionGroup>
                      ))}
                    </Combobox>
                  </HelpField>
                  {selectedConverterType && (
                    <div className={styles.selectedTypeSummary}>
                      <div className={styles.selectedTypeHeader}>
                        <Text weight="semibold">{selectedConverterType.converter_type}</Text>
                        {selectedConverterType.is_llm_based && (
                          <span className={styles.llmBadge}>LLM</span>
                        )}
                      </div>
                      <Text>{selectedConverterType.description || 'No description is available.'}</Text>
                      <Text size={200} className={styles.typeMetadata}>
                        {getModalityLabel(selectedConverterType)}
                      </Text>
                    </div>
                  )}
                  {creating && <HelpField
                    label="Registry name"
                    required
                    help="A unique name used to select this converter in chats and techniques: lowercase letters, digits, and underscores, starting with a letter."
                    validationMessage={nameMessage ?? undefined}
                  >
                    <Input
                      readOnly={submitting}
                      input={{ ref: nameInputRef }}
                      value={nameValue}
                      onChange={(_, data) => {
                        setRegistryName(data.value)
                        setNameEdited(true)
                      }}
                    />
                  </HelpField>}
                  {editing && (
                    <Text>
                      Only changed fields apply to this stage, not the registered converter.
                      {keepsSourceConnection && ' Connection settings stay with the source converter.'}
                    </Text>
                  )}
                  {copiedName !== undefined && (
                    <Text>
                      A saved copy of {copiedName}. The settings it doesn't change follow {copiedName}.
                      {keepsSourceConnection && ` Connection settings stay with ${copiedName}.`}
                    </Text>
                  )}
                  <div className={styles.parameterGrid}>
                    {editableParameters.map((parameter) => (
                      <div key={`${selectedType}:${parameter.name}`} className={styles.parameterRow}>
                        {parameter.variants || parameter.multiline ? (
                          <ParameterField
                            parameter={parameter}
                            value={parameterValues[parameter.name] ?? ''}
                            disabled={submitting}
                            showRequiredError={showValidation && parameter.required}
                            testIdPrefix="structured"
                            onChange={(name, value) => {
                              setChangedParameters((current) => new Set([...current, name]))
                              setParameterValues((current) => ({ ...current, [name]: value }))
                            }}
                          />
                        ) : <ParameterInput
                          parameter={parameter}
                          referenceOptions={referenceOptions(parameter)}
                          value={stringFormValue(parameterValues[parameter.name])}
                          showError={showValidation && isMissing(parameter)}
                          onChange={(value) => {
                            forgetFileRead(parameter.name)
                            setFileNotice(null)
                            setSelectedFiles((current) =>
                              Object.fromEntries(Object.entries(current).filter(([key]) => key !== parameter.name)),
                            )
                            setChangedParameters((current) => new Set([...current, parameter.name]))
                            setParameterValues((current) => ({ ...current, [parameter.name]: value }))
                          }}
                          onBrowse={() => browse(parameter.name)}
                          onFiles={(files: File[], onReadSuccess?: () => void) =>
                            readFiles(parameter.name, files, onReadSuccess)}
                          allowUploads={allowUploads && !changingSaved}
                          changingSaved={changingSaved}
                          disabled={submitting}
                          selectedFile={selectedFiles[parameter.name]}
                        />}
                        {readingFiles[parameter.name] !== undefined && (
                          <Spinner size="extra-tiny" labelPosition="after" className={styles.fileReading}
                            label={`Reading ${readingFiles[parameter.name]}...`} />
                        )}
                      </div>
                    ))}
                  </div>
                </>
              )}
              {/* Preserve Enter-key form submission now that the combobox adds a second text input. */}
              <button type="submit" hidden disabled={submitDisabled} />
            </form>
          </DialogContent>
          {/* Outside the scrolling form, so it shows next to the button it explains without moving the fields. */}
          {warningReason && (
            <MessageBar intent="warning" className={styles.temporaryWarning} role="status">
              <MessageBarBody>
                <MessageBarTitle>
                  {temporaryReason ? "This converter can't be saved" : 'Checking whether this converter can be saved...'}
                </MessageBarTitle>
                {warningReason} {TEMPORARY_CONVERTER_NOTE}
              </MessageBarBody>
            </MessageBar>
          )}
          <DialogActions className={warningReason ? styles.actionsBelowWarning : changingSaved ? styles.wideActions : undefined}>
            {savedEdit.outdated && (
              <Button disabledFocusable={submitting} onClick={() => { void lookAgain() }}>Look again</Button>
            )}
            <Button ref={fluentRef(cancelRef)} appearance="secondary" disabledFocusable={changingSaved && submitting}
              onClick={close}>Cancel</Button>
            <Button
              appearance="primary"
              disabled={submitDisabled}
              disabledFocusable={submitDisabled}
              onClick={() => void submit()}
            >
              {submitting
                ? creating ? 'Adding...' : 'Saving...'
                : readingFile ? 'Reading file...'
                  : changingSaved ? 'Save Changes' : editing ? 'Apply Settings' : persist === null ? 'Checking...' : persist ? 'Save Converter' : 'Create as Temporary'}
            </Button>
          </DialogActions>
        </DialogBody>
      </DialogSurface>
    </Dialog>
  )
}
