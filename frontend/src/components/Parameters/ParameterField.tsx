import {
  Checkbox,
  Input,
  Select,
  Textarea,
} from '@fluentui/react-components'
import { useState, type Ref } from 'react'

import HelpField from '@/components/HelpField'
import type { Parameter } from '@/types'

import { useParameterFieldStyles } from './ParameterField.styles'
import {
  getInitialFormValues,
  getParameterControlKind,
  hasLineBreak,
  isStructuredParameterFormValue,
  KEPT_SETTING_HINT,
  parseJsonObjectFormValue,
  type ParameterFormValue,
} from './parameterForm'
import { fluentRef } from '@/utils/fluentRef'

export interface ParameterFieldProps {
  parameter: Parameter
  value: ParameterFormValue
  disabled: boolean
  onChange: (name: string, value: ParameterFormValue) => void
  /** Optional presentation label when the parameter name should remain unchanged for submission. */
  label?: string
  /** Present the declared default as guidance while keeping the field unset. */
  showDefaultHint?: boolean
  /** Let a list field distinguish an explicit empty list from an omitted value. */
  allowEmptyList?: boolean
  /** Show required validation for a structured input whose variant is unset. */
  showRequiredError?: boolean
  /** Prefix for `data-testid` attributes. Defaults to `'param'` (e.g. `param-<name>`). */
  testIdPrefix?: string
  /** Extra guidance appended to the field's hint, e.g. explaining why it's disabled. */
  extraHint?: string | undefined
  /** Associate a server-side validation error with this field's control. */
  validationMessage?: string | undefined
  /** Ref for a multiline control when the parent needs to restore focus. */
  controlRef?: Ref<HTMLTextAreaElement> | undefined
}

/**
 * Renders the appropriate Fluent UI control for a declared {@link Parameter},
 * driven by {@link getParameterControlKind}. Shared by every dynamic
 * parameter form (initializers, scenario launch) so a parameter always looks
 * and behaves the same way regardless of where it's rendered.
 *
 * A boolean parameter renders as a tri-state select (unset / True / False)
 * rather than a switch, so "not set" (omit — use the server default) stays
 * distinguishable from an explicitly chosen `False`.
 */
export default function ParameterField({
  parameter,
  value,
  disabled,
  onChange,
  label: labelOverride,
  showDefaultHint = false,
  allowEmptyList = false,
  showRequiredError = false,
  testIdPrefix = 'param',
  extraHint,
  validationMessage: externalValidationMessage,
  controlRef,
}: ParameterFieldProps) {
  const styles = useParameterFieldStyles()
  // Text that has a line break gets a multi-line field, and keeps it when the user takes the last one out.
  const [hadLineBreak, setHadLineBreak] = useState(false)
  if (!hadLineBreak && hasLineBreak(value)) setHadLineBreak(true)
  const declaredKind = getParameterControlKind(parameter)
  const kind = declaredKind === 'text' && hadLineBreak && !parameter.sensitive ? 'multiline' : declaredKind
  const label = labelOverride ?? parameter.name
  const testId = `${testIdPrefix}-${parameter.name}`
  const defaultText = Array.isArray(parameter.default)
    ? parameter.default.join(', ')
    : parameter.default
  const hasDisplayDefault = defaultText != null && defaultText !== ''
  const defaultHint = showDefaultHint && hasDisplayDefault
    ? `Defaults to ${defaultText}.`
    : null
  const help = parameter.description?.trim()
  const descriptiveHint = [defaultHint, extraHint]
    .filter((part): part is string => Boolean(part))
    .join(' ')
  if (kind === 'structured') {
    const current = isStructuredParameterFormValue(value) ? value : { type: '', values: {} }
    return (
      <>
        <HelpField
          label={label}
          help={help}
          required={parameter.required}
          hint={descriptiveHint || undefined}
          validationMessage={showRequiredError && !current.type ? 'Required' : externalValidationMessage}
          validationState={showRequiredError && !current.type || externalValidationMessage ? 'error' : 'none'}
        >
          <Select
            className={styles.control}
            value={current.type}
            disabled={disabled}
            onChange={(_, data) => onChange(parameter.name, {
              type: data.value,
              values: getInitialFormValues(parameter.variants?.[data.value] ?? []),
            })}
            data-testid={testId}
          >
            <option value="">Use default / not set</option>
            {Object.keys(parameter.variants ?? {}).map((type) => (
              <option key={type} value={type}>{type}</option>
            ))}
          </Select>
        </HelpField>
        {(parameter.variants?.[current.type] ?? []).map((nested) => (
          <ParameterField
            key={nested.name}
            parameter={nested}
            value={current.values[nested.name] ?? ''}
            disabled={disabled}
            allowEmptyList
            testIdPrefix={`${testIdPrefix}-${parameter.name}`}
            onChange={(name, nestedValue) => onChange(parameter.name, {
              ...current,
              values: { ...current.values, [name]: nestedValue },
            })}
          />
        ))}
      </>
    )
  }

  if (kind === 'json') {
    const current = typeof value === 'string' ? value : ''
    const parsed = current.trim()
      ? parseJsonObjectFormValue(current, label.replace(/ \*$/, ''))
      : null
    const validationMessage = parsed && !parsed.ok ? parsed.error : externalValidationMessage
    const jsonHint = [descriptiveHint, 'Enter a JSON object.']
      .filter((part): part is string => Boolean(part))
      .join(' ')
    return (
      <HelpField
        label={label}
        help={help}
        required={parameter.required}
        hint={jsonHint}
        validationMessage={validationMessage}
        validationState={validationMessage ? 'error' : 'none'}
      >
        <Textarea
          className={styles.control}
          value={current}
          placeholder={hasDisplayDefault
            ? showDefaultHint ? `Defaults to ${defaultText}` : defaultText
            : '{"key": "value"}'}
          disabled={disabled}
          resize="vertical"
          onChange={(_, data) => onChange(parameter.name, data.value)}
          data-testid={testId}
        />
      </HelpField>
    )
  }

  if (kind === 'boolean') {
    const current = value === 'true' || value === 'false' ? value : ''
    return (
      <HelpField
        label={label}
        help={help}
        required={parameter.required}
        hint={descriptiveHint || undefined}
        validationMessage={externalValidationMessage}
        validationState={externalValidationMessage ? 'error' : 'none'}
      >
        <Select
          className={styles.control}
          value={current}
          disabled={disabled}
          onChange={(_, data) => onChange(parameter.name, data.value)}
          data-testid={testId}
        >
          <option value="">
            {hasDisplayDefault ? `Use default (${defaultText})` : 'Use default / not set'}
          </option>
          <option value="true">True</option>
          <option value="false">False</option>
        </Select>
      </HelpField>
    )
  }

  if (kind === 'multiselect') {
    const selected = Array.isArray(value) ? value : []
    return (
      <HelpField
        label={label}
        help={help}
        required={parameter.required}
        hint={descriptiveHint || undefined}
        validationMessage={externalValidationMessage}
        validationState={externalValidationMessage ? 'error' : 'none'}
      >
        <div className={styles.checkboxGroup} role="group" aria-labelledby={`${testId}-group-label`}>
          <span id={`${testId}-group-label`} className={styles.srOnly}>
            {label}
          </span>
          {(parameter.choices ?? []).map((choice) => {
            const choiceId = `${testId}-${encodeURIComponent(choice)}`
            const choiceLabelId = `${choiceId}-label`
            return (
              <Checkbox
                className={styles.selectionControl}
                key={choice}
                id={choiceId}
                aria-labelledby={choiceLabelId}
                label={{ children: choice, id: choiceLabelId }}
                checked={selected.includes(choice)}
                disabled={disabled}
                onChange={(_, data) => {
                  const next = data.checked
                    ? [...selected, choice]
                    : selected.filter((entry) => entry !== choice)
                  onChange(parameter.name, next)
                }}
                data-testid={`${testId}-${choice}`}
              />
            )
          })}
        </div>
      </HelpField>
    )
  }

  if (Array.isArray(value) && value.length > 0) {
    return (
      <HelpField label={label} help={help} required={parameter.required} hint={KEPT_SETTING_HINT}>
        <Input className={styles.control} value={JSON.stringify(value)} readOnly appearance="filled-darker" data-testid={testId} />
      </HelpField>
    )
  }

  const stringValue = typeof value === 'string' ? value : ''
  const emptyListSelected = allowEmptyList && kind === 'list' && Array.isArray(value) && value.length === 0

  if (kind === 'select') {
    return (
      <HelpField
        label={label}
        help={help}
        required={parameter.required}
        hint={descriptiveHint || undefined}
        validationMessage={externalValidationMessage}
        validationState={externalValidationMessage ? 'error' : 'none'}
      >
        <Select
          className={styles.control}
          value={stringValue}
          disabled={disabled}
          onChange={(_, data) => onChange(parameter.name, data.value)}
          data-testid={testId}
        >
          <option value="">
            {hasDisplayDefault ? `Use default (${defaultText})` : 'Select a value'}
          </option>
          {(parameter.choices ?? []).map((choice) => (
            <option key={choice} value={choice}>
              {choice}
            </option>
          ))}
        </Select>
      </HelpField>
    )
  }

  const placeholder = hasDisplayDefault
    ? showDefaultHint ? `Defaults to ${defaultText}` : defaultText
    : undefined
  const hint = [descriptiveHint, kind === 'list' ? 'Comma-separated list of values.' : undefined]
    .filter((part): part is string => Boolean(part)).join(' ') || undefined

  if (kind === 'multiline') {
    // A text area gives every line break back as \n, so text with \r\n gets its own back.
    const lineBreak = stringValue.includes('\r\n') ? '\r\n' : '\n'
    return (
      <HelpField
        label={label}
        help={help}
        required={parameter.required}
        hint={hint}
        validationMessage={externalValidationMessage}
        validationState={externalValidationMessage ? 'error' : 'none'}
      >
        <Textarea
          ref={fluentRef(controlRef)}
          className={styles.control}
          value={stringValue.replace(/\r\n/g, '\n')}
          placeholder={placeholder}
          disabled={disabled}
          resize="vertical"
          onChange={(_, data) => onChange(parameter.name, data.value.replace(/\n/g, lineBreak))}
          data-testid={testId}
        />
      </HelpField>
    )
  }

  return (
    <>
      <HelpField
        label={label}
        help={help}
        required={parameter.required}
        hint={hint}
        validationMessage={externalValidationMessage}
        validationState={externalValidationMessage ? 'error' : 'none'}
      >
        <Input
          className={styles.control}
          value={stringValue}
          type={parameter.sensitive ? 'password' : kind === 'number' ? 'number' : 'text'}
          placeholder={placeholder}
          disabled={disabled || emptyListSelected}
          onChange={(_, data) => onChange(parameter.name, data.value)}
          data-testid={testId}
        />
      </HelpField>
      {kind === 'list' && allowEmptyList && (
        <Checkbox
          label={`Use empty list for ${parameter.name}`}
          checked={emptyListSelected}
          disabled={disabled}
          onChange={(_, data) => onChange(parameter.name, data.checked ? [] : '')}
        />
      )}
    </>
  )
}
