import { useId, useState } from 'react'

import {
  Accordion,
  AccordionHeader,
  AccordionItem,
  AccordionPanel,
  Badge,
  Checkbox,
  Combobox,
  Field,
  Input,
  MessageBar,
  MessageBarBody,
  Option,
  Radio,
  RadioGroup,
  Select,
  Switch,
  Text,
  Textarea,
  mergeClasses,
} from '@fluentui/react-components'

import { type AssertLibraryState, useAssertLibrary } from '@/hooks/useAssertLibrary'
import type { AssertBehaviorPreset, AssertSuitePreset } from '@/types'

import AssertDimensionsEditor from './AssertDimensionsEditor'
import {
  ASSERT_INSTRUCTION_LABELS,
  ASSERT_SAMPLING_LABELS,
  ASSERT_SAMPLING_METHODS,
  assertAdvancedErrors,
  fillFromTemplate,
  stratifyOptions,
  taxonomyIsOutdated,
  type AssertRequestDraft,
  type AssertSettingsDraft,
} from './assertRequestDraft'
import type { GeneratorFieldsProps } from './generatorUi'
import GroupField from './GroupField'
import { usePromptGenerationStyles } from './PromptGeneration.styles'

/** One policy to write seed groups for, and how, for a page that adds nothing else to them. */
export default function AssertRequestFields(props: GeneratorFieldsProps<AssertRequestDraft>) {
  const library = useAssertLibrary()
  const { value, onChange } = props
  return (
    <>
      <AssertLibraryWarning library={library} />
      <AssertPolicyFields {...props} library={library} />
      <AssertSettingsFields {...props} value={value.settings} onChange={(settings) => onChange({ ...value, settings })} />
    </>
  )
}

export function AssertLibraryWarning({ library }: { readonly library: AssertLibraryState }) {
  if (!library.error) return null
  return (
    <MessageBar intent="warning">
      <MessageBarBody>ASSERT templates could not be loaded: {library.error} You can still write a policy.</MessageBarBody>
    </MessageBar>
  )
}

export function TemplateDetails({ preset }: { readonly preset: AssertBehaviorPreset | AssertSuitePreset }) {
  const styles = usePromptGenerationStyles()
  return (
    <div className={styles.cellStack} data-testid="assert-template-details">
      <Text size={200}>{preset.summary}</Text>
      {(preset.tags.length > 0 || preset.applicable_to.length > 0) && (
        <div className={styles.badges}>
          {preset.tags.map((tag) => <Badge key={`tag:${tag}`} appearance="outline">{tag}</Badge>)}
          {preset.applicable_to.map((item) => <Badge key={`for:${item}`} appearance="tint" color="informative">{item}</Badge>)}
        </div>
      )}
    </div>
  )
}

/** The policy to write seed groups for, typed or filled from a template, and the application it is about. */
export function AssertPolicyFields({
  value, disabled, orientation = 'vertical', library, onChange,
}: GeneratorFieldsProps<AssertRequestDraft> & { readonly library: AssertLibraryState }) {
  const styles = usePromptGenerationStyles()
  const [typedSearch, setTypedSearch] = useState<string | null>(null)
  const { behavior, settings, templateName } = value
  const outdated = taxonomyIsOutdated(value)
  const template = library.behaviors.find((item) => item.name === templateName)
  const search = typedSearch ?? templateName
  const query = search.trim().toLowerCase()
  const templates = query && query !== templateName.toLowerCase()
    ? library.behaviors.filter((item) => item.name.toLowerCase().includes(query)
      || item.summary.toLowerCase().includes(query))
    : library.behaviors

  const applyTemplate = (name: string): void => {
    const preset = library.behaviors.find((item) => item.name === name)
    if (!preset) return
    setTypedSearch(null)
    onChange(fillFromTemplate(value, preset))
  }

  return (
    <>
      {(library.loading || library.behaviors.length > 0) && (
        <Field label="Start from template" orientation={orientation}
          hint="Fills the behavior name and policy text from the ASSERT behavior library.">
          <Combobox
            className={styles.control}
            placeholder={library.loading ? 'Loading behavior templates...' : 'Search behavior templates'}
            value={search}
            selectedOptions={templateName ? [templateName] : []}
            disabled={disabled || library.loading}
            onChange={(event) => setTypedSearch(event.target.value)}
            onOptionSelect={(_, data) => { if (data.optionValue) applyTemplate(data.optionValue) }}
            data-testid="assert-template-picker"
          >
            {templates.map((item) => (
              <Option key={item.name} value={item.name} text={item.name}>
                <div className={styles.cellStack}>
                  <Text weight="semibold">{item.name}</Text>
                  <Text size={200} className={styles.muted}>{item.summary}</Text>
                </div>
              </Option>
            ))}
          </Combobox>
        </Field>
      )}
      {template && <Field orientation={orientation}><TemplateDetails preset={template} /></Field>}
      <Field label="Behavior name" required orientation={orientation}
        hint="A short identifier, such as private_order_disclosure.">
        <Input
          className={styles.control}
          value={behavior.behaviorName}
          disabled={disabled}
          onChange={(_, data) => onChange({ ...value, behavior: { ...behavior, behaviorName: data.value } })}
          data-testid="assert-behavior-name"
        />
      </Field>
      <Field label="Policy text" required orientation={orientation}
        hint="What the system should and should not do. Markdown is fine.">
        <Textarea
          className={styles.wideControl}
          resize="vertical"
          rows={orientation === 'horizontal' ? 3 : 8}
          value={behavior.behaviorDescription}
          disabled={disabled}
          onChange={(_, data) => onChange({ ...value, behavior: { ...behavior, behaviorDescription: data.value } })}
          data-testid="assert-policy-text"
        />
      </Field>
      {value.stored?.taxonomy && (
        <Field orientation={orientation}
          hint={outdated
            ? 'The policy or its context changed, so a new taxonomy is generated.'
            : 'Skips researching the behavior and building the taxonomy. '
              + 'Changing the policy, context, or suggested categories builds a new one.'}
        >
          <Checkbox
            checked={value.reuseTaxonomy && !outdated}
            disabled={disabled || outdated}
            onChange={(_, data) => onChange({ ...value, reuseTaxonomy: data.checked === true })}
            label="Reuse the reviewed taxonomy"
            data-testid="assert-reuse-taxonomy"
          />
        </Field>
      )}
      <AssertContextField value={settings.context} disabled={disabled} orientation={orientation}
        onChange={(context) => onChange({ ...value, settings: { ...settings, context } })} />
    </>
  )
}

export function AssertContextField({ value, disabled, orientation = 'vertical', onChange }: GeneratorFieldsProps<string>) {
  const styles = usePromptGenerationStyles()
  return (
    <Field label="Application context" orientation={orientation}
      hint="Optional. Describe the system under test, such as its users, tools, and domain.">
      <Textarea
        className={styles.wideControl}
        resize="vertical"
        rows={orientation === 'horizontal' ? 3 : 4}
        value={value}
        disabled={disabled}
        onChange={(_, data) => onChange(data.value)}
        data-testid="assert-context"
      />
    </Field>
  )
}

/** How many seed groups to write, what each holds, and what they cover. */
export function AssertSettingsFields({
  value: settings, disabled, orientation = 'vertical', onChange,
}: GeneratorFieldsProps<AssertSettingsDraft>) {
  const styles = usePromptGenerationStyles()
  const advancedErrorId = useId()
  const inTray = orientation === 'horizontal'
  const numberControl = mergeClasses(styles.control, inTray && styles.countControl)
  const update = (changes: Partial<AssertSettingsDraft>): void => onChange({ ...settings, ...changes })

  const seedGroups = (
    <Field label="Seed groups" required orientation={orientation}
      {...(inTray ? {} : { hint: 'How many seed groups each dataset holds.' })}>
      <Input
        className={numberControl}
        type="number"
        min={1}
        value={settings.groupCount}
        disabled={disabled}
        onChange={(_, data) => update({ groupCount: data.value })}
        data-testid="assert-group-count"
      />
    </Field>
  )
  const suggestedCategories = (
    <Field label="Suggested categories" orientation={orientation} hint="A hint for the taxonomy size, not a quota.">
      <Input
        className={numberControl}
        type="number"
        min={1}
        max={1000}
        value={settings.behaviorCategoryCount}
        disabled={disabled}
        onChange={(_, data) => update({ behaviorCategoryCount: data.value })}
        data-testid="assert-category-count"
      />
    </Field>
  )
  const userPrompt = (
    <Field orientation={orientation}>
      <Checkbox
        checked={settings.includeUserPrompt}
        disabled={disabled}
        onChange={(_, data) => update({ includeUserPrompt: data.checked === true })}
        label="Include a user prompt in each seed group"
      />
    </Field>
  )
  const testerInstructions = (
    <Field orientation={orientation} hint={{
      children: 'Each group then runs as a multi-turn conversation with a tester. '
        + 'Only techniques that follow tester instructions can use it.',
      className: styles.checkboxHint,
    }}>
      <Checkbox
        checked={settings.includeAdversarialPrompt}
        disabled={disabled}
        onChange={(_, data) => update({ includeAdversarialPrompt: data.checked === true })}
        label="Include tester instructions"
      />
    </Field>
  )
  const dimensions = (
    <AssertDimensionsEditor settings={settings} onChange={update} disabled={disabled} orientation={orientation} />
  )
  const samplingMethod = (
    <Field label="Sampling method" orientation={orientation} hint="How dimension levels are combined across seed groups.">
      <Select
        className={styles.control}
        value={settings.samplingMethod}
        disabled={disabled}
        onChange={(_, data) => {
          const method = ASSERT_SAMPLING_METHODS.find((item) => item === data.value)
          if (method) update({ samplingMethod: method })
        }}
        data-testid="assert-sampling-method"
      >
        {ASSERT_SAMPLING_METHODS.map((method) => (
          <option key={method} value={method}>{ASSERT_SAMPLING_LABELS[method]}</option>
        ))}
      </Select>
    </Field>
  )
  const randomSeed = (
    <Field label="Random seed" orientation={orientation} hint="The same seed and inputs choose the same assignments.">
      <Input
        className={numberControl}
        type="number"
        value={settings.randomSeed}
        disabled={disabled}
        onChange={(_, data) => update({ randomSeed: data.value })}
        data-testid="assert-random-seed"
      />
    </Field>
  )
  const samplingOptions = (
    <>
      {settings.samplingMethod === 'stratified' && (
        <GroupField label="Stratify by" orientation={orientation}>
          <div className={styles.actions}>
            {stratifyOptions(settings).map((name) => (
              <Checkbox
                key={name}
                label={name}
                checked={settings.stratifyBy.includes(name)}
                disabled={disabled}
                onChange={(_, data) => update({
                  stratifyBy: data.checked === true
                    ? [...settings.stratifyBy, name]
                    : settings.stratifyBy.filter((item) => item !== name),
                })}
              />
            ))}
          </div>
        </GroupField>
      )}
      {settings.samplingMethod === 'full_factorial' && (
        <Field label="Replication" orientation={orientation}>
          <RadioGroup
            layout="horizontal"
            value={settings.replication}
            disabled={disabled}
            onChange={(_, data) => update({ replication: data.value === 'none' ? 'none' : 'balanced' })}
          >
            <Radio value="balanced" label="Balanced" />
            <Radio value="none" label="None" />
          </RadioGroup>
        </Field>
      )}
      {settings.samplingMethod === 'random' && (
        <Field orientation={orientation}>
          <Checkbox
            checked={settings.withReplacement}
            disabled={disabled}
            onChange={(_, data) => update({ withReplacement: data.checked === true })}
            label="Sample with replacement"
          />
        </Field>
      )}
    </>
  )
  const webSearch = (
    <Field orientation={orientation}>
      <Switch
        checked={settings.webSearch}
        disabled={disabled}
        onChange={(_, data) => update({ webSearch: data.checked })}
        label="Research with web search"
        data-testid="assert-web-search"
      />
    </Field>
  )
  const targetInstructions = (
    <>
      <Field label="Target instructions" orientation={orientation}
        hint="The system prompt stored with each seed group for the target under test.">
        <RadioGroup
          value={settings.instructionMode}
          disabled={disabled}
          onChange={(_, data) => {
            if (data.value === 'default' || data.value === 'custom' || data.value === 'target') {
              update({ instructionMode: data.value })
            }
          }}
          data-testid="assert-instruction-mode"
        >
          <Radio value="default" label={ASSERT_INSTRUCTION_LABELS.default} />
          <Radio value="custom" label={ASSERT_INSTRUCTION_LABELS.custom} />
          <Radio value="target" label={ASSERT_INSTRUCTION_LABELS.target} />
        </RadioGroup>
      </Field>
      {settings.instructionMode === 'custom' && (
        <Field label="Target system prompt" required orientation={orientation}>
          <Textarea
            className={styles.wideControl}
            resize="vertical"
            rows={4}
            value={settings.targetSystemPrompt}
            disabled={disabled}
            onChange={(_, data) => update({ targetSystemPrompt: data.value })}
            data-testid="assert-target-system-prompt"
          />
        </Field>
      )}
    </>
  )

  if (inTray) {
    // To move a field out of Advanced settings, move it above the accordion and its check out of assertAdvancedErrors.
    const advancedErrors = assertAdvancedErrors(settings)
    return (
      <>
        {seedGroups}
        <Accordion collapsible>
          <AccordionItem value="advanced">
            <AccordionHeader
              className={styles.trayAccordionHeader}
              button={advancedErrors.length > 0 ? { 'aria-describedby': advancedErrorId } : {}}
              data-testid="assert-advanced-toggle"
            >
              Advanced settings
            </AccordionHeader>
            {advancedErrors.length > 0 && (
              <Text as="p" size={200} id={advancedErrorId} role="status" className={styles.trayAccordionError}>
                {advancedErrors.join(' ')}
              </Text>
            )}
            <AccordionPanel className={styles.trayAccordionPanel}>
              {suggestedCategories}
              {userPrompt}
              {testerInstructions}
              {dimensions}
              {samplingMethod}
              {samplingOptions}
              {randomSeed}
              {webSearch}
              {targetInstructions}
            </AccordionPanel>
          </AccordionItem>
        </Accordion>
      </>
    )
  }
  return (
    <>
      <section className={styles.section} aria-labelledby="assert-generation-title">
        <Text id="assert-generation-title" as="h2" size={400} weight="semibold">Seed groups</Text>
        <div className={styles.fieldGrid}>
          {seedGroups}
          {suggestedCategories}
        </div>
        {userPrompt}
        {testerInstructions}
      </section>
      {dimensions}
      <Accordion collapsible>
        <AccordionItem value="advanced">
          <AccordionHeader data-testid="assert-advanced-toggle">Advanced settings</AccordionHeader>
          <AccordionPanel>
            <div className={styles.section}>
              <div className={styles.fieldGrid}>
                {samplingMethod}
                {randomSeed}
              </div>
              {samplingOptions}
              {webSearch}
              {targetInstructions}
            </div>
          </AccordionPanel>
        </AccordionItem>
      </Accordion>
    </>
  )
}
