import { useState } from 'react'

import {
  Button,
  Field,
  Input,
  MessageBar,
  MessageBarBody,
  Radio,
  RadioGroup,
  Select,
  Spinner,
  Table,
  TableBody,
  TableCell,
  TableHeader,
  TableHeaderCell,
  TableRow,
  Text,
} from '@fluentui/react-components'
import { DismissRegular } from '@fluentui/react-icons'

import SearchableMultiCombobox from '@/components/SearchableMultiCombobox'
import { type AssertLibraryState, useAssertLibrary } from '@/hooks/useAssertLibrary'
import { useGenerationTargetSelection } from '@/hooks/useGenerationTargetSelection'
import { usePromptGenerationPreflight } from '@/hooks/usePromptGenerationPreflight'
import { type PromptGenerationSubmission, usePromptGenerationSubmit } from '@/hooks/usePromptGenerationSubmit'
import type { AssertSuitePreset, PromptGenerationBatchItem, PromptGenerationCreateRequest } from '@/types'

import {
  AssertContextField, AssertLibraryWarning, AssertPolicyFields, AssertSettingsFields, TemplateDetails,
} from './AssertRequestFields'
import {
  assertRequestDraft,
  assertSettingsErrors,
  buildAssertRequest,
  fillFromTemplate,
  parseAssertRequest,
  suiteDatasetName,
  type AssertRequestDraft,
  type AssertSettingsDraft,
} from './assertRequestDraft'
import GenerationCommonFields from './GenerationCommonFields'
import GenerationFormFooter from './GenerationFormFooter'
import { preflightProblems } from './generationFormHelpers'
import type { PromptGenerationFormProps } from './generatorUi'
import { datasetNameError, datasetNameFromText } from './promptGenerationPresentation'
import { usePromptGenerationStyles } from './PromptGeneration.styles'

type AssertFormMode = 'single' | 'suite'

const MAX_SUITE_DATASETS = 100
const MAX_GROUP_LABEL_LENGTH = 200

/** Turns a written policy into a behavior taxonomy and seed groups, or a suite of them. */
export default function AssertGenerationForm(props: PromptGenerationFormProps) {
  const library = useAssertLibrary()
  if (library.loading) return <Spinner label="Loading ASSERT templates..." />
  return <AssertGenerationFormContent {...props} library={library} />
}

interface AssertGenerationFormContentProps extends PromptGenerationFormProps {
  readonly library: AssertLibraryState
}

interface InitialAssertForm {
  readonly mode: AssertFormMode
  readonly draft: AssertRequestDraft
  readonly suite: AssertSuitePreset | undefined
}

function initialAssertForm(
  seed: PromptGenerationFormProps['seed'],
  library: AssertLibraryState,
): InitialAssertForm {
  let draft = assertRequestDraft(seed.request)
  if (seed.request) return { mode: 'single', draft, suite: undefined }
  const template = library.behaviors.find((item) => item.name === seed.template)
  if (template) draft = fillFromTemplate(draft, template)
  const suite = library.suites.find((item) => item.name === seed.suite)
  if (!suite) return { mode: 'single', draft, suite }
  return { mode: 'suite', draft: { ...draft, settings: { ...draft.settings, context: suite.context } }, suite }
}

function AssertGenerationFormContent({
  descriptor,
  targets,
  targetsLoading,
  targetsError,
  defaultTarget,
  seed,
  metadataRefreshing = false,
  library,
}: AssertGenerationFormContentProps) {
  const styles = usePromptGenerationStyles()
  const [initial] = useState(() => initialAssertForm(seed, library))
  const [mode, setMode] = useState<AssertFormMode>(initial.mode)
  const [draft, setDraft] = useState(initial.draft)
  const { behavior, settings } = draft
  const [datasetName, setDatasetName] = useState(seed.datasetName ?? '')
  const [datasetNameTouched, setDatasetNameTouched] = useState(seed.datasetName !== undefined)
  const [suiteName, setSuiteName] = useState(initial.suite?.name ?? '')
  const [suiteLabel, setSuiteLabel] = useState(initial.suite?.name ?? '')
  const [suiteBehaviors, setSuiteBehaviors] = useState<string[]>(
    () => (initial.suite?.behaviors ?? []).filter((name) => library.behaviors.some((item) => item.name === name)),
  )
  const [suiteDatasetNames, setSuiteDatasetNames] = useState<Record<string, string>>({})
  const { selection: selectedTargets, choose: setSelectedTargets } = useGenerationTargetSelection(
    descriptor, seed.targets, defaultTarget,
  )
  const [pauseForReview, setPauseForReview] = useState(seed.pauseForReview ?? false)
  const { submitting, error: submitError, submit } = usePromptGenerationSubmit()

  const updateSettings = (changes: Partial<AssertSettingsDraft>): void => {
    setDraft((previous) => ({ ...previous, settings: { ...previous.settings, ...changes } }))
  }

  const behaviorPresets = new Map(library.behaviors.map((item) => [item.name, item]))
  const selectedSuite = library.suites.find((item) => item.name === suiteName)
  const missingTemplate = seed.template && !library.error && !behaviorPresets.has(seed.template) ? seed.template : null
  const missingSuite = seed.suite && !library.error && !library.suites.some((item) => item.name === seed.suite)
    ? seed.suite : null
  const singleDatasetName = datasetNameTouched ? datasetName : datasetNameFromText(behavior.behaviorName)
  // Default dataset names follow the label, so a renamed run of the same suite gets new names.
  const suitePrefix = suiteLabel
  const suiteItemName = (behaviorName: string): string =>
    suiteDatasetNames[behaviorName] ?? suiteDatasetName(suitePrefix, behaviorName)
  const parsed = parseAssertRequest(draft)

  const clientErrors: string[] = []
  if (mode === 'single') {
    clientErrors.push(...parsed.errors)
    const nameError = datasetNameError(singleDatasetName)
    if (nameError) clientErrors.push(nameError)
  } else {
    if (!suiteLabel.trim()) clientErrors.push('Enter a suite label.')
    if (suiteLabel.length > MAX_GROUP_LABEL_LENGTH) clientErrors.push(`Suite labels are at most ${MAX_GROUP_LABEL_LENGTH} characters.`)
    if (suiteBehaviors.length === 0) clientErrors.push('Choose at least one behavior for the suite.')
    if (suiteBehaviors.length > MAX_SUITE_DATASETS) clientErrors.push(`A suite can generate at most ${MAX_SUITE_DATASETS} datasets.`)
    clientErrors.push(...assertSettingsErrors(settings))
    const names = suiteBehaviors.map(suiteItemName)
    for (const [index, name] of names.entries()) {
      const nameError = datasetNameError(name)
      if (nameError) clientErrors.push(`${suiteBehaviors[index]}: ${nameError}`)
    }
    if (new Set(names).size !== names.length) clientErrors.push('Each behavior in the suite needs a different dataset name.')
  }

  let submission: PromptGenerationSubmission | null = null
  if (clientErrors.length === 0) {
    if (mode === 'single') {
      if (parsed.request) submission = { kind: 'single', datasetName: singleDatasetName, request: parsed.request }
    } else {
      const items: PromptGenerationBatchItem[] = suiteBehaviors.map((name) => ({
        dataset_name: suiteItemName(name),
        request: {
          ...buildAssertRequest(settings, {
            behaviorName: name,
            behaviorDescription: behaviorPresets.get(name)?.description ?? '',
          }),
        },
      }))
      submission = { kind: 'batch', label: suiteLabel.trim(), items }
    }
  }
  const datasetNames = submission === null ? []
    : submission.kind === 'single' ? [submission.datasetName] : submission.items.map((item) => item.dataset_name)
  const preflightRequests: PromptGenerationCreateRequest[] | null = submission === null ? null
    : (submission.kind === 'single'
      ? [{ dataset_name: submission.datasetName, request: submission.request }]
      : submission.items.map((item) => ({ dataset_name: item.dataset_name, request: item.request })))
      .map((item) => ({
        generator: descriptor.name,
        dataset_name: item.dataset_name,
        request: item.request,
        targets: selectedTargets,
        pause_for_review: pauseForReview,
      }))
  const preflight = usePromptGenerationPreflight(preflightRequests)
  const problems = preflightProblems(preflight.results, datasetNames)

  const handleSubmit = (): void => {
    if (!submission) return
    void submit({ generator: descriptor.name, submission, targets: selectedTargets, pauseForReview })
  }

  const applySuite = (name: string): void => {
    setSuiteName(name)
    setSuiteDatasetNames({})
    const suite = library.suites.find((item) => item.name === name)
    if (!suite) return
    setSuiteLabel(suite.name)
    setSuiteBehaviors(suite.behaviors.filter((behaviorName) => behaviorPresets.has(behaviorName)))
    updateSettings({ context: suite.context })
  }

  return (
    <form
      className={styles.form}
      aria-label={`${descriptor.display_name} settings`}
      noValidate
      onSubmit={(event) => { event.preventDefault() }}
      data-testid="assert-generation-form"
    >
      <AssertLibraryWarning library={library} />
      {missingTemplate && (
        <MessageBar intent="warning">
          <MessageBarBody>No ASSERT behavior template is named &quot;{missingTemplate}&quot;.</MessageBarBody>
        </MessageBar>
      )}
      {missingSuite && (
        <MessageBar intent="warning">
          <MessageBarBody>No ASSERT suite is named &quot;{missingSuite}&quot;.</MessageBarBody>
        </MessageBar>
      )}

      {!seed.request && (
        <Field label="What to generate">
          <RadioGroup
            layout="horizontal"
            value={mode}
            disabled={submitting}
            onChange={(_, data) => { if (data.value === 'single' || data.value === 'suite') setMode(data.value) }}
            data-testid="assert-mode"
          >
            <Radio value="single" label="One policy" />
            <Radio value="suite" label="A suite: one dataset per behavior" />
          </RadioGroup>
        </Field>
      )}

      {mode === 'single' ? (
        <section className={styles.section} aria-labelledby="assert-policy-title">
          <Text id="assert-policy-title" as="h2" size={400} weight="semibold">Policy</Text>
          <AssertPolicyFields value={draft} disabled={submitting} library={library} onChange={setDraft} />
        </section>
      ) : (
        <section className={styles.section} aria-labelledby="assert-suite-title" data-testid="assert-suite">
          <Text id="assert-suite-title" as="h2" size={400} weight="semibold">Suite</Text>
          <Field label="Suite template" hint="Picks behaviors and context for an application. Choose behaviors yourself with a custom selection.">
            <Select
              className={styles.control}
              value={suiteName}
              disabled={submitting}
              onChange={(_, data) => applySuite(data.value)}
              data-testid="assert-suite-picker"
            >
              <option value="">Custom selection</option>
              {library.suites.map((item) => <option key={item.name} value={item.name}>{item.name}</option>)}
            </Select>
          </Field>
          {selectedSuite && <TemplateDetails preset={selectedSuite} />}
          <Field label="Suite label" required hint="Names the group of generations.">
            <Input
              className={styles.control}
              value={suiteLabel}
              disabled={submitting}
              onChange={(_, data) => setSuiteLabel(data.value)}
              data-testid="assert-suite-label"
            />
          </Field>
          <Field label="Behaviors">
            <SearchableMultiCombobox
              className={styles.control}
              ariaLabel="Behaviors"
              placeholder="Choose behaviors"
              summaryPrefix="Behaviors"
              options={library.behaviors.map((item) => ({ value: item.name, label: item.name }))}
              selectedOptions={suiteBehaviors}
              onSelect={setSuiteBehaviors}
              testId="assert-suite-behaviors"
            />
          </Field>
          {suiteBehaviors.length > 0 && (
            <div className={styles.tableScroll}>
              <Table className={styles.suiteTable} aria-label="Suite datasets">
                <TableHeader>
                  <TableRow>
                    <TableHeaderCell>Behavior</TableHeaderCell>
                    <TableHeaderCell>Dataset name</TableHeaderCell>
                    <TableHeaderCell className={styles.suiteRemoveColumn} aria-label="Remove behavior" />
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {suiteBehaviors.map((name) => (
                    <TableRow key={name} data-testid={`assert-suite-row-${name}`}>
                      <TableCell>
                        <div className={styles.cellStack}>
                          <Text weight="semibold">{name}</Text>
                          <Text size={200} className={styles.muted}>{behaviorPresets.get(name)?.summary}</Text>
                        </div>
                      </TableCell>
                      <TableCell>
                        <Input
                          className={styles.wideControl}
                          aria-label={`Dataset name for ${name}`}
                          value={suiteItemName(name)}
                          disabled={submitting}
                          onChange={(_, data) => setSuiteDatasetNames((previous) => ({ ...previous, [name]: data.value }))}
                        />
                      </TableCell>
                      <TableCell>
                        <Button
                          className={styles.touchTarget}
                          appearance="subtle"
                          icon={<DismissRegular />}
                          aria-label={`Remove ${name}`}
                          disabled={submitting}
                          onClick={() => setSuiteBehaviors((previous) => previous.filter((item) => item !== name))}
                        />
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          )}
          <AssertContextField value={settings.context} disabled={submitting}
            onChange={(context) => updateSettings({ context })} />
        </section>
      )}

      <AssertSettingsFields value={settings} disabled={submitting} onChange={updateSettings} />

      <GenerationCommonFields
        descriptor={descriptor}
        {...(mode === 'single' ? {
          datasetName: {
            value: singleDatasetName,
            onChange: (value: string) => {
              setDatasetName(value)
              setDatasetNameTouched(true)
            },
            error: singleDatasetName ? datasetNameError(singleDatasetName) : null,
          },
        } : {})}
        targets={targets}
        targetsLoading={targetsLoading}
        targetsError={targetsError}
        selectedTargets={selectedTargets}
        onTargetsChange={setSelectedTargets}
        pauseForReview={pauseForReview}
        onPauseForReviewChange={setPauseForReview}
        disabled={submitting}
      />

      <GenerationFormFooter
        descriptor={descriptor}
        clientErrors={clientErrors}
        preflight={preflight}
        problems={problems}
        datasetCount={mode === 'suite' ? Math.max(suiteBehaviors.length, 1) : 1}
        submitting={submitting}
        submitError={submitError}
        metadataRefreshing={metadataRefreshing}
        onGenerate={handleSubmit}
      />
    </form>
  )
}
