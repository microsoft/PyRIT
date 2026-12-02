import { type FormEvent, useState } from 'react'

import {
  Button,
  Dialog,
  DialogActions,
  DialogBody,
  DialogContent,
  DialogSurface,
  DialogTitle,
  Field,
  Input,
  MessageBar,
  MessageBarBody,
  Textarea,
} from '@fluentui/react-components'

import type { NewSuiteInput, SuiteAttempt, SuiteMutationOutcome } from '@/hooks/useScenarioSuiteMutations'
import type { RegisteredScenario, ScenarioPresetResponse } from '@/types'
import { validateRegistryName } from '@/utils/registryName'

import PartialSaveNotice from './PartialSaveNotice'
import { EMPTY_SOURCE, type ScenarioSourceDraft, sourceOf } from './scenarioSource'
import ScenarioSourceField from './ScenarioSourceField'
import { useSuiteDialogStyles } from './SuiteDialogs.styles'

interface NewSuiteDialogProps {
  scenarios: RegisteredScenario[]
  /** Saved scenarios the first scenario can reuse instead of a new one. */
  savedScenarios: ScenarioPresetResponse[]
  /** Names of the presets already loaded, rejected before anything is saved. */
  existingNames: ReadonlySet<string>
  onCreate: (input: NewSuiteInput, retry?: SuiteAttempt) => Promise<SuiteMutationOutcome>
  onCreated: (name: string) => void
  onDismiss: () => void
}

/** Creates a preset with its first scenario; a preset is never created empty. */
export default function NewSuiteDialog({
  scenarios,
  savedScenarios,
  existingNames,
  onCreate,
  onCreated,
  onDismiss,
}: NewSuiteDialogProps) {
  const styles = useSuiteDialogStyles()
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [source, setSource] = useState<ScenarioSourceDraft>(EMPTY_SOURCE)
  const [nameError, setNameError] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [partial, setPartial] = useState(false)
  // Set once a try may have created the preset, so Retry finishes that try.
  const [retry, setRetry] = useState<SuiteAttempt>()
  const [saving, setSaving] = useState(false)
  const scenario = sourceOf(source)

  const handleSubmit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault()
    const trimmedName = name.trim()
    // A retry checks the name itself: the reload may list the preset the earlier try created.
    const validation = validateRegistryName(trimmedName)
      ?? (retry === undefined && existingNames.has(trimmedName) ? `A preset named '${trimmedName}' already exists.` : null)
    if (validation) {
      setNameError(validation)
      return
    }
    if (scenario === null) return
    setSaving(true)
    setError(null)
    const outcome = await onCreate({ name: trimmedName, description, scenario }, retry)
    setSaving(false)
    if (outcome.status === 'done') {
      onCreated(trimmedName)
      return
    }
    setPartial(outcome.status === 'partial')
    setRetry(outcome.retry)
    setError(outcome.error)
  }

  return (
    <Dialog open onOpenChange={(_, data) => { if (!data.open && !saving) onDismiss() }}>
      <DialogSurface>
        <form onSubmit={(event) => void handleSubmit(event)} noValidate>
          <DialogBody>
            <DialogTitle>New preset</DialogTitle>
            <DialogContent className={styles.body}>
              {error && (!partial ? (
                <MessageBar intent="error">
                  <MessageBarBody>{error}</MessageBarBody>
                </MessageBar>
              ) : (
                <PartialSaveNotice missingFrom="added to a new preset" error={error} />
              ))}
              <Field
                label="Name"
                required
                hint="Lowercase letters, digits, and underscores, starting with a letter."
                validationState={nameError ? 'error' : 'none'}
                validationMessage={nameError ?? null}
              >
                <Input
                  className={styles.control}
                  value={name}
                  placeholder="e.g. release_candidate_gate"
                  disabled={saving}
                  onChange={(_, data) => {
                    setName(data.value)
                    setNameError(null)
                  }}
                />
              </Field>
              <Field label="Description">
                <Textarea
                  className={styles.control}
                  value={description}
                  disabled={saving}
                  onChange={(_, data) => setDescription(data.value)}
                />
              </Field>
              <ScenarioSourceField
                scenarios={scenarios}
                saved={savedScenarios}
                value={source}
                disabled={saving || retry !== undefined}
                onChange={setSource}
              />
            </DialogContent>
            <DialogActions>
              <Button className={styles.touchTarget} appearance="secondary" disabled={saving} onClick={onDismiss}>
                Cancel
              </Button>
              <Button
                className={styles.touchTarget}
                appearance="primary"
                type="submit"
                disabled={saving || name.trim() === '' || scenario === null}
              >
                {saving ? 'Creating...' : retry === undefined ? 'Create' : 'Retry'}
              </Button>
            </DialogActions>
          </DialogBody>
        </form>
      </DialogSurface>
    </Dialog>
  )
}
