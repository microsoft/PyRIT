import { type SubmitEvent, useState } from 'react'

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
import { useScenarioSourceDraft } from '@/hooks/useScenarioSourceDraft'
import type { RegisteredScenario, ScenarioPresetResponse, ScorerInstance } from '@/types'
import { validateRegistryName } from '@/utils/registryName'

import PartialSaveNotice from './PartialSaveNotice'
import ScenarioSourceField from './ScenarioSourceField'
import { useSuiteDialogStyles } from './SuiteDialogs.styles'

interface NewSuiteDialogProps {
  scenarios: RegisteredScenario[]
  /** Saved scenarios the first scenario can reuse instead of a new one. */
  savedScenarios: ScenarioPresetResponse[]
  /** Registered scorers for a new scenario's objective scorer. */
  scorers: ScorerInstance[]
  scorersLoading?: boolean | undefined
  scorersError?: string | null | undefined
  /** Names of the presets already loaded, rejected before anything is saved. */
  existingNames: ReadonlySet<string>
  onCreate: (input: NewSuiteInput, retry?: SuiteAttempt) => Promise<SuiteMutationOutcome>
  onCreated: (name: string) => void
  onDismiss: () => void
}

/**
 * Creates a preset with its first scenario, configured here or saved already; a preset is never
 * created empty. Nothing is saved until Create.
 */
export default function NewSuiteDialog({
  scenarios,
  savedScenarios,
  scorers,
  scorersLoading,
  scorersError,
  existingNames,
  onCreate,
  onCreated,
  onDismiss,
}: NewSuiteDialogProps) {
  const styles = useSuiteDialogStyles()
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const source = useScenarioSourceDraft()
  const [nameError, setNameError] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [partial, setPartial] = useState(false)
  // Set once a try may have created the preset, so Retry finishes that try under its name.
  const [retry, setRetry] = useState<{ readonly attempt: SuiteAttempt; readonly name: string }>()
  const [saving, setSaving] = useState(false)

  const handleSubmit = async (event: SubmitEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault()
    const trimmedName = name.trim()
    // Retrying under the same name checks it itself, since the reload may list the preset the
    // earlier try created. A new name is checked like any other.
    const retryingSameName = retry?.name === trimmedName
    const validation = validateRegistryName(trimmedName)
      ?? (!retryingSameName && existingNames.has(trimmedName) ? `A preset named '${trimmedName}' already exists.` : null)
    if (validation) setNameError(validation)
    // Both are checked, so one Create shows every problem.
    const scenario = source.resolve()
    if (validation || scenario === null) return
    setSaving(true)
    setError(null)
    const outcome = await onCreate({ name: trimmedName, description, scenario }, retry?.attempt)
    setSaving(false)
    if (outcome.status === 'done') {
      onCreated(trimmedName)
      return
    }
    setPartial(outcome.status === 'partial')
    setRetry(outcome.retry === undefined ? undefined : { attempt: outcome.retry, name: trimmedName })
    setError(outcome.error)
  }

  return (
    <Dialog open onOpenChange={(_, data) => { if (!data.open && !saving) onDismiss() }}>
      <DialogSurface className={styles.surface}>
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
                source={source}
                scorers={scorers}
                scorersLoading={scorersLoading}
                scorersError={scorersError}
                disabled={saving || retry !== undefined}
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
                disabled={saving || name.trim() === '' || !source.complete}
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
