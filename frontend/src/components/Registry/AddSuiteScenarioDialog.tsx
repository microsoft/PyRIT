import { type SubmitEvent, useState } from 'react'

import {
  Button,
  Dialog,
  DialogActions,
  DialogBody,
  DialogContent,
  DialogSurface,
  DialogTitle,
  MessageBar,
  MessageBarBody,
} from '@fluentui/react-components'

import type { SuiteAttempt, SuiteMutationOutcome, SuiteScenarioSource } from '@/hooks/useScenarioSuiteMutations'
import { useScenarioSourceDraft } from '@/hooks/useScenarioSourceDraft'
import type { RegisteredScenario, ScenarioPresetResponse, ScorerInstance } from '@/types'

import PartialSaveNotice from './PartialSaveNotice'
import ScenarioSourceField from './ScenarioSourceField'
import { useSuiteDialogStyles } from './SuiteDialogs.styles'

interface AddSuiteScenarioDialogProps {
  suiteName: string
  scenarios: RegisteredScenario[]
  /** Saved scenarios that can be added as they are, including one removed from this preset. */
  savedScenarios: ScenarioPresetResponse[]
  /** Registered scorers for a new scenario's objective scorer. */
  scorers: ScorerInstance[]
  scorersLoading?: boolean | undefined
  scorersError?: string | null | undefined
  onAdd: (scenario: SuiteScenarioSource, retry?: SuiteAttempt) => Promise<SuiteMutationOutcome>
  onDismiss: () => void
}

/**
 * Adds a new scenario, configured here from its defaults, or a saved one to the end of a preset.
 * Nothing is saved until Add.
 */
export default function AddSuiteScenarioDialog({
  suiteName,
  scenarios,
  savedScenarios,
  scorers,
  scorersLoading,
  scorersError,
  onAdd,
  onDismiss,
}: AddSuiteScenarioDialogProps) {
  const styles = useSuiteDialogStyles()
  const source = useScenarioSourceDraft()
  const [error, setError] = useState<string | null>(null)
  const [partial, setPartial] = useState(false)
  // Set once a try may have changed the preset, so Retry finishes that try.
  const [retry, setRetry] = useState<SuiteAttempt>()
  const [saving, setSaving] = useState(false)

  const handleSubmit = async (event: SubmitEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault()
    const scenario = source.resolve()
    if (scenario === null) return
    setSaving(true)
    setError(null)
    const outcome = await onAdd(scenario, retry)
    setSaving(false)
    if (outcome.status === 'done') {
      onDismiss()
      return
    }
    setPartial(outcome.status === 'partial')
    setRetry(outcome.retry)
    setError(outcome.error)
  }

  return (
    <Dialog open onOpenChange={(_, data) => { if (!data.open && !saving) onDismiss() }}>
      <DialogSurface className={styles.surface}>
        <form onSubmit={(event) => void handleSubmit(event)} noValidate>
          <DialogBody>
            <DialogTitle>Add a scenario to {suiteName}</DialogTitle>
            <DialogContent className={styles.body}>
              {error && (!partial ? (
                <MessageBar intent="error">
                  <MessageBarBody>{error}</MessageBarBody>
                </MessageBar>
              ) : (
                <PartialSaveNotice missingFrom={`added to ${suiteName}`} error={error} />
              ))}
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
                disabled={saving || !source.complete}
              >
                {saving ? 'Adding...' : retry === undefined ? 'Add' : 'Retry'}
              </Button>
            </DialogActions>
          </DialogBody>
        </form>
      </DialogSurface>
    </Dialog>
  )
}
