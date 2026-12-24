import { useEffect, useMemo, useRef, useState } from 'react'

import {
  Button,
  MessageBar,
  MessageBarActions,
  MessageBarBody,
  Spinner,
  Text,
  useRestoreFocusTarget,
} from '@fluentui/react-components'
import { AddRegular } from '@fluentui/react-icons'
import { useMatch, useNavigate } from 'react-router'

import ConfirmDialog from '@/components/ConfirmDialog'
import { NEW_PRESET_ROUTE, PRESETS_ROUTE, presetEditorRoutePath } from '@/components/ScenarioPresets/presetRoutes'
import {
  otherSuitesUsing,
  suiteMembers,
  suiteNeedsAttention,
  type SuiteMember,
} from '@/components/ScenarioSuites/suiteMembers'
import { useScenarioSuiteLibrary } from '@/hooks/useScenarioSuiteLibrary'
import { type SuiteMutationOutcome, useScenarioSuiteMutations } from '@/hooks/useScenarioSuiteMutations'
import type { ScenarioPresetResponse, ScenarioSuiteResponse, ScorerInstance } from '@/types'
import { fluentRef } from '@/utils/fluentRef'

import AddSuiteScenarioDialog from './AddSuiteScenarioDialog'
import EditSuiteDialog from './EditSuiteDialog'
import NewSuiteDialog from './NewSuiteDialog'
import RegistrySuiteCard from './RegistrySuiteCard'
import RegistryUnusedScenarios, { type ScenarioRefusal } from './RegistryUnusedScenarios'
import { useScenarioPresetRegistryStyles } from './ScenarioPresetRegistry.styles'

interface ScenarioPresetRegistryProps {
  /** Registered scorers offered as a new scenario's objective scorer. */
  scorers: ScorerInstance[]
  scorersLoading?: boolean | undefined
  scorersError?: string | null | undefined
}

interface SharedEdit {
  readonly presetName: string
  readonly otherSuites: string[]
}


/** Presets that need attention come first so they are fixed before anything else. */
function compareForReview(left: ScenarioSuiteResponse, right: ScenarioSuiteResponse): number {
  const attention = Number(suiteNeedsAttention(right)) - Number(suiteNeedsAttention(left))
  return attention !== 0 ? attention : left.suite.name.localeCompare(right.suite.name)
}

function attentionMessage(count: number): string {
  return count === 1
    ? "1 preset needs attention and won't show in the Scanner until fixed."
    : `${count} presets need attention and won't show in the Scanner until fixed.`
}

/** Stored scenarios that no preset references, such as scenario presets saved by PyRIT 1.2. */
function unusedScenarios(
  presets: ReadonlyMap<string, ScenarioPresetResponse>,
  suites: ScenarioSuiteResponse[],
): ScenarioPresetResponse[] {
  const referenced = new Set(suites.flatMap((item) => item.suite.entries.map((entry) => entry.preset_name)))
  return [...presets.values()]
    .filter((item) => item.origin === 'stored' && !referenced.has(item.preset.name))
    .sort((left, right) => left.preset.name.localeCompare(right.preset.name))
}

/**
 * The Registry's Scenario presets page. A preset (backend scenario suite) is a saved set
 * of scenarios that the Scanner launches together; this page creates presets and adds,
 * edits, and removes the scenarios inside them.
 */
export default function ScenarioPresetRegistry({
  scorers = [], scorersLoading, scorersError,
}: Partial<ScenarioPresetRegistryProps>) {
  const styles = useScenarioPresetRegistryStyles()
  const navigate = useNavigate()
  // Links such as the Scanner's Create a preset open the New preset dialog through this route.
  const creating = useMatch(NEW_PRESET_ROUTE) !== null
  const library = useScenarioSuiteLibrary()
  const mutations = useScenarioSuiteMutations(library.presets, library.reload)
  const newPresetButton = useRef<HTMLButtonElement>(null)
  // Dialogs return focus to the button that opened them.
  const restoreFocusTarget = useRestoreFocusTarget()
  // Set after a delete; the reload can swap the header button for the empty state's.
  // 'ifLost' moves focus only when the reload removed the focused control.
  const focusNewPresetAfterLoad = useRef<'always' | 'ifLost' | null>(null)
  const addScenarioButtons = useRef(new Map<string, HTMLButtonElement>())
  const [openNames, setOpenNames] = useState<ReadonlySet<string>>(new Set())
  const [newOpen, setNewOpen] = useState(false)
  // The add dialog keeps only the preset's name and reads it from the latest load; its
  // retry reads the preset again before writing.
  const [addingName, setAddingName] = useState<string | null>(null)
  // The description editor keeps the preset as it opened, so Save sends the version the
  // operator saw. After a failed save it follows the reload, so Retry sends that version.
  const [editOpened, setEditOpened] = useState<ScenarioSuiteResponse | null>(null)
  const [editFailed, setEditFailed] = useState(false)
  const [deleting, setDeleting] = useState<ScenarioSuiteResponse | null>(null)
  // The scenario as it was when Delete was clicked, so Delete sends the version the user confirmed.
  const [deletingScenarioClicked, setDeletingScenarioClicked] = useState<ScenarioPresetResponse | null>(null)
  const [unusedOpen, setUnusedOpen] = useState(false)
  const [sharedEdit, setSharedEdit] = useState<SharedEdit | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  // A refused scenario delete keeps its row, and focus, far below the page's message bar,
  // so its reason shows in that row. The key remounts the row's bar so a repeat is announced.
  // It waits for the reload the delete starts, so it shows once, in the row or, when the reload
  // removed the row, at the top.
  const [refusedScenario, setRefusedScenario] = useState<ScenarioRefusal & { settled: boolean } | null>(null)
  const refusalCount = useRef(0)

  // Sorted once per load, so a card does not jump while the user works in it.
  const suites = useMemo(() => [...library.suites].sort(compareForReview), [library.suites])
  const unused = useMemo(() => unusedScenarios(library.presets, library.suites), [library.presets, library.suites])
  const editableSuites = useMemo(
    () => library.suites
      .filter((item) => item.origin === 'stored')
      .sort((left, right) => left.suite.name.localeCompare(right.suite.name)),
    [library.suites],
  )
  const scenarioOptions = useMemo(() => [...library.scenarios.values()], [library.scenarios])
  const savedScenarios = useMemo(() => [...library.presets.values()], [library.presets])
  const attentionNames = suites.filter(suiteNeedsAttention).map((item) => item.suite.name)
  const currentSuite = (name: string | null): ScenarioSuiteResponse | undefined => (
    name === null ? undefined : library.suites.find((item) => item.suite.name === name)
  )
  const adding = currentSuite(addingName)
  const editing = editOpened && editFailed ? currentSuite(editOpened.suite.name) ?? editOpened : editOpened
  // A reload while Delete is open can show that the scenario changed or that a preset now uses it.
  const deletingScenarioName = deletingScenarioClicked?.preset.name ?? null
  const deletingScenarioLatest = unused.find((item) => item.preset.name === deletingScenarioName)
  const deletingScenarioChanged = deletingScenarioLatest !== undefined
    && deletingScenarioLatest.version !== deletingScenarioClicked?.version
  const deletingScenario = deletingScenarioLatest !== undefined && !deletingScenarioChanged
    ? deletingScenarioClicked ?? undefined
    : undefined
  const deletingScenarioUsers = deletingScenarioName === null
    ? []
    : library.suites
      .filter((item) => item.suite.entries.some((entry) => entry.preset_name === deletingScenarioName))
      .map((item) => item.suite.name)
  // A failed load hides the unused rows, so the refusal then shows at the top.
  const unusedShown = !library.loading && !library.error && unused.length > 0
  // When the reload removed the refused row, its reason has nowhere else to show.
  const refusal = refusedScenario?.settled === true ? refusedScenario : null
  const refusedRowShown = refusal !== null && unusedShown && unused.some((item) => item.preset.name === refusal.name)
  const pageError = actionError ?? (refusal !== null && !refusedRowShown ? refusal.error : null)
  const showNewPreset = newOpen || creating

  const setCardOpen = (name: string, open: boolean): void => {
    setOpenNames((current) => {
      const next = new Set(current)
      if (open) next.add(name)
      else next.delete(name)
      return next
    })
  }

  const closeNewPreset = (): void => {
    setNewOpen(false)
    if (creating) void navigate(PRESETS_ROUTE, { replace: true })
  }

  const reportOutcome = (outcome: SuiteMutationOutcome): void => {
    setRefusedScenario(null)
    setActionError(outcome.status === 'done' ? null : outcome.error)
  }

  const handleEditMember = (item: ScenarioSuiteResponse, member: SuiteMember): void => {
    const otherSuites = otherSuitesUsing(member.presetName, item.suite.name, library.suites)
    if (otherSuites.length === 0) {
      void navigate(presetEditorRoutePath(member.presetName))
      return
    }
    setSharedEdit({ presetName: member.presetName, otherSuites })
  }

  const handleDelete = async (item: ScenarioSuiteResponse): Promise<void> => {
    setDeleting(null)
    const outcome = await mutations.deleteSuite(item)
    reportOutcome(outcome)
    if (outcome.status === 'done') focusNewPresetAfterLoad.current = 'always'
  }

  const handleDeleteScenario = async (item: ScenarioPresetResponse): Promise<void> => {
    setDeletingScenarioClicked(null)
    const outcome = await mutations.deleteScenario(item)
    if (outcome.status === 'done') {
      reportOutcome(outcome)
    } else {
      setActionError(null)
      refusalCount.current += 1
      setRefusedScenario({ name: item.preset.name, error: outcome.error, key: refusalCount.current, settled: false })
    }
    // The deleted row takes the focused button with it. A refused delete can also remove
    // the row, when the reload shows a preset now uses the scenario.
    focusNewPresetAfterLoad.current = outcome.status === 'done' ? 'always' : 'ifLost'
  }

  const handleAddUnused = async (item: ScenarioPresetResponse, target: ScenarioSuiteResponse): Promise<void> => {
    // A saved source adds this scenario itself rather than a new copy of it.
    const outcome = await mutations.addScenario(target, { kind: 'saved', presetName: item.preset.name })
    reportOutcome(outcome)
    if (outcome.status === 'done') {
      setCardOpen(target.suite.name, true)
      addScenarioButtons.current.get(target.suite.name)?.focus()
    }
  }

  const empty = !library.loading && !library.error && suites.length === 0

  // After a delete removes the focused card, focus the New preset button the reload rendered.
  // Every finished load counts, a failed one too, so a refusal never waits for a later load.
  useEffect(() => {
    const mode = focusNewPresetAfterLoad.current
    if (mode === null || library.loading) return
    focusNewPresetAfterLoad.current = null
    setRefusedScenario((current) => (current === null || current.settled ? current : { ...current, settled: true }))
    const focusLost = document.activeElement === null || document.activeElement === document.body
    if (mode === 'always' || focusLost) newPresetButton.current?.focus()
  }, [library.loading, library.loads])

  return (
    <div className={styles.root} data-testid="scenario-preset-registry">
      <Text as="h1" size={600} weight="semibold">Scenario presets</Text>
      <div className={styles.intro}>
        <Text size={300} className={styles.subtitle}>
          A scenario preset is a saved set of scenarios that the Scanner launches together.
        </Text>
        {!empty && (
          <Button
            ref={fluentRef(newPresetButton)}
            {...restoreFocusTarget}
            className={styles.touchTarget}
            appearance="primary"
            icon={<AddRegular />}
            disabled={library.loading}
            onClick={() => setNewOpen(true)}
          >
            New preset
          </Button>
        )}
      </div>

      {pageError && (
        <MessageBar intent="error">
          <MessageBarBody className={styles.messageBody}>{pageError}</MessageBarBody>
        </MessageBar>
      )}
      {library.presetProblems && (
        <MessageBar intent="warning">
          <MessageBarBody className={styles.messageBody}>{library.presetProblems}</MessageBarBody>
        </MessageBar>
      )}
      {attentionNames.length > 0 && (
        <MessageBar intent="warning" layout="multiline" data-testid="attention-banner">
          <MessageBarBody className={styles.messageBody}>{attentionMessage(attentionNames.length)}</MessageBarBody>
          <MessageBarActions>
            <Button
              className={styles.touchTarget}
              onClick={() => setOpenNames((current) => new Set([...current, ...attentionNames]))}
            >
              Show
            </Button>
          </MessageBarActions>
        </MessageBar>
      )}
      {library.error && (
        <MessageBar intent="error" layout="multiline" data-testid="presets-load-error">
          <MessageBarBody className={styles.messageBody}>Couldn&apos;t load presets. {library.error}</MessageBarBody>
          <MessageBarActions>
            <Button className={styles.touchTarget} onClick={library.reload}>Retry</Button>
          </MessageBarActions>
        </MessageBar>
      )}

      {library.loading ? (
        <div className={styles.centeredState}>
          <Spinner label="Loading presets..." />
        </div>
      ) : empty ? (
        <div className={styles.centeredState} data-testid="registry-presets-empty-state">
          <Text as="h2" size={400} weight="semibold">No presets yet</Text>
          <Text size={300}>Create a preset, then add the scenarios it should run.</Text>
          <Button
            ref={fluentRef(newPresetButton)}
            {...restoreFocusTarget}
            className={styles.touchTarget}
            appearance="primary"
            icon={<AddRegular />}
            onClick={() => setNewOpen(true)}
          >
            New preset
          </Button>
        </div>
      ) : (
        <div className={styles.cards}>
          {suites.map((item) => (
            <RegistrySuiteCard
              key={item.suite.name}
              item={item}
              members={suiteMembers(item, library.presets, library.scenarios)}
              sharedWith={(presetName) => otherSuitesUsing(presetName, item.suite.name, library.suites)}
              estimatesLoading={library.presetChecksLoading}
              open={openNames.has(item.suite.name)}
              busy={mutations.busy}
              onOpenChange={(open) => setCardOpen(item.suite.name, open)}
              addScenarioRef={(node) => {
                if (node) addScenarioButtons.current.set(item.suite.name, node)
                else addScenarioButtons.current.delete(item.suite.name)
              }}
              onAddScenario={(item) => setAddingName(item.suite.name)}
              onEdit={(item) => {
                setEditOpened(item)
                setEditFailed(false)
              }}
              onDelete={setDeleting}
              onEditMember={handleEditMember}
              onRemoveMember={(suite, member) => {
                void mutations.removeEntry(suite, member.entryId).then((outcome) => {
                  reportOutcome(outcome)
                  // The removed row takes the focused button with it; keep focus on the same card.
                  if (outcome.status === 'done') addScenarioButtons.current.get(suite.suite.name)?.focus()
                })
              }}
            />
          ))}
        </div>
      )}
      {unusedShown && (
        <RegistryUnusedScenarios
          items={unused}
          scenarios={library.scenarios}
          targets={editableSuites}
          open={unusedOpen}
          busy={mutations.busy}
          refusal={refusedRowShown ? refusal : null}
          onOpenChange={setUnusedOpen}
          onEdit={(item) => void navigate(presetEditorRoutePath(item.preset.name))}
          onAddTo={(item, target) => void handleAddUnused(item, target)}
          onDelete={setDeletingScenarioClicked}
        />
      )}

      {showNewPreset && (
        <NewSuiteDialog
          scenarios={scenarioOptions}
          savedScenarios={savedScenarios}
          scorers={scorers}
          scorersLoading={scorersLoading}
          scorersError={scorersError}
          existingNames={new Set(library.suites.map((item) => item.suite.name))}
          onCreate={mutations.createSuite}
          onCreated={(name) => {
            closeNewPreset()
            setCardOpen(name, true)
          }}
          onDismiss={closeNewPreset}
        />
      )}
      {adding && (
        <AddSuiteScenarioDialog
          suiteName={adding.suite.name}
          scenarios={scenarioOptions}
          savedScenarios={savedScenarios}
          scorers={scorers}
          scorersLoading={scorersLoading}
          scorersError={scorersError}
          onAdd={async (scenario, retry) => {
            const outcome = await mutations.addScenario(adding, scenario, retry)
            if (outcome.status === 'done') setCardOpen(adding.suite.name, true)
            return outcome
          }}
          onDismiss={() => setAddingName(null)}
        />
      )}
      {editing && (
        <EditSuiteDialog
          suiteName={editing.suite.name}
          description={editing.suite.description ?? ''}
          onSave={async (description) => {
            setEditOpened(editing)
            setEditFailed(false)
            const outcome = await mutations.updateDescription(editing, description)
            if (outcome.status !== 'done') setEditFailed(true)
            return outcome
          }}
          onDismiss={() => {
            setEditOpened(null)
            setEditFailed(false)
          }}
        />
      )}
      <ConfirmDialog
        open={deleting !== null}
        title={`Delete ${deleting?.suite.name ?? ''}?`}
        confirmLabel="Delete"
        onConfirm={() => { if (deleting) void handleDelete(deleting) }}
        onCancel={() => setDeleting(null)}
      >
        This removes the preset. Its scenario configurations stay saved, so you can add them to another preset, and
        runs already started from it are unaffected.
      </ConfirmDialog>
      <ConfirmDialog
        open={deletingScenarioName !== null}
        title={`Delete ${deletingScenarioName ?? ''}?`}
        confirmLabel="Delete"
        confirmDisabled={deletingScenario === undefined}
        onConfirm={() => { if (deletingScenario) void handleDeleteScenario(deletingScenario) }}
        onCancel={() => setDeletingScenarioClicked(null)}
        // The row that opened it is gone when a preset now uses the scenario or it was deleted.
        onOpenerGone={() => newPresetButton.current?.focus()}
      >
        {deletingScenario
          ? 'This deletes the scenario configuration. No preset uses it.'
          : deletingScenarioChanged
            ? 'This scenario changed after you opened this. Cancel, review it, then delete it again.'
            : deletingScenarioUsers.length > 0
              ? `${deletingScenarioUsers.join(', ')} now uses this scenario, so it can't be deleted here. `
                + 'Remove it from that preset first.'
              : 'This scenario was already deleted.'}
      </ConfirmDialog>
      <ConfirmDialog
        open={sharedEdit !== null}
        title={`${sharedEdit?.presetName ?? ''} is shared`}
        confirmLabel="Edit for all presets"
        onConfirm={() => { if (sharedEdit) void navigate(presetEditorRoutePath(sharedEdit.presetName)) }}
        onCancel={() => setSharedEdit(null)}
      >
        This scenario configuration is also used in {sharedEdit?.otherSuites.join(', ')}. Your changes will apply
        to every preset that uses it.
      </ConfirmDialog>
    </div>
  )
}
