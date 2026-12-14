import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { Ref } from 'react'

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
  Spinner,
  Text,
  mergeClasses,
  useMergedRefs,
} from '@fluentui/react-components'
import { DeleteRegular } from '@fluentui/react-icons'

import { convertersApi, savedEntriesApi, scorersApi, targetsApi, techniquesApi } from '@/services/api'
import { isEntryChangedError, toApiError } from '@/services/errors'
import { fluentRef } from '@/utils/fluentRef'
import type { RegistryEntryOrigin, RegistryRecipeKind, RestoreFailure } from '@/types'

import { useDeleteEntryStyles } from './DeleteEntryButton.styles'

const SINGULAR: Record<RegistryRecipeKind, string> = {
  targets: 'target',
  converters: 'converter',
  scorers: 'scorer',
  techniques: 'technique',
}

/** What deleting does, by where the entry comes from. */
const WARNINGS: Record<RegistryEntryOrigin, string> = {
  saved: "It's deleted for everyone and doesn't come back after the backend restarts.",
  configuration:
    "An initializer registered it, so it's removed for everyone and comes back when PyRIT is reinitialized or the "
    + 'backend restarts.',
  temporary: "It's temporary, so it's removed for everyone who can use it and doesn't come back.",
}

/** What deleting does to a saved file the runtime couldn't restore, after the runtime's reason. */
const RESTORE_FAILURE_RESULT = "Deleting removes its saved file, so it can't be restored later."

interface LoadedEntry {
  origin?: RegistryEntryOrigin | null
  identifier: { hash: string }
}

const ENTRY_APIS: Record<RegistryRecipeKind, {
  get: (name: string) => Promise<LoadedEntry>
  remove: (name: string, expectedHash: string) => Promise<void>
}> = {
  targets: { get: (name) => targetsApi.getTarget(name), remove: (name, hash) => targetsApi.deleteTarget(name, hash) },
  converters: {
    get: (name) => convertersApi.getConverter(name),
    remove: (name, hash) => convertersApi.deleteConverter(name, hash),
  },
  scorers: { get: (name) => scorersApi.getScorer(name), remove: (name, hash) => scorersApi.deleteScorer(name, hash) },
  techniques: {
    get: (name) => techniquesApi.getTechnique(name),
    remove: (name, hash) => techniquesApi.deleteTechnique(name, hash),
  },
}

interface DeleteEntryDialogProps {
  kind: RegistryRecipeKind
  name: string
  restoreFailure?: RestoreFailure | undefined
  onClose: () => void
  onDeleted: () => void
}

// A refused delete answers the click on Delete, so it takes the keyboard, as a refused create does. Each refusal is a
// new object, so the same message twice is focused twice.
interface DeleteFailure {
  message: string
  // An entry that changed since it was read can be looked at again, which also gives its new identity.
  changed: boolean
}

function DeleteEntryDialog({ kind, name, restoreFailure, onClose, onDeleted }: DeleteEntryDialogProps) {
  const styles = useDeleteEntryStyles()
  const singular = SINGULAR[kind]
  const [entry, setEntry] = useState<LoadedEntry | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [failure, setFailure] = useState<DeleteFailure | null>(null)
  const [deleting, setDeleting] = useState(false)
  const [reads, setReads] = useState(0)
  const failureRef = useRef<HTMLDivElement>(null)
  const cancelRef = useRef<HTMLButtonElement>(null)
  const changed = failure?.changed ?? false

  useEffect(() => {
    if (restoreFailure) return
    let cancelled = false
    ENTRY_APIS[kind].get(name)
      .then((loaded) => { if (!cancelled) setEntry(loaded) })
      .catch((error: unknown) => { if (!cancelled) setLoadError(toApiError(error).detail) })
    return () => { cancelled = true }
  }, [kind, name, restoreFailure, reads])

  // Hand the keyboard to a refusal once React has committed it, as the create dialogs do.
  useEffect(() => {
    if (failure) failureRef.current?.focus()
  }, [failure])

  const readAgain = () => {
    // Look again goes away with the refusal it answers, so the keyboard moves to Cancel first.
    cancelRef.current?.focus()
    setEntry(null)
    setLoadError(null)
    setFailure(null)
    setReads((count) => count + 1)
  }

  const remove = async () => {
    setDeleting(true)
    setFailure(null)
    try {
      if (restoreFailure) await savedEntriesApi.delete(kind, name, restoreFailure.version)
      else if (entry) await ENTRY_APIS[kind].remove(name, entry.identifier.hash)
      onDeleted()
    } catch (error) {
      const apiError = toApiError(error)
      setFailure({ message: apiError.detail, changed: isEntryChangedError(apiError) })
    } finally {
      setDeleting(false)
    }
  }

  const ready = restoreFailure !== undefined || entry !== null
  return (
    <Dialog open onOpenChange={(_, data) => { if (!data.open && !deleting) onClose() }}>
      <DialogSurface>
        <DialogBody>
          <DialogTitle>{`Delete ${singular} '${name}'?`}</DialogTitle>
          <DialogContent className={styles.content}>
            {!ready && !loadError && <Spinner size="tiny" label={`Loading ${singular}...`} />}
            {loadError && (
              <div role="alert">
                <MessageBar intent="error"><MessageBarBody>{loadError}</MessageBarBody></MessageBar>
              </div>
            )}
            {restoreFailure
              ? (
                <>
                  <Text>{restoreFailure.message}</Text>
                  <Text>{RESTORE_FAILURE_RESULT}</Text>
                </>
              )
              : entry && <Text>{WARNINGS[entry.origin ?? 'temporary']}</Text>}
            {failure && (
              <MessageBar intent="error">
                <MessageBarBody ref={fluentRef(failureRef)} tabIndex={-1} role="alert">{failure.message}</MessageBarBody>
              </MessageBar>
            )}
          </DialogContent>
          <DialogActions>
            {/* Focusable while unavailable, so the button that started a delete keeps the keyboard while it runs. */}
            {changed && !restoreFailure && (
              <Button disabledFocusable={deleting} onClick={readAgain}>Look again</Button>
            )}
            <Button ref={fluentRef(cancelRef)} disabledFocusable={deleting} onClick={onClose}>Cancel</Button>
            <Button appearance="primary" disabledFocusable={!ready || deleting || changed} onClick={() => void remove()}>
              {deleting ? 'Deleting...' : 'Delete'}
            </Button>
          </DialogActions>
        </DialogBody>
      </DialogSurface>
    </Dialog>
  )
}

interface DeleteEntryButtonProps {
  kind: RegistryRecipeKind
  name: string
  /** Called once the entry is deleted, so the list can be loaded again and focus moved off its row. */
  onDeleted: () => void
  /** Delete the saved file of an entry the runtime lists as failed to restore, instead of a registered entry. */
  restoreFailure?: RestoreFailure | undefined
  /** Show only the icon, for a row's actions column. */
  iconOnly?: boolean
  className?: string
  /** The button, for a list that moves the keyboard to another row's button after a delete. */
  buttonRef?: Ref<HTMLButtonElement> | undefined
}

/** A button that deletes a registry entry of any origin, after a dialog that says what deleting it does. */
export default function DeleteEntryButton({
  kind, name, onDeleted, restoreFailure, iconOnly = false, className, buttonRef: outerButtonRef,
}: DeleteEntryButtonProps) {
  const styles = useDeleteEntryStyles()
  const [open, setOpen] = useState(false)
  // A fresh request per dismissal. It's honoured in the commit that unmounts the dialog, so the keyboard goes
  // straight back to this button rather than through <body>.
  const [focusRequest, setFocusRequest] = useState<object | null>(null)
  const buttonRef = useRef<HTMLButtonElement>(null)
  const mergedButtonRef = useMergedRefs(buttonRef, outerButtonRef)
  useLayoutEffect(() => {
    if (focusRequest) buttonRef.current?.focus()
  }, [focusRequest])
  return (
    <>
      <Button
        ref={fluentRef(mergedButtonRef)}
        className={mergeClasses(iconOnly && styles.iconOnly, className)}
        appearance="subtle"
        size="small"
        icon={<DeleteRegular />}
        aria-label={`Delete ${SINGULAR[kind]} ${name}`}
        onClick={() => setOpen(true)}
      >
        {iconOnly ? undefined : 'Delete'}
      </Button>
      {open && (
        <DeleteEntryDialog
          kind={kind}
          name={name}
          restoreFailure={restoreFailure}
          onClose={() => {
            setOpen(false)
            setFocusRequest({})
          }}
          onDeleted={() => {
            setOpen(false)
            onDeleted()
          }}
        />
      )}
    </>
  )
}
