import { useLayoutEffect, useRef, useState } from 'react'

import DeleteEntryButton from '@/components/Registry/DeleteEntryButton'
import type { RegistryRecipeKind, RestoreFailure } from '@/types'

import { useRestoreFailuresStyles } from './RestoreFailures.styles'

const KIND_LABELS: Record<RegistryRecipeKind, string> = {
  targets: 'Target',
  converters: 'Converter',
  scorers: 'Scorer',
  techniques: 'Technique',
}

function describeFailure(failure: RestoreFailure): string {
  const subject = failure.name === null ? `Saved ${failure.kind}` : `${KIND_LABELS[failure.kind]} ${failure.name}`
  // The message usually names the entry it depends on already.
  const dependency = failure.dependency && !failure.message.includes(`'${failure.dependency.name}'`)
    ? ` (${KIND_LABELS[failure.dependency.kind].toLowerCase()} ${failure.dependency.name})`
    : ''
  return `${subject}: ${failure.message}${dependency}`
}

interface RestoreFailuresProps {
  failures: RestoreFailure[]
  /** Moves the keyboard on once no other listed entry can be deleted, since the list is about to go. */
  onLastDeleted: () => void
}

function keyOf(failure: RestoreFailure): string {
  return `${failure.kind}/${failure.name ?? ''}`
}

export default function RestoreFailures({ failures, onLastDeleted }: RestoreFailuresProps) {
  const styles = useRestoreFailuresStyles()
  const buttons = useRef(new Map<string, HTMLButtonElement>())
  // The Delete buttons to hand the keyboard to after a delete, nearest first. It's honoured in the commit that closes
  // the dialog, before the runtime status is read again and the deleted entry leaves the list.
  const [focusRequest, setFocusRequest] = useState<{ candidates: string[] } | null>(null)
  useLayoutEffect(() => {
    if (!focusRequest) return
    for (const key of focusRequest.candidates) {
      const button = buttons.current.get(key)
      if (button?.isConnected) {
        button.focus()
        return
      }
    }
    onLastDeleted()
  }, [focusRequest, onLastDeleted])

  const handleDeleted = (index: number) => {
    const named = failures.flatMap((failure, position) => (failure.name === null ? [] : [{ position, key: keyOf(failure) }]))
    const after = named.filter(({ position }) => position > index).map(({ key }) => key)
    const before = named.filter(({ position }) => position < index).map(({ key }) => key).reverse()
    setFocusRequest({ candidates: [...after, ...before] })
  }

  return (
    <div
      role="region"
      aria-label="Saved entries that couldn't be restored"
      // Focusable so a long list can be scrolled from the keyboard.
      tabIndex={0}
      className={styles.list}
    >
      <ul>
        {failures.map((failure, index) => (
          <li key={keyOf(failure)}>
            {describeFailure(failure)}
            {failure.name !== null && (
              <DeleteEntryButton
                kind={failure.kind}
                name={failure.name}
                restoreFailure={failure}
                className={styles.delete}
                buttonRef={(button: HTMLButtonElement | null) => {
                  if (button) buttons.current.set(keyOf(failure), button)
                  else buttons.current.delete(keyOf(failure))
                }}
                // The runtime status is read again every second, so a deleted entry leaves the list on its own.
                onDeleted={() => handleDeleted(index)}
              />
            )}
          </li>
        ))}
      </ul>
    </div>
  )
}
