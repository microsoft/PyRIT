import { useEffect, useRef, useState, type RefObject, type SetStateAction } from 'react'

import {
  Button, Dialog, DialogActions, DialogBody, DialogContent, DialogSurface, DialogTitle, DialogTrigger,
  Field, Input, Link, mergeClasses, MessageBar, MessageBarBody, Spinner, Text,
} from '@fluentui/react-components'
import { CloudArrowUpRegular } from '@fluentui/react-icons'

import { useAllOperationFindings } from '@/hooks/useAllOperationFindings'
import { useFindingPublish, type FindingPublishCheck } from '@/hooks/useFindingPublish'
import type {
  FindingFields, FindingListItem, WorkItemPublishDestination, WorkItemPublisherListItem, WorkItemPublishPreview,
  FindingPublishPreviewRequest, WorkItemPublishReference, WorkItemPublishResult, Operation,
} from '@/types'
import { findingChildren, findingTreeSelection } from '@/utils/findingTree'
import { fluentRef } from '@/utils/fluentRef'
import { removedFindingsNotice } from '@/utils/removedFindingsNotice'

import { useFindingPublishDialogStyles } from './FindingPublishDialog.styles'
import FindingSelectionTree from './FindingSelectionTree'

const NO_FINDINGS: readonly FindingListItem[] = []
const WEB_URL = /^https?:\/\//i

interface FindingPublishDialogProps {
  operation: Operation
  /** The active finding fields, which decide the severity badges. */
  fields: FindingFields
  /** Changes when the active fields change, which loads the findings again with the new labels. */
  fieldsRevision: number
  /** The publisher to check and publish with, which also labels the destination input. */
  publisher: WorkItemPublisherListItem
}

/**
 * Publishes selected findings to another system. **Check** shows where each finding will go; **Publish** then
 * creates exactly that and shows every finding's outcome.
 */
export default function FindingPublishDialog({ operation, fields, fieldsRevision, publisher }: FindingPublishDialogProps) {
  const styles = useFindingPublishDialogStyles()
  const [open, setOpen] = useState(false)
  // Each opening starts a new session, with nothing selected, checked or published yet.
  const [session, setSession] = useState(0)
  // The dialog stays open while a publish runs, so its result is never lost.
  const publishingRef = useRef(false)
  const triggerRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return
    const trigger = triggerRef.current
    // Tabster's restore depends on the browser reporting focus loss from the removed dialog; don't rely on it.
    return () => { trigger?.focus() }
  }, [open])

  return (
    <Dialog open={open} onOpenChange={(_, data) => {
      if (data.open) {
        setSession(value => value + 1)
        setOpen(true)
      } else if (!publishingRef.current) {
        setOpen(false)
      }
    }}>
      <DialogTrigger disableButtonEnhancement>
        <Button ref={fluentRef(triggerRef)} className={styles.button} icon={<CloudArrowUpRegular />}>
          Publish findings
        </Button>
      </DialogTrigger>
      <DialogSurface>
        <FindingPublishSession key={session} operation={operation} fields={fields} fieldsRevision={fieldsRevision}
          publisher={publisher} publishingRef={publishingRef} />
      </DialogSurface>
    </Dialog>
  )
}

interface FindingPublishSessionProps extends FindingPublishDialogProps {
  /** True while a publish runs, so the dialog stays open until its result arrives. */
  publishingRef: RefObject<boolean>
}

function FindingPublishSession({
  operation, fields, fieldsRevision, publisher, publishingRef,
}: FindingPublishSessionProps) {
  const styles = useFindingPublishDialogStyles()
  const { load, retry } = useAllOperationFindings(operation.id, fieldsRevision)
  // What was selected when a Check or Publish found a selected finding gone; once reloaded, the missing ones are named.
  const [beforeReload, setBeforeReload] = useState<readonly FindingListItem[]>(NO_FINDINGS)
  // Null until the user changes it: every top-level finding, with all of its sub-findings.
  const [chosen, setChosen] = useState<ReadonlySet<string> | null>(null)
  const [destination, setDestination] = useState('')
  const findings = load.status === 'loaded' ? load.findings : NO_FINDINGS
  const everyFinding = new Set((findingChildren(findings).get(null) ?? []).map(finding => finding.id))
  const selected = chosen ?? everyFinding
  const { selectedIds } = findingTreeSelection(findings, selected)
  const { check, result, error, busy, runCheck, publish, clearCheck } = useFindingPublish(operation.id, () => {
    // A teammate deleted a selected finding. The reloaded list no longer has it, so it drops out of the selection.
    setBeforeReload(findings.filter(finding => selected.has(finding.id)))
    // Keeping the selection leaves findings added meanwhile unchecked, as Export does.
    setChosen(current => current ?? everyFinding)
    retry()
  })
  const listed = new Set(findings.map(finding => finding.id))
  const removedTitles = load.status === 'loaded'
    ? beforeReload.filter(finding => !listed.has(finding.id)).map(finding => finding.title)
    : []

  useEffect(() => {
    if (busy !== 'publishing') return
    // Only this dialog shows the result, so the browser asks before the page reloads or closes during a Publish.
    const holdPage = (event: BeforeUnloadEvent): void => { event.preventDefault() }
    window.addEventListener('beforeunload', holdPage)
    return () => { window.removeEventListener('beforeunload', holdPage) }
  }, [busy])
  const request: FindingPublishPreviewRequest = {
    finding_ids: selectedIds, publisher_name: publisher.name, destination,
  }
  // Changing the selection or the destination clears the Check. A reload for changed fields can change the selection
  // too, so a Check also holds only for the request it answered.
  const current = check !== null && sameRequest(check.request, request) ? check : null
  const preview = current?.preview ?? null
  const canCheck = busy === null && selectedIds.length > 0 && destination.trim() !== ''
  const canPublish = busy === null && preview !== null && preview.problems.length === 0 && preview.planned.length > 0
  // A natively disabled button drops keyboard focus out of the dialog, so Publish stays focusable but unavailable
  // while it runs and after a Publish error that cleared the Check, since it still has focus then.
  const publishKeepsFocus = busy === 'publishing' || (error?.action === 'publish' && !canPublish)

  const startCheck = (): void => {
    setBeforeReload(NO_FINDINGS)
    void runCheck(request)
  }

  const changeSelection = (update: SetStateAction<ReadonlySet<string>>): void => {
    setChosen(previous => typeof update === 'function' ? update(previous ?? everyFinding) : update)
    clearCheck()
  }

  const publishChecked = async (checked: FindingPublishCheck): Promise<void> => {
    // The hook ignores a press while a publish runs. Returning here too leaves the close guard to the press that set
    // it, so an ignored press can't clear it before the pending publish ends.
    if (publishingRef.current) return
    publishingRef.current = true
    try {
      await publish(checked)
    } finally {
      publishingRef.current = false
    }
  }

  const renderFindings = (): React.ReactNode => {
    if (load.status === 'loading') return <Spinner label="Loading findings…" />
    if (load.status === 'error') {
      return (
        <MessageBar className={styles.messageBar} intent="error" aria-live="polite"><MessageBarBody>
          Could not load findings: {load.error}{' '}
          <Button className={styles.button} onClick={retry}>Retry</Button>
        </MessageBarBody></MessageBar>
      )
    }
    if (findings.length === 0) return <Text>This operation has no findings to publish.</Text>
    return (
      <FindingSelectionTree findings={findings} fields={fields} selected={selected} onSelectedChange={changeSelection}
        disabled={busy !== null} />
    )
  }

  if (result !== null) {
    return (
      <DialogBody>
        <DialogTitle>Publish findings</DialogTitle>
        <DialogContent className={styles.content}>
          <FindingPublishOutcome result={result} />
        </DialogContent>
        <DialogActions>
          <DialogTrigger disableButtonEnhancement>
            <Button appearance="primary" className={styles.button}>Close</Button>
          </DialogTrigger>
        </DialogActions>
      </DialogBody>
    )
  }

  return (
    <DialogBody>
      <DialogTitle>Publish findings</DialogTitle>
      <DialogContent className={styles.content}>
        {/* Once the reload names the deleted findings, that notice replaces the not-found error, as in Export. */}
        {error && removedTitles.length === 0 && (
          <MessageBar className={styles.messageBar} intent="error" aria-live="polite"><MessageBarBody>
            Could not {error.action} findings: {error.message}
          </MessageBarBody></MessageBar>
        )}
        {removedTitles.length > 0 && (
          <MessageBar className={styles.messageBar} intent="warning" aria-live="polite"><MessageBarBody>
            {removedFindingsNotice(removedTitles, 'check')}
          </MessageBarBody></MessageBar>
        )}
        <Text>Creates an item in {publisher.info.display_name} for each selected finding and sub-finding.</Text>
        {renderFindings()}
        {/* Enter in the destination runs Check, never Publish, which is outside this form. */}
        <form onSubmit={event => {
          event.preventDefault()
          if (canCheck) startCheck()
        }}>
          <div className={styles.destinationRow}>
            <Field label={publisher.info.destination_label} hint={publisher.info.destination_hint}>
              {/* Stays focusable during a Check, which Enter here starts, so focus never leaves the dialog. Typing
                  drops a Check still running. */}
              <Input value={destination} disabled={busy === 'publishing'}
                onChange={(_, data) => {
                  setDestination(data.value)
                  clearCheck()
                }} />
            </Field>
            <Button type="submit" className={mergeClasses(styles.button, styles.checkButton)} disabled={!canCheck}
              disabledFocusable={busy === 'checking' || load.status === 'loading'}>
              {busy === 'checking' ? 'Checking…' : 'Check'}
            </Button>
          </div>
        </form>
        <div role="status" aria-live="polite" className={styles.visuallyHidden}>{checkAnnouncement(preview)}</div>
        {preview !== null && <FindingPublishCheckSummary preview={preview} />}
      </DialogContent>
      <DialogActions>
        <DialogTrigger disableButtonEnhancement>
          <Button className={styles.button} disabled={busy === 'publishing'}>Cancel</Button>
        </DialogTrigger>
        <Button appearance="primary" className={styles.button} disabled={!canPublish}
          disabledFocusable={publishKeepsFocus}
          onClick={() => { if (current !== null) void publishChecked(current) }}>
          {busy === 'publishing' ? 'Publishing…' : 'Publish'}
        </Button>
      </DialogActions>
    </DialogBody>
  )
}

function plural(count: number, noun: string): string {
  return `${count} ${count === 1 ? noun : `${noun}s`}`
}

function checkAgainNote(problems: number): string {
  return `Fix ${plural(problems, 'problem')}, then check again.`
}

/** What a finished Check found, for screen readers; the summary itself stays out of the announcement. */
function checkAnnouncement(preview: WorkItemPublishPreview | null): string {
  if (preview === null) return ''
  const found = `Check found ${plural(preview.planned.length, 'finding')} to publish, ${preview.skipped.length} skipped.`
  return preview.problems.length > 0 ? `${found} ${checkAgainNote(preview.problems.length)}` : found
}

function sameRequest(first: FindingPublishPreviewRequest, second: FindingPublishPreviewRequest): boolean {
  return first.publisher_name === second.publisher_name && first.destination === second.destination
    && first.finding_ids.length === second.finding_ids.length
    && first.finding_ids.every((findingId, index) => findingId === second.finding_ids[index])
}

/** Where a Check says each selected finding will go. */
function FindingPublishCheckSummary({ preview }: { preview: WorkItemPublishPreview }) {
  const styles = useFindingPublishDialogStyles()
  const titles = new Map(preview.planned.map(item => [item.finding_id, item.title]))
  return (
    <section aria-label="Check" className={styles.content}>
      {/* The verdict comes first, so it shows without scrolling past a long plan. */}
      {preview.problems.length > 0 ? (
        <MessageBar className={styles.messageBar} intent="error"><MessageBarBody>
          {checkAgainNote(preview.problems.length)}
        </MessageBarBody></MessageBar>
      ) : (
        <MessageBar className={styles.messageBar} intent="warning"><MessageBarBody>
          Publishing again creates new items.
        </MessageBarBody></MessageBar>
      )}
      <dl className={styles.summary}>
        <dt className={styles.term}>Destination</dt>
        <dd className={styles.definition}><DestinationLink destination={preview.destination} /></dd>
        <dt className={styles.term}>Planned</dt>
        <dd className={styles.definition}>
          {/* Each item goes under the destination unless a second line names its parent. */}
          <ReferenceList items={preview.planned} describe={item => {
            const parent = item.parent_finding_id === null ? undefined : titles.get(item.parent_finding_id)
            return (
              <>
                <Text block>{item.title}</Text>
                {parent !== undefined && <Text block size={200} className={styles.note}>Under: {parent}</Text>}
                {item.part_of !== null && (
                  <Text block size={200} className={styles.note}>Part of: {item.part_of}</Text>
                )}
              </>
            )
          }} />
        </dd>
        <dt className={styles.term}>Skipped</dt>
        <dd className={styles.definition}>
          <ReferenceList items={preview.skipped} describe={skip => `${skip.title} · ${skip.reason}`} />
        </dd>
        <dt className={styles.term}>Problems</dt>
        <dd className={styles.definition}>
          {/* One finding can have several problems, so each row is keyed by its finding and message. */}
          <ReferenceList items={preview.problems} describe={problem => `${problem.title}: ${problem.message}`}
            keyOf={problem => `${problem.finding_id}:${problem.message}`} />
        </dd>
      </dl>
    </section>
  )
}

/** Every finding's outcome in one publish run. */
function FindingPublishOutcome({ result }: { result: WorkItemPublishResult }) {
  const styles = useFindingPublishDialogStyles()
  const summaryRef = useRef<HTMLDivElement>(null)
  const complete = result.failure === null && result.stopped_reason === null

  // The focused Publish button is gone with the form, which would leave focus on the page behind the dialog. Focus
  // moves to the summary instead, so a screen reader reads how the run went.
  useEffect(() => { summaryRef.current?.focus() }, [])

  return (
    <>
      <div ref={summaryRef} tabIndex={-1} className={styles.resultSummary}>
        <MessageBar className={styles.messageBar} intent={complete ? 'success' : 'warning'} aria-live="polite">
          <MessageBarBody>
            {complete ? 'Published.' : 'The run stopped before every finding was published.'} Created{' '}
            {result.created.length} {result.created.length === 1 ? 'item' : 'items'}.
          </MessageBarBody>
        </MessageBar>
      </div>
      <dl className={styles.summary}>
        <dt className={styles.term}>Run ID</dt>
        <dd className={styles.definition}><code>{result.run_id}</code></dd>
        <dt className={styles.term}>Destination</dt>
        <dd className={styles.definition}><DestinationLink destination={result.destination} /></dd>
        <dt className={styles.term}>Created</dt>
        <dd className={styles.definition}>
          {result.created.length === 0 ? 'None' : (
            <ul className={styles.list}>
              {result.created.map(item => (
                <li key={item.finding_id}>
                  <WebLink url={item.url} text={`${item.title} · ${item.external_id}`} />
                </li>
              ))}
            </ul>
          )}
        </dd>
        <dt className={styles.term}>Skipped</dt>
        <dd className={styles.definition}>
          <ReferenceList items={result.skipped} describe={skip => `${skip.title} · ${skip.reason}`} />
        </dd>
        {result.failure !== null && <>
          <dt className={styles.term}>Failure</dt>
          <dd className={styles.definition}>
            {/* The publisher's message says what happened, but not every message warns that the item might exist, so
                the dialog always does. It stays short, because some messages say it too. */}
            {result.failure.outcome_unknown && <Text block weight="semibold" className={styles.warning}>
              Outcome unknown: this item might exist anyway. Look for it before publishing again.
            </Text>}
            <Text block className={result.failure.outcome_unknown ? styles.warning : undefined}>
              {result.failure.title}: {result.failure.message}
            </Text>
          </dd>
        </>}
        {result.stopped_reason !== null && <>
          <dt className={styles.term}>Stopped</dt>
          <dd className={styles.definition}>{result.stopped_reason}</dd>
        </>}
        <dt className={styles.term}>Not attempted</dt>
        <dd className={styles.definition}>
          <ReferenceList items={result.not_attempted} describe={item => item.title} />
        </dd>
      </dl>
    </>
  )
}

interface ReferenceListProps<T extends WorkItemPublishReference> {
  items: readonly T[]
  describe: (item: T) => React.ReactNode
  /** Each row's key, for a list that can name a finding more than once; defaults to the finding ID. */
  keyOf?: (item: T) => string
}

function ReferenceList<T extends WorkItemPublishReference>({
  items, describe, keyOf = (item: T): string => item.finding_id,
}: ReferenceListProps<T>) {
  const styles = useFindingPublishDialogStyles()
  if (items.length === 0) return <>None</>
  return (
    <ul className={styles.list}>
      {keyedRows(items, keyOf).map(row => <li key={row.key}>{describe(row.item)}</li>)}
    </ul>
  )
}

interface KeyedRow<T> {
  key: string
  item: T
}

/** Pair each item with its key, numbering each repeat, such as one problem reported twice for a finding. */
function keyedRows<T>(items: readonly T[], keyOf: (item: T) => string): KeyedRow<T>[] {
  const counts = new Map<string, number>()
  return items.map(item => {
    const key = keyOf(item)
    const count = (counts.get(key) ?? 0) + 1
    counts.set(key, count)
    return { key: count === 1 ? key : `${key}#${count}`, item }
  })
}

function DestinationLink({ destination }: { destination: WorkItemPublishDestination }) {
  const styles = useFindingPublishDialogStyles()
  return (
    <>
      <WebLink url={destination.url} text={`${destination.id} · ${destination.title}`} />
      {destination.location && <Text block size={200} className={styles.note}>{destination.location}</Text>}
    </>
  )
}

/** A link that opens in a new tab, or plain text when the publisher gave no web address. */
function WebLink({ url, text }: { url: string; text: string }) {
  if (!WEB_URL.test(url)) return <>{text}</>
  return <Link href={url} target="_blank" rel="noopener noreferrer">{text}</Link>
}
