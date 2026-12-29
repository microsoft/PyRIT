import { useEffect, useState } from 'react'

import { Badge, Button, MessageBar, MessageBarBody, Spinner, Text } from '@fluentui/react-components'
import { ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'

import { operationsApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { FindingFields, FindingListItem } from '@/types'
import { subFindingNumbers } from '@/utils/findingTree'

import FindingCardContent from './FindingCardContent'
import FindingEvidenceList from './FindingEvidenceList'
import FindingPathsPanel from './FindingPathsPanel'
import FindingSeverityBadge from './FindingSeverityBadge'
import { useFindingTreeItemStyles } from './FindingTreeItem.styles'
import { useOperationsStyles } from './Operations.styles'

const CHILD_PAGE_SIZE = 100
// The page's Findings section is an h2, so findings start at h3 and sub-findings nest until the deepest heading.
const HEADINGS = ['h3', 'h4', 'h5', 'h6'] as const

/** What the page does when an operator acts on a finding in the tree. */
export interface FindingTreeActions {
  onToggle: (findingId: string) => void
  onEdit: (finding: FindingListItem, parentTitle: string | undefined, trigger: HTMLElement) => void
  onAddSubFinding: (parent: FindingListItem, trigger: HTMLElement) => void
  onDelete: (finding: FindingListItem, trigger: HTMLElement) => void
  onEditPaths: (parent: FindingListItem, parentNumber: string, subFindings: FindingListItem[], trigger: HTMLElement) => void
  onEvidenceDetached: () => void
}

interface FindingTreeItemProps {
  operationId: string
  finding: FindingListItem
  /** The active finding fields, which decide the severity badges. */
  fields: FindingFields
  /** The finding's number in the exported report: 1, 2, … for top-level findings, 1.1, 1.2, … below them. */
  number: string
  depth: number
  /** The parent's title, when this is a sub-finding. */
  parentTitle?: string
  /** Changes whenever findings or the finding fields change, so expanded sub-findings reload. */
  revision: number
  /** Changes when the page refreshes itself, so expanded sub-findings are read again while they stay on screen. */
  refreshRevision: number
  expanded: ReadonlySet<string>
  actions: FindingTreeActions
}

type ChildrenLoad =
  | { key: string; status: 'loaded'; children: FindingListItem[]; refreshError?: string }
  | { key: string; status: 'error'; error: string }

/** One finding, its evidence and actions, and its sub-findings and paths when expanded. */
export default function FindingTreeItem({
  operationId, finding, fields, number, depth, parentTitle, revision, refreshRevision, expanded, actions,
}: FindingTreeItemProps) {
  const styles = useOperationsStyles()
  const treeStyles = useFindingTreeItemStyles()
  const Heading = HEADINGS[Math.min(depth, HEADINGS.length - 1)] ?? 'h6'
  const isExpanded = expanded.has(finding.id)
  const childCount = finding.child_count
  return (
    <li className={styles.item}>
      <div className={treeStyles.titleRow}>
        <Text className={treeStyles.number}>{number}</Text>
        <Heading className={styles.title}>{finding.title}</Heading>
      </div>
      <div className={styles.metadata}>
        <FindingSeverityBadge fields={fields} severity={finding.severity} />
        {!finding.demonstrated && (
          <Badge className={treeStyles.badge} appearance="outline" color="warning">Not demonstrated</Badge>
        )}
        <time dateTime={finding.created_at}>{new Date(finding.created_at).toLocaleString()}</time>
      </div>
      <FindingCardContent finding={finding} />
      <FindingEvidenceList operationId={operationId} findingId={finding.id} count={finding.evidence_count}
        onDetached={actions.onEvidenceDetached} actions={<>
          <Button className={styles.button} aria-label={`Edit finding: ${finding.title}`}
            onClick={event => { actions.onEdit(finding, parentTitle, event.currentTarget) }}>Edit</Button>
          <Button className={styles.button} aria-label={`Add sub-finding: ${finding.title}`}
            onClick={event => { actions.onAddSubFinding(finding, event.currentTarget) }}>Add sub-finding</Button>
          <Button className={styles.button} aria-label={`Delete finding: ${finding.title}`}
            onClick={event => { actions.onDelete(finding, event.currentTarget) }}>Delete</Button>
        </>} />
      {childCount > 0 && (
        <Button className={treeStyles.toggle} aria-expanded={isExpanded}
          aria-label={`Sub-findings (${childCount}): ${finding.title}`}
          icon={isExpanded ? <ChevronDownRegular /> : <ChevronRightRegular />}
          onClick={() => { actions.onToggle(finding.id) }}>Sub-findings ({childCount})</Button>
      )}
      {childCount > 0 && isExpanded && (
        <FindingChildren operationId={operationId} parent={finding} fields={fields} parentNumber={number} depth={depth + 1}
          revision={revision} refreshRevision={refreshRevision} expanded={expanded} actions={actions} />
      )}
    </li>
  )
}

interface FindingChildrenProps {
  operationId: string
  parent: FindingListItem
  fields: FindingFields
  parentNumber: string
  depth: number
  revision: number
  refreshRevision: number
  expanded: ReadonlySet<string>
  actions: FindingTreeActions
}

/** A finding's paths and every one of its direct sub-findings, which the paths choose their steps from. */
function FindingChildren({
  operationId, parent, fields, parentNumber, depth, revision, refreshRevision, expanded, actions,
}: FindingChildrenProps) {
  const treeStyles = useFindingTreeItemStyles()
  const [retry, setRetry] = useState(0)
  const [load, setLoad] = useState<ChildrenLoad | null>(null)
  const requestKey = JSON.stringify([operationId, parent.id, revision, retry])

  useEffect(() => {
    let ignore = false
    const loadAllPages = async (): Promise<FindingListItem[] | null> => {
      const loaded = new Map<string, FindingListItem>()
      const seenOffsets = new Set<number>()
      let offset: number | null = 0
      while (offset !== null) {
        // A repeated offset means the server is not advancing the page; fetching it again would loop forever.
        if (seenOffsets.has(offset)) throw new Error('The sub-findings page offset did not advance.')
        seenOffsets.add(offset)
        const page = await operationsApi.listFindings(operationId, {
          limit: CHILD_PAGE_SIZE, offset, parent_finding_id: parent.id,
        })
        if (ignore) return null
        // A sub-finding added while pages load shifts later pages, so a page can repeat an earlier one.
        for (const child of page.items) {
          if (!loaded.has(child.id)) loaded.set(child.id, child)
        }
        offset = page.has_more ? page.next_offset : null
      }
      return [...loaded.values()]
    }
    loadAllPages()
      .then(children => { if (children !== null) setLoad({ key: requestKey, status: 'loaded', children }) })
      .catch((cause: unknown) => {
        if (ignore) return
        const { detail } = toApiError(cause)
        setLoad((loaded: ChildrenLoad | null) => loaded?.key === requestKey && loaded.status === 'loaded'
          ? { ...loaded, refreshError: detail } : { key: requestKey, status: 'error', error: detail })
      })
    return () => { ignore = true }
  }, [operationId, parent.id, requestKey, refreshRevision])

  const current = load?.key === requestKey ? load : null
  // The server lists sub-findings in report order, so their positions are their report numbers.
  const numbers = current?.status === 'loaded' ? subFindingNumbers(parentNumber, current.children) : new Map<string, string>()
  return (
    <div role="region" aria-label={`Sub-findings of ${parent.title}`} className={treeStyles.children}>
      {current === null ? <Spinner size="small" label="Loading sub-findings…" /> : current.status === 'error' ? (
        <MessageBar intent="error"><MessageBarBody>
          Could not load sub-findings: {current.error}{' '}
          <Button className={treeStyles.button} onClick={() => { setRetry(value => value + 1) }}>Retry sub-findings</Button>
        </MessageBarBody></MessageBar>
      ) : (
        <>
          {current.refreshError && <MessageBar intent="error"><MessageBarBody>
            Could not refresh these sub-findings: {current.refreshError}
          </MessageBarBody></MessageBar>}
          <FindingPathsPanel parent={parent} subFindings={current.children} numbers={numbers}
            onEdit={trigger => { actions.onEditPaths(parent, parentNumber, current.children, trigger) }} />
          <ul className={treeStyles.childList}>
            {current.children.map(child => (
              <FindingTreeItem key={child.id} operationId={operationId} finding={child} fields={fields}
                number={numbers.get(child.id) ?? ''} depth={depth}
                parentTitle={parent.title} revision={revision} refreshRevision={refreshRevision}
                expanded={expanded} actions={actions} />
            ))}
          </ul>
        </>
      )}
    </div>
  )
}
