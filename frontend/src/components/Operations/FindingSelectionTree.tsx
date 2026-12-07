import { useId, type Dispatch, type SetStateAction } from 'react'

import { Checkbox, Text } from '@fluentui/react-components'

import type { FindingFields, FindingListItem } from '@/types'
import { findingDescendantIds, findingTreeSelection, flattenFindingTree } from '@/utils/findingTree'

import { findingIndent, useFindingSelectionTreeStyles } from './FindingSelectionTree.styles'
import FindingSeverityBadge from './FindingSeverityBadge'

const NO_SELECTION: ReadonlySet<string> = new Set()

interface FindingSelectionTreeProps {
  /** Every finding of the operation, in listing order. */
  findings: readonly FindingListItem[]
  /** The active finding fields, which decide the severity badges. */
  fields: FindingFields
  /** The findings the user chose. A chosen finding includes all of its sub-findings. */
  selected: ReadonlySet<string>
  onSelectedChange: Dispatch<SetStateAction<ReadonlySet<string>>>
  disabled: boolean
}

/**
 * A "Select all" box and every finding as a checkbox, sub-findings indented under their parents. Choosing a finding
 * includes its sub-findings, which then show as checked and can't be unchecked alone.
 */
export default function FindingSelectionTree({
  findings, fields, selected, onSelectedChange, disabled,
}: FindingSelectionTreeProps) {
  const styles = useFindingSelectionTreeStyles()
  const rowId = useId()
  const { children, roots, implied, included, allSelected } = findingTreeSelection(findings, selected)
  const selectAllChecked = allSelected ? true : included.length === 0 ? false : 'mixed'
  const titles = new Map(findings.map(finding => [finding.id, finding.title]))

  const toggle = (findingId: string, checked: boolean): void => {
    onSelectedChange(current => {
      const next = new Set(current)
      if (checked) {
        next.add(findingId)
        // Its sub-findings are now included with it, so they no longer need their own selection.
        for (const descendant of findingDescendantIds(children, findingId)) next.delete(descendant)
      } else {
        next.delete(findingId)
      }
      return next
    })
  }

  // One flat list in tree order: nesting elements per level would recurse once per level of a deep decomposition.
  return (
    <>
      <Checkbox label="Select all" checked={selectAllChecked} disabled={disabled}
        onChange={() => { onSelectedChange(allSelected ? NO_SELECTION : new Set(roots.map(finding => finding.id))) }} />
      <ul className={styles.list}>
        {flattenFindingTree(findings).map(({ finding, depth }) => {
          const createdId = `${rowId}-${finding.id}-created`
          const relationId = `${rowId}-${finding.id}-relation`
          const isImplied = implied.has(finding.id)
          const parentTitle = depth > 0 && finding.parent_finding_id ? titles.get(finding.parent_finding_id) : undefined
          return (
            <li key={finding.id} className={styles.row} style={findingIndent(depth)}>
              <Checkbox className={styles.checkbox} label={{ children: finding.title, className: styles.label }}
                aria-describedby={parentTitle === undefined ? createdId : `${relationId} ${createdId}`}
                checked={selected.has(finding.id) || isImplied} disabled={disabled || isImplied}
                onChange={(_, data) => { toggle(finding.id, data.checked === true) }} />
              <FindingSeverityBadge fields={fields} severity={finding.severity} />
              {parentTitle !== undefined && <span id={relationId} className={styles.visuallyHidden}>
                {isImplied ? 'Included with' : 'Sub-finding of'} “{parentTitle}”
              </span>}
              <Text size={200} className={styles.created}>
                <time id={createdId} dateTime={finding.created_at}>
                  {new Date(finding.created_at).toLocaleString()}
                </time>
              </Text>
            </li>
          )
        })}
      </ul>
    </>
  )
}
