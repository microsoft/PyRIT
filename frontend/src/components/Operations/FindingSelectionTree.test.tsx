import { useState } from 'react'

import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { DEFAULT_FINDING_FIELDS_FIXTURE } from '@/test-utils/findingFieldsFixtures'
import type { FindingListItem } from '@/types'
import FindingSelectionTree from './FindingSelectionTree'

function finding(index: number, overrides: Partial<FindingListItem> = {}): FindingListItem {
  return {
    id: `finding-${index}`, operation_id: 'operation-1', title: `Finding ${index}`, severity: 'moderate',
    field_values: {}, created_at: `2026-12-01T12:0${index}:00Z`, evidence_count: 0, rows: [], retired: [],
    parent_finding_id: null, demonstrated: true, paths: [], child_count: 0, ...overrides,
  }
}

const PARENT = finding(1, { title: 'Parent' })
const CHILD = finding(2, { title: 'Child', parent_finding_id: PARENT.id })
const GRANDCHILD = finding(3, { title: 'Grandchild', parent_finding_id: CHILD.id })
const OTHER = finding(4, { title: 'Other' })
const FINDINGS = [PARENT, OTHER, GRANDCHILD, CHILD]

function Harness({ initial, disabled = false }: { initial: ReadonlySet<string>; disabled?: boolean }) {
  const [selected, setSelected] = useState(initial)
  return (
    <FluentProvider theme={webLightTheme}>
      <FindingSelectionTree findings={FINDINGS} fields={DEFAULT_FINDING_FIELDS_FIXTURE} selected={selected}
        onSelectedChange={setSelected} disabled={disabled} />
      <output aria-label="Selected">{[...selected].sort().join(',')}</output>
    </FluentProvider>
  )
}

describe('FindingSelectionTree', () => {
  it('lists sub-findings under their parents, naming each parent for screen readers', () => {
    render(<Harness initial={new Set()} />)

    const rows = screen.getAllByRole('listitem').map(item => item.textContent ?? '')
    expect(rows.map(row => row.split('Moderate')[0])).toEqual(['Parent', 'Child', 'Grandchild', 'Other'])
    expect(screen.getByRole('checkbox', { name: 'Child' })).toHaveAccessibleDescription(/Sub-finding of “Parent”/)
  })

  it('includes every sub-finding of a chosen finding, which then can’t be unchecked alone', async () => {
    const user = userEvent.setup()
    render(<Harness initial={new Set([CHILD.id])} />)

    await user.click(screen.getByRole('checkbox', { name: 'Parent' }))

    expect(screen.getByRole('checkbox', { name: 'Child' })).toBeChecked()
    expect(screen.getByRole('checkbox', { name: 'Child' })).toBeDisabled()
    expect(screen.getByRole('checkbox', { name: 'Grandchild' })).toBeChecked()
    expect(screen.getByRole('checkbox', { name: 'Grandchild' })).toHaveAccessibleDescription(/Included with “Child”/)
    // The parent now includes the child, so the child's own choice is dropped.
    expect(screen.getByRole('status', { name: 'Selected' })).toHaveTextContent(new RegExp(`^${PARENT.id}$`))
    expect(screen.getByRole('checkbox', { name: 'Select all' })).toBePartiallyChecked()
  })

  it('leaves a sub-finding unchecked after its parent is unchecked, since it was only included', async () => {
    const user = userEvent.setup()
    render(<Harness initial={new Set([CHILD.id])} />)
    const parent = screen.getByRole('checkbox', { name: 'Parent' })

    await user.click(parent)
    await user.click(parent)

    expect(screen.getByRole('checkbox', { name: 'Child' })).not.toBeChecked()
    expect(screen.getByRole('checkbox', { name: 'Child' })).toBeEnabled()
    expect(screen.getByRole('status', { name: 'Selected' })).toBeEmptyDOMElement()
  })

  it('selects every top-level finding, then nothing', async () => {
    const user = userEvent.setup()
    render(<Harness initial={new Set()} />)
    const selectAll = screen.getByRole('checkbox', { name: 'Select all' })

    await user.click(selectAll)
    expect(selectAll).toBeChecked()
    expect(screen.getByRole('status', { name: 'Selected' })).toHaveTextContent(`${PARENT.id},${OTHER.id}`)

    await user.click(selectAll)
    expect(selectAll).not.toBeChecked()
    expect(screen.getByRole('status', { name: 'Selected' })).toBeEmptyDOMElement()
  })

  it('disables every box while disabled', () => {
    render(<Harness initial={new Set([PARENT.id])} disabled />)

    for (const checkbox of screen.getAllByRole('checkbox')) expect(checkbox).toBeDisabled()
  })
})
