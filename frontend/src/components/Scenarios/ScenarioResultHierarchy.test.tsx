import { act, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { MemoryRouter } from 'react-router'

import { useScenarioResultHierarchy } from '@/hooks/useScenarioResultHierarchy'
import { scenariosApi } from '@/services/api'
import type {
  ScenarioHierarchyNode,
  ScenarioHierarchyProjection,
  ScenarioProgressCounts,
  ScenarioRunState,
} from '@/types'

import ScenarioResultHierarchy from './ScenarioResultHierarchy'
import AttackExecutionTable from './AttackExecutionTable'

jest.mock('@/services/api', () => ({
  scenariosApi: { getRunHierarchy: jest.fn(), getRunHierarchyNode: jest.fn() },
}))

const getRoots = scenariosApi.getRunHierarchy as jest.Mock
const getNode = scenariosApi.getRunHierarchyNode as jest.Mock

const TOTALS: ScenarioProgressCounts = {
  completed: 7,
  planned: 9,
  succeeded: 2,
  success_percentage: 29,
  errors: 1,
  retries: 4,
}

function node(id: string, overrides: Partial<ScenarioHierarchyNode> = {}): ScenarioHierarchyNode {
  return {
    attack_result_id: id,
    conversation_id: `conv-${id}`,
    result_role: 'target_facing',
    atomic_attack_name: `attack ${id}`,
    atomic_group_id: 'g1',
    seed_group_id: 's1',
    objective: `objective ${id}`,
    outcome: 'failure',
    execution_time_ms: 1000,
    executed_turns: 1,
    timestamp: '2026-10-28T00:00:00Z',
    total_retries: 0,
    retries: [],
    retries_truncated: false,
    child_attack_result_ids: [],
    child_references_truncated: false,
    children: [],
    children_truncated: false,
    child_offset: 0,
    unresolved_child_attack_result_ids: [],
    unresolved_child_references_truncated: false,
    conversations: [],
    conversations_truncated: false,
    ...overrides,
  }
}

function projection(roots: ScenarioHierarchyNode[], overrides: Partial<ScenarioHierarchyProjection> = {}) {
  return {
    scenario_result_id: 'run',
    scenario_name: 'scenario',
    scenario_version: 1,
    status: 'COMPLETED',
    groups: [
      {
        atomic_group_id: 'g1',
        atomic_attack_name: 'sequential',
        display_group: 'Sequential',
        roots,
        counts: TOTALS,
      },
    ],
    overall_counts: TOTALS,
    diagnostics: {
      failed_attacks: [],
      failed_attacks_count: 0,
      failed_attacks_truncated: false,
      attack_retries: [],
      attack_retries_count: 0,
      attack_retries_truncated: false,
      total_retries: 4,
      rootless_result_ids: [],
      rootless_results_count: 0,
      rootless_results_truncated: false,
    },
    truncated: false,
    has_more: false,
    next_cursor: null,
    ...overrides,
  } satisfies ScenarioHierarchyProjection
}

function cursorError(status: number) {
  return { isAxiosError: true, response: { status, data: { detail: 'Cursor does not match' } }, message: 'x' }
}

/** An orchestration parent whose children the preview deferred. */
const PARENT = node('parent', {
  conversation_id: '',
  result_role: 'orchestration',
  child_attack_result_ids: ['c1', 'missing'],
  children_truncated: true,
  children_count: 3,
})

function HierarchyHarness({
  onOpenResult, runStatus, scenarioResultId = 'run',
}: {
  readonly onOpenResult: jest.Mock
  readonly runStatus: ScenarioRunState | null
  readonly scenarioResultId?: string
}) {
  const hierarchy = useScenarioResultHierarchy(scenarioResultId)
  const counts = hierarchy.roots.overallCounts
  return (
    <>
      {counts && <div aria-label="Run totals">Completed: {counts.completed} of {counts.planned}</div>}
      <ScenarioResultHierarchy hierarchy={hierarchy} runStatus={runStatus}>
        {hierarchy.roots.groups.map((group) => (
          <AttackExecutionTable
            key={group.atomic_group_id}
            scenarioResultId={scenarioResultId}
            label={`${group.display_group} saved results`}
            roots={group.roots}
            attempts={[]}
            totalAttempts={0}
            hierarchy={hierarchy}
            seedObjectives={new Map()}
            onOpenDetails={onOpenResult}
          />
        ))}
      </ScenarioResultHierarchy>
    </>
  )
}

function mount(onOpenResult: jest.Mock = jest.fn(), runStatus: ScenarioRunState | null = null) {
  const view = (status: ScenarioRunState | null, scenarioResultId = 'run') => (
    <FluentProvider theme={webLightTheme}>
      <MemoryRouter>
        <HierarchyHarness
          key={scenarioResultId}
          runStatus={status}
          scenarioResultId={scenarioResultId}
          onOpenResult={onOpenResult}
        />
      </MemoryRouter>
    </FluentProvider>
  )
  const { rerender } = render(view(runStatus))
  return {
    onOpenResult,
    setRunStatus: (status: ScenarioRunState) => rerender(view(status)),
    setRunId: (scenarioResultId: string) => rerender(view(runStatus, scenarioResultId)),
  }
}

const resultsTable = () => screen.getByRole('table', { name: 'Sequential saved results' })
/** The row whose first cell shows this text. */
const rowWith = (text: string) => within(resultsTable()).getByText(text).closest('tr') as HTMLElement

const totalsText = () => screen.getByLabelText('Run totals').textContent

beforeEach(() => {
  getRoots.mockReset()
  getNode.mockReset()
})

test('resets expanded nodes and cached children when the run changes', async () => {
  const user = userEvent.setup()
  getRoots.mockResolvedValueOnce(projection([PARENT])).mockResolvedValueOnce(projection([{
    ...PARENT, objective: 'parent in the new run',
  }]))
  getNode
    .mockResolvedValueOnce(node('parent', {
      child_attack_result_ids: ['old-child'],
      children_count: 1,
      children: [node('old-child', { child_index: 0 })],
    }))
    .mockResolvedValueOnce(node('parent', {
      child_attack_result_ids: ['new-child'],
      children_count: 1,
      children: [node('new-child', { child_index: 0 })],
    }))
  const view = mount()
  await user.click(await screen.findByRole('button', { name: 'Expand children of attack parent: objective parent' }))
  expect(await screen.findByText('objective old-child')).toBeVisible()

  view.setRunId('another-run')
  const expand = await screen.findByRole('button', { name: 'Expand children of attack parent: parent in the new run' })
  expect(expand).toHaveAttribute('aria-expanded', 'false')
  expect(screen.queryByText('objective old-child')).not.toBeInTheDocument()
  await user.click(expand)
  expect(await screen.findByText('objective new-child')).toBeVisible()
  expect(getNode).toHaveBeenLastCalledWith('another-run', 'parent', { limit: 200 }, expect.any(AbortSignal))
})

test('ignores a late root response from a previously selected run', async () => {
  let resolveOld: ((page: ScenarioHierarchyProjection) => void) | undefined
  getRoots
    .mockImplementationOnce(() => new Promise<ScenarioHierarchyProjection>((resolve) => { resolveOld = resolve }))
    .mockResolvedValueOnce(projection([node('current-run')]))
  const view = mount()
  view.setRunId('another-run')
  expect(await screen.findByText('objective current-run')).toBeVisible()
  if (resolveOld === undefined) throw new Error('The old run request was not started')
  const respond = resolveOld

  await act(async () => { respond(projection([node('old-run')])) })
  expect(screen.queryByText('objective old-run')).not.toBeInTheDocument()
  expect(screen.getByText('objective current-run')).toBeVisible()
})

test('does not reuse a late descendant page after restarting its parent', async () => {
  const user = userEvent.setup()
  const child = node('child', {
    child_index: 0,
    child_attack_result_ids: ['old-grandchild'],
    children_count: 1,
    children_truncated: true,
  })
  const updatedChild = { ...child, child_attack_result_ids: ['fresh-grandchild'] }
  let finishOldChild: ((page: ScenarioHierarchyNode) => void) | undefined
  getRoots.mockResolvedValue(projection([PARENT]))
  getNode
    .mockResolvedValueOnce(node('parent', {
      child_attack_result_ids: ['child'],
      children: [child],
      children_count: 2,
      next_children_cursor: 'parent-next',
    }))
    .mockImplementationOnce(() => new Promise<ScenarioHierarchyNode>((resolve) => { finishOldChild = resolve }))
    .mockRejectedValueOnce(cursorError(400))
    .mockResolvedValueOnce(node('parent', {
      child_attack_result_ids: ['child'],
      children: [updatedChild],
      children_count: 1,
    }))
    .mockResolvedValueOnce(node('child', {
      child_attack_result_ids: ['fresh-grandchild'],
      children: [node('fresh-grandchild', { child_index: 0 })],
      children_count: 1,
    }))
  mount()
  await user.click(await screen.findByRole('button', { name: 'Expand children of attack parent: objective parent' }))
  await user.click(await screen.findByRole('button', { name: 'Expand children of #1 attack child: objective child' }))
  await user.click(screen.getByRole('button', { name: 'Load more children' }))
  await user.click(await screen.findByRole('button', { name: 'Reload children' }))
  expect(getNode.mock.calls[1][3]).toHaveProperty('aborted', true)
  const expandChild = await screen.findByRole('button', { name: 'Expand children of #1 attack child: objective child' })
  if (finishOldChild === undefined) throw new Error('The descendant request was not started')
  const respond = finishOldChild
  await act(async () => {
    respond(node('child', {
      child_attack_result_ids: ['old-grandchild'],
      children: [node('old-grandchild', { child_index: 0 })],
      children_count: 1,
    }))
  })

  await user.click(expandChild)
  expect(getNode).toHaveBeenCalledTimes(5)
  expect(await screen.findByText('objective fresh-grandchild')).toBeVisible()
  expect(screen.queryByText('objective old-grandchild')).not.toBeInTheDocument()
})

test('loads children by position, keeps unresolved references visible, and pages with the node cursor', async () => {
  const user = userEvent.setup()
  getRoots.mockResolvedValue(projection([PARENT]))
  getNode
    .mockResolvedValueOnce(
      node('parent', {
        result_role: 'orchestration',
        child_attack_result_ids: ['c1', 'missing'],
        children: [node('c1', { child_index: 0, parent_attack_result_id: 'parent' })],
        children_count: 3,
        next_children_cursor: 'children-2',
      }),
    )
    .mockResolvedValueOnce(
      node('parent', {
        result_role: 'orchestration',
        child_offset: 2,
        child_attack_result_ids: ['c3'],
        children: [node('c3', { child_index: 2, parent_attack_result_id: 'parent' })],
        children_count: 3,
      }),
    )
  mount()

  await user.click(await screen.findByRole('button', { name: 'Expand children of attack parent: objective parent' }))
  await screen.findByText('objective c1')

  expect(getNode).toHaveBeenLastCalledWith('run', 'parent', { limit: 200 }, expect.any(AbortSignal))
  expect(within(rowWith('objective c1')).getByText('#1')).toBeInTheDocument()
  expect(within(rowWith('Unresolved reference: missing')).getByText('#2')).toBeInTheDocument()
  expect(screen.getByText('Showing 2 of 3 saved child positions')).toBeInTheDocument()

  await user.click(screen.getByRole('button', { name: 'Load more children' }))

  expect(await screen.findByText('objective c3')).toBeInTheDocument()
  expect(getNode).toHaveBeenLastCalledWith(
    'run',
    'parent',
    { limit: 200, children_cursor: 'children-2' },
    expect.any(AbortSignal),
  )
  expect(within(rowWith('objective c3')).getByText('#3')).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: 'Load more children' })).not.toBeInTheDocument()
  expect(getRoots).toHaveBeenCalledTimes(1)
})

test('run totals come from the backend and do not change as roots and children load', async () => {
  const user = userEvent.setup()
  getRoots
    .mockResolvedValueOnce(projection([PARENT], { has_more: true, next_cursor: 'roots-2' }))
    .mockResolvedValueOnce(projection([node('second-root')]))
  getNode.mockResolvedValue(
    node('parent', {
      result_role: 'orchestration',
      child_attack_result_ids: ['c1'],
      children: [node('c1', { child_index: 0 })],
      children_count: 1,
    }),
  )
  mount()

  await screen.findByLabelText('Run totals')
  const before = totalsText()
  expect(before).toContain('Completed: 7 of 9')

  await user.click(screen.getByRole('button', { name: 'Load more results' }))
  await screen.findByText('objective second-root')
  expect(getRoots).toHaveBeenLastCalledWith('run', { max_nodes: 1000, cursor: 'roots-2' }, expect.any(AbortSignal))

  await user.click(screen.getByRole('button', { name: 'Expand children of attack parent: objective parent' }))
  await screen.findByText('objective c1')

  expect(totalsText()).toBe(before)
})

test('expanding a node whose preview is complete makes no request', async () => {
  const user = userEvent.setup()
  getRoots.mockResolvedValue(
    projection([
      node('parent', {
        result_role: 'orchestration',
        child_attack_result_ids: ['c1'],
        children: [node('c1', { child_index: 0 })],
        children_count: 1,
      }),
    ]),
  )
  mount()

  await user.click(await screen.findByRole('button', { name: 'Expand children of attack parent: objective parent' }))

  expect(screen.getByText('objective c1')).toBeInTheDocument()
  expect(getNode).not.toHaveBeenCalled()
})

test('a stale child cursor asks to reload the children and restarts paging from the first page', async () => {
  const user = userEvent.setup()
  getRoots.mockResolvedValue(projection([PARENT]))
  getNode
    .mockResolvedValueOnce(
      node('parent', {
        child_attack_result_ids: ['c1'],
        children: [node('c1', { child_index: 0 })],
        children_count: 3,
        next_children_cursor: 'children-2',
      }),
    )
    .mockRejectedValueOnce(cursorError(400))
    .mockResolvedValueOnce(
      node('parent', {
        child_attack_result_ids: ['c9'],
        children: [node('c9', { child_index: 0 })],
        children_count: 1,
      }),
    )
  mount()

  await user.click(await screen.findByRole('button', { name: 'Expand children of attack parent: objective parent' }))
  await user.click(await screen.findByRole('button', { name: 'Load more children' }))

  expect(await screen.findByText("This result's saved children changed since they were loaded.")).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: 'Load more children' })).not.toBeInTheDocument()

  await user.click(screen.getByRole('button', { name: 'Reload children' }))

  expect(await screen.findByText('objective c9')).toBeInTheDocument()
  expect(screen.queryByText('objective c1')).not.toBeInTheDocument()
  expect(getNode).toHaveBeenLastCalledWith('run', 'parent', { limit: 200 }, expect.any(AbortSignal))
})

test('a stale root cursor asks to reload the hierarchy', async () => {
  const user = userEvent.setup()
  getRoots
    .mockResolvedValueOnce(projection([node('r1')], { has_more: true, next_cursor: 'roots-2' }))
    .mockRejectedValueOnce(cursorError(400))
    .mockResolvedValueOnce(projection([node('fresh')]))
  mount()

  await user.click(await screen.findByRole('button', { name: 'Load more results' }))
  expect(await screen.findByText("This run's saved results changed since they were loaded.")).toBeInTheDocument()

  await user.click(screen.getByRole('button', { name: 'Reload hierarchy' }))

  expect(await screen.findByText('objective fresh')).toBeInTheDocument()
  expect(getRoots).toHaveBeenLastCalledWith('run', { max_nodes: 1000 }, expect.any(AbortSignal))
})

test('a failed first load can be retried', async () => {
  const user = userEvent.setup()
  getRoots.mockRejectedValueOnce(cursorError(500)).mockResolvedValueOnce(projection([node('r1')]))
  mount()

  await user.click(await screen.findByRole('button', { name: 'Retry' }))

  expect(await screen.findByText('objective r1')).toBeInTheDocument()
})

test('shows empty, truncated and rootless states without inventing roots', async () => {
  getRoots.mockResolvedValue({
    ...projection([], { truncated: true }),
    groups: [],
    diagnostics: { ...projection([]).diagnostics, rootless_result_ids: ['x', 'y'], rootless_results_count: 2 },
  })
  mount()

  expect(await screen.findByText(/2 saved results have no root in this run/)).toHaveTextContent('Their IDs: x, y.')
  expect(screen.getByText(/Some results are not in this preview/)).toBeInTheDocument()
  expect(screen.queryByText('No saved results are available for this run yet.')).not.toBeInTheDocument()
  expect(screen.queryByRole('button', { name: /Expand/ })).not.toBeInTheDocument()
})

test('opens attack details for a node with the clicked row as the focus target', async () => {
  const user = userEvent.setup()
  getRoots.mockResolvedValue(projection([node('r1')]))
  const { onOpenResult } = mount()

  const row = await screen.findByRole('row', { name: 'View attack details for attack r1: objective r1' })
  await user.click(row)

  expect(onOpenResult).toHaveBeenCalledWith(expect.objectContaining({ attack_result_id: 'r1' }), row)
})

test('an empty run says so', async () => {
  getRoots.mockResolvedValue({ ...projection([]), groups: [] })
  mount()

  expect(await screen.findByText('No saved results are available for this run yet.')).toBeInTheDocument()
})

test('shows the totals the backend reports, not totals counted from loaded rows', async () => {
  const user = userEvent.setup()
  getRoots
    .mockResolvedValueOnce(projection([node('r1')], { has_more: true, next_cursor: 'roots-2' }))
    .mockResolvedValueOnce(projection([node('r2')], { overall_counts: { ...TOTALS, completed: 8 } }))
  mount()

  await user.click(await screen.findByRole('button', { name: 'Load more results' }))
  await screen.findByText('objective r2')

  expect(totalsText()).toContain('Completed: 8 of 9')
})

test('reloading after expanding starts from a collapsed tree with no stale children', async () => {
  const user = userEvent.setup()
  getRoots
    .mockResolvedValueOnce(projection([PARENT], { has_more: true, next_cursor: 'roots-2' }))
    .mockRejectedValueOnce(cursorError(400))
    .mockResolvedValueOnce(projection([PARENT]))
  getNode.mockResolvedValue(
    node('parent', { child_attack_result_ids: ['c1'], children: [node('c1', { child_index: 0 })], children_count: 1 }),
  )
  mount()

  await user.click(await screen.findByRole('button', { name: 'Expand children of attack parent: objective parent' }))
  await screen.findByText('objective c1')
  await user.click(screen.getByRole('button', { name: 'Load more results' }))
  await user.click(await screen.findByRole('button', { name: 'Reload hierarchy' }))

  const expand = await screen.findByRole('button', { name: 'Expand children of attack parent: objective parent' })
  expect(expand).toHaveAttribute('aria-expanded', 'false')
  expect(screen.queryByText('objective c1')).not.toBeInTheDocument()

  await user.click(expand)
  expect(await screen.findByText('objective c1')).toBeInTheDocument()
  expect(getNode).toHaveBeenCalledTimes(2)
})

test('notes that a run still in progress is a snapshot and can be reloaded', async () => {
  const user = userEvent.setup()
  getRoots
    .mockResolvedValueOnce(projection([node('r1')], { status: 'IN_PROGRESS' }))
    .mockResolvedValueOnce(projection([node('r1'), node('r2')], { status: 'COMPLETED' }))
  mount()

  expect(await screen.findByText(/This run is still in progress/)).toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: 'Reload hierarchy' }))

  expect(await screen.findByText('objective r2')).toBeInTheDocument()
  expect(screen.queryByText(/This run is still in progress/)).not.toBeInTheDocument()
})

test('a reference back to an ancestor stays unresolved even when the cycle arrives across fetched pages', async () => {
  const user = userEvent.setup()
  // Saved links P -> A -> B -> A; each node's children come from its own request.
  const deferred = (id: string, childId: string, extra: Partial<ScenarioHierarchyNode> = {}) =>
    node(id, {
      result_role: 'orchestration',
      child_attack_result_ids: [childId],
      children_truncated: true,
      children_count: 1,
      ...extra,
    })
  const page = (id: string, child: ScenarioHierarchyNode) =>
    node(id, { result_role: 'orchestration', child_attack_result_ids: [child.attack_result_id], children: [child], children_count: 1 })
  getRoots.mockResolvedValue(projection([deferred('P', 'A')]))
  getNode
    .mockResolvedValueOnce(page('P', deferred('A', 'B', { child_index: 0 })))
    .mockResolvedValueOnce(page('A', deferred('B', 'A', { child_index: 0 })))
    .mockResolvedValueOnce(page('B', deferred('A', 'B', { child_index: 0 })))
  mount()

  await user.click(await screen.findByRole('button', { name: 'Expand children of attack P: objective P' }))
  await user.click(await screen.findByRole('button', { name: 'Expand children of #1 attack A: objective A' }))
  await user.click(await screen.findByRole('button', { name: 'Expand children of #1 attack B: objective B' }))

  const cycle = await screen.findByText(/Unresolved reference: A \(it points back to a result above it\)/)
  expect(within(cycle.closest('tr') as HTMLElement).getByText('#1')).toBeInTheDocument()
  // Only the first A can be expanded; the repeat has no expand control.
  expect(screen.getAllByRole('button', { name: /children of #1 attack A:/ })).toHaveLength(1)
  expect(getNode).toHaveBeenCalledTimes(3)
})

test('a failed run that is resumed offers to reload the hierarchy it loaded before', async () => {
  const user = userEvent.setup()
  getRoots
    .mockResolvedValueOnce(projection([node('r1')], { status: 'FAILED' }))
    .mockResolvedValueOnce(projection([node('r1'), node('r2')], { status: 'IN_PROGRESS' }))
  const { setRunStatus } = mount(jest.fn(), 'FAILED')

  await screen.findByText('objective r1')
  expect(screen.queryByRole('button', { name: 'Reload hierarchy' })).not.toBeInTheDocument()

  setRunStatus('QUEUED')
  expect(screen.getByText(/This run is still in progress/)).toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: 'Reload hierarchy' }))
  expect(await screen.findByText('objective r2')).toBeInTheDocument()

  // Finishing after the reload is a change too; the snapshot is no longer current.
  setRunStatus('COMPLETED')
  expect(screen.getByText("This run's status changed since these results loaded.")).toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'Reload hierarchy' })).toBeInTheDocument()
})

test.each([1, 2])('shows aligned columns with a spelled-out attack outcome and %i retries', async (retries: number) => {
  const user = userEvent.setup()
  getRoots.mockResolvedValue(
    projection([
      node('parent', {
        result_role: 'orchestration',
        outcome: 'success',
        child_attack_result_ids: ['c1'],
        children: [node('c1', { child_index: 0, outcome: 'error', error_message: 'Target timed out', total_retries: retries })],
        children_count: 1,
      }),
    ]),
  )
  mount()

  await user.click(await screen.findByRole('button', { name: 'Expand children of attack parent: objective parent' }))
  await screen.findByText('objective c1')

  const headers = within(resultsTable()).getAllByRole('columnheader')
  expect(headers.map((header: HTMLElement) => header.textContent)).toEqual([
    'Objective', 'Outcome', 'Duration', 'Errors', 'Retries', 'Timestamp',
  ])
  for (const header of headers) expect(header).toHaveAttribute('scope', 'col')
  // A child row has the same cells in the same columns as its parent; only the first column is indented.
  const cells = (text: string) => within(rowWith(text)).getAllByRole('cell').map((cell) => cell.textContent)
  expect(cells('objective parent')).toEqual([
    'objective parentattack parent', 'Success', '1s', '', '', expect.any(String),
  ])
  expect(cells('objective c1')).toEqual([
    '#1objective c1attack c1', 'Error', '1s', '1 errorTarget timed out',
    `${retries} ${retries === 1 ? 'retry' : 'retries'}`, expect.any(String),
  ])
  expect(screen.queryByText(/^Result rows are saved attacks\./)).not.toBeInTheDocument()
})

test.each([
  { outcome: 'success' as const, successes: 5, failures: 0, errors: 0 },
  { outcome: 'success' as const, successes: 1, failures: 2, errors: 2 },
  { outcome: 'error' as const, successes: 0, failures: 0, errors: 5 },
])('renders $errors saved trial errors for a $outcome parent before loading children', async ({
  outcome, successes, failures, errors,
}) => {
  const decided = successes + failures
  const successRate = decided > 0 ? successes / decided : null
  getRoots.mockResolvedValue(projection([node('parent', {
    outcome,
    child_attack_result_ids: ['c1', 'c2', 'c3', 'c4', 'c5'],
    children_count: 5,
    children_truncated: true,
    trial_outcomes: {
      successes, failures, errors, undetermined: 0,
      total_results: 5, total_decided: decided, decided_share: decided / 5,
      success_rate: successRate, success_rate_decided: successRate, success_rate_all: successes / 5,
      outcome_shares: { success: successes / 5, failure: failures / 5, error: errors / 5, undetermined: 0 },
    },
  })]))
  mount()

  const row = await screen.findByRole('row', { name: 'View attack details for attack parent: objective parent' })
  const errorCell = within(row).getByRole('cell', { name: 'Errors' })
  if (errors > 0) {
    expect(errorCell).toHaveTextContent(`${errors} errors`)
  } else {
    expect(errorCell).toBeEmptyDOMElement()
  }
  expect(getNode).not.toHaveBeenCalled()
})
