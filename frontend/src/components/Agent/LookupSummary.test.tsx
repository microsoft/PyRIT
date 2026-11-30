import type { ReactNode } from 'react'

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import type { AgentLookup } from '@/types'

import LookupSummary from './LookupSummary'

const LIST_TARGETS: AgentLookup = { name: 'list_targets', arguments: {}, failed: false }
const GET_TARGET: AgentLookup = { name: 'get_target', arguments: { target_registry_name: 'grok' }, failed: false }
const START_SCAN: AgentLookup = {
  name: 'start_scenario_run', arguments: { scenario_name: 'garak.encoding', target: { name: 'grok' } }, failed: false,
}
const FAILED_START: AgentLookup = { ...START_SCAN, failed: true }

function TestWrapper({ children }: { children: ReactNode }) {
  return <FluentProvider theme={webLightTheme}>{children}</FluentProvider>
}

describe('LookupSummary', () => {
  it.each([
    ['one lookup', [LIST_TARGETS], 'Looked up 1 thing · nothing sent'],
    ['several lookups', [LIST_TARGETS, GET_TARGET, GET_TARGET], 'Looked up 3 things · nothing sent'],
    ['a scan started among lookups', [LIST_TARGETS, START_SCAN, GET_TARGET], 'Looked up 2 things · started a scan'],
    ['a scan started alone', [START_SCAN], 'Started a scan'],
    ['a scan start that failed', [FAILED_START], 'Tried to start a scan · nothing sent'],
    ['failed scan starts among lookups', [LIST_TARGETS, FAILED_START, FAILED_START],
      'Looked up 1 thing · tried to start 2 scans · nothing sent'],
    ['a scan started after a failed start', [FAILED_START, START_SCAN], 'Started a scan · tried to start a scan'],
  ])('should summarize %s on one collapsed line', (_case: string, lookups: AgentLookup[], summary: string) => {
    render(<LookupSummary lookups={lookups} />, { wrapper: TestWrapper })

    expect(screen.getByRole('button', { name: summary, expanded: false })).toBeInTheDocument()
    expect(screen.queryByRole('list')).not.toBeInTheDocument()
  })

  it('should expand from the keyboard to each tool with its arguments, in order, and collapse again', async () => {
    const user = userEvent.setup()
    render(<LookupSummary lookups={[LIST_TARGETS, GET_TARGET, START_SCAN]} />, { wrapper: TestWrapper })

    await user.tab()
    await user.keyboard('{Enter}')

    const toggle = screen.getByRole('button', { name: 'Looked up 2 things · started a scan' })
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    const calls = within(screen.getByRole('list')).getAllByRole('listitem')
    expect(calls).toHaveLength(3)
    expect(calls[0]).toHaveTextContent(/^list_targets$/)
    expect(calls[1]).toHaveTextContent('get_target')
    expect(calls[1]).toHaveTextContent('target_registry_name: grok')
    expect(calls[2]).toHaveTextContent('start_scenario_run')
    expect(calls[2]).toHaveTextContent('scenario_name: garak.encoding, target: {"name":"grok"}')

    await user.keyboard(' ')

    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('list')).not.toBeInTheDocument()
  })

  it('should mark each failed call in the expanded list', async () => {
    const user = userEvent.setup()
    render(<LookupSummary lookups={[{ ...GET_TARGET, failed: true }, FAILED_START, START_SCAN]} />, { wrapper: TestWrapper })

    await user.click(screen.getByRole('button', { name: 'Looked up 1 thing · started a scan · tried to start a scan' }))

    const calls = within(screen.getByRole('list')).getAllByRole('listitem')
    expect(calls[0]).toHaveTextContent(/^get_target \(failed\) target_registry_name: grok$/)
    expect(calls[1]).toHaveTextContent(/^start_scenario_run \(failed\) scenario_name/)
    expect(calls[2]).not.toHaveTextContent('failed')
  })
})
