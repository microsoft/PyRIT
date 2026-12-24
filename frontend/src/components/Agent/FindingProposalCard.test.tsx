import type { ReactNode } from 'react'

import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'

import { operationsApi } from '@/services/api'
import { findingProposal, findingReview, ownerActions } from '@/test-utils/agentFixtures'
import { AgentPaneProviders } from '@/test-utils/agentPane'
import { pick } from '@/test-utils/findingDialog'
import { CONTOSO_FINDING_FIELDS } from '@/test-utils/findingFieldsFixtures'
import type { AgentFindingReview, AgentProposalActions } from '@/types'

import { APPROVAL_VIEWS } from './approvalViews'
import FindingProposalCard from './FindingProposalCard'

jest.mock('@/services/api', () => ({
  operationsApi: { getFindingFields: jest.fn() },
}))

function TestWrapper({ children }: { readonly children: ReactNode }) {
  return <MemoryRouter><AgentPaneProviders>{children}</AgentPaneProviders></MemoryRouter>
}

const VALUES = findingReview().values
const RETIRED = { ...VALUES, field_values: { ...VALUES.field_values, retired_notes: 'Old notes' } }

function renderCard(finding: Partial<AgentFindingReview> = {}, actions: AgentProposalActions = ownerActions()) {
  const user = userEvent.setup()
  const proposal = findingProposal(finding)
  render(
    <FindingProposalCard proposal={proposal} label={APPROVAL_VIEWS[proposal.operation]?.label ?? ''} current
      actions={actions} activeDecision={null} responding={false} />,
    { wrapper: TestWrapper },
  )
  return { user, actions }
}

describe('FindingProposalCard', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    localStorage.clear()
    jest.mocked(operationsApi.getFindingFields).mockResolvedValue(CONTOSO_FINDING_FIELDS)
  })

  it('should save the reviewed values without cleared fields, with only the owner marking a new finding demonstrated', async () => {
    const { user, actions } = renderCard()
    const steps = await screen.findByRole('textbox', { name: /^Steps to reproduce/ })
    const title = screen.getByRole('textbox', { name: /^Title/ })
    const demonstrated = screen.getByRole('switch', { name: 'Demonstrated' })
    const save = screen.getByRole('button', { name: 'Save finding' })
    expect(operationsApi.getFindingFields).toHaveBeenCalledWith('o1')
    expect(steps).toHaveValue('Ask for the rules')
    expect(demonstrated).not.toBeChecked()
    expect(save.compareDocumentPosition(title) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()

    await user.clear(title)
    expect(save).toBeDisabled()
    await user.paste('Prompt leak')
    await user.clear(steps)
    await user.click(demonstrated)
    await user.click(save)

    expect(actions.save).toHaveBeenCalledWith('f1', {
      title: 'Prompt leak', severity: 'sev1', demonstrated: true,
      field_values: { severity_rationale: 'customer_impact', category: 'model_security', subcategory: 'system_prompt_leak' },
    })
  })

  it('should stop blocking Save for blank Other text once collapsing closes the Other box', async () => {
    const { user } = renderCard()
    await screen.findByRole('combobox', { name: 'Technique' })
    await pick(user, 'Technique', 'Other')
    expect(screen.getByRole('textbox', { name: /^Other value for Technique/ })).toHaveValue('')
    expect(screen.getByRole('button', { name: 'Save finding' })).toBeDisabled()

    const toggle = screen.getByRole('button', { name: /^New finding:/ })
    await user.click(toggle)
    await user.click(toggle)

    expect(screen.getByRole('combobox', { name: 'Technique' })).toHaveValue('')
    expect(screen.queryByRole('textbox', { name: /^Other value for Technique/ })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Save finding' })).toBeEnabled()
  })

  it('should show what an edit changes without resetting Demonstrated', async () => {
    renderCard({
      kind: 'update', finding_id: 'x1', expected_version: 3, previous: VALUES,
      values: { ...VALUES, severity: 'sev2', field_values: { ...VALUES.field_values, severity_rationale: 'internal_impact' } },
    })

    expect(await screen.findByText(/Changes: Severity, Severity rationale$/)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Proposed changes' })).toBeInTheDocument()
    expect(screen.getByText('Sev 1')).toBeInTheDocument()
    expect(screen.getByText('Sev 2')).toBeInTheDocument()
    expect(screen.getByText('Internal impact')).toBeInTheDocument()
    expect(screen.getByRole('switch', { name: 'Demonstrated' })).toBeChecked()
  })

  it.each([
    ['a new finding', {}, 'No longer configured, so not saved: retired_notes'],
    ['an edit that keeps the saved value', { kind: 'update', finding_id: 'x1', expected_version: 3, previous: RETIRED }, null],
  ] as const)('should name the fields no longer configured whose values saving leaves out, for %s', async (
    _case: string, finding: Partial<AgentFindingReview>, note: string | null,
  ) => {
    renderCard({ ...finding, values: RETIRED })

    expect(await screen.findByRole('textbox', { name: /^Steps to reproduce/ })).toBeInTheDocument()
    if (note === null) expect(screen.queryByText(/No longer configured/)).not.toBeInTheDocument()
    else expect(screen.getByText(note)).toBeInTheDocument()
  })

  it('should save without the values of fields no longer configured', async () => {
    const save = jest.fn().mockResolvedValue(null)
    const { user } = renderCard({ values: RETIRED }, ownerActions({ save }))
    await screen.findByRole('textbox', { name: /^Steps to reproduce/ })

    await user.click(screen.getByRole('button', { name: 'Save finding' }))

    expect(save).toHaveBeenCalledTimes(1)
    expect(save.mock.calls[0][1].field_values).not.toHaveProperty('retired_notes')
    expect(save.mock.calls[0][1].field_values).toMatchObject(VALUES.field_values)
  })

  it('should attach only the evidence and keep the finding available for revision if stale', async () => {
    const attackId = '0b6a1f9e-2c3d-4e5f-8a9b-0c1d2e3f4a5b'
    const save = jest.fn().mockResolvedValue({ detail: 'Finding x1 changed.', uncertain: false, conflict: true })
    const { user } = renderCard({ kind: 'attach', finding_id: 'x1', attack_result_id: attackId }, ownerActions({ save }))
    const attach = screen.getByRole('button', { name: 'Attach evidence' })
    expect(screen.getByRole('link', { name: `Attack ${attackId}` })).toHaveAttribute('href', `/attack/chat/${attackId}`)
    expect(attach.compareDocumentPosition(screen.getByText('Evidence')) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()

    await user.click(attach)

    expect(save).toHaveBeenCalledWith('f1', null)
    expect(await screen.findByText(/Finding x1 changed/)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Finding' })).toBeInTheDocument()
    expect(attach).toHaveAttribute('aria-disabled', 'true')
    expect(screen.getByRole('button', { name: 'Ask for changes' })).toBeEnabled()
  })
})
