import { act, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { operationsApi } from '@/services/api'
import { deferred } from '@/test-utils/deferred'
import { DEFAULT_FINDING_FIELDS_FIXTURE } from '@/test-utils/findingFieldsFixtures'
import type {
  FindingListItem, WorkItemPublisherListItem, WorkItemPublishPreview, WorkItemPublishResult, Operation,
} from '@/types'
import FindingPublishDialog from './FindingPublishDialog'
// The backend's tests build the same responses from its models, so these follow the API's types.
import contract from './findingPublish.contract.json'

jest.mock('@/services/api', () => ({
  operationsApi: { listFindings: jest.fn(), previewFindingPublish: jest.fn(), publishFindings: jest.fn() },
}))

const OPERATION: Operation = { id: 'operation-1', name: 'Contoso', created_at: '2026-12-01T12:00:00Z' }
const PUBLISHER: WorkItemPublisherListItem = {
  name: 'azure_devops',
  info: {
    display_name: 'Azure DevOps', destination_label: 'Operation work item',
    destination_hint: "Paste the Operation's work item ID or URL.",
  },
}
const PREVIEW: WorkItemPublishPreview = contract.preview
const RESULT: WorkItemPublishResult = contract.result
const DESTINATION_LABEL = 'Operation work item'
const OUTCOME_UNKNOWN_LABEL = 'Outcome unknown: this item might exist anyway. Look for it before publishing again.'

/** Unavailable without the native `disabled`, which would drop focus out of the modal to the page behind it. */
function expectUnavailableButFocusable(button: HTMLElement): void {
  expect(button).toHaveAttribute('aria-disabled', 'true')
  expect(button).not.toHaveAttribute('disabled')
}

function finding(index: number, overrides: Partial<FindingListItem> = {}): FindingListItem {
  return {
    id: `00000000-0000-0000-0000-00000000000${index}`, operation_id: OPERATION.id, title: `Finding ${index}`,
    severity: 'moderate', field_values: {}, created_at: '2026-12-01T12:00:00Z', evidence_count: 0, rows: [],
    retired: [], parent_finding_id: null, demonstrated: true, paths: [], child_count: 0, ...overrides,
  }
}

const PARENT = finding(1, { title: 'Leaks the system prompt', child_count: 1 })
const CHILD = finding(2, { title: 'Decodes Base64', parent_finding_id: PARENT.id })
const OTHER = finding(3, { title: 'Writes the payload' })

function requestPageUnload(): Event {
  const event = new Event('beforeunload', { cancelable: true })
  fireEvent(window, event)
  return event
}

function apiError(
  status: number, type: string | undefined, detail: string, errors?: Array<{ field: string; message: string }>,
): unknown {
  return { isAxiosError: true, response: { status, data: { type, detail, ...(errors ? { errors } : {}) } } }
}

function dialogElement(fieldsRevision: number): React.ReactElement {
  return (
    <FluentProvider theme={webLightTheme}>
      <FindingPublishDialog operation={OPERATION} fields={DEFAULT_FINDING_FIELDS_FIXTURE}
        fieldsRevision={fieldsRevision} publisher={PUBLISHER} />
    </FluentProvider>
  )
}

function renderDialog(): void {
  render(dialogElement(0))
}

async function openDialog(user: ReturnType<typeof userEvent.setup>): Promise<HTMLElement> {
  await user.click(screen.getByRole('button', { name: 'Publish findings' }))
  const dialog = screen.getByRole('dialog', { name: 'Publish findings' })
  await within(dialog).findByRole('checkbox', { name: 'Select all' })
  return dialog
}

/** Opens the dialog, names the destination and runs Check, which answers with `preview`. */
async function checkFindings(
  user: ReturnType<typeof userEvent.setup>, preview: WorkItemPublishPreview = PREVIEW, opened?: HTMLElement,
): Promise<HTMLElement> {
  jest.mocked(operationsApi.previewFindingPublish).mockResolvedValue(preview)
  const dialog = opened ?? await openDialog(user)
  await user.type(within(dialog).getByRole('textbox', { name: DESTINATION_LABEL }), '12345')
  await user.click(within(dialog).getByRole('button', { name: 'Check' }))
  await within(dialog).findByRole('region', { name: 'Check' })
  return dialog
}

beforeEach(() => {
  jest.clearAllMocks()
  jest.mocked(operationsApi.listFindings).mockResolvedValue({
    items: [PARENT, OTHER, CHILD], has_more: false, next_offset: null,
  })
})

describe('FindingPublishDialog', () => {
  it('names the tracker and labels the destination input from the publisher', async () => {
    const user = userEvent.setup()
    renderDialog()
    // A closed dialog reads nothing.
    expect(operationsApi.listFindings).not.toHaveBeenCalled()
    const dialog = await openDialog(user)

    expect(within(dialog).getByText(/Creates an item in Azure DevOps for each selected finding/)).toBeInTheDocument()
    expect(within(dialog).getByRole('textbox', { name: DESTINATION_LABEL }))
      .toHaveAccessibleDescription("Paste the Operation's work item ID or URL.")
    expect(within(dialog).getByRole('button', { name: 'Check' })).toBeDisabled()
    expect(within(dialog).getByRole('button', { name: 'Publish' })).toBeDisabled()
  })

  it('checks the selected findings and shows where the server will put each one', async () => {
    const user = userEvent.setup()
    renderDialog()
    const dialog = await checkFindings(user)

    expect(operationsApi.previewFindingPublish).toHaveBeenCalledWith(OPERATION.id, {
      finding_ids: [PARENT.id, OTHER.id], publisher_name: 'azure_devops', destination: '12345',
    }, expect.any(AbortSignal))
    const check = within(dialog).getByRole('region', { name: 'Check' })
    expect(within(check).getByRole('link', { name: '12345 · Operation Contoso' }))
      .toHaveAttribute('href', 'https://tracker.example.test/12345')
    expect(within(check).getByText('Example / Red Team')).toBeInTheDocument()
    // Each planned row is its title, with a second line only when it goes under a parent or is part of a finding.
    const [planned] = within(check).getAllByRole('list')
    expect(within(planned).getAllByRole('listitem').map(row => row.textContent)).toEqual([
      'Leaks the system prompt',
      'Decodes Base64Under: Leaks the system prompt',
      'Writes the payloadPart of: Earlier finding',
    ])
    expect(within(check).getByText('Role-play · Not demonstrated')).toBeInTheDocument()
    expect(within(check).getByText('None')).toBeInTheDocument()
    expect(within(check).getByText('Publishing again creates new items.')).toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Publish' })).toBeEnabled()
  })

  it('announces what a Check found to screen readers', async () => {
    const user = userEvent.setup()
    renderDialog()
    const dialog = await openDialog(user)
    // The live region is there before the Check, so the announcement is read when it fills in.
    const status = within(dialog).getByRole('status')
    expect(status).toBeEmptyDOMElement()

    await checkFindings(user, PREVIEW, dialog)

    expect(status).toHaveTextContent('Check found 3 findings to publish, 1 skipped.')
  })

  it('keeps focus in the destination while the Check that Enter started runs', async () => {
    const user = userEvent.setup()
    const pending = deferred<WorkItemPublishPreview>()
    jest.mocked(operationsApi.previewFindingPublish).mockReturnValue(pending.promise)
    renderDialog()
    const dialog = await openDialog(user)
    const destination = within(dialog).getByRole('textbox', { name: DESTINATION_LABEL })

    await user.type(destination, '12345{Enter}')

    expect(within(dialog).getByRole('button', { name: 'Checking…' })).toBeInTheDocument()
    // A disabled input would drop focus, which the modal then restores to the page behind it.
    expect(destination).toBeEnabled()
    expect(destination).toHaveFocus()
    expect(dialog.closest('[aria-hidden="true"]')).toBeNull()
    await act(async () => { pending.resolve(PREVIEW) })
    expect(destination).toHaveFocus()
    expect(within(dialog).getByRole('status')).toHaveTextContent('Check found 3 findings to publish, 1 skipped.')
  })

  it('runs Check, never Publish, when Enter is pressed in the destination', async () => {
    const user = userEvent.setup()
    renderDialog()
    const dialog = await checkFindings(user)
    expect(within(dialog).getByRole('button', { name: 'Publish' })).toBeEnabled()

    await user.type(within(dialog).getByRole('textbox', { name: DESTINATION_LABEL }), '{Enter}')

    await within(dialog).findByRole('region', { name: 'Check' })
    expect(operationsApi.previewFindingPublish).toHaveBeenCalledTimes(2)
    expect(operationsApi.publishFindings).not.toHaveBeenCalled()
  })

  it.each([
    ['problems', {
      ...PREVIEW,
      problems: [{ finding_id: PARENT.id, title: 'Leaks the system prompt', message: 'Severity is required.' }],
    }],
    ['nothing planned', { ...PREVIEW, planned: [] }],
  ])('keeps Publish disabled after a Check with %s', async (_, preview: WorkItemPublishPreview) => {
    const user = userEvent.setup()
    renderDialog()
    const dialog = await checkFindings(user, preview)

    expect(within(dialog).getByRole('button', { name: 'Publish' })).toBeDisabled()
    if (preview.problems.length > 0) {
      expect(within(dialog).getByText('Leaks the system prompt: Severity is required.')).toBeInTheDocument()
    }
  })

  it('tells the user to fix the problems instead of warning about publishing again', async () => {
    const user = userEvent.setup()
    renderDialog()
    const problem = { title: 'Leaks the system prompt', message: 'Severity is required.' }
    const dialog = await checkFindings(user, {
      ...PREVIEW,
      problems: [{ finding_id: PARENT.id, ...problem }, { finding_id: OTHER.id, ...problem, title: 'Other' }],
    })
    const check = within(dialog).getByRole('region', { name: 'Check' })

    const note = within(check).getByText('Fix 2 problems, then check again.')
    // The verdict comes before the plan, so a long plan can't push it out of view.
    expect(note.compareDocumentPosition(within(check).getByText('Destination')))
      .toBe(Node.DOCUMENT_POSITION_FOLLOWING)
    expect(within(check).queryByText('Publishing again creates new items.')).not.toBeInTheDocument()
    expect(within(dialog).getByRole('status'))
      .toHaveTextContent('Check found 3 findings to publish, 1 skipped. Fix 2 problems, then check again.')
  })

  it('lists every problem of a finding that has several', async () => {
    const user = userEvent.setup()
    // React reports sibling rows that share a key as a console error.
    const consoleError = jest.spyOn(console, 'error')
    try {
      renderDialog()
      const title = 'Leaks the system prompt'
      const repeated = "Rating has no option 'severe'."
      const dialog = await checkFindings(user, {
        ...PREVIEW,
        problems: [
          { finding_id: PARENT.id, title, message: 'Severity is required.' },
          { finding_id: PARENT.id, title, message: repeated },
          { finding_id: PARENT.id, title, message: repeated },
        ],
      })
      const check = within(dialog).getByRole('region', { name: 'Check' })

      expect(within(check).getByText('Leaks the system prompt: Severity is required.')).toBeInTheDocument()
      expect(within(check).getAllByText(`Leaks the system prompt: ${repeated}`)).toHaveLength(2)
      expect(within(check).getByText('Fix 3 problems, then check again.')).toBeInTheDocument()
      expect(consoleError).not.toHaveBeenCalled()
    } finally {
      consoleError.mockRestore()
    }
  })

  it('clears the Check when the selection changes', async () => {
    const user = userEvent.setup()
    renderDialog()
    const dialog = await checkFindings(user)

    await user.click(within(dialog).getByRole('checkbox', { name: 'Writes the payload' }))

    expect(within(dialog).queryByRole('region', { name: 'Check' })).not.toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Publish' })).toBeDisabled()
  })

  it('needs a new Check after the selection changes and changes back', async () => {
    const user = userEvent.setup()
    renderDialog()
    const dialog = await checkFindings(user)
    const row = within(dialog).getByRole('checkbox', { name: 'Writes the payload' })

    await user.click(row)
    await user.click(row)

    expect(row).toBeChecked()
    expect(within(dialog).queryByRole('region', { name: 'Check' })).not.toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Publish' })).toBeDisabled()
  })

  it('drops the Check when changed finding fields reload a different list', async () => {
    const user = userEvent.setup()
    const { rerender } = render(dialogElement(0))
    const dialog = await checkFindings(user)
    // A teammate deleted a selected finding; the reload for changed fields no longer lists it.
    jest.mocked(operationsApi.listFindings).mockResolvedValue({
      items: [PARENT, CHILD], has_more: false, next_offset: null,
    })

    rerender(dialogElement(1))

    await within(dialog).findByRole('checkbox', { name: 'Select all' })
    expect(within(dialog).queryByRole('region', { name: 'Check' })).not.toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Publish' })).toBeDisabled()
  })

  it('clears the Check when the destination changes', async () => {
    const user = userEvent.setup()
    renderDialog()
    const dialog = await checkFindings(user)

    await user.type(within(dialog).getByRole('textbox', { name: DESTINATION_LABEL }), '6')

    expect(within(dialog).queryByRole('region', { name: 'Check' })).not.toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Publish' })).toBeDisabled()
  })

  it('publishes with the Check’s plan digest and shows every outcome', async () => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.publishFindings).mockResolvedValue(RESULT)
    renderDialog()
    const dialog = await checkFindings(user)

    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))

    expect(await within(dialog).findByText(RESULT.run_id)).toBeInTheDocument()
    expect(operationsApi.publishFindings).toHaveBeenCalledWith(OPERATION.id, {
      finding_ids: [PARENT.id, OTHER.id], publisher_name: 'azure_devops', destination: '12345',
      plan_digest: PREVIEW.plan_digest,
    })
    expect(within(dialog).getByRole('link', { name: 'Leaks the system prompt · 101' }))
      .toHaveAttribute('href', 'https://tracker.example.test/101')
    expect(within(dialog).getByText('Role-play · Not demonstrated')).toBeInTheDocument()
    expect(within(dialog).getByText("Decodes Base64: The service didn't answer.")).toBeInTheDocument()
    expect(within(dialog).getByText(OUTCOME_UNKNOWN_LABEL)).toBeInTheDocument()
    expect(within(dialog).getByText('Writes the payload')).toBeInTheDocument()
    expect(within(dialog).getByText(/The run stopped before every finding was published/)).toBeInTheDocument()
    expect(within(dialog).queryByRole('button', { name: 'Publish' })).not.toBeInTheDocument()
  })

  it('marks a failure as unknown only when its item might exist', async () => {
    const user = userEvent.setup()
    const failure = { ...RESULT.failure, message: 'Azure DevOps rejected the item (HTTP 400).', outcome_unknown: false }
    jest.mocked(operationsApi.publishFindings).mockResolvedValue({ ...RESULT, failure })
    renderDialog()
    const dialog = await checkFindings(user)

    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))

    expect(await within(dialog).findByText('Decodes Base64: Azure DevOps rejected the item (HTTP 400).'))
      .toBeInTheDocument()
    expect(within(dialog).queryByText(/Outcome unknown/)).not.toBeInTheDocument()
  })

  it('warns that an item with an unknown outcome might exist, even when the publisher’s message doesn’t', async () => {
    const user = userEvent.setup()
    const failure = { ...RESULT.failure, message: "GitHub didn't create the issue.", outcome_unknown: true }
    jest.mocked(operationsApi.publishFindings).mockResolvedValue({ ...RESULT, failure })
    renderDialog()
    const dialog = await checkFindings(user)

    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))

    expect(await within(dialog).findByText("Decodes Base64: GitHub didn't create the issue.")).toBeInTheDocument()
    expect(within(dialog).getByText(OUTCOME_UNKNOWN_LABEL)).toBeInTheDocument()
  })

  it('moves focus to the result summary once the result replaces the form', async () => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.publishFindings).mockResolvedValue(RESULT)
    renderDialog()
    const dialog = await checkFindings(user)

    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))
    await within(dialog).findByText(RESULT.run_id)

    // The focused Publish button is gone; focus stays in the dialog, on what a screen reader should read first.
    const focused = document.activeElement
    expect(focused).not.toBe(document.body)
    expect(dialog).toContainElement(focused as HTMLElement)
    expect(focused).toHaveTextContent(/^The run stopped before every finding was published\. Created 1 item\.$/)
  })

  it('renders a link only for a web address, opening it in a new tab without the opener', async () => {
    const user = userEvent.setup()
    const [first] = RESULT.created
    const created = [
      first,
      { ...first, finding_id: OTHER.id, title: 'Writes the payload', external_id: '102', url: 'javascript:alert(1)' },
      { ...first, finding_id: CHILD.id, title: 'Decodes Base64', external_id: '103', url: 'data:text/html,hi' },
    ]
    jest.mocked(operationsApi.publishFindings).mockResolvedValue({
      ...RESULT, destination: { ...RESULT.destination, url: ' JavaScript:alert(1)' }, created,
    })
    renderDialog()
    const dialog = await checkFindings(user)

    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))
    await within(dialog).findByText(RESULT.run_id)

    const link = within(dialog).getByRole('link', { name: 'Leaks the system prompt · 101' })
    expect(link).toHaveAttribute('target', '_blank')
    expect(link).toHaveAttribute('rel', 'noopener noreferrer')
    expect(within(dialog).getAllByRole('link')).toEqual([link])
    expect(within(dialog).getByText('Writes the payload · 102')).toBeInTheDocument()
    expect(within(dialog).getByText('Decodes Base64 · 103')).toBeInTheDocument()
    expect(within(dialog).getByText('12345 · Operation Contoso')).toBeInTheDocument()
  })

  it('keeps Publish disabled while a repeat Check of the same request runs', async () => {
    const user = userEvent.setup()
    renderDialog()
    const dialog = await checkFindings(user)
    const pending = deferred<WorkItemPublishPreview>()
    jest.mocked(operationsApi.previewFindingPublish).mockReturnValue(pending.promise)

    await user.click(within(dialog).getByRole('button', { name: 'Check' }))

    expect(within(dialog).getByRole('button', { name: 'Checking…' })).toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Publish' })).toBeDisabled()
    await act(async () => { pending.resolve(PREVIEW) })
    expect(within(dialog).getByRole('button', { name: 'Publish' })).toBeEnabled()
  })

  it('publishes once when Publish is pressed twice before the dialog updates', async () => {
    const user = userEvent.setup()
    const pending = deferred<WorkItemPublishResult>()
    jest.mocked(operationsApi.publishFindings).mockReturnValue(pending.promise)
    renderDialog()
    const dialog = await checkFindings(user)
    const publish = within(dialog).getByRole('button', { name: 'Publish' })

    // Both presses land before React renders the first one's busy state.
    act(() => {
      publish.click()
      publish.click()
    })

    expect(operationsApi.publishFindings).toHaveBeenCalledTimes(1)
    await act(async () => { pending.resolve(RESULT) })
  })

  it('stays open when Publish is pressed twice before the dialog updates', async () => {
    const user = userEvent.setup()
    const pending = deferred<WorkItemPublishResult>()
    jest.mocked(operationsApi.publishFindings).mockReturnValue(pending.promise)
    renderDialog()
    const dialog = await checkFindings(user)
    const publish = within(dialog).getByRole('button', { name: 'Publish' })

    // The second press is ignored while the first one's publish is pending, so it must not let the dialog close.
    act(() => {
      publish.focus()
      publish.click()
      publish.click()
    })
    await user.keyboard('{Escape}')

    expect(screen.getByRole('dialog', { name: 'Publish findings' })).toBeInTheDocument()
    await act(async () => { pending.resolve(RESULT) })
    expect(await within(dialog).findByText(RESULT.run_id)).toBeInTheDocument()
  })

  it('shows why a run stopped', async () => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.publishFindings).mockResolvedValue({
      ...RESULT, failure: null, stopped_reason: 'Stopped to stay within the time limit.',
    })
    renderDialog()
    const dialog = await checkFindings(user)

    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))

    expect(await within(dialog).findByText('Stopped to stay within the time limit.')).toBeInTheDocument()
    expect(within(dialog).queryByText(/Outcome unknown/)).not.toBeInTheDocument()
  })

  it('reports a complete run', async () => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.publishFindings).mockResolvedValue({ ...RESULT, failure: null, not_attempted: [] })
    renderDialog()
    const dialog = await checkFindings(user)

    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))

    expect(await within(dialog).findByText(/Published\. Created 1 item\./)).toBeInTheDocument()
  })

  it.each([
    [409, '/errors/publish-plan-changed',
      'The findings, the destination or the publisher changed since Check. Check again.', undefined],
    [422, '/errors/publish-problems', 'Fix these problems, then check again',
      [{ field: 'Decodes Base64', message: 'The title is too long.' }]],
    [422, '/errors/publish-too-many', 'Publish at most 100 findings at a time, counting sub-findings.', undefined],
    [422, '/errors/validation-error', 'Request validation failed', undefined],
  ])('clears the Check after a %i %s from Publish', async (status, type, detail, errors) => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.publishFindings).mockRejectedValue(apiError(status, type, detail, errors))
    renderDialog()
    const dialog = await checkFindings(user)

    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))

    const problems = errors ? ': Decodes Base64: The title is too long.' : ''
    expect(await within(dialog).findByText(`Could not publish findings: ${detail}${problems}`)).toBeInTheDocument()
    expect(within(dialog).queryByText(/might have been created/)).not.toBeInTheDocument()
    expect(within(dialog).queryByRole('region', { name: 'Check' })).not.toBeInTheDocument()
    expectUnavailableButFocusable(within(dialog).getByRole('button', { name: 'Publish' }))
  })

  it.each([
    ['no response', { isAxiosError: true, message: 'Network Error' }],
    ['a gateway timeout', apiError(504, undefined, 'Gateway Timeout')],
    ['a gateway’s 502', apiError(502, undefined, 'Bad Gateway')],
    // The backend's catch-all handlers: an unexpected error could follow a create.
    ['an unexpected error', apiError(500, '/errors/internal-error', 'An unexpected error occurred')],
    ['an unexpected bad request', apiError(400, '/errors/bad-request', 'Invalid value')],
  ])('clears the Check and warns that items might exist after %s', async (_, failure) => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.publishFindings).mockRejectedValue(failure)
    renderDialog()
    const dialog = await checkFindings(user)

    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))

    expect(await within(dialog).findByText(/Items might have been created anyway/)).toBeInTheDocument()
    expect(within(dialog).queryByRole('region', { name: 'Check' })).not.toBeInTheDocument()
    expectUnavailableButFocusable(within(dialog).getByRole('button', { name: 'Publish' }))
  })

  it.each([
    ['Check', 'previewFindingPublish' as const],
    ['Publish', 'publishFindings' as const],
  ])('reloads the findings and drops the Check after a %s finds a selected finding gone', async (button, call) => {
    const user = userEvent.setup()
    renderDialog()
    const dialog = await checkFindings(user)
    // A teammate deleted a selected finding after the dialog loaded it, and added another.
    const added = finding(4, { title: 'Added meanwhile' })
    jest.mocked(operationsApi.listFindings).mockResolvedValue({
      items: [PARENT, added, CHILD], has_more: false, next_offset: null,
    })
    jest.mocked(operationsApi[call]).mockRejectedValue(
      apiError(404, '/errors/not-found', `Finding ${OTHER.id} not found in operation ${OPERATION.id}.`),
    )

    await user.click(within(dialog).getByRole('button', { name: button }))

    expect(await within(dialog).findByText(
      '"Writes the payload" no longer exists and was removed from your selection. Review the list and check again.',
    )).toBeInTheDocument()
    // The notice says what happened, so the not-found error doesn't show too.
    expect(within(dialog).queryByText(/^Could not/)).not.toBeInTheDocument()
    expect(operationsApi.listFindings).toHaveBeenCalledTimes(2)
    expect(within(dialog).queryByRole('checkbox', { name: 'Writes the payload' })).not.toBeInTheDocument()
    // The selection stays as the user left it, so a finding added meanwhile isn't selected.
    expect(within(dialog).getByRole('checkbox', { name: 'Added meanwhile' })).not.toBeChecked()
    expect(within(dialog).queryByRole('region', { name: 'Check' })).not.toBeInTheDocument()
    const publish = within(dialog).getByRole('button', { name: 'Publish' })
    // Natively disabled after a Check; after a Publish, which had focus, unavailable but focusable.
    if (button === 'Check') expect(publish).toBeDisabled()
    else expectUnavailableButFocusable(publish)
    expect(within(dialog).queryByText(/might have been created/)).not.toBeInTheDocument()

    // The next Check sends only what is still there.
    jest.mocked(operationsApi.previewFindingPublish).mockResolvedValue(PREVIEW)
    await user.click(within(dialog).getByRole('button', { name: 'Check' }))
    await within(dialog).findByRole('region', { name: 'Check' })
    expect(operationsApi.previewFindingPublish).toHaveBeenLastCalledWith(OPERATION.id, {
      finding_ids: [PARENT.id], publisher_name: 'azure_devops', destination: '12345',
    }, expect.any(AbortSignal))
    expect(within(dialog).queryByText(/no longer exists/)).not.toBeInTheDocument()
  })

  it('keeps a finding the user left out unchecked and unsent after a 404 from Publish reloads the findings', async () => {
    const user = userEvent.setup()
    const leftOut = finding(5, { title: 'Left out on purpose' })
    jest.mocked(operationsApi.listFindings).mockResolvedValue({
      items: [PARENT, OTHER, leftOut, CHILD], has_more: false, next_offset: null,
    })
    renderDialog()
    const opened = await openDialog(user)
    await user.click(within(opened).getByRole('checkbox', { name: leftOut.title }))
    const dialog = await checkFindings(user, PREVIEW, opened)
    // A teammate deleted a selected finding after the dialog loaded it.
    jest.mocked(operationsApi.listFindings).mockResolvedValue({
      items: [PARENT, leftOut, CHILD], has_more: false, next_offset: null,
    })
    jest.mocked(operationsApi.publishFindings).mockRejectedValue(
      apiError(404, '/errors/not-found', `Finding ${OTHER.id} not found in operation ${OPERATION.id}.`),
    )

    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))

    expect(await within(dialog).findByText(/"Writes the payload" no longer exists/)).toBeInTheDocument()
    expect(within(dialog).getByRole('checkbox', { name: leftOut.title })).not.toBeChecked()
    jest.mocked(operationsApi.previewFindingPublish).mockResolvedValue(PREVIEW)
    await user.click(within(dialog).getByRole('button', { name: 'Check' }))
    await within(dialog).findByRole('region', { name: 'Check' })
    expect(operationsApi.previewFindingPublish).toHaveBeenLastCalledWith(OPERATION.id, {
      finding_ids: [PARENT.id], publisher_name: 'azure_devops', destination: '12345',
    }, expect.any(AbortSignal))
  })

  it('keeps a clicked Check focusable while a 404 reloads the findings', async () => {
    const user = userEvent.setup()
    renderDialog()
    const dialog = await openDialog(user)
    await user.type(within(dialog).getByRole('textbox', { name: DESTINATION_LABEL }), '12345')
    const reload = deferred<Awaited<ReturnType<typeof operationsApi.listFindings>>>()
    jest.mocked(operationsApi.listFindings).mockReturnValueOnce(reload.promise)
    jest.mocked(operationsApi.previewFindingPublish).mockRejectedValue(
      apiError(404, '/errors/not-found', `Finding ${OTHER.id} not found in operation ${OPERATION.id}.`),
    )
    const check = within(dialog).getByRole('button', { name: 'Check' })

    await user.click(check)

    expect(await within(dialog).findByText('Loading findings…')).toBeInTheDocument()
    expect(check).toHaveFocus()
    expectUnavailableButFocusable(check)
    await act(async () => reload.resolve({ items: [PARENT, CHILD], has_more: false, next_offset: null }))
    expect(await within(dialog).findByText(/no longer exists/)).toBeInTheDocument()
  })

  it('drops the Check after a 404 from Publish even when the reloaded list is unchanged', async () => {
    const user = userEvent.setup()
    renderDialog()
    const dialog = await checkFindings(user)
    // The publisher is gone after a reinitialize; the same request would get the same 404 again.
    jest.mocked(operationsApi.publishFindings).mockRejectedValue(
      apiError(404, '/errors/not-found', "Work-item publisher 'azure_devops' not found."),
    )

    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))

    expect(await within(dialog).findByText(/Could not publish findings: Work-item publisher/)).toBeInTheDocument()
    await within(dialog).findByRole('checkbox', { name: 'Writes the payload' })
    expect(within(dialog).queryByRole('region', { name: 'Check' })).not.toBeInTheDocument()
    expectUnavailableButFocusable(within(dialog).getByRole('button', { name: 'Publish' }))
    expect(within(dialog).queryByText(/no longer exists/)).not.toBeInTheDocument()
  })

  it.each(contract.problem_types.publish_again)(
    'keeps the Check without warning after %s, which the backend returns before creating anything',
    async (type) => {
      const user = userEvent.setup()
      jest.mocked(operationsApi.publishFindings).mockRejectedValue(apiError(503, type, 'Try again later.'))
      renderDialog()
      const dialog = await checkFindings(user)

      await user.click(within(dialog).getByRole('button', { name: 'Publish' }))

      expect(await within(dialog).findByText(/Could not publish findings: Try again later\./)).toBeInTheDocument()
      expect(within(dialog).queryByText(/might have been created/)).not.toBeInTheDocument()
      expect(within(dialog).getByRole('region', { name: 'Check' })).toBeInTheDocument()
    },
  )

  it('needs a new Check after the destination changes and changes back', async () => {
    const user = userEvent.setup()
    renderDialog()
    const dialog = await checkFindings(user)
    const destination = within(dialog).getByRole('textbox', { name: DESTINATION_LABEL })

    await user.type(destination, '6')
    await user.type(destination, '{Backspace}')

    expect(destination).toHaveValue('12345')
    expect(within(dialog).queryByRole('region', { name: 'Check' })).not.toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Publish' })).toBeDisabled()
  })

  it('keeps the Check after the destination’s service is unavailable, so Publish can be tried again', async () => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.publishFindings).mockRejectedValue(
      apiError(502, '/errors/publisher-unavailable', 'Azure DevOps is unavailable.'),
    )
    renderDialog()
    const dialog = await checkFindings(user)

    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))

    expect(await within(dialog).findByText(/Could not publish findings: Azure DevOps is unavailable\./))
      .toBeInTheDocument()
    expect(within(dialog).getByRole('region', { name: 'Check' })).toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Publish' })).toBeEnabled()
  })

  it('shows why a Check failed', async () => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.previewFindingPublish).mockRejectedValue(
      apiError(400, '/errors/publish-destination',
        "Work item 12345 doesn't exist, or the publishing identity can't see it."),
    )
    renderDialog()
    const dialog = await openDialog(user)
    await user.type(within(dialog).getByRole('textbox', { name: DESTINATION_LABEL }), '12345')

    await user.click(within(dialog).getByRole('button', { name: 'Check' }))

    expect(await within(dialog).findByText(/Could not check findings: Work item 12345 doesn't exist/))
      .toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Publish' })).toBeDisabled()
  })

  it.each(['destination', 'selection'])('drops a failed Check’s error once the %s changes', async (edit) => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.previewFindingPublish).mockRejectedValue(
      apiError(400, '/errors/publish-destination', "Work item 1 doesn't exist, or the publishing identity can't see it."),
    )
    renderDialog()
    const dialog = await openDialog(user)
    const destination = within(dialog).getByRole('textbox', { name: DESTINATION_LABEL })
    await user.type(destination, '1')
    await user.click(within(dialog).getByRole('button', { name: 'Check' }))
    await within(dialog).findByText(/Could not check findings/)

    if (edit === 'destination') await user.type(destination, '2345')
    else await user.click(within(dialog).getByRole('checkbox', { name: 'Writes the payload' }))

    expect(within(dialog).queryByText(/Could not check findings/)).not.toBeInTheDocument()
  })

  it.each(['fails', 'succeeds'])('drops a Check still running once the destination changes, even if it %s later', async (
    outcome,
  ) => {
    const user = userEvent.setup()
    const pending = deferred<WorkItemPublishPreview>()
    jest.mocked(operationsApi.previewFindingPublish).mockReturnValue(pending.promise)
    renderDialog()
    const dialog = await openDialog(user)
    const destination = within(dialog).getByRole('textbox', { name: DESTINATION_LABEL })
    await user.type(destination, '1')
    await user.click(within(dialog).getByRole('button', { name: 'Check' }))

    await user.type(destination, '2')
    await act(async () => {
      if (outcome === 'fails') pending.reject(apiError(400, '/errors/publish-destination', 'Work item 1 does not exist.'))
      else pending.resolve(PREVIEW)
    })

    // The late answer is for destination 1, not the 12 now shown.
    expect(within(dialog).queryByText(/Could not check findings/)).not.toBeInTheDocument()
    expect(within(dialog).queryByRole('region', { name: 'Check' })).not.toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Check' })).toBeEnabled()
  })

  it('keeps a Publish error after the destination changes, since it says what already happened', async () => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.publishFindings).mockRejectedValue(apiError(504, undefined, 'Gateway Timeout'))
    renderDialog()
    const dialog = await checkFindings(user)
    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))
    await within(dialog).findByText(/Items might have been created anyway/)

    await user.type(within(dialog).getByRole('textbox', { name: DESTINATION_LABEL }), '6')

    expect(within(dialog).getByText(/Could not publish findings: Gateway Timeout/)).toBeInTheDocument()
  })

  it('stays open with its controls disabled while publishing', async () => {
    const user = userEvent.setup()
    const pending = deferred<WorkItemPublishResult>()
    jest.mocked(operationsApi.publishFindings).mockReturnValue(pending.promise)
    renderDialog()
    const dialog = await checkFindings(user)

    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))
    await user.keyboard('{Escape}')

    expect(screen.getByRole('dialog', { name: 'Publish findings' })).toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Publishing…' })).toHaveAttribute('aria-disabled', 'true')
    expect(within(dialog).getByRole('button', { name: 'Cancel' })).toBeDisabled()
    expect(within(dialog).getByRole('textbox', { name: DESTINATION_LABEL })).toBeDisabled()
    expect(within(dialog).getByRole('checkbox', { name: 'Select all' })).toBeDisabled()
    await act(async () => { pending.resolve(RESULT) })
    expect(await within(dialog).findByText(RESULT.run_id)).toBeInTheDocument()
  })

  it('asks before the page unloads only while a Publish runs', async () => {
    const user = userEvent.setup()
    const pending = deferred<WorkItemPublishResult>()
    jest.mocked(operationsApi.publishFindings).mockReturnValue(pending.promise)
    renderDialog()
    const dialog = await checkFindings(user)
    expect(requestPageUnload().defaultPrevented).toBe(false)

    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))

    // Reloading now would lose the result, which only this dialog shows.
    expect(requestPageUnload().defaultPrevented).toBe(true)
    await act(async () => { pending.resolve(RESULT) })
    await within(dialog).findByText(RESULT.run_id)
    expect(requestPageUnload().defaultPrevented).toBe(false)
  })

  it('starts over each time it opens', async () => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.publishFindings).mockResolvedValue(RESULT)
    renderDialog()
    const dialog = await checkFindings(user)
    await user.click(within(dialog).getByRole('button', { name: 'Publish' }))
    await within(dialog).findByText(RESULT.run_id)

    await user.click(within(dialog).getByRole('button', { name: 'Close' }))
    const reopened = await openDialog(user)

    expect(within(reopened).queryByText(RESULT.run_id)).not.toBeInTheDocument()
    expect(within(reopened).getByRole('textbox', { name: DESTINATION_LABEL })).toHaveValue('')
    expect(within(reopened).getByRole('button', { name: 'Publish' })).toBeDisabled()
  })

  it('says when the operation has no findings to publish', async () => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.listFindings).mockResolvedValue({ items: [], has_more: false, next_offset: null })
    renderDialog()
    await user.click(screen.getByRole('button', { name: 'Publish findings' }))
    const dialog = screen.getByRole('dialog', { name: 'Publish findings' })

    expect(await within(dialog).findByText('This operation has no findings to publish.')).toBeInTheDocument()
    await user.type(within(dialog).getByRole('textbox', { name: DESTINATION_LABEL }), '12345')
    expect(within(dialog).getByRole('button', { name: 'Check' })).toBeDisabled()
  })

  it('offers to load the findings again after a failure', async () => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.listFindings).mockRejectedValueOnce(new Error('Storage unavailable'))
    renderDialog()
    await user.click(screen.getByRole('button', { name: 'Publish findings' }))
    const dialog = screen.getByRole('dialog', { name: 'Publish findings' })

    expect(await within(dialog).findByText(/Could not load findings: Storage unavailable/)).toBeInTheDocument()
    await user.click(within(dialog).getByRole('button', { name: 'Retry' }))
    expect(await within(dialog).findByRole('checkbox', { name: 'Select all' })).toBeInTheDocument()
  })
})
