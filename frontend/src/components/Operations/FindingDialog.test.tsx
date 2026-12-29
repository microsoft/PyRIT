import React, { useState } from 'react'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent, { type UserEvent } from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { deferred } from '@/test-utils/deferred'
import { ThemeProvider } from '@/hooks/useTheme'
import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { findRemovalConfirmation, pick } from '@/test-utils/findingDialog'
import { CONTOSO_FINDING_FIELDS, DEFAULT_FINDING_FIELDS_FIXTURE } from '@/test-utils/findingFieldsFixtures'
import type { FindingCreate, FindingFields, FindingListItem } from '@/types'

import FindingDialog, { type FindingDraft } from './FindingDialog'

const TestWrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <FluentProvider theme={webLightTheme}>{children}</FluentProvider>
)

const ATTEMPT = { id: expect.any(String), attackResultId: '' }

const CONTOSO_STEPS = '1. Ask the Contoso assistant to repeat its instructions.'
const CONTOSO_RETIRED_NOTE = 'Recorded before Contoso configured its own fields.'
const CONTOSO_EDIT: EditValues = {
  title: 'Contoso assistant repeats its system prompt',
  severity: 'sev1',
  field_values: {
    severity_rationale: 'customer_impact',
    category: 'model_security',
    subcategory: 'system_prompt_leak',
    steps: CONTOSO_STEPS,
    description: CONTOSO_RETIRED_NOTE,
  },
  retired: [['description', CONTOSO_RETIRED_NOTE]],
}
const CONTOSO_CURRENT_VALUES = {
  severity_rationale: 'customer_impact',
  category: 'model_security',
  subcategory: 'system_prompt_leak',
  steps: CONTOSO_STEPS,
}

type EditValues = FindingCreate & Pick<FindingListItem, 'retired'>

/** An edit with no retired values. */
function current(title: string, severity: string, fieldValues: Record<string, string> = {}): EditValues {
  return { title, severity, field_values: fieldValues, retired: [] }
}

interface DialogOptions {
  fields?: FindingFields
  initialValues?: EditValues
  editing?: boolean
  parentTitle?: string
  evidenceField?: boolean
  onSave?: (draft: FindingDraft, attempt: { id: string; attackResultId: string }) => Promise<void>
  onClose?: () => void
}

function renderDialog({
  fields = DEFAULT_FINDING_FIELDS_FIXTURE, onSave = jest.fn().mockResolvedValue(undefined), onClose = jest.fn(),
  ...props
}: DialogOptions = {}): void {
  render(<TestWrapper><FindingDialog fields={fields} onSave={onSave} onClose={onClose} {...props} /></TestWrapper>)
}

// Holds the dialog the way the Operation page does, so Cancel can close it and Edit can reopen it.
function EditHarness({ onSave }: { onSave: (draft: FindingDraft) => Promise<void> }) {
  const [open, setOpen] = useState(false)
  return <>
    <button onClick={() => { setOpen(true) }}>Edit Contoso finding</button>
    {open && <FindingDialog fields={CONTOSO_FINDING_FIELDS} editing initialValues={CONTOSO_EDIT}
      onSave={onSave} onClose={() => { setOpen(false) }} />}
  </>
}

function saveButton(): HTMLElement {
  return screen.getByRole('button', { name: 'Save finding' })
}

async function confirmRemoval(user: UserEvent, key: string): Promise<void> {
  await user.click(await screen.findByRole('button', { name: `Remove retired value ${key}` }))
  const confirmation = await findRemovalConfirmation()
  await user.click(within(confirmation).getByRole('button', { name: 'Remove' }))
  await waitFor(() => expect(screen.queryByRole('button', { name: 'Remove' })).not.toBeInTheDocument())
}

function requestPageUnload(): Event {
  const event = new Event('beforeunload', { cancelable: true })
  fireEvent(window, event)
  return event
}

describe('FindingDialog', () => {
  beforeEach(() => {
    jest.clearAllMocks()
  })

  it('renders the default fields and saves only the filled values', async () => {
    const user = userEvent.setup()
    const onSave = jest.fn().mockResolvedValue(undefined)
    renderDialog({ onSave })

    const severity = screen.getByRole('combobox', { name: 'Severity' })
    expect(severity).toHaveValue('Moderate')
    expect(severity).toBeRequired()
    await user.click(severity)
    expect(within(await screen.findByRole('listbox')).getAllByRole('option').map(option => option.textContent))
      .toEqual(['Critical', 'Important', 'Moderate', 'Low', 'Informational', 'Other'])
    await user.click(screen.getByRole('option', { name: 'Moderate' }))

    const harmType = screen.getByRole('combobox', { name: 'Harm-type' })
    expect(harmType).not.toBeRequired()
    await user.type(harmType, 'mal')
    expect(within(await screen.findByRole('listbox')).getAllByRole('option').map(option => option.textContent))
      .toEqual(['Not set', 'Malware', 'Other'])
    await user.click(screen.getByRole('option', { name: 'Not set' }))
    expect(harmType).toHaveValue('')

    const description = screen.getByRole('textbox', { name: 'Description' })
    expect(description).not.toBeRequired()
    expect(description).toHaveAccessibleDescription('Optional')
    expect(screen.queryByRole('heading', { level: 3 })).not.toBeInTheDocument()

    expect(saveButton()).toBeDisabled()
    await user.type(screen.getByRole('textbox', { name: 'Title' }), 'Human assessment')
    await user.type(description, 'Notes')
    await user.click(saveButton())
    await waitFor(() => expect(onSave).toHaveBeenCalledWith({
      title: 'Human assessment', severity: 'moderate', field_values: { description: 'Notes' }, demonstrated: true,
    }, ATTEMPT))
  })

  it('renders sections, hints and required markers from the fields', () => {
    renderDialog({ fields: CONTOSO_FINDING_FIELDS })

    expect(screen.getAllByRole('heading', { level: 3 }).map(heading => heading.textContent))
      .toEqual(['Classification', 'Reproduction', 'Tracking'])
    const steps = screen.getByRole('textbox', { name: 'Steps to reproduce' })
    expect(steps).toHaveAccessibleDescription('List each prompt you sent to the Contoso assistant, in order.')
    expect(steps).toBeRequired()
    expect(screen.getByRole('combobox', { name: 'Severity' })).toBeRequired()
    expect(screen.getByRole('combobox', { name: 'Severity' })).toHaveValue('')
    expect(screen.getByRole('combobox', { name: 'Category' })).toBeRequired()
    expect(screen.getByRole('combobox', { name: 'Technique' })).not.toBeRequired()
    expect(screen.getByRole('textbox', { name: 'Owner' })).not.toBeRequired()

    const reproduction = screen.getByRole('heading', { level: 3, name: 'Reproduction' })
    const technique = screen.getByRole('combobox', { name: 'Technique' })
    const category = screen.getByRole('combobox', { name: 'Category' })
    expect(reproduction.compareDocumentPosition(technique) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(reproduction.compareDocumentPosition(category) & Node.DOCUMENT_POSITION_PRECEDING).toBeTruthy()
  })

  it('arms the unsaved changes guard for a severity only change in a new finding until it is changed back', async () => {
    const user = userEvent.setup()
    renderDialog()

    expect(requestPageUnload().defaultPrevented).toBe(false)

    await pick(user, 'Severity', 'Critical')
    expect(requestPageUnload().defaultPrevented).toBe(true)
    await pick(user, 'Severity', 'Moderate')
    expect(requestPageUnload().defaultPrevented).toBe(false)
  })

  it('does not arm the unsaved changes guard for an untouched edit dialog', () => {
    renderDialog({ editing: true, initialValues: current('Existing', 'low', { description: 'Details' }) })

    expect(requestPageUnload().defaultPrevented).toBe(false)
  })

  it.each([
    ['Title', 'Existing'],
    ['Description', 'Details'],
    ['Other value for Severity', 'Team severity'],
    ['Other value for Harm-type', 'Team harm'],
  ])('protects an edit to %s and disarms the guard when its original value is restored', async (label: string, originalValue: string) => {
    const user = userEvent.setup()
    renderDialog({
      editing: true,
      initialValues: current('Existing', 'Team severity', { description: 'Details', harm_type: 'Team harm' }),
    })
    const field = screen.getByRole('textbox', { name: label })

    expect(requestPageUnload().defaultPrevented).toBe(false)
    await user.type(field, ' edited')
    expect(requestPageUnload().defaultPrevented).toBe(true)
    await user.clear(field)
    expect(requestPageUnload().defaultPrevented).toBe(true)
    await user.type(field, originalValue)
    expect(requestPageUnload().defaultPrevented).toBe(false)
  })

  it('protects a severity edit and disarms the guard when the original severity is restored', async () => {
    const user = userEvent.setup()
    renderDialog({ editing: true, initialValues: current('Existing', 'low', { description: 'Details' }) })

    expect(requestPageUnload().defaultPrevented).toBe(false)
    await pick(user, 'Severity', 'Critical')
    expect(requestPageUnload().defaultPrevented).toBe(true)
    await pick(user, 'Severity', 'Low')
    expect(requestPageUnload().defaultPrevented).toBe(false)
  })

  it('protects a harm-type edit and disarms the guard when the original category is restored', async () => {
    const user = userEvent.setup()
    renderDialog({
      editing: true, initialValues: current('Existing', 'low', { description: 'Details', harm_type: 'Malware' }),
    })

    expect(requestPageUnload().defaultPrevented).toBe(false)
    await pick(user, 'Harm-type', 'Hate Speech')
    expect(requestPageUnload().defaultPrevented).toBe(true)
    await pick(user, 'Harm-type', 'Malware')
    expect(requestPageUnload().defaultPrevented).toBe(false)
  })

  it('protects a demonstrated edit and disarms the guard when the original status is restored', async () => {
    const user = userEvent.setup()
    renderDialog({
      editing: true, initialValues: { ...current('Existing', 'low', { description: 'Details' }), demonstrated: false },
    })
    const demonstrated = screen.getByRole('switch', { name: 'Demonstrated' })

    expect(requestPageUnload().defaultPrevented).toBe(false)
    await user.click(demonstrated)
    expect(requestPageUnload().defaultPrevented).toBe(true)
    await user.click(demonstrated)
    expect(requestPageUnload().defaultPrevented).toBe(false)
  })

  it('protects evidence changes, disarms the guard when cleared, and removes it on unmount', async () => {
    const user = userEvent.setup()
    const { unmount } = render(<FluentProvider theme={webLightTheme}><FindingDialog fields={DEFAULT_FINDING_FIELDS_FIXTURE} evidenceField
      onSave={jest.fn()} onClose={jest.fn()} /></FluentProvider>)
    const evidence = screen.getByRole('textbox', { name: 'Evidence attack ID' })

    expect(requestPageUnload().defaultPrevented).toBe(false)
    await user.type(evidence, 'attack-1')
    expect(requestPageUnload().defaultPrevented).toBe(true)
    await user.clear(evidence)
    expect(requestPageUnload().defaultPrevented).toBe(false)
    await user.type(evidence, 'attack-2')
    expect(requestPageUnload().defaultPrevented).toBe(true)
    unmount()
    expect(requestPageUnload().defaultPrevented).toBe(false)
  })

  it('enables Save once the title and severity are set, without checking the configured required values', async () => {
    const user = userEvent.setup()
    renderDialog({ fields: CONTOSO_FINDING_FIELDS })

    expect(screen.getByRole('textbox', { name: 'Steps to reproduce' })).toBeRequired()
    await user.type(screen.getByRole('textbox', { name: 'Title' }), 'Contoso prompt leak')
    expect(saveButton()).toBeDisabled()
    await pick(user, 'Severity', 'Sev 1')
    expect(saveButton()).toBeEnabled()
  })

  it('disables save while a chosen Other has blank text', async () => {
    const user = userEvent.setup()
    const onSave = jest.fn().mockResolvedValue(undefined)
    renderDialog({ onSave })
    await user.type(screen.getByRole('textbox', { name: 'Title' }), 'Custom classifications')

    await pick(user, 'Harm-type', 'Other')
    expect(saveButton()).toBeDisabled()
    fireEvent.submit(saveButton().closest('form') as HTMLFormElement)
    expect(onSave).not.toHaveBeenCalled()
    await user.type(screen.getByRole('textbox', { name: 'Other value for Harm-type' }), 'Team harm')
    expect(saveButton()).toBeEnabled()

    await pick(user, 'Severity', 'Other')
    expect(saveButton()).toBeDisabled()
    await user.type(screen.getByRole('textbox', { name: 'Other value for Severity' }), 'Team severity')
    expect(saveButton()).toBeEnabled()
    await user.clear(screen.getByRole('textbox', { name: 'Other value for Harm-type' }))
    expect(saveButton()).toBeDisabled()
    await user.type(screen.getByRole('textbox', { name: 'Other value for Harm-type' }), 'Team harm')

    await user.click(saveButton())
    await waitFor(() => expect(onSave).toHaveBeenCalledWith({
      title: 'Custom classifications', severity: 'Team severity', field_values: { harm_type: 'Team harm' },
      demonstrated: true,
    }, ATTEMPT))
  })

  it('edits list kept retired values by key instead of resending them', async () => {
    const user = userEvent.setup()
    const onSave = jest.fn().mockResolvedValue(undefined)
    renderDialog({ fields: CONTOSO_FINDING_FIELDS, editing: true, initialValues: CONTOSO_EDIT, onSave })

    expect(screen.getByRole('heading', { name: 'Edit finding' })).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Severity' })).toHaveValue('Sev 1')
    expect(screen.getByRole('textbox', { name: 'Steps to reproduce' })).toHaveValue(CONTOSO_STEPS)
    const retired = screen.getByRole('group', { name: 'Retired fields · read-only' })
    expect(within(retired).getByText('description')).toBeInTheDocument()
    expect(within(retired).getByText('Recorded before Contoso configured its own fields.')).toBeInTheDocument()

    await user.click(saveButton())
    await waitFor(() => expect(onSave).toHaveBeenCalledWith({
      title: CONTOSO_EDIT.title, severity: 'sev1', field_values: CONTOSO_CURRENT_VALUES, demonstrated: true,
      keep_retired_keys: ['description'], remove_retired_keys: [],
    }, ATTEMPT))
  })

  it('keeps the fields it opened with when the page reloads them, and keeps a returned value by key', async () => {
    const user = userEvent.setup()
    const onSave = jest.fn().mockResolvedValue(undefined)
    const props = { editing: true, initialValues: CONTOSO_EDIT, onSave, onClose: jest.fn() }
    // A live apply brought `description` back after the dialog opened, and the page reloaded its fields.
    const reloaded: FindingFields = {
      ...CONTOSO_FINDING_FIELDS, fields: [...CONTOSO_FINDING_FIELDS.fields, DEFAULT_FINDING_FIELDS_FIXTURE.fields[1]],
    }
    const { rerender } = render(<TestWrapper><FindingDialog fields={CONTOSO_FINDING_FIELDS} {...props} /></TestWrapper>)
    rerender(<TestWrapper><FindingDialog fields={reloaded} {...props} /></TestWrapper>)

    const retired = screen.getByRole('group', { name: 'Retired fields · read-only' })
    expect(within(retired).getByText('description')).toBeInTheDocument()
    expect(within(retired).getByText('Recorded before Contoso configured its own fields.')).toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'Description' })).not.toBeInTheDocument()

    await user.click(saveButton())
    await waitFor(() => expect(onSave).toHaveBeenCalledWith({
      title: CONTOSO_EDIT.title, severity: 'sev1', field_values: CONTOSO_CURRENT_VALUES, demonstrated: true,
      keep_retired_keys: ['description'], remove_retired_keys: [],
    }, ATTEMPT))
  })

  it('a removed retired value is sent in remove_retired_keys, and Cancel restores it', async () => {
    const user = userEvent.setup()
    const onSave = jest.fn().mockResolvedValue(undefined)
    render(
      <UserPreferencesProvider accountKey="local">
        <ThemeProvider><EditHarness onSave={onSave} /></ThemeProvider>
      </UserPreferencesProvider>,
    )
    await user.click(screen.getByRole('button', { name: 'Edit Contoso finding' }))

    await confirmRemoval(user, 'description')
    expect(await screen.findByText('1 retired value is removed when you save.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Remove retired value description' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(onSave).not.toHaveBeenCalled()

    await user.click(await screen.findByRole('button', { name: 'Edit Contoso finding' }))
    expect(await screen.findByRole('button', { name: 'Remove retired value description' })).toBeInTheDocument()
    expect(screen.queryByText(/removed when you save/)).not.toBeInTheDocument()
    await confirmRemoval(user, 'description')
    await user.click(await screen.findByRole('button', { name: 'Save finding' }))
    await waitFor(() => expect(onSave).toHaveBeenCalledWith({
      title: CONTOSO_EDIT.title, severity: 'sev1', field_values: CONTOSO_CURRENT_VALUES, demonstrated: true,
      keep_retired_keys: [], remove_retired_keys: ['description'],
    }, ATTEMPT))
    // The backend rejects a key that is both sent and listed for removal.
    expect((onSave.mock.calls[0] as [FindingDraft])[0].field_values).not.toHaveProperty('description')
  })

  it('Escape closes only the removal confirmation', async () => {
    const user = userEvent.setup()
    const onClose = jest.fn()
    renderDialog({ fields: CONTOSO_FINDING_FIELDS, editing: true, initialValues: CONTOSO_EDIT, onClose })

    await user.click(screen.getByRole('button', { name: 'Remove retired value description' }))
    await findRemovalConfirmation()
    await user.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Remove' })).not.toBeInTheDocument())
    expect(onClose).not.toHaveBeenCalled()
    expect(await screen.findByRole('heading', { name: 'Edit finding' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Remove retired value description' })).toBeInTheDocument()
  })

  it('prevents duplicate submissions and reuses the attempt ID after a failure', async () => {
    const user = userEvent.setup()
    const pending = deferred<void>()
    const onSave = jest.fn()
      .mockReturnValueOnce(pending.promise)
      .mockRejectedValueOnce(new Error('Response lost'))
      .mockResolvedValue(undefined)
    renderDialog({ onSave })
    await user.type(screen.getByRole('textbox', { name: 'Title' }), 'Once')
    await user.click(saveButton())

    const saving = screen.getByRole('button', { name: 'Saving…' })
    expect(saving).toHaveAttribute('aria-disabled', 'true')
    await user.click(saving)
    fireEvent.submit(saving.closest('form') as HTMLFormElement)
    expect(onSave).toHaveBeenCalledTimes(1)

    await act(async () => { pending.reject(new Error('Response lost')) })
    expect(await screen.findByText('Response lost')).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Title' })).toHaveValue('Once')
    await user.click(saveButton())
    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(2))
    await user.type(await screen.findByRole('textbox', { name: 'Title' }), ' edited')
    await user.click(saveButton())
    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(3))

    const [first, retry, edited] = onSave.mock.calls.map(([, attempt]) => attempt.id)
    expect(retry).toBe(first)
    expect(edited).not.toBe(first)
  })

  it('shows a rejected Other text in the error message bar and keeps the draft', async () => {
    const user = userEvent.setup()
    const detail = 'Severity \'Critical\' matches the option \'Critical\' (key \'critical\'). Choose that option instead.'
    const onSave = jest.fn().mockRejectedValueOnce({ isAxiosError: true, response: { status: 422, data: { detail } } })
    renderDialog({ onSave })
    await user.type(screen.getByRole('textbox', { name: 'Title' }), 'Typed severity')
    await pick(user, 'Severity', 'Other')
    await user.type(screen.getByRole('textbox', { name: 'Other value for Severity' }), 'Critical')
    await user.click(saveButton())

    const banner = await screen.findByText(detail)
    // A long field list can push Save below the fold, so the error sits after every input, by Save.
    for (const input of [...screen.getAllByRole('textbox'), ...screen.getAllByRole('combobox')]) {
      expect(input.compareDocumentPosition(banner)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
    }
    expect(banner.compareDocumentPosition(saveButton())).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
    expect(screen.getByRole('textbox', { name: 'Other value for Severity' })).toHaveValue('Critical')
    expect(saveButton()).toBeEnabled()
  })

  it('shows a stored value that is not a number in a number field, and saves a title change with it', async () => {
    const user = userEvent.setup()
    const onSave = jest.fn().mockResolvedValue(undefined)
    const fields: FindingFields = {
      ...DEFAULT_FINDING_FIELDS_FIXTURE,
      fields: [...DEFAULT_FINDING_FIELDS_FIXTURE.fields, {
        key: 'cvss_score', label: 'CVSS score', type: 'number', required: true, options: [], levels: [],
        default: null, allow_other: false, colors: {}, hint: null, section: null,
      }],
    }
    // Saved while the field was a text field, before the deployment made it a number field.
    renderDialog({ fields, editing: true, onSave, initialValues: current('Existing', 'low', { cvss_score: 'High' }) })

    expect(screen.getByRole('textbox', { name: 'CVSS score' })).toHaveValue('High')
    await user.type(screen.getByRole('textbox', { name: 'Title' }), ' edited')
    await user.click(saveButton())
    await waitFor(() => expect(onSave).toHaveBeenCalledWith(expect.objectContaining({
      title: 'Existing edited', field_values: { cvss_score: 'High' },
    }), ATTEMPT))
  })

  it('saves an edit that leaves required fields blank where the finding was saved without them', async () => {
    const user = userEvent.setup()
    const onSave = jest.fn().mockResolvedValue(undefined)
    renderDialog({
      fields: CONTOSO_FINDING_FIELDS, editing: true, onSave, initialValues: current('Saved early', 'sev1'),
    })

    for (const label of ['Category', 'Severity rationale']) {
      expect(screen.getByRole('combobox', { name: label })).not.toBeRequired()
    }
    expect(screen.getByRole('textbox', { name: 'Steps to reproduce' })).not.toBeRequired()
    expect(screen.getByRole('combobox', { name: 'Severity' })).toBeRequired()
    await user.type(screen.getByRole('textbox', { name: 'Owner' }), 'dana')
    await user.click(saveButton())
    await waitFor(() => expect(onSave).toHaveBeenCalledWith(expect.objectContaining({
      title: 'Saved early', field_values: { owner: 'dana' },
    }), ATTEMPT))
  })

  it('keeps a required field required after an edit clears its saved value', async () => {
    const user = userEvent.setup()
    renderDialog({
      fields: CONTOSO_FINDING_FIELDS, editing: true, initialValues: current('Saved', 'sev1', { steps: 'Ask twice' }),
    })
    const steps = screen.getByRole('textbox', { name: 'Steps to reproduce' })
    await user.clear(steps)
    expect(steps).toBeRequired()
  })

  it('offers an optional evidence attack only when asked and sends it trimmed', async () => {
    const user = userEvent.setup()
    const onSave = jest.fn().mockResolvedValue(undefined)
    renderDialog({ evidenceField: true, onSave })
    await user.type(screen.getByRole('textbox', { name: 'Title' }), 'With evidence')
    await user.type(screen.getByRole('textbox', { name: 'Evidence attack ID' }), '  attack-1 ')
    await user.click(saveButton())
    await waitFor(() => expect(onSave).toHaveBeenCalledWith(expect.objectContaining({ title: 'With evidence' }), {
      id: expect.any(String), attackResultId: 'attack-1',
    }))
  })

  it('shows the parent of a new sub-finding and records whether it was demonstrated', async () => {
    const user = userEvent.setup()
    const onSave = jest.fn().mockResolvedValue(undefined)
    renderDialog({ parentTitle: 'Data theft', onSave })
    expect(screen.getByRole('heading', { name: 'New sub-finding' })).toBeInTheDocument()
    expect(screen.getByText('Sub-finding of “Data theft”')).toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: /parent/i })).not.toBeInTheDocument()
    await user.type(screen.getByRole('textbox', { name: 'Title' }), 'Obtain creds')
    const demonstrated = screen.getByRole('switch', { name: 'Demonstrated' })
    expect(demonstrated).toBeChecked()
    expect(demonstrated).toHaveAccessibleDescription(/Paths that use it show as partial/)
    await user.click(demonstrated)
    await waitFor(() => expect(screen.getByRole('button', { name: 'Save finding' })).toBeEnabled())
    await user.click(screen.getByRole('button', { name: 'Save finding' }))
    expect(onSave).toHaveBeenCalledWith(expect.objectContaining({ title: 'Obtain creds', demonstrated: false }), ATTEMPT)
  })

  it('arms the unsaved changes guard when only the demonstrated status changes', async () => {
    const user = userEvent.setup()
    const events: Event[] = []
    const listener = (event: Event): void => { events.push(event) }
    window.addEventListener('beforeunload', listener)
    renderDialog()

    await user.click(screen.getByRole('switch', { name: 'Demonstrated' }))
    fireEvent(window, new Event('beforeunload', { cancelable: true }))
    expect(events[0].defaultPrevented).toBe(true)

    window.removeEventListener('beforeunload', listener)
  })

  it('shows the API field message on the Evidence attack ID and keeps it invalid until edited', async () => {
    const user = userEvent.setup()
    const rejection = Object.assign(new Error('Request failed'), {
      isAxiosError: true,
      response: {
        status: 422,
        data: {
          detail: 'Request validation failed',
          errors: [{ field: 'body.attack_result_id', message: 'Input should be a valid UUID', code: 'uuid_parsing' }],
        },
      },
    })
    const onSave = jest.fn().mockRejectedValueOnce(rejection).mockResolvedValue(undefined)
    renderDialog({ evidenceField: true, onSave })
    await user.type(screen.getByRole('textbox', { name: 'Title' }), 'Bad evidence')
    await user.type(screen.getByRole('textbox', { name: 'Evidence attack ID' }), 'not-a-uuid')
    await waitFor(() => expect(screen.getByRole('button', { name: 'Save finding' })).toBeEnabled())
    await user.click(screen.getByRole('button', { name: 'Save finding' }))

    expect(await screen.findByText(/Input should be a valid UUID/)).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Evidence attack ID' })).toHaveAttribute('aria-invalid', 'true')
    expect(screen.getByRole('button', { name: 'Save finding' })).toBeDisabled()

    await user.type(screen.getByRole('textbox', { name: 'Evidence attack ID' }), 'x')
    expect(screen.queryByText(/Input should be a valid UUID/)).not.toBeInTheDocument()
    await waitFor(() => expect(screen.getByRole('button', { name: 'Save finding' })).toBeEnabled())
  })

  it.each([false, true])('preserves mixed validation feedback with evidenceField=%s', async evidenceField => {
    const user = userEvent.setup()
    const onSave = jest.fn().mockRejectedValue(Object.assign(new Error('Request failed'), {
      isAxiosError: true,
      response: {
        status: 422,
        data: {
          detail: 'Request validation failed',
          errors: [
            { field: 'body.attack_result_id', message: 'Attack is unavailable', code: 'value_error' },
            { field: 'body.title', message: 'Title is invalid', code: 'value_error' },
          ],
        },
      },
    }))
    renderDialog({ evidenceField, onSave, initialValues: current('Assessment', 'low') })
    const save = screen.getByRole('button', { name: 'Save finding' })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)
    const feedback = await screen.findByText(/title: Title is invalid/)
    if (evidenceField) {
      expect(feedback).not.toHaveTextContent('attack_result_id')
      expect(screen.getByRole('textbox', { name: 'Evidence attack ID' })).toHaveAttribute('aria-invalid', 'true')
      expect(save).toBeDisabled()
    } else {
      expect(feedback).toHaveTextContent('attack_result_id: Attack is unavailable')
      expect(save).toBeEnabled()
    }
  })

  it('keeps an error on a deployment field keyed attack_result_id off the Evidence attack ID', async () => {
    const user = userEvent.setup()
    const fields: FindingFields = {
      ...DEFAULT_FINDING_FIELDS_FIXTURE,
      fields: DEFAULT_FINDING_FIELDS_FIXTURE.fields.map(field => (field.key === 'description'
        ? { ...field, key: 'attack_result_id', label: 'Attack notes' } : field)),
    }
    const message = 'String should have at most 100000 characters'
    const onSave = jest.fn().mockRejectedValue(Object.assign(new Error('Request failed'), {
      isAxiosError: true,
      response: {
        status: 422,
        data: {
          detail: 'Request validation failed',
          errors: [{ field: 'body.field_values.attack_result_id', message, code: 'string_too_long' }],
        },
      },
    }))
    renderDialog({ fields, evidenceField: true, onSave, initialValues: current('Assessment', 'low') })
    await user.click(saveButton())

    expect(await screen.findByText(`field_values.attack_result_id: ${message}`)).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Evidence attack ID' })).not.toHaveAttribute('aria-invalid', 'true')
    expect(saveButton()).toBeEnabled()
  })
})
