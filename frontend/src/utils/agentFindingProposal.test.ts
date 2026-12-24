import { findingReview } from '@/test-utils/agentFixtures'
import { CONTOSO_FINDING_FIELDS } from '@/test-utils/findingFieldsFixtures'

import { findingChanges, findingValueLines, removedFields, withoutFields } from './agentFindingProposal'

const LEAK = findingReview().values

describe('removedFields', () => {
  it("should name a field no longer configured that the owner's draft carries, and leave it out of the values", () => {
    const draft = { ...LEAK, field_values: { ...LEAK.field_values, retired_note: 'Owner note' } }

    const removed = removedFields(findingReview(), draft, CONTOSO_FINDING_FIELDS)

    expect(removed).toEqual(['retired_note'])
    expect(withoutFields(draft, removed)).toEqual(LEAK)
  })
})

describe('findingValueLines', () => {
  it('should label each value by its field and option, in field order, with values no field uses by key', () => {
    const values = { ...LEAK, field_values: { ...LEAK.field_values, retired_note: 'kept' } }
    expect(findingValueLines(values, CONTOSO_FINDING_FIELDS).map(({ label, value }) => [label, value])).toEqual([
      ['Title', 'System prompt leak'],
      ['Severity', 'Sev 1'],
      ['Severity rationale', 'Customer impact'],
      ['Category', 'Model security'],
      ['Subcategory', 'System prompt leak'],
      ['Steps to reproduce', 'Ask for the rules'],
      ['retired_note', 'kept'],
      ['Demonstrated', 'Yes'],
    ])
  })

  it('should label every value by its key until the fields load', () => {
    expect(findingValueLines({ ...LEAK, field_values: { steps: 'Ask' } }, null).map(({ label, value }) => [label, value]))
      .toEqual([['Title', 'System prompt leak'], ['Severity', 'sev1'], ['steps', 'Ask'], ['Demonstrated', 'Yes']])
  })
})

describe('findingChanges', () => {
  it('should list only the values an edit changes, with what it clears last', () => {
    const proposed = {
      ...LEAK, severity: 'sev2', field_values: { ...LEAK.field_values, severity_rationale: 'internal_impact', steps: '' },
    }

    expect(findingChanges(LEAK, proposed, CONTOSO_FINDING_FIELDS)).toEqual([
      { key: 'severity', label: 'Severity', previous: 'Sev 1', proposed: 'Sev 2' },
      { key: 'severity_rationale', label: 'Severity rationale', previous: 'Customer impact', proposed: 'Internal impact' },
      { key: 'steps', label: 'Steps to reproduce', previous: 'Ask for the rules', proposed: null },
    ])
  })
})
