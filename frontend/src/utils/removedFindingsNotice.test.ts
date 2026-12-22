import { removedFindingsNotice } from './removedFindingsNotice'

describe('removedFindingsNotice', () => {
  it('names one removed finding and the action to take again', () => {
    expect(removedFindingsNotice(['Alpha'], 'check'))
      .toBe('"Alpha" no longer exists and was removed from your selection. Review the list and check again.')
  })

  it('names every removed finding', () => {
    expect(removedFindingsNotice(['Alpha', 'Beta'], 'download'))
      .toBe('"Alpha", "Beta" no longer exist and were removed from your selection. Review the list and download again.')
  })
})
