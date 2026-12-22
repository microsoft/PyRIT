import { singleSeedGroupChoice } from './seedGroupSelection'

describe('singleSeedGroupChoice', () => {
  it('keeps one dataset name and one seed group id', () => {
    expect(singleSeedGroupChoice('', 'seed-group-1')).toEqual({
      datasetName: '',
      groupId: 'seed-group-1',
    })
  })
})
