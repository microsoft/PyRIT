import { rowIssueProblems } from './exactSeedGroups'

describe('rowIssueProblems', () => {
  it('says each reason once after its techniques, with what blocks the scan first', () => {
    const objectiveOnly = 'Technique accepts only an objective.'
    expect(rowIssueProblems([
      { index: 0, technique: 'many_shot', outcome: 'skipped', reason: objectiveOnly },
      { index: 0, technique: 'crescendo', outcome: 'adapted', reason: objectiveOnly },
      { index: 1, technique: 'tap', outcome: 'skipped', reason: objectiveOnly },
      { index: 0, technique: 'role_play', outcome: 'skipped', reason: objectiveOnly },
      { index: 0, technique: null, outcome: 'rejected', reason: 'No selected technique can use it.' },
    ], 0)).toEqual([
      { message: 'No selected technique can use it.', blocksLaunch: true, changed: false },
      { message: `many_shot, role_play: ${objectiveOnly}`, blocksLaunch: false, changed: false },
      { message: 'crescendo: Sends only the objective.', blocksLaunch: false, changed: false },
    ])
  })
})
