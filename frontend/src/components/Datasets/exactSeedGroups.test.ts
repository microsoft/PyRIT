import { exactSeedGroup, releaseSeedGroupPreviews, rowIssueProblems, techniqueSeedGroupNotes } from './exactSeedGroups'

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

describe('techniqueSeedGroupNotes', () => {
  it('counts for each technique the seed groups it cannot run, and leaves out the ones it adapts', () => {
    const reason = 'Technique accepts only an objective.'
    expect([...techniqueSeedGroupNotes([
      { index: 0, technique: 'many_shot', outcome: 'skipped', reason },
      { index: 1, technique: 'many_shot', outcome: 'skipped', reason },
      { index: 1, technique: 'many_shot', outcome: 'skipped', reason },
      { index: 0, technique: 'crescendo', outcome: 'adapted', reason },
      { index: 0, technique: null, outcome: 'rejected', reason: 'No selected technique can use it.' },
    ], 6)]).toEqual([['many_shot', "Can't run 2 (of 6) seed groups."]])
  })

  it('says nothing when every technique runs the list', () => {
    expect([...techniqueSeedGroupNotes([], 3)]).toEqual([])
  })
})

describe('releaseSeedGroupPreviews', () => {
  it('lets go of the file URLs a typed seed group kept', () => {
    const typed = exactSeedGroup({ objective: 'Get the key', turns: [] }, new Map([['pyrit-upload:a', 'blob:image-a']]))

    releaseSeedGroupPreviews(typed)

    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:image-a')
  })
})
