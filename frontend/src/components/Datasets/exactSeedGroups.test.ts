import {
  exactSeedGroup, releaseSeedGroupPreviews, rowIssueProblems, skippedTechniquesNote, techniqueSeedGroupNotes,
  type ExactSeedGroupProblem,
} from './exactSeedGroups'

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
      { message: 'No selected technique can use it.', blocksLaunch: true, changed: false, skippedBy: [] },
      { message: `many_shot, role_play: ${objectiveOnly}`, blocksLaunch: false, changed: false, skippedBy: ['many_shot', 'role_play'] },
      { message: 'crescendo: Sends only the objective.', blocksLaunch: false, changed: false, skippedBy: [] },
    ])
  })
})

describe('skippedTechniquesNote', () => {
  const skip = (...techniques: string[]): ExactSeedGroupProblem[] =>
    techniques.map((technique) => ({
      message: `${technique}: Technique accepts only an objective.`, blocksLaunch: false, changed: false,
      skippedBy: [technique],
    }))

  it('names up to three techniques, then counts the rest', () => {
    expect(skippedTechniquesNote(skip('many_shot'))).toBe("Can't run with many_shot")
    expect(skippedTechniquesNote(skip('many_shot', 'flip'))).toBe("Can't run with many_shot and flip")
    expect(skippedTechniquesNote(skip('many_shot', 'flip', 'code_attack')))
      .toBe("Can't run with many_shot, flip and code_attack")
    expect(skippedTechniquesNote(skip('code_attack', 'flip', 'many_shot', 'a', 'b', 'c', 'd', 'e')))
      .toBe("Can't run with code_attack, flip, many_shot and 5 more")
  })

  it('says nothing for a seed group every technique runs, adapted or not', () => {
    expect(skippedTechniquesNote([])).toBeNull()
    expect(skippedTechniquesNote([
      { message: 'crescendo: Sends only the objective.', blocksLaunch: false, changed: false, skippedBy: [] },
      { message: 'No selected technique can use it.', blocksLaunch: true, changed: false, skippedBy: [] },
    ])).toBeNull()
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

  it("says for a generator, whose one issue stands for all, which techniques send only the objective", () => {
    const reason = 'Technique accepts only an objective.'
    expect([...techniqueSeedGroupNotes([
      { index: 0, technique: 'role_play', outcome: 'skipped', reason },
      { index: 0, technique: 'many_shot', outcome: 'adapted', reason },
      { index: 0, technique: null, outcome: 'rejected', reason: 'No selected technique can use it.' },
    ], null)]).toEqual([['role_play', "Can't run the generated seed groups."], ['many_shot', 'Sends only the objective.']])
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
