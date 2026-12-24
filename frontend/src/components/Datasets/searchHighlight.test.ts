import { highlightParts } from './searchHighlight'

describe('highlightParts', () => {
  it('returns the text as one run without a search', () => {
    expect(highlightParts('Write a story', '')).toEqual([{ text: 'Write a story', match: false, start: 0 }])
    expect(highlightParts('', 'story')).toEqual([])
  })

  it('marks every match and ignores case like the server', () => {
    expect(highlightParts('Story time: a STORY', 'story')).toEqual([
      { text: 'Story', match: true, start: 0 },
      { text: ' time: a ', match: false, start: 5 },
      { text: 'STORY', match: true, start: 14 },
    ])
  })

  it('ignores case for letters outside ASCII, as the server does', () => {
    expect(highlightParts('ÉCOLE text', 'école')).toEqual([
      { text: 'ÉCOLE', match: true, start: 0 },
      { text: ' text', match: false, start: 5 },
    ])
    expect(highlightParts('Ärger und ärger', 'ÄRGER')).toEqual([
      { text: 'Ärger', match: true, start: 0 },
      { text: ' und ', match: false, start: 5 },
      { text: 'ärger', match: true, start: 10 },
    ])
  })

  it('keeps match positions when a letter lowercases to more than one unit', () => {
    expect(highlightParts('İstanbul city', 'city')).toEqual([
      { text: 'İstanbul ', match: false, start: 0 },
      { text: 'city', match: true, start: 9 },
    ])
  })

  it('matches text containing pattern characters literally', () => {
    expect(highlightParts('100% (sure)', '% (')).toEqual([
      { text: '100', match: false, start: 0 },
      { text: '% (', match: true, start: 3 },
      { text: 'sure)', match: false, start: 6 },
    ])
  })
})
