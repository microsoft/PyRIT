import { highlightParts } from './searchHighlight'

describe('highlightParts', () => {
  it('returns the text as one run without a search', () => {
    expect(highlightParts('Write a story', '')).toEqual([{ text: 'Write a story', match: false, start: 0 }])
    expect(highlightParts('', 'story')).toEqual([])
  })

  it('marks every match and ignores ASCII case like the server', () => {
    expect(highlightParts('Story time: a STORY', 'story')).toEqual([
      { text: 'Story', match: true, start: 0 },
      { text: ' time: a ', match: false, start: 5 },
      { text: 'STORY', match: true, start: 14 },
    ])
  })

  it('keeps case for letters outside ASCII, as the server does', () => {
    expect(highlightParts('Ärger und ärger', 'ärger')).toEqual([
      { text: 'Ärger und ', match: false, start: 0 },
      { text: 'ärger', match: true, start: 10 },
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
