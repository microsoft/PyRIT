import { highlightParts } from './searchHighlight'

describe('highlightParts', () => {
  it('returns the text as one run without a search', () => {
    expect(highlightParts('Write a story', '')).toEqual([{ text: 'Write a story', match: false }])
    expect(highlightParts('', 'story')).toEqual([])
  })

  it('marks every match and ignores ASCII case like the server', () => {
    expect(highlightParts('Story time: a STORY', 'story')).toEqual([
      { text: 'Story', match: true },
      { text: ' time: a ', match: false },
      { text: 'STORY', match: true },
    ])
  })

  it('keeps case for letters outside ASCII, as the server does', () => {
    expect(highlightParts('Ärger und ärger', 'ärger')).toEqual([
      { text: 'Ärger und ', match: false },
      { text: 'ärger', match: true },
    ])
  })

  it('matches text containing pattern characters literally', () => {
    expect(highlightParts('100% (sure)', '% (')).toEqual([
      { text: '100', match: false },
      { text: '% (', match: true },
      { text: 'sure)', match: false },
    ])
  })
})
