/** One run of text, marked when it matches the search. */
export interface HighlightPart {
  readonly text: string
  readonly match: boolean
  /** Where the run starts in the text, which also identifies it. */
  readonly start: number
}

// The server's search ignores case only for ASCII letters, so the highlight does too.
function foldAscii(value: string): string {
  return value.replace(/[A-Z]/g, (letter) => letter.toLowerCase())
}

/**
 * Split text into runs that match the search and runs that don't, so the
 * matches can be marked. An empty search returns the text as one run.
 */
export function highlightParts(text: string, search: string): HighlightPart[] {
  if (search === '' || text === '') return text === '' ? [] : [{ text, match: false, start: 0 }]
  const folded = foldAscii(text)
  const needle = foldAscii(search)
  const parts: HighlightPart[] = []
  let start = 0
  let index = folded.indexOf(needle)
  while (index !== -1) {
    if (index > start) parts.push({ text: text.slice(start, index), match: false, start })
    parts.push({ text: text.slice(index, index + needle.length), match: true, start: index })
    start = index + needle.length
    index = folded.indexOf(needle, start)
  }
  if (start < text.length) parts.push({ text: text.slice(start), match: false, start })
  return parts
}
