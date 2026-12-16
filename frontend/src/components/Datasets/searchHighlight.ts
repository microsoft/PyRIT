/** One run of text, marked when it matches the search. */
export interface HighlightPart {
  readonly text: string
  readonly match: boolean
  /** Where the run starts in the text, which also identifies it. */
  readonly start: number
}

// The highlight ignores case one UTF-16 unit at a time, accented and other non-ASCII letters too. Each unit
// keeps its length (a unit whose lower case is longer, such as the dotted capital I, stays as it is), so match
// indexes still point into the text. The server's search uses full case folding, so the highlight can miss a
// match it finds where folding changes length, such as "ß" for "ss" or a final sigma.
function foldCase(value: string): string {
  return value.replace(/[\s\S]/g, (unit) => {
    const lower = unit.toLowerCase()
    return lower.length === 1 ? lower : unit
  })
}

/**
 * Split text into runs that match the search and runs that don't, so the
 * matches can be marked. An empty search returns the text as one run.
 */
export function highlightParts(text: string, search: string): HighlightPart[] {
  if (search === '' || text === '') return text === '' ? [] : [{ text, match: false, start: 0 }]
  const folded = foldCase(text)
  const needle = foldCase(search)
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
