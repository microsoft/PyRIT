/** Formats a local date like "12 Dec 2026". */
function formatDate(timestamp: string): string {
  return new Date(timestamp).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })
}

/** Formats the local dates of a time span, like "12 Dec 2026–16 Dec 2026", or one date when both fall on the same day. */
export function formatDateSpan(start: string, end: string): string {
  const first = formatDate(start)
  const last = formatDate(end)
  return first === last ? first : `${first}\u2013${last}`
}
