/**
 * Names the selected findings that were deleted meanwhile and dropped from the selection, and what to do next.
 * @param titles - The titles of the findings that no longer exist.
 * @param action - What to do again once the list is reviewed, such as "download" or "check".
 */
export function removedFindingsNotice(titles: readonly string[], action: string): string {
  const names = titles.map(title => `"${title}"`).join(', ')
  const verb = titles.length === 1 ? 'no longer exists and was' : 'no longer exist and were'
  return `${names} ${verb} removed from your selection. Review the list and ${action} again.`
}
