const UNITS = ['KB', 'MB', 'GB', 'TB'] as const

/** A byte count for display, such as "512 B", "1.5 KB" or "2.0 GB", with one decimal above bytes. */
export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  let value = bytes / 1024
  let unit = 0
  // Move up a unit when the value, as shown with one decimal, would read 1024 or more (1048575 B is "1.0 MB").
  while (unit < UNITS.length - 1 && Number(value.toFixed(1)) >= 1024) {
    value /= 1024
    unit += 1
  }
  return `${value.toFixed(1)} ${UNITS[unit]}`
}
