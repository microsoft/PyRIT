import { formatDay } from './formatDay'

it('formats a day in the reader\'s locale and ignores a missing or malformed time', () => {
  expect(formatDay('2026-11-30T17:42:10Z')).toBe(
    new Date('2026-11-30T17:42:10Z').toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' }),
  )
  expect(formatDay(null)).toBeNull()
  expect(formatDay('not a time')).toBeNull()
})
