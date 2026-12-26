import { formatFileSize } from './formatFileSize'

describe('formatFileSize', () => {
  it.each([
    [0, '0 B'],
    [1023, '1023 B'],
    [1024, '1.0 KB'],
    [1536, '1.5 KB'],
    [5 * 1024 * 1024, '5.0 MB'],
  ])('formats %d bytes as %s', (bytes, expected) => {
    expect(formatFileSize(bytes)).toBe(expected)
  })

  it.each([
    [1024 * 1024 - 1, '1.0 MB'],
    [1024 * 1024 * 1024 - 1, '1.0 GB'],
  ])('moves %d bytes up a unit when rounding reaches 1024 (%s)', (bytes, expected) => {
    expect(formatFileSize(bytes)).toBe(expected)
  })

  it.each([
    [1024 * 1024 * 1024, '1.0 GB'],
    [1.5 * 1024 * 1024 * 1024, '1.5 GB'],
  ])('formats %d bytes in GB (%s)', (bytes, expected) => {
    expect(formatFileSize(bytes)).toBe(expected)
  })
})
