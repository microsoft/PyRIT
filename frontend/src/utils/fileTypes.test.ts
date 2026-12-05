import { acceptsFileType, describeFileTypes, fileMimeType } from './fileTypes'

describe('fileTypes', () => {
  it.each([
    ['report.PDF', '', 'application/pdf'],
    ['rows.csv', 'application/vnd.ms-excel', 'text/csv'],
    ['data.parquet', 'application/vnd.apache.parquet', 'application/vnd.apache.parquet'],
    ['payload', '', 'application/octet-stream'],
  ])('types %s (browser type %j) as %s', (name: string, type: string, expected: string) => {
    expect(fileMimeType({ name, type })).toBe(expected)
  })

  it.each([
    [undefined, 'application/pdf', true],
    [['*/*'], 'application/zip', true],
    [['text/*'], 'text/markdown', true],
    [['application/pdf'], 'Application/PDF', true],
    [['application/pdf'], 'text/plain', false],
    [[], 'application/pdf', false],
  ])('file types %j accept %s: %s', (accepted: string[] | undefined, fileType: string, expected: boolean) => {
    expect(acceptsFileType(accepted, fileType)).toBe(expected)
  })

  it.each([
    [undefined, 'any type'],
    [['*/*'], 'any type'],
    [[], 'none'],
    [['application/msword', 'application/pdf', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'], 'Word, PDF'],
    [['application/x-custom'], 'application/x-custom'],
  ])('describes %j as %s', (accepted: string[] | undefined, expected: string) => {
    expect(describeFileTypes(accepted)).toBe(expected)
  })
})
