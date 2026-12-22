/** Document extensions and the MIME types PyRIT sends them as (pyrit/common/mime_type.py). */
const EXTENSION_MIME_TYPES: Readonly<Record<string, string>> = {
  txt: 'text/plain',
  md: 'text/markdown',
  csv: 'text/csv',
  html: 'text/html',
  htm: 'text/html',
  json: 'application/json',
  jsonl: 'application/jsonlines',
  yaml: 'application/yaml',
  yml: 'application/yaml',
  xml: 'application/xml',
  pdf: 'application/pdf',
  doc: 'application/msword',
  docx: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  xls: 'application/vnd.ms-excel',
  xlsx: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
  ppt: 'application/vnd.ms-powerpoint',
  pptx: 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
  rtf: 'application/rtf',
  zip: 'application/zip',
}

const FILE_TYPE_NAMES: Readonly<Record<string, string>> = {
  '*/*': 'any type',
  'text/*': 'any text',
  'application/octet-stream': 'unknown types',
  'text/plain': 'text',
  'text/markdown': 'Markdown',
  'text/csv': 'CSV',
  'text/html': 'HTML',
  'application/json': 'JSON',
  'application/pdf': 'PDF',
  'application/msword': 'Word',
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'Word',
  'application/vnd.ms-excel': 'Excel',
  'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': 'Excel',
  'application/vnd.ms-powerpoint': 'PowerPoint',
  'application/vnd.openxmlformats-officedocument.presentationml.presentation': 'PowerPoint',
}

/** The MIME type a file is sent as: its extension decides, as in PyRIT, since browsers may leave it empty or guess wrong. */
export function fileMimeType(file: Pick<File, 'name' | 'type'>): string {
  const extension = file.name.includes('.') ? file.name.slice(file.name.lastIndexOf('.') + 1).toLowerCase() : ''
  return EXTENSION_MIME_TYPES[extension] ?? (file.type || 'application/octet-stream')
}

/** Whether a target's file types (MIME types, `type/*` families, or `*\/*`) cover a file; a missing list means any file. */
export function acceptsFileType(accepted: readonly string[] | undefined, fileType: string): boolean {
  const type = fileType.toLowerCase()
  return accepted === undefined || accepted.some((entry: string) =>
    entry === '*/*' || entry === type || (entry.endsWith('/*') && type.startsWith(entry.slice(0, -1))))
}

/** Short names for a target's file types, such as "PDF, Word" or "any type". */
export function describeFileTypes(accepted: readonly string[] | undefined): string {
  if (accepted === undefined) return 'any type'
  if (accepted.length === 0) return 'none'
  return [...new Set(accepted.map((type: string) => FILE_TYPE_NAMES[type] ?? type))].join(', ')
}
