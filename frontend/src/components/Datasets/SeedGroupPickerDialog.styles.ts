import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget } from '@/styles/touchTargets'

import { lineClamp } from './SeedTable.styles'

export const useSeedGroupPickerDialogStyles = makeStyles({
  // The height stays the same while pages of different lengths load.
  surface: { width: '90vw', maxWidth: '75rem', height: '85vh', minWidth: 0 },
  body: { height: '100%', minHeight: 0 },
  // Only the rows scroll, so the search, the filters, and the page buttons stay in place.
  content: { display: 'flex', flexDirection: 'column', gap: tokens.spacingVerticalM, minWidth: 0, overflow: 'hidden' },
  rows: {
    position: 'relative', display: 'flex', flexDirection: 'column', alignItems: 'flex-start',
    gap: tokens.spacingVerticalS, flexGrow: 1, minHeight: 0, overflowY: 'auto', alignSelf: 'stretch',
  },
  progress: { position: 'absolute', top: 0, left: 0, right: 0 },
  cell: { paddingTop: tokens.spacingVerticalS, paddingBottom: tokens.spacingVerticalS, verticalAlign: 'top', overflowWrap: 'anywhere' },
  selectCell: { width: '3em' },
  datasetCell: { width: '30%' },
  text: lineClamp(3),
  note: { color: tokens.colorNeutralForeground3 },
  button: { ...mobileTouchTarget },
})
