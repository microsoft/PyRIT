import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget, mobileTouchTargetHeight } from '@/styles/touchTargets'

export const useScenarioDatasetFieldsStyles = makeStyles({
  root: { display: 'flex', flexDirection: 'column', gap: tokens.spacingVerticalM },
  controls: { display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: tokens.spacingHorizontalM },
  chips: { display: 'flex', flexWrap: 'wrap', gap: tokens.spacingHorizontalXS },
  chipName: { overflowWrap: 'anywhere' },
  chipFact: { paddingLeft: tokens.spacingHorizontalS, color: tokens.colorNeutralForeground3 },
  // A filter's color says what it filters by: a harm category or a data type.
  filterChip: { color: tokens.colorNeutralForegroundOnBrand },
  harmChip: {
    backgroundColor: tokens.colorBrandBackground,
    '& span': { color: tokens.colorNeutralForegroundOnBrand },
  },
  typeChip: {
    backgroundColor: tokens.colorPaletteGreenBackground3,
    '& span': { color: tokens.colorNeutralForegroundOnBrand },
  },
  picker: { minWidth: '12rem', maxWidth: '100%', ...mobileTouchTargetHeight },
  // The first read waits where the box will be, and takes its height, so nothing moves when the listing arrives.
  pickerSpinner: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'flex-start',
    minWidth: '12rem',
    minHeight: '32px',
    ...mobileTouchTargetHeight,
  },
  // Keeps a long dataset list inside the window, so it opens below the box instead of over the tabs.
  listbox: {
    maxHeight: 'min(20rem, calc(100vh - 10rem))',
    overflowY: 'auto',
  },
  limitRow: { display: 'flex', flexWrap: 'wrap', alignItems: 'center' },
  limitInput: { maxWidth: '7rem', ...mobileTouchTargetHeight },
  matchingCount: { color: tokens.colorNeutralForeground3, paddingLeft: tokens.spacingHorizontalS },
  hint: { color: tokens.colorNeutralForeground3 },
  error: { color: tokens.colorPaletteRedForeground1 },
  visuallyHidden: {
    position: 'absolute',
    width: '1px',
    height: '1px',
    padding: 0,
    margin: '-1px',
    overflow: 'hidden',
    clipPath: 'inset(50%)',
    whiteSpace: 'nowrap',
    border: 0,
  },
  button: { ...mobileTouchTarget },
  // Lines the chevron up with the text of the list below.
  listToggle: { alignSelf: 'flex-start', paddingLeft: tokens.spacingHorizontalS, ...mobileTouchTarget },
})
