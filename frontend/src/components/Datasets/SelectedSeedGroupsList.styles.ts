import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget } from '@/styles/touchTargets'

import { lineClamp } from './SeedTable.styles'

export const useSelectedSeedGroupsListStyles = makeStyles({
  // A short list grows with the page, so an opened row is read whole.
  scroll: {
    minWidth: 0,
    overflow: 'auto',
  },
  // An exact list can hold 1,000 seed groups, so a long one scrolls in a box instead of pushing the
  // actions around it out of view. The box still shows an opened row with an image whole.
  longList: { maxHeight: '70vh' },
  table: { width: '100%' },
  cell: {
    paddingTop: tokens.spacingVerticalS,
    paddingBottom: tokens.spacingVerticalS,
    verticalAlign: 'top',
    overflowWrap: 'anywhere',
  },
  name: lineClamp(3),
  context: {
    ...lineClamp(1),
    color: tokens.colorNeutralForeground3,
  },
  badges: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: tokens.spacingHorizontalXS,
    paddingTop: tokens.spacingVerticalXXS,
  },
  actionsCell: { width: '3em' },
  problem: { color: tokens.colorNeutralForeground3 },
  blockingProblem: { color: tokens.colorPaletteRedForeground1 },
  skipped: {
    display: 'flex',
    alignItems: 'center',
    gap: tokens.spacingHorizontalXXS,
    color: tokens.colorPaletteDarkOrangeForeground1,
  },
  // A row something won't run stands out from the rest of the list.
  problemRow: { backgroundColor: tokens.colorPaletteYellowBackground1 },
  // The reasons line up with the turns under them, which the blue line insets.
  panelReasons: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXXS,
    paddingLeft: tokens.spacingHorizontalM,
    paddingBottom: tokens.spacingVerticalM,
    borderLeft: '2px solid transparent',
  },
  button: { ...mobileTouchTarget },
})
