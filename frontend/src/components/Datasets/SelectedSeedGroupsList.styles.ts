import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget } from '@/styles/touchTargets'

import { lineClamp } from './SeedTable.styles'

export const useSelectedSeedGroupsListStyles = makeStyles({
  // An exact list can hold 1,000 seed groups, so it scrolls instead of pushing the actions around it out of view.
  scroll: {
    maxHeight: '24rem',
    minWidth: 0,
    overflow: 'auto',
  },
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
  button: { ...mobileTouchTarget },
})
