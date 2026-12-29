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
  datasetCell: { width: '30%' },
  actionsCell: { width: '3em' },
  problem: { color: tokens.colorNeutralForeground3 },
  blockingProblem: { color: tokens.colorPaletteRedForeground1 },
  button: { ...mobileTouchTarget },
})
