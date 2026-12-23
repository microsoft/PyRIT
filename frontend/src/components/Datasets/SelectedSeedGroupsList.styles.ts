import { makeStyles, tokens } from '@fluentui/react-components'

export const useSelectedSeedGroupsListStyles = makeStyles({
  // An exact list can hold 100 seed groups, so it scrolls instead of pushing the actions around it out of view.
  scroll: {
    maxHeight: '200px',
    minWidth: 0,
    overflowY: 'auto',
    overflowWrap: 'anywhere',
  },
  problem: {
    color: tokens.colorPaletteRedForeground1,
  },
})
