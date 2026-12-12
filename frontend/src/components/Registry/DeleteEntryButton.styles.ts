import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget } from '@/styles/touchTargets'

export const useDeleteEntryStyles = makeStyles({
  content: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalS,
    overflowWrap: 'anywhere',
  },
  // The same delete icon at the end of each registry table's rows, red so it doesn't read as a reversible action.
  iconOnly: {
    ...mobileTouchTarget,
    color: tokens.colorPaletteRedForeground1,
    ':hover': {
      color: tokens.colorPaletteRedForeground1,
    },
    ':active': {
      color: tokens.colorPaletteRedForeground1,
    },
  },
})

/** The trailing Actions column that holds a registry table's row actions, such as Delete. */
export const useRegistryActionStyles = makeStyles({
  actionColumn: {
    width: '5rem',
  },
  actionCell: {
    verticalAlign: 'middle',
    textAlign: 'right',
    paddingTop: 0,
    paddingBottom: 0,
    paddingLeft: tokens.spacingHorizontalXXS,
    paddingRight: tokens.spacingHorizontalXXS,
  },
})
