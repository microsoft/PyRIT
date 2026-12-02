import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget } from '@/styles/touchTargets'

/**
 * Rows wrap their parts instead of using a table, so the scenario, its techniques and its
 * actions stack at narrow widths and every row grows to fit its text.
 */
export const useRegistryUnusedScenariosStyles = makeStyles({
  list: {
    listStyleType: 'none',
    margin: 0,
    padding: 0,
    minWidth: 0,
  },
  row: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'flex-start',
    columnGap: tokens.spacingHorizontalL,
    rowGap: tokens.spacingVerticalS,
    padding: `${tokens.spacingVerticalS} ${tokens.spacingHorizontalS}`,
    borderTop: `${tokens.strokeWidthThin} solid ${tokens.colorNeutralStroke2}`,
    ':first-child': {
      borderTopStyle: 'none',
    },
  },
  issueRow: {
    backgroundColor: tokens.colorStatusWarningBackground1,
  },
  details: {
    flex: '2 1 16rem',
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXXS,
    minWidth: 0,
    overflowWrap: 'anywhere',
  },
  techniques: {
    flex: '1 1 10rem',
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXXS,
    minWidth: 0,
    overflowWrap: 'anywhere',
  },
  actions: {
    flex: '1 1 18rem',
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXXS,
    minWidth: 0,
  },
  buttons: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalXS,
  },
  secondary: {
    color: tokens.colorNeutralForeground3,
  },
  issue: {
    color: tokens.colorStatusWarningForeground1,
  },
  refusal: {
    flexBasis: '100%',
    minWidth: 0,
  },
  refusalBody: {
    minWidth: 0,
    overflowWrap: 'anywhere',
  },
  touchTarget: {
    ...mobileTouchTarget,
  },
})
