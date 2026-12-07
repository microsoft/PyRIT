import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget } from '@/styles/touchTargets'

export const useAgentPaneStyles = makeStyles({
  root: {
    display: 'flex',
    flexDirection: 'column',
    // Fluent's drawer aligns its children to the start, so fill its width explicitly.
    alignSelf: 'stretch',
    height: '100%',
    minHeight: 0,
    backgroundColor: tokens.colorNeutralBackground1,
  },
  // Matches the labels bar beside it: 8px above and below a row of small controls.
  header: {
    display: 'flex',
    alignItems: 'center',
    flexShrink: 0,
    gap: tokens.spacingHorizontalS,
    padding: `${tokens.spacingVerticalS} ${tokens.spacingHorizontalS} ${tokens.spacingVerticalS} ${tokens.spacingHorizontalM}`,
    borderBottom: `1px solid ${tokens.colorNeutralStroke2}`,
  },
  mark: {
    flexShrink: 0,
    fontSize: tokens.fontSizeBase400,
    color: tokens.colorBrandForeground1,
  },
  title: {
    flexShrink: 0,
    margin: 0,
    fontSize: tokens.fontSizeBase400,
    lineHeight: tokens.lineHeightBase400,
    fontWeight: tokens.fontWeightSemibold,
  },
  chip: {
    minWidth: 0,
  },
  // The labels bar's small inputs are 24px; a small button can render a fraction shorter.
  headerButton: {
    minHeight: '24px',
    ...mobileTouchTarget,
  },
  history: {
    marginLeft: 'auto',
  },
  unavailable: {
    flexShrink: 0,
    margin: `${tokens.spacingVerticalS} ${tokens.spacingHorizontalM} 0`,
  },
  targetBlock: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'flex-start',
    flexShrink: 0,
    gap: tokens.spacingVerticalS,
    padding: `${tokens.spacingVerticalM} ${tokens.spacingHorizontalM} 0`,
  },
  excluded: {
    margin: 0,
    color: tokens.colorNeutralForeground2,
  },
  excludedList: {
    margin: 0,
    paddingLeft: tokens.spacingHorizontalXL,
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXS,
    fontSize: tokens.fontSizeBase200,
    lineHeight: tokens.lineHeightBase200,
    color: tokens.colorNeutralForeground2,
    overflowWrap: 'anywhere',
  },
  excludedName: {
    fontWeight: tokens.fontWeightSemibold,
  },
  targetAction: {
    ...mobileTouchTarget,
  },
  notice: {
    flexShrink: 0,
    margin: `0 ${tokens.spacingHorizontalM} ${tokens.spacingVerticalS}`,
  },
})
