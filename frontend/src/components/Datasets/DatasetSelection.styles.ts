import { makeStyles, tokens } from '@fluentui/react-components'

import { MINIMUM_TOUCH_TARGET_SIZE, mobileTouchTarget, NARROW_VIEWPORT_QUERY, TOUCH_INPUT_QUERY } from '@/styles/touchTargets'
import { WORKSPACE_CANVAS_BACKGROUND } from '@/styles/workspaceBackground'

export const useDatasetSelectionStyles = makeStyles({
  root: {
    height: '100%',
    width: '100%',
    minWidth: 0,
    // No top padding: rows scrolling under the sticky toolbar would show through it.
    padding: `0 ${tokens.spacingVerticalXXL} ${tokens.spacingVerticalXXL}`,
    overflowX: 'hidden',
    overflowY: 'auto',
    backgroundColor: WORKSPACE_CANVAS_BACKGROUND,
    [NARROW_VIEWPORT_QUERY]: {
      padding: `0 ${tokens.spacingHorizontalM} ${tokens.spacingVerticalL}`,
    },
  },
  // The scan launch page's centered column.
  content: {
    display: 'flex',
    flexDirection: 'column',
    width: '100%',
    maxWidth: '80rem',
    minWidth: 0,
    margin: '0 auto',
    paddingTop: tokens.spacingVerticalXXL,
    gap: tokens.spacingVerticalL,
    [NARROW_VIEWPORT_QUERY]: {
      paddingTop: tokens.spacingVerticalL,
    },
  },
  backLinks: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalL,
  },
  header: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: tokens.spacingHorizontalM,
    minWidth: 0,
  },
  headerActions: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: tokens.spacingHorizontalM,
  },
  // A provider's error can be one long token, such as a URL, so it breaks anywhere to stay inside the page.
  errorBody: {
    overflowWrap: 'anywhere',
  },
  touchTarget: {
    ...mobileTouchTarget,
  },
  title: {
    margin: 0,
    color: tokens.colorNeutralForeground1,
    fontSize: tokens.fontSizeBase600,
    lineHeight: tokens.lineHeightBase600,
    fontWeight: tokens.fontWeightSemibold,
    overflowWrap: 'anywhere',
    // A finished Load dataset moves focus here; show a ring only when the user is on the keyboard.
    ':focus-visible': {
      outline: `2px solid ${tokens.colorStrokeFocus2}`,
      outlineOffset: '2px',
    },
  },
  backLink: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: tokens.spacingHorizontalXS,
    color: tokens.colorBrandForegroundLink,
    textDecorationLine: 'none',
    ':hover': {
      textDecorationLine: 'underline',
    },
    ':focus-visible': {
      outline: `2px solid ${tokens.colorStrokeFocus2}`,
      outlineOffset: '2px',
    },
    [TOUCH_INPUT_QUERY]: {
      minHeight: MINIMUM_TOUCH_TARGET_SIZE,
    },
  },
  requestedName: {
    margin: 0,
    maxWidth: '100%',
    overflowWrap: 'anywhere',
    color: tokens.colorNeutralForeground2,
  },
})
