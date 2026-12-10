import { makeStyles, tokens } from '@fluentui/react-components'

import {
  mobileTouchTarget,
  mobileTouchTargetHeight,
  NARROW_VIEWPORT_QUERY,
  TOUCH_INPUT_QUERY,
  MINIMUM_TOUCH_TARGET_SIZE,
} from '@/styles/touchTargets'
import { WORKSPACE_CANVAS_BACKGROUND } from '@/styles/workspaceBackground'

export const useSeedExampleBrowserStyles = makeStyles({
  root: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalM,
    width: '100%',
    minWidth: 0,
  },
  toolbar: {
    position: 'sticky',
    top: 0,
    zIndex: 2,
    display: 'flex',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalS,
    alignItems: 'center',
    paddingTop: tokens.spacingVerticalS,
    paddingBottom: tokens.spacingVerticalS,
    backgroundColor: WORKSPACE_CANVAS_BACKGROUND,
    // On a narrow screen the stacked search and filters would cover much of the rows, so they scroll away.
    [NARROW_VIEWPORT_QUERY]: {
      position: 'static',
      alignItems: 'stretch',
    },
  },
  search: {
    flex: '1 1 20rem',
    minWidth: '16rem',
    maxWidth: '32rem',
    [NARROW_VIEWPORT_QUERY]: {
      minWidth: 0,
      maxWidth: 'none',
      flex: '1 1 100%',
    },
    [TOUCH_INPUT_QUERY]: {
      minHeight: MINIMUM_TOUCH_TARGET_SIZE,
    },
    '& input': {
      [TOUCH_INPUT_QUERY]: {
        height: MINIMUM_TOUCH_TARGET_SIZE,
        minHeight: MINIMUM_TOUCH_TARGET_SIZE,
      },
    },
  },
  filterControl: {
    // Wide enough for "Harm categories: " and one short selected value.
    minWidth: '16rem',
    maxWidth: '100%',
    ...mobileTouchTargetHeight,
    '& > input, & select': {
      [TOUCH_INPUT_QUERY]: {
        height: MINIMUM_TOUCH_TARGET_SIZE,
        minHeight: MINIMUM_TOUCH_TARGET_SIZE,
      },
    },
    [NARROW_VIEWPORT_QUERY]: {
      minWidth: 0,
      flex: '1 1 12rem',
    },
  },
  touchTarget: {
    ...mobileTouchTarget,
    maxWidth: '100%',
  },
  visuallyHidden: {
    position: 'absolute',
    width: '1px',
    height: '1px',
    padding: 0,
    margin: '-1px',
    overflow: 'hidden',
    clip: 'rect(0, 0, 0, 0)',
    whiteSpace: 'nowrap',
    border: 0,
  },
  tableArea: {
    position: 'relative',
    display: 'flex',
    flexDirection: 'column',
    minWidth: 0,
  },
  progress: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    zIndex: 1,
  },
  empty: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'flex-start',
    gap: tokens.spacingVerticalS,
    padding: tokens.spacingVerticalXL,
    border: `1px solid ${tokens.colorNeutralStroke2}`,
    borderRadius: tokens.borderRadiusLarge,
    backgroundColor: tokens.colorNeutralBackground1,
  },
  emptyTitle: {
    margin: 0,
    fontSize: tokens.fontSizeBase400,
    lineHeight: tokens.lineHeightBase400,
    fontWeight: tokens.fontWeightSemibold,
  },
  pagination: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: tokens.spacingHorizontalM,
    paddingLeft: tokens.spacingHorizontalS,
    paddingRight: tokens.spacingHorizontalS,
  },
  pageSize: {
    display: 'flex',
    alignItems: 'center',
    gap: tokens.spacingHorizontalS,
    color: tokens.colorNeutralForeground2,
    fontSize: tokens.fontSizeBase200,
  },
  pageSizeSelect: {
    minWidth: '5rem',
    ...mobileTouchTargetHeight,
    '& select': {
      [TOUCH_INPUT_QUERY]: {
        height: MINIMUM_TOUCH_TARGET_SIZE,
        minHeight: MINIMUM_TOUCH_TARGET_SIZE,
      },
    },
  },
  pageNav: {
    display: 'flex',
    alignItems: 'center',
    gap: tokens.spacingHorizontalXS,
    color: tokens.colorNeutralForeground2,
    fontSize: tokens.fontSizeBase200,
  },
  detailHeader: {
    display: 'flex',
    justifyContent: 'flex-end',
    gap: tokens.spacingHorizontalS,
  },
  message: {
    margin: 0,
    maxWidth: '70ch',
    ':focus': {
      outline: `2px solid ${tokens.colorStrokeFocus2}`,
      outlineOffset: '2px',
    },
  },
})
