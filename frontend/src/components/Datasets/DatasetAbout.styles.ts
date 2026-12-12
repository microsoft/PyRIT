import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget, mobileTouchTargetHeight, NARROW_VIEWPORT_QUERY } from '@/styles/touchTargets'

import { lineClamp } from './SeedTable.styles'

export const useDatasetAboutStyles = makeStyles({
  card: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalL,
    padding: `${tokens.spacingVerticalXL} ${tokens.spacingHorizontalXL}`,
    border: `1px solid ${tokens.colorNeutralStroke2}`,
    borderRadius: tokens.borderRadiusLarge,
    backgroundColor: tokens.colorNeutralBackground1,
    minWidth: 0,
    [NARROW_VIEWPORT_QUERY]: {
      padding: tokens.spacingVerticalL,
    },
  },
  descriptionBlock: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'flex-start',
    gap: tokens.spacingVerticalXS,
    minWidth: 0,
  },
  description: {
    maxWidth: '70ch',
    color: tokens.colorNeutralForeground1,
  },
  clamped: lineClamp(4),
  toggle: {
    ...mobileTouchTargetHeight,
  },
  facts: {
    display: 'flex',
    flexWrap: 'wrap',
    columnGap: tokens.spacingHorizontalXXXL,
    rowGap: tokens.spacingVerticalM,
    margin: 0,
  },
  fact: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXXS,
    minWidth: 0,
  },
  term: {
    margin: 0,
    color: tokens.colorNeutralForeground3,
    fontSize: tokens.fontSizeBase200,
    lineHeight: tokens.lineHeightBase200,
  },
  value: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXXS,
    margin: 0,
    minWidth: 0,
    overflowWrap: 'anywhere',
  },
  iconValue: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: tokens.spacingHorizontalS,
    minWidth: 0,
    // A long link wraps; its icon keeps its size.
    '& > svg': {
      flexShrink: 0,
    },
  },
  secondary: {
    color: tokens.colorNeutralForeground3,
    fontSize: tokens.fontSizeBase200,
    lineHeight: tokens.lineHeightBase200,
  },
  undeclared: {
    color: tokens.colorNeutralForeground3,
  },
  stack: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXXS,
    minWidth: 0,
  },
  // License icons by kind: free use reads green, limits on use read as a caution.
  permissive: { color: tokens.colorPaletteGreenForeground1 },
  attribution: { color: tokens.colorNeutralForeground2 },
  share_alike: { color: tokens.colorNeutralForeground2 },
  non_commercial: { color: tokens.colorPaletteRedForeground1 },
  restricted: { color: tokens.colorPaletteRedForeground1 },
  unknown: { color: tokens.colorNeutralForeground2 },
  authorsButton: {
    ...mobileTouchTargetHeight,
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'flex-start',
    gap: tokens.spacingVerticalXXS,
    textAlign: 'start',
  },
  authorsSurface: {
    // The list renders in place, so it must sit above the sticky row toolbar (zIndex 2) that follows the card.
    zIndex: 3,
    maxWidth: '360px',
  },
  // Only a list taller than most of the screen scrolls; the surface itself doesn't, so its arrow isn't clipped.
  authorsLists: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalM,
    maxHeight: '70vh',
    overflowY: 'auto',
  },
  names: {
    margin: 0,
    paddingInlineStart: tokens.spacingHorizontalL,
  },
  chips: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalS,
  },
  chip: {
    ...mobileTouchTarget,
    maxWidth: '100%',
    whiteSpace: 'normal',
    overflowWrap: 'anywhere',
    borderRadius: tokens.borderRadiusCircular,
  },
})
