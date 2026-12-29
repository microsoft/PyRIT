import { makeStyles, tokens } from '@fluentui/react-components'

export const useBreakdownChartStyles = makeStyles({
  root: {
    display: 'flex',
    alignItems: 'center',
    gap: tokens.spacingHorizontalL,
    minWidth: 0,
  },
  ring: { position: 'relative', flexShrink: 0, width: '112px', height: '112px' },
  // Slices start at the top and run clockwise, in the order of the list.
  svg: { display: 'block', width: '100%', height: '100%', transform: 'rotate(-90deg)' },
  track: { stroke: tokens.colorNeutralBackground4 },
  total: {
    position: 'absolute',
    inset: 0,
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    fontSize: tokens.fontSizeBase500,
    fontWeight: tokens.fontWeightSemibold,
    // The slices under the number stay hoverable.
    pointerEvents: 'none',
  },
  details: { flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', gap: tokens.spacingVerticalS },
  list: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXXS,
    // Keeps each count near its name on a wide card.
    maxWidth: '240px',
    margin: 0,
    padding: 0,
    listStyleType: 'none',
  },
  item: { display: 'flex', alignItems: 'baseline', gap: tokens.spacingHorizontalS },
  swatch: {
    flexShrink: 0,
    width: '10px',
    height: '10px',
    borderRadius: tokens.borderRadiusSmall,
    forcedColorAdjust: 'none',
  },
  label: { flex: 1, minWidth: 0, overflowWrap: 'anywhere' },
  count: { fontVariantNumeric: 'tabular-nums', fontWeight: tokens.fontWeightSemibold },
  muted: { color: tokens.colorNeutralForeground3 },
})
