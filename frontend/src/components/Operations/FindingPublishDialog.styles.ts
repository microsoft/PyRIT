import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTargetHeight, NARROW_VIEWPORT_QUERY } from '@/styles/touchTargets'

export const useFindingPublishDialogStyles = makeStyles({
  content: { display: 'flex', flexDirection: 'column', gap: tokens.spacingVerticalM },
  messageBar: { flexShrink: 0 },
  button: { ...mobileTouchTargetHeight },
  // The destination field (label, input, hint) beside Check; on narrow screens Check goes below the hint.
  destinationRow: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr) auto',
    alignItems: 'start',
    columnGap: tokens.spacingHorizontalM,
    rowGap: tokens.spacingVerticalS,
    [NARROW_VIEWPORT_QUERY]: { gridTemplateColumns: 'minmax(0, 1fr)' },
  },
  // Level with the input: below the field's medium label, its line plus its padding and margin.
  checkButton: {
    marginTop: `calc(${tokens.lineHeightBase300} + 3 * ${tokens.spacingVerticalXXS})`,
    [NARROW_VIEWPORT_QUERY]: { marginTop: 0, justifySelf: 'start' },
  },
  // Read to screen readers only; the Check summary already shows the same on screen.
  visuallyHidden: {
    position: 'absolute',
    width: '1px',
    height: '1px',
    padding: 0,
    margin: '-1px',
    overflow: 'hidden',
    clipPath: 'inset(50%)',
    whiteSpace: 'nowrap',
    border: 0,
  },
  // Takes focus when a result replaces the form; the outline shows only for keyboard focus.
  resultSummary: {
    borderRadius: tokens.borderRadiusMedium,
    ':focus': { outlineStyle: 'none' },
    ':focus-visible': {
      outline: `${tokens.strokeWidthThick} solid ${tokens.colorStrokeFocus2}`,
      outlineOffset: tokens.strokeWidthThin,
    },
  },
  summary: {
    display: 'grid',
    gridTemplateColumns: 'max-content minmax(0, 1fr)',
    columnGap: tokens.spacingHorizontalL,
    rowGap: tokens.spacingVerticalS,
    margin: 0,
    padding: tokens.spacingHorizontalM,
    border: `${tokens.strokeWidthThin} solid ${tokens.colorNeutralStroke2}`,
    borderRadius: tokens.borderRadiusMedium,
    // On narrow screens each label sits above its value.
    [NARROW_VIEWPORT_QUERY]: { gridTemplateColumns: 'minmax(0, 1fr)' },
  },
  term: { fontWeight: tokens.fontWeightSemibold },
  definition: { margin: 0, minWidth: 0, overflowWrap: 'anywhere' },
  // A small gap between rows, so a wrapped row doesn't read as the next one.
  list: { margin: 0, padding: 0, listStyleType: 'none', display: 'grid', rowGap: tokens.spacingVerticalXS },
  note: { color: tokens.colorNeutralForeground3 },
  warning: { color: tokens.colorPaletteDarkOrangeForeground1 },
})
