import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget, mobileTouchTargetHeight } from '@/styles/touchTargets'

/**
 * The width the unwrapped columns need. The table wraps below it, measured on the scroller rather
 * than the viewport: the page's sidebar and padding leave the table far less width than the window
 * has, so a viewport query would keep the columns side by side while they already overflow.
 */
const TABLE_COLUMNS_WIDTH = '44rem'
const NARROW_TABLE_QUERY = `@container (max-width: ${TABLE_COLUMNS_WIDTH})`

export const useAttackExecutionTableStyles = makeStyles({
  tableScroll: {
    width: '100%',
    overflowX: 'auto',
    border: `${tokens.strokeWidthThin} solid ${tokens.colorNeutralStroke2}`,
    borderRadius: tokens.borderRadiusLarge,
    backgroundColor: tokens.colorNeutralBackground1,
    containerType: 'inline-size',
  },
  table: {
    minWidth: TABLE_COLUMNS_WIDTH,
    tableLayout: 'auto',
    // Too narrow for the columns: each row's cells wrap under its title rather than scrolling sideways.
    [NARROW_TABLE_QUERY]: {
      display: 'block',
      minWidth: 0,
      '& > tbody': { display: 'block' },
      '& > tbody > tr': { display: 'flex', flexWrap: 'wrap', alignItems: 'center' },
      // Fluent fixes a table cell's height, which wrapped cells would overflow.
      '& > tbody > tr > td': { height: 'auto', paddingBlock: tokens.spacingVerticalXS },
      '& > tbody > tr > td:first-child': { flexBasis: '100%' },
    },
  },
  semanticHeader: {
    position: 'absolute',
    width: '1px',
    height: '1px',
    overflow: 'hidden',
    clipPath: 'inset(50%)',
    whiteSpace: 'nowrap',
  },
  resultRow: {
    cursor: 'pointer',
    ':hover': { backgroundColor: tokens.colorNeutralBackground1Hover },
    ':focus-visible': {
      outline: `${tokens.strokeWidthThick} solid ${tokens.colorStrokeFocus2}`,
      outlineOffset: `-${tokens.strokeWidthThick}`,
    },
  },
  resultCell: {
    display: 'flex',
    alignItems: 'center',
    gap: tokens.spacingHorizontalS,
    minWidth: '18rem',
    [NARROW_TABLE_QUERY]: { minWidth: 0 },
  },
  identity: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXXS,
    minWidth: 0,
    overflowWrap: 'anywhere',
  },
  actions: { textAlign: 'end', whiteSpace: 'nowrap' },
  // An expand button and the spacer in rows without one share this box, so row titles line up.
  expandSlot: { width: '2rem', minWidth: '2rem', maxWidth: '2rem', flexShrink: 0, ...mobileTouchTarget },
  position: { color: tokens.colorNeutralForeground3, fontVariantNumeric: 'tabular-nums' },
  hint: { color: tokens.colorNeutralForeground3 },
  // A note above the table lines up with the cells' text.
  note: { padding: `${tokens.spacingVerticalXS} ${tokens.spacingHorizontalS}` },
  // The width matches the scan page's other one-line previews.
  errorMessage: { maxWidth: '24rem', overflowWrap: 'anywhere' },
  // One line however long the error is, clamped rather than unwrapped so the column can still narrow.
  errorClamp: {
    overflow: 'hidden',
    display: '-webkit-box',
    WebkitLineClamp: 1,
    // eslint-disable-next-line @typescript-eslint/no-deprecated -- Required alongside WebkitLineClamp for multi-line ellipsis.
    WebkitBoxOrient: 'vertical',
  },
  toggle: { ...mobileTouchTargetHeight },
  unresolved: {
    color: tokens.colorNeutralForeground3,
    fontStyle: 'italic',
    overflowWrap: 'anywhere',
  },
  nowrap: { whiteSpace: 'nowrap', fontVariantNumeric: 'tabular-nums' },
  footer: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalS,
    paddingTop: tokens.spacingVerticalXS,
  },
  touchTarget: { flexShrink: 0, ...mobileTouchTarget },
})
