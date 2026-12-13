import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget } from '@/styles/touchTargets'

export const useAttackExecutionTableStyles = makeStyles({
  tableScroll: {
    width: '100%',
    overflowX: 'auto',
    border: `${tokens.strokeWidthThin} solid ${tokens.colorNeutralStroke2}`,
    borderRadius: tokens.borderRadiusLarge,
    backgroundColor: tokens.colorNeutralBackground1,
  },
  table: { minWidth: '44rem', tableLayout: 'auto' },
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
  // One line however long the error is, clamped rather than unwrapped so the column can still narrow; its title
  // holds the whole message. The width matches the scan page's other one-line previews.
  errorMessage: {
    maxWidth: '24rem',
    overflowWrap: 'anywhere',
    overflow: 'hidden',
    display: '-webkit-box',
    WebkitLineClamp: 1,
    // eslint-disable-next-line @typescript-eslint/no-deprecated -- Required alongside WebkitLineClamp for multi-line ellipsis.
    WebkitBoxOrient: 'vertical',
  },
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
