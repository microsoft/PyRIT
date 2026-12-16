import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget, mobileTouchTargetHeight } from '@/styles/touchTargets'

// A clamped preview flows its line breaks as spaces, so a blank line doesn't use up a clamped
// line; the expanded text keeps them.
export const lineClamp = (lines: number) => ({
  display: '-webkit-box',
  WebkitBoxOrient: 'vertical' as const,
  WebkitLineClamp: lines,
  overflow: 'hidden',
  whiteSpace: 'normal' as const,
})

export const useSeedTableStyles = makeStyles({
  root: {
    width: '100%',
    minWidth: 0,
    border: `1px solid ${tokens.colorNeutralStroke2}`,
    borderRadius: tokens.borderRadiusLarge,
    backgroundColor: tokens.colorNeutralBackground1,
    overflow: 'hidden',
  },
  table: {
    width: '100%',
    tableLayout: 'fixed',
    transitionProperty: 'opacity',
    transitionDuration: tokens.durationFast,
  },
  dimmed: {
    opacity: 0.55,
  },
  expanderColumn: {
    width: '2.75rem',
  },
  harmColumn: {
    width: '20rem',
  },
  actionsColumn: {
    width: '3.5rem',
  },
  editableActionsColumn: {
    width: '6rem',
  },
  actions: {
    display: 'flex',
    justifyContent: 'flex-end',
  },
  headerLabel: {
    fontWeight: tokens.fontWeightSemibold,
  },
  cell: {
    minWidth: 0,
    paddingTop: tokens.spacingVerticalS,
    paddingBottom: tokens.spacingVerticalS,
    verticalAlign: 'top',
    whiteSpace: 'normal',
    overflowWrap: 'anywhere',
    wordBreak: 'break-word',
  },
  selectedRow: {
    backgroundColor: tokens.colorNeutralBackground1Selected,
  },
  // A row just added, outlined so it differs from the row whose details are open.
  addedRow: {
    outline: `2px solid ${tokens.colorBrandStroke1}`,
    outlineOffset: '-2px',
    backgroundColor: tokens.colorBrandBackground2,
  },
  textCell: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXS,
    minWidth: 0,
  },
  mainText: {
    display: 'flex',
    alignItems: 'flex-start',
    gap: tokens.spacingHorizontalS,
    minWidth: 0,
  },
  /** In the compact layout the tag sits above the text, so the text keeps the cell's width. */
  mainTextStacked: {
    flexDirection: 'column',
    gap: tokens.spacingVerticalXS,
  },
  textContent: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXS,
    minWidth: 0,
    width: '100%',
  },
  text: {
    margin: 0,
    minWidth: 0,
    whiteSpace: 'pre-wrap',
    overflowWrap: 'anywhere',
    wordBreak: 'break-word',
  },
  clamp3: lineClamp(3),
  typeTag: {
    flexShrink: 0,
    marginTop: '2px',
  },
  mark: {
    backgroundColor: tokens.colorPaletteYellowBackground2,
    color: 'inherit',
    borderRadius: tokens.borderRadiusSmall,
  },
  media: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalS,
    '& img, & video': {
      maxWidth: 'min(12rem, 100%)',
      maxHeight: '8rem',
      objectFit: 'contain',
    },
  },
  toggle: {
    alignSelf: 'flex-start',
    ...mobileTouchTargetHeight,
  },
  rowFooter: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: tokens.spacingHorizontalS,
  },
  note: {
    margin: 0,
    color: tokens.colorNeutralForeground3,
    fontSize: tokens.fontSizeBase200,
  },
  badges: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalXS,
    minWidth: 0,
  },
  valueBadge: {
    '&&': {
      maxWidth: '100%',
      minWidth: 0,
      height: 'auto',
      minHeight: '20px',
      whiteSpace: 'normal',
      overflowWrap: 'anywhere',
      textAlign: 'start',
    },
  },
  none: {
    color: tokens.colorNeutralForeground3,
  },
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
  touchTarget: {
    ...mobileTouchTarget,
  },
  menuItemText: {
    display: 'flex',
    flexDirection: 'column',
  },
  menuReason: {
    color: tokens.colorNeutralForeground3,
    fontSize: tokens.fontSizeBase200,
    lineHeight: tokens.lineHeightBase200,
    whiteSpace: 'normal',
    maxWidth: '18rem',
  },
  attachedRow: {
    backgroundColor: tokens.colorNeutralBackground2,
    ':hover': {
      backgroundColor: tokens.colorNeutralBackground2,
    },
  },
  attachedList: {
    display: 'grid',
    gridTemplateColumns: 'minmax(7rem, 10rem) minmax(0, 1fr)',
    gap: `${tokens.spacingVerticalS} ${tokens.spacingHorizontalL}`,
    margin: 0,
    paddingLeft: tokens.spacingHorizontalM,
    borderLeft: `2px solid ${tokens.colorBrandStroke2}`,
  },
  /** In the compact layout each label sits above its prompt, so the prompt keeps the table's width. */
  attachedListStacked: {
    gridTemplateColumns: 'minmax(0, 1fr)',
    '& dt:empty': {
      display: 'none',
    },
  },
  attachedLabel: {
    margin: 0,
    color: tokens.colorNeutralForeground3,
    fontSize: tokens.fontSizeBase200,
  },
  attachedValue: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXS,
    margin: 0,
    minWidth: 0,
  },
})
