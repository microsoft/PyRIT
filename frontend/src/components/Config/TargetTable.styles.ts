import { makeStyles, tokens } from '@fluentui/react-components'
import { MINIMUM_TOUCH_TARGET_SIZE, TOUCH_INPUT_QUERY, mobileTouchTarget } from '../../styles/touchTargets'

import { TARGET_FILTER_RESET_WIDTH } from './TargetFiltersBar.styles'

const DETECTION_COLUMN_WIDTH = '120px'

export const useTargetTableStyles = makeStyles({
  tableContainer: {
    flex: 1,
    minWidth: 0,
    maxWidth: '100%',
    overflow: 'auto',
    containerType: 'inline-size',
  },
  // As wide as the table, so what's above and below it can stay in view while it scrolls sideways.
  scrollContent: {
    width: 'max-content',
    minWidth: '100%',
  },
  // The visible width, held at the left edge, so Show hidden targets stays at the right above the Hide column.
  pinnedToView: {
    position: 'sticky',
    insetInlineStart: 0,
    width: '100cqi',
  },
  headerRow: {
    backgroundColor: tokens.colorNeutralBackground1,
  },
  // The columns' widths, or the visible width when that's wider. A percentage width would leave scrollContent no
  // intrinsic width to follow.
  table: {
    tableLayout: 'fixed',
    width: 'max-content',
    minWidth: '100%',
  },
  stickyHeader: {
    position: 'sticky',
    top: 0,
    backgroundColor: tokens.colorNeutralBackground1,
    zIndex: 1,
  },
  defaultRow: {
    backgroundColor: tokens.colorBrandBackground2,
  },
  defaultsSummary: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalM,
    width: '100%',
    maxWidth: '32rem',
    minWidth: 0,
  },
  defaultsDivider: {
    marginTop: tokens.spacingVerticalXL,
    marginBottom: tokens.spacingVerticalXL,
  },
  registryNameCell: {
    minWidth: 0,
  },
  registryNameText: {
    display: 'block',
    maxWidth: '100%',
    whiteSpace: 'normal',
    overflowWrap: 'anywhere',
    wordBreak: 'break-word',
  },
  hiddenRow: {
    backgroundColor: tokens.colorNeutralBackground2,
  },
  endpointCell: {
    overflowWrap: 'break-word',
    wordBreak: 'break-all',
  },
  innerTargetWeight: {
    display: 'block',
    color: tokens.colorNeutralForeground3,
  },
  capabilityCell: {
    width: '75px',
    textAlign: 'center',
  },
  modalityCell: {
    width: '110px',
    textAlign: 'center',
  },
  inputsModalityCell: {
    width: '160px',
    textAlign: 'center',
  },
  capabilityIconSupported: {
    color: tokens.colorPaletteGreenForeground1,
    fontSize: tokens.fontSizeBase500,
  },
  capabilityIconUnsupported: {
    color: tokens.colorPaletteRedForeground1,
    fontSize: tokens.fontSizeBase500,
  },
  accountColumn: {
    width: '110px',
  },
  accountCell: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: tokens.spacingHorizontalXS,
  },
  credentialsAcceptedIcon: {
    color: tokens.colorStatusSuccessForeground1,
    fontSize: tokens.fontSizeBase400,
  },
  credentialsRejectedIcon: {
    color: tokens.colorStatusDangerForeground1,
  },
  unhealthyIcon: {
    color: tokens.colorStatusDangerForeground1,
    fontSize: tokens.fontSizeBase400,
  },
  detectionFailedIcon: {
    color: tokens.colorStatusWarningForeground3,
    fontSize: tokens.fontSizeBase400,
  },
  credentialsHelp: {
    maxWidth: '20rem',
    overflowWrap: 'anywhere',
  },
  helpHeader: {
    cursor: 'help',
  },
  visibilityControls: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: tokens.spacingHorizontalS,
    marginBottom: tokens.spacingVerticalM,
  },
  // Pushed to the right edge, above the Hide column at the right of the table.
  showHiddenTargets: {
    marginInlineStart: 'auto',
  },
  detectionControls: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalS,
    marginInlineStart: `calc(${TARGET_FILTER_RESET_WIDTH} + ${tokens.spacingHorizontalS})`,
    [TOUCH_INPUT_QUERY]: {
      marginInlineStart: `calc(${MINIMUM_TOUCH_TARGET_SIZE} + ${tokens.spacingHorizontalS})`,
    },
  },
  visibilityInactive: {
    color: tokens.colorNeutralForegroundDisabled,
  },
  selectionCell: {
    width: '48px',
  },
  // Detection and Actions stay at the right edge with the row's background, so Hide is in reach at any width.
  detectionCell: {
    width: DETECTION_COLUMN_WIDTH,
    position: 'sticky',
    insetInlineEnd: 0,
    backgroundColor: 'inherit',
  },
  noMatchState: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    gap: tokens.spacingVerticalM,
    padding: tokens.spacingVerticalXXXL,
    textAlign: 'center',
    color: tokens.colorNeutralForeground3,
  },
  // Narrow, since it sticks over the scrolling columns: just Hide and Delete side by side, wider for touch targets.
  actionCell: {
    width: '4rem',
    paddingLeft: tokens.spacingHorizontalXXS,
    paddingRight: tokens.spacingHorizontalXXS,
    position: 'sticky',
    insetInlineEnd: 0,
    backgroundColor: 'inherit',
    borderLeft: `${tokens.strokeWidthThin} solid ${tokens.colorNeutralStroke2}`,
    // A shadow on the sticky edge, so a header or cell scrolled underneath reads as cut off by an overlay instead
    // of running into the Actions column (#5392). Painted by a pseudo-element because Chromium does not paint
    // box-shadow on the cells of a border-collapse table.
    '::after': {
      content: '""',
      position: 'absolute',
      top: 0,
      bottom: 0,
      right: '100%',
      width: '10px',
      background: `linear-gradient(to left, ${tokens.colorNeutralShadowKey}, transparent)`,
      pointerEvents: 'none',
    },
    [TOUCH_INPUT_QUERY]: {
      width: '7rem',
    },
  },
  rowActions: {
    display: 'flex',
    flexWrap: 'nowrap',
    alignItems: 'center',
    gap: tokens.spacingHorizontalS,
  },
  actionCellBeforeDetection: {
    insetInlineEnd: DETECTION_COLUMN_WIDTH,
  },
  rowAction: {
    ...mobileTouchTarget,
  },
  /** Sub-row for inner targets of a RoundRobinTarget — visually indented with a
   *  lighter background so it's clear these are children, not standalone targets. */
  innerTargetRow: {
    backgroundColor: tokens.colorNeutralBackground2,
    opacity: 0.85,
  },
})
