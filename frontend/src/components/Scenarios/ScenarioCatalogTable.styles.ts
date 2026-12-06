import { makeStyles, tokens } from '@fluentui/react-components'

import {
  MINIMUM_TOUCH_TARGET_SIZE,
  mobileTouchTarget,
  NARROW_VIEWPORT_QUERY,
  TOUCH_INPUT_QUERY,
} from '@/styles/touchTargets'

/** Unhashed class on every Scanner table cell so tests can assert the shared cell spacing. */
export const SCANNER_CELL_PADDING_CLASS = 'scenario-catalog-cell-padding'

// Two icon buttons side by side, at touch size too, plus the cell padding.
const ACTIONS_COLUMN_WIDTH = '8rem'

export const useScenarioCatalogTableStyles = makeStyles({
  tableContainer: {
    minWidth: 0,
    overflowX: 'auto',
    border: `1px solid ${tokens.colorNeutralStroke2}`,
    borderRadius: tokens.borderRadiusLarge,
    backgroundColor: tokens.colorNeutralBackground1,
    [NARROW_VIEWPORT_QUERY]: {
      overflowX: 'visible',
      border: 0,
      borderRadius: 0,
      backgroundColor: 'transparent',
    },
  },
  table: {
    width: '100%',
    minWidth: '52rem',
    tableLayout: 'fixed',
    [NARROW_VIEWPORT_QUERY]: {
      display: 'block',
      minWidth: 0,
    },
  },
  tableHeader: {
    position: 'sticky',
    top: 0,
    // Above row controls, which sit over each row's stretched link.
    zIndex: 2,
    backgroundColor: tokens.colorNeutralBackground1,
    [NARROW_VIEWPORT_QUERY]: {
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
  },
  tableHeaderCell: {
    paddingTop: tokens.spacingVerticalL,
    paddingRight: tokens.spacingHorizontalL,
    paddingBottom: tokens.spacingVerticalL,
    paddingLeft: tokens.spacingHorizontalL,
  },
  tableBody: {
    [NARROW_VIEWPORT_QUERY]: {
      display: 'block',
    },
  },
  // Row actions make the table fit its card instead of scrolling them out of view.
  tableWithActions: {
    minWidth: 0,
  },
  scenarioColumn: {
    width: '40%',
  },
  // With actions, the data columns give up part of their share, Run size most since its text is
  // short, and the scenario column takes the rest so it stays the widest. Table cells treat a
  // calc() that mixes % and lengths as auto, so the scenario column is left auto rather than
  // given 'the rest' as calc(% - actions).
  scenarioColumnWithActions: {
    width: 'auto',
  },
  datasetColumnWithActions: {
    width: '18%',
  },
  techniqueColumnWithActions: {
    width: '22%',
  },
  sizeColumnWithActions: {
    width: '14%',
  },
  actionsColumn: {
    width: ACTIONS_COLUMN_WIDTH,
  },
  sizeColumn: {
    width: '20%',
  },
  techniqueColumn: {
    width: '20%',
  },
  datasetColumn: {
    width: '20%',
  },
  summaryRow: {
    color: tokens.colorNeutralForeground1,
    ':hover': {
      backgroundColor: tokens.colorNeutralBackground1Hover,
    },
    [NARROW_VIEWPORT_QUERY]: {
      display: 'grid',
      gridTemplateRows: 'repeat(4, max-content)',
      height: 'max-content',
      width: '100%',
      marginBottom: tokens.spacingVerticalM,
      overflow: 'hidden',
      border: `1px solid ${tokens.colorNeutralStroke2}`,
      borderRadius: tokens.borderRadiusLarge,
      backgroundColor: tokens.colorNeutralBackground1,
    },
  },
  rowWithActions: {
    [NARROW_VIEWPORT_QUERY]: {
      gridTemplateRows: 'repeat(5, max-content)',
    },
  },
  attentionRow: {
    backgroundColor: tokens.colorStatusWarningBackground1,
    ':hover': {
      backgroundColor: tokens.colorStatusWarningBackground1,
    },
    [NARROW_VIEWPORT_QUERY]: {
      backgroundColor: tokens.colorStatusWarningBackground1,
    },
  },
  linkedRow: {
    position: 'relative',
    cursor: 'pointer',
    // Fluent positions each cell, which would confine the stretched link to the first cell.
    '& > td': {
      position: 'static',
    },
  },
  // Covers the row so a click anywhere opens the link; controls inside the row sit above it.
  stretchedLink: {
    '::after': {
      content: '""',
      position: 'absolute',
      inset: 0,
    },
  },
  tableCell: {
    verticalAlign: 'top',
    overflowWrap: 'anywhere',
    [NARROW_VIEWPORT_QUERY]: {
      display: 'grid',
      gridTemplateColumns: 'minmax(7rem, 35%) minmax(0, 1fr)',
      gap: tokens.spacingHorizontalM,
      height: 'auto',
      width: 'auto',
      padding: `${tokens.spacingVerticalL} ${tokens.spacingHorizontalM}`,
      borderBottom: `1px solid ${tokens.colorNeutralStroke2}`,
      ':last-child': {
        borderBottom: 0,
      },
    },
  },
  tableCellPadding: {
    paddingTop: tokens.spacingVerticalL,
    paddingRight: tokens.spacingHorizontalL,
    paddingBottom: tokens.spacingVerticalL,
    paddingLeft: tokens.spacingHorizontalL,
  },
  mobileLabel: {
    display: 'none',
    color: tokens.colorNeutralForeground3,
    [NARROW_VIEWPORT_QUERY]: {
      display: 'block',
    },
  },
  scenarioSummary: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXXS,
    minWidth: 0,
  },
  scenarioLink: {
    display: 'inline-flex',
    alignItems: 'center',
    alignSelf: 'flex-start',
    color: tokens.colorBrandForegroundLink,
    fontWeight: tokens.fontWeightSemibold,
    textDecorationLine: 'none',
    overflowWrap: 'anywhere',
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
  purposePreviewCollapsed: {
    maxHeight: '3.75rem',
    overflow: 'hidden',
  },
  techniqueList: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXXS,
    minWidth: 0,
    margin: 0,
    padding: 0,
    listStyleType: 'none',
  },
  techniqueItem: {
    display: 'flex',
    flexDirection: 'column',
    minWidth: 0,
  },
  descriptionToggle: {
    position: 'relative',
    zIndex: 1,
    alignSelf: 'flex-start',
    minWidth: 0,
    width: '2rem',
    height: '2rem',
    padding: 0,
    ...mobileTouchTarget,
  },
  actions: {
    display: 'flex',
    flexWrap: 'nowrap',
    gap: tokens.spacingHorizontalXS,
  },
  compactStack: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'flex-start',
    gap: tokens.spacingVerticalXS,
    minWidth: 0,
  },
  secondaryText: {
    color: tokens.colorNeutralForeground3,
  },
})
