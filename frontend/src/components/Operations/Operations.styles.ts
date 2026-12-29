import { makeStyles, tokens } from '@fluentui/react-components'

import { MINIMUM_TOUCH_TARGET_SIZE, mobileTouchTargetHeight, NARROW_VIEWPORT_QUERY } from '@/styles/touchTargets'
import { WORKSPACE_CANVAS_BACKGROUND } from '@/styles/workspaceBackground'

/** A list item without blocks inside, around which kept line breaks would show as blank lines. */
const TEXT_LIST_ITEM = 'li:not(:has(> p)):not(:has(> ul)):not(:has(> ol)):not(:has(> pre))'

export const useOperationsStyles = makeStyles({
  root: {
    flex: 1,
    minHeight: 0,
    overflowY: 'auto',
    backgroundColor: WORKSPACE_CANVAS_BACKGROUND,
    padding: tokens.spacingHorizontalXXL,
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalL,
    [NARROW_VIEWPORT_QUERY]: { padding: tokens.spacingHorizontalM },
  },
  header: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalM,
  },
  heading: { margin: 0, overflowWrap: 'anywhere', minWidth: 0 },
  headerActions: { display: 'flex', flexWrap: 'wrap', gap: tokens.spacingHorizontalS },
  link: {
    display: 'inline-flex',
    alignItems: 'center',
    alignSelf: 'flex-start',
    gap: tokens.spacingHorizontalXS,
    minHeight: MINIMUM_TOUCH_TARGET_SIZE,
    color: tokens.colorBrandForegroundLink,
    textDecorationLine: 'none',
    overflowWrap: 'anywhere',
    ':hover': { textDecorationLine: 'underline' },
    ':focus-visible': {
      outline: `2px solid ${tokens.colorStrokeFocus2}`,
      outlineOffset: '2px',
    },
  },
  input: { width: '100%', minWidth: 0, ...mobileTouchTargetHeight },
  form: { display: 'flex', flexDirection: 'column', gap: tokens.spacingVerticalL },
  actions: { display: 'flex', justifyContent: 'end', gap: tokens.spacingHorizontalS },
  list: { margin: 0, padding: 0, listStyleType: 'none' },
  item: {
    paddingTop: tokens.spacingVerticalL,
    paddingBottom: tokens.spacingVerticalL,
    borderBottom: `${tokens.strokeWidthThin} solid ${tokens.colorNeutralStroke2}`,
    overflowWrap: 'anywhere',
  },
  title: { margin: 0, fontSize: tokens.fontSizeBase400, fontWeight: tokens.fontWeightSemibold },
  metadata: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: tokens.spacingHorizontalM,
    marginTop: tokens.spacingVerticalS,
  },
  section: {
    display: 'flex',
    flexDirection: 'column',
    // The page scrolls, so a section keeps its full height. Its tables scroll sideways inside it.
    flexShrink: 0,
    minWidth: 0,
    gap: tokens.spacingVerticalM,
    marginTop: tokens.spacingVerticalL,
    paddingTop: tokens.spacingVerticalXXL,
    // Heavier than the lines between findings, so each section stands apart from the one above it.
    borderTop: `${tokens.strokeWidthThicker} solid ${tokens.colorNeutralStroke1}`,
  },
  markdown: {
    overflowWrap: 'anywhere',
    // Text saved before Markdown was supported keeps its line breaks.
    '& p': { whiteSpace: 'pre-line' },
    [`& ${TEXT_LIST_ITEM}`]: { whiteSpace: 'pre-line' },
    // Markdown's own line breaks already come with a newline.
    '& p br': { display: 'none' },
    [`& ${TEXT_LIST_ITEM} br`]: { display: 'none' },
    // A wide table scrolls sideways instead of breaking words to fit.
    '& table': { display: 'block', overflowX: 'auto' },
    '& th, & td': { wordBreak: 'normal', overflowWrap: 'normal' },
  },
  overview: {
    display: 'grid',
    // At most two columns, so the two charts share the full width.
    gridTemplateColumns: 'repeat(auto-fit, minmax(min(max(320px, 34%), 100%), 1fr))',
    gap: tokens.spacingHorizontalL,
    '& > *': {
      minWidth: 0,
      padding: tokens.spacingHorizontalL,
      backgroundColor: tokens.colorNeutralBackground1,
      border: `${tokens.strokeWidthThin} solid ${tokens.colorNeutralStroke2}`,
      borderRadius: tokens.borderRadiusLarge,
    },
  },
  // On a row of its own below the charts, since an operation can cover one scenario or dozens.
  scenarios: { gridColumn: '1 / -1', display: 'flex', flexDirection: 'column', gap: tokens.spacingVerticalS },
  scenarioList: {
    display: 'grid',
    gridTemplateColumns: 'repeat(auto-fill, minmax(min(260px, 100%), 1fr))',
    gap: `${tokens.spacingVerticalXXS} ${tokens.spacingHorizontalL}`,
    margin: 0,
    padding: 0,
    listStyleType: 'none',
  },
  scenario: { display: 'flex', alignItems: 'baseline', flexWrap: 'wrap', columnGap: tokens.spacingHorizontalS },
  scenarioLink: {
    ...mobileTouchTargetHeight,
    minWidth: 0,
    color: tokens.colorBrandForegroundLink,
    textDecorationLine: 'none',
    overflowWrap: 'anywhere',
    ':hover': { textDecorationLine: 'underline' },
    ':focus-visible': { outline: `2px solid ${tokens.colorStrokeFocus2}`, outlineOffset: '2px' },
  },
  values: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXS,
    marginTop: tokens.spacingVerticalS,
  },
  valueList: { display: 'flex', flexDirection: 'column', gap: tokens.spacingVerticalXS, margin: 0 },
  inlineTerm: { display: 'inline' },
  inlineValue: { display: 'inline', margin: 0 },
  multilineValue: { margin: 0, marginTop: tokens.spacingVerticalXXS },
  retired: { display: 'flex', flexDirection: 'column', gap: tokens.spacingVerticalXXS },
  retiredKey: { fontFamily: tokens.fontFamilyMonospace, fontSize: tokens.fontSizeBase200 },
  retiredValue: { margin: 0, whiteSpace: 'pre-wrap' },
  notice: { flexShrink: 0 },
  table: { minWidth: '960px' },
  sortButton: { minWidth: 0, ...mobileTouchTargetHeight },
  names: { maxWidth: '280px', overflowWrap: 'anywhere' },
  name: { display: 'inline-block', maxWidth: '100%' },
  badgeGroup: { display: 'flex', flexWrap: 'wrap', gap: tokens.spacingHorizontalXXS },
  muted: { color: tokens.colorNeutralForeground3 },
  button: { ...mobileTouchTargetHeight },
})
