import { makeStyles, tokens } from '@fluentui/react-components'

import {
  MINIMUM_TOUCH_TARGET_SIZE,
  NARROW_VIEWPORT_QUERY,
  TOUCH_INPUT_QUERY,
  mobileTouchTargetHeight,
} from '@/styles/touchTargets'

export const useRegistryLayoutStyles = makeStyles({
  root: {
    display: 'flex',
    flexDirection: 'column',
    height: '100%',
    // Without this the tall content of a nested route (the preset editor form)
    // raises the automatic minimum size, so the layout cannot shrink to the
    // space the labels bar leaves and its bottom is clipped by `main`.
    minHeight: 0,
    minWidth: 0,
  },
  tabs: {
    flexShrink: 0,
    // Scrolls when the page is narrower than the tabs, such as beside a docked Agent pane.
    overflowX: 'auto',
    padding: `${tokens.spacingVerticalS} ${tokens.spacingHorizontalXXL} 0`,
    backgroundColor: tokens.colorNeutralBackground2,
    borderBottom: `1px solid ${tokens.colorNeutralStroke2}`,
    [NARROW_VIEWPORT_QUERY]: {
      paddingLeft: tokens.spacingHorizontalM,
      paddingRight: tokens.spacingHorizontalM,
    },
  },
  content: {
    flex: 1,
    minHeight: 0,
  },
})

export const useConverterRegistryStyles = makeStyles({
  root: {
    display: 'flex',
    flexDirection: 'column',
    height: '100%',
    minWidth: 0,
    padding: tokens.spacingVerticalXXL,
    overflow: 'auto',
    backgroundColor: tokens.colorNeutralBackground2,
    [NARROW_VIEWPORT_QUERY]: {
      padding: `${tokens.spacingVerticalL} ${tokens.spacingHorizontalM}`,
    },
  },
  header: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexWrap: 'wrap',
    gap: tokens.spacingVerticalM,
    marginBottom: tokens.spacingVerticalXL,
  },
  headerText: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXS,
  },
  actions: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalS,
  },
  action: {
    [NARROW_VIEWPORT_QUERY]: {
      minHeight: MINIMUM_TOUCH_TARGET_SIZE,
    },
    [TOUCH_INPUT_QUERY]: {
      minHeight: MINIMUM_TOUCH_TARGET_SIZE,
    },
  },
  state: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    justifyContent: 'center',
    gap: tokens.spacingVerticalM,
    padding: tokens.spacingVerticalXXXL,
    textAlign: 'center',
  },
  error: {
    color: tokens.colorPaletteRedForeground1,
  },
  tableContainer: {
    width: '100%',
    overflowX: 'auto',
  },
  table: {
    minWidth: '780px',
    backgroundColor: tokens.colorNeutralBackground1,
  },
  typeList: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalXS,
  },
})

export const useCreateConverterDialogStyles = makeStyles({
  surface: {
    width: 'min(560px, calc(100vw - 32px))',
    maxWidth: '560px',
    maxHeight: 'calc(100vh - 32px)',
  },
  // The surface's height less its padding and border, so a long form scrolls instead of pushing the actions out.
  body: {
    minHeight: 0,
    maxHeight: 'calc(100vh - 32px - 50px)',
  },
  content: {
    minHeight: 0,
    maxHeight: '70vh',
    overflowY: 'auto',
  },
  // DialogBody is a grid with the actions in its third row; while the warning shows, it takes that row and the
  // actions move below it.
  temporaryWarning: {
    gridRowStart: 3,
    gridRowEnd: 3,
    gridColumnStart: 1,
    gridColumnEnd: 4,
  },
  // The whole row, so Create as Temporary stays on one line and the dialog keeps its size while a check runs.
  actionsBelowWarning: {
    gridRowStart: 4,
    gridRowEnd: 4,
    gridColumnStart: 1,
    gridColumnEnd: -1,
    justifySelf: 'end',
  },
  // Keeps Look again, Cancel, and Save Changes on one line.
  wideActions: {
    gridColumnStart: 1,
    gridColumnEnd: -1,
    justifySelf: 'end',
  },
  form: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalM,
  },
  typeDropdown: {
    width: '100%',
  },
  typeListbox: {
    maxHeight: 'calc(100vh - 10rem)',
    overflowY: 'auto',
  },
  typeOption: {
    display: 'flex',
    flexDirection: 'column',
    width: '100%',
    minWidth: 0,
    gap: tokens.spacingVerticalXXS,
    whiteSpace: 'normal',
  },
  typeOptionHeader: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    width: '100%',
    minWidth: 0,
    gap: tokens.spacingHorizontalS,
  },
  typeDescription: {
    color: tokens.colorNeutralForeground3,
  },
  selectedTypeSummary: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXXS,
    padding: tokens.spacingVerticalS,
    borderRadius: tokens.borderRadiusMedium,
    border: `1px solid ${tokens.colorNeutralStroke1}`,
    backgroundColor: tokens.colorNeutralBackground2,
  },
  selectedTypeHeader: {
    display: 'flex',
    alignItems: 'center',
    gap: tokens.spacingHorizontalXS,
  },
  typeMetadata: {
    color: tokens.colorNeutralForeground3,
  },
  llmBadge: {
    display: 'inline-block',
    padding: `0 ${tokens.spacingHorizontalXXS}`,
    borderRadius: tokens.borderRadiusSmall,
    backgroundColor: tokens.colorPalettePurpleBackground2,
    color: tokens.colorPalettePurpleForeground2,
    fontSize: tokens.fontSizeBase100,
    fontWeight: tokens.fontWeightSemibold,
  },
  parameterGrid: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalS,
  },
  parameterRow: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXXS,
  },
  fileRow: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalS,
  },
  fileInput: {
    flex: 1,
    minWidth: 0,
  },
  filePreview: {
    display: 'flex',
    alignItems: 'center',
    flex: '1 1 180px',
    gap: tokens.spacingHorizontalS,
    minWidth: 0,
  },
  fileDetails: {
    display: 'flex',
    flexDirection: 'column',
    flex: 1,
    minWidth: 0,
    gap: tokens.spacingVerticalXXS,
  },
  fileName: {
    display: 'block',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  fileThumbnailContainer: {
    position: 'relative',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    width: '80px',
    height: '64px',
    flexShrink: 0,
    borderRadius: tokens.borderRadiusMedium,
    backgroundColor: tokens.colorNeutralBackground2,
    overflow: 'hidden',
  },
  fileThumbnail: {
    display: 'block',
    maxWidth: '100%',
    maxHeight: '100%',
    objectFit: 'contain',
  },
  fileButton: {
    ...mobileTouchTargetHeight,
  },
  // Under the field it belongs to, instead of the Spinner's default centering.
  fileReading: {
    justifyContent: 'flex-start',
  },
  errorText: {
    color: tokens.colorPaletteRedForeground1,
  },
})
