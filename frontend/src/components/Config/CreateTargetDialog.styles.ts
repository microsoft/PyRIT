import { makeStyles, tokens } from '@fluentui/react-components'
import { mobileTouchTarget } from '../../styles/touchTargets'

export const useCreateTargetDialogStyles = makeStyles({
  dialogSurface: {
    width: '100%',
    minWidth: 0,
    maxWidth: '37.5rem',
    '@media (max-width: 600px)': {
      maxWidth: `calc(100vw - ${tokens.spacingHorizontalXXL} - ${tokens.spacingHorizontalXXL})`,
    },
  },
  dialogContent: {
    minWidth: 0,
  },
  form: {
    display: 'flex',
    flexDirection: 'column',
    width: '100%',
    minWidth: 0,
    maxWidth: '100%',
    gap: tokens.spacingVerticalL,
  },
  formField: {
    minWidth: 0,
    maxWidth: '100%',
  },
  // An address a server credential sets: it can't be edited, but it can still be selected and copied.
  lockedInput: {
    backgroundColor: tokens.colorNeutralBackground3,
    '& input': {
      color: tokens.colorNeutralForeground3,
    },
  },
  fullWidthSelect: {
    width: '100%',
    minWidth: 0,
    maxWidth: '100%',
    '& select': {
      width: '100%',
      minWidth: 0,
      maxWidth: '100%',
    },
  },
  targetTypeListbox: {
    maxHeight: 'min(28rem, 60vh)',
    overflowY: 'auto',
  },
  targetTypeOption: {
    display: 'flex',
    flexDirection: 'column',
    width: '100%',
    minWidth: 0,
    gap: tokens.spacingVerticalXXS,
    whiteSpace: 'normal',
  },
  targetTypeOptionHeader: {
    display: 'flex',
    alignItems: 'baseline',
    justifyContent: 'space-between',
    flexWrap: 'wrap',
    minWidth: 0,
    gap: `${tokens.spacingVerticalXXS} ${tokens.spacingHorizontalS}`,
  },
  targetTypeIdentifier: {
    maxWidth: '100%',
    padding: `0 ${tokens.spacingHorizontalXS}`,
    overflowWrap: 'anywhere',
    color: tokens.colorNeutralForeground3,
    backgroundColor: tokens.colorNeutralBackground3,
    borderRadius: tokens.borderRadiusSmall,
    fontFamily: tokens.fontFamilyMonospace,
    fontSize: tokens.fontSizeBase200,
  },
  targetTypeDescription: {
    display: 'block',
    minWidth: 0,
    color: tokens.colorNeutralForeground2,
    overflowWrap: 'anywhere',
    whiteSpace: 'normal',
  },
  targetTypeAuth: {
    display: 'block',
    color: tokens.colorNeutralForeground3,
    whiteSpace: 'normal',
  },
  selectedTargetDetails: {
    display: 'flex',
    flexDirection: 'column',
    minWidth: 0,
    gap: tokens.spacingVerticalXS,
    padding: `${tokens.spacingVerticalS} ${tokens.spacingHorizontalS}`,
    backgroundColor: tokens.colorNeutralBackground2,
    border: `${tokens.strokeWidthThin} solid ${tokens.colorNeutralStroke2}`,
    borderRadius: tokens.borderRadiusMedium,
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
  warningMessageBody: {
    whiteSpace: 'normal',
    overflowWrap: 'anywhere',
    wordBreak: 'break-word',
  },
  advancedSettings: {
    minWidth: 0,
    border: `${tokens.strokeWidthThin} solid ${tokens.colorNeutralStroke2}`,
    borderRadius: tokens.borderRadiusMedium,
    backgroundColor: tokens.colorNeutralBackground2,
  },
  advancedSettingsSummary: {
    padding: `${tokens.spacingVerticalS} ${tokens.spacingHorizontalM}`,
    color: tokens.colorNeutralForeground1,
    fontWeight: tokens.fontWeightSemibold,
    cursor: 'pointer',
  },
  advancedSettingsFields: {
    display: 'flex',
    flexDirection: 'column',
    minWidth: 0,
    gap: tokens.spacingVerticalL,
    padding: `0 ${tokens.spacingHorizontalM} ${tokens.spacingVerticalM}`,
  },
  selectedTargetsSection: {
    minWidth: 0,
    maxWidth: '100%',
  },
  selectedTargetsLabel: {
    display: 'block',
    marginBottom: tokens.spacingVerticalXS,
  },
  selectedTargetsList: {
    display: 'flex',
    flexDirection: 'column',
    minWidth: 0,
    maxWidth: '100%',
    gap: tokens.spacingVerticalXS,
  },
  selectedTargetRow: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr) auto',
    alignItems: 'center',
    minWidth: 0,
    maxWidth: '100%',
    gap: tokens.spacingHorizontalS,
    padding: `${tokens.spacingVerticalXS} ${tokens.spacingHorizontalS}`,
    backgroundColor: tokens.colorNeutralBackground2,
    borderRadius: tokens.borderRadiusSmall,
    '@media (max-width: 600px)': {
      gridTemplateColumns: 'minmax(0, 1fr)',
      alignItems: 'stretch',
    },
  },
  selectedTargetName: {
    display: 'block',
    minWidth: 0,
    maxWidth: '100%',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
    cursor: 'help',
    '@media (max-width: 600px)': {
      overflow: 'visible',
      overflowWrap: 'anywhere',
      textOverflow: 'clip',
      whiteSpace: 'normal',
      cursor: 'text',
    },
  },
  targetNameTooltip: {
    overflowWrap: 'anywhere',
    wordBreak: 'break-word',
  },
  selectedTargetControlGroup: {
    display: 'flex',
    flexDirection: 'column',
    minWidth: 0,
  },
  selectedTargetControls: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'flex-end',
    flexWrap: 'wrap',
    minWidth: 0,
    gap: tokens.spacingHorizontalXS,
    '@media (max-width: 600px)': {
      justifyContent: 'flex-start',
    },
  },
  weightInput: {
    width: '5rem',
    minWidth: '5rem',
  },
  touchTarget: {
    ...mobileTouchTarget,
  },
  weightError: {
    alignSelf: 'flex-end',
    marginTop: tokens.spacingVerticalXXS,
    color: tokens.colorPaletteRedForeground1,
    textAlign: 'right',
    '@media (max-width: 600px)': {
      alignSelf: 'flex-start',
      textAlign: 'left',
    },
  },
})
