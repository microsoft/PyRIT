import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget, mobileTouchTargetHeight } from '@/styles/touchTargets'

export const useAgentConversationStyles = makeStyles({
  root: {
    position: 'relative',
    flex: 1,
    minHeight: 0,
    display: 'flex',
    flexDirection: 'column',
  },
  log: {
    flex: 1,
    minHeight: 0,
    overflowY: 'auto',
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalM,
    padding: `${tokens.spacingVerticalM} ${tokens.spacingHorizontalM}`,
  },
  // Floats over the conversation's bottom edge, just above the message box.
  jump: {
    position: 'absolute',
    bottom: tokens.spacingVerticalS,
    left: '50%',
    transform: 'translateX(-50%)',
    boxShadow: tokens.shadow8,
    ...mobileTouchTarget,
  },
  operatorMessage: {
    alignSelf: 'flex-end',
    maxWidth: '85%',
    padding: `${tokens.spacingVerticalS} ${tokens.spacingHorizontalM}`,
    borderRadius: tokens.borderRadiusLarge,
    backgroundColor: tokens.colorNeutralBackground3,
    fontSize: tokens.fontSizeBase300,
    lineHeight: tokens.lineHeightBase300,
    whiteSpace: 'pre-wrap',
    overflowWrap: 'anywhere',
  },
  reply: {
    overflowWrap: 'anywhere',
  },
  // A turn that ended without a reply: stopped, failed, or interrupted.
  turnEnd: {
    margin: 0,
    color: tokens.colorNeutralForeground3,
    overflowWrap: 'anywhere',
  },
  turnEndFailed: {
    color: tokens.colorPaletteRedForeground1,
  },
  // What the operator can ask, before the conversation's first message.
  empty: {
    margin: 'auto 0',
    textAlign: 'center',
    color: tokens.colorNeutralForeground3,
  },
  // Where the operator switched agent targets.
  targetSwitch: {
    flexGrow: 0,
    fontSize: tokens.fontSizeBase200,
    lineHeight: tokens.lineHeightBase200,
    color: tokens.colorNeutralForeground3,
  },
  responding: {
    color: tokens.colorNeutralForeground3,
  },
  // The same soft pulse as Chat's waiting ellipsis.
  ellipsis: {
    animationName: {
      '0%': { opacity: '0.3' },
      '50%': { opacity: '1' },
      '100%': { opacity: '0.3' },
    },
    animationDuration: '1.5s',
    animationIterationCount: 'infinite',
    '@media (prefers-reduced-motion: reduce)': { animationName: 'none' },
  },
  lookups: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'flex-start',
    gap: tokens.spacingVerticalXS,
  },
  lookupsToggle: {
    minWidth: 0,
    paddingLeft: 0,
    paddingRight: 0,
    fontWeight: tokens.fontWeightRegular,
    color: tokens.colorNeutralForeground3,
    ...mobileTouchTargetHeight,
  },
  lookupList: {
    margin: 0,
    paddingLeft: tokens.spacingHorizontalXL,
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXS,
    fontSize: tokens.fontSizeBase200,
    lineHeight: tokens.lineHeightBase200,
    color: tokens.colorNeutralForeground2,
  },
  lookup: {
    overflowWrap: 'anywhere',
  },
  lookupName: {
    fontFamily: tokens.fontFamilyMonospace,
  },
  lookupFailed: {
    color: tokens.colorPaletteRedForeground1,
  },
})
