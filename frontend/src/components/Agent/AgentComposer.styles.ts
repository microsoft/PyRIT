import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget, mobileTouchTargetHeight } from '@/styles/touchTargets'

const LINE_HEIGHT = tokens.lineHeightBase300
const VERTICAL_PADDING = tokens.spacingVerticalS

export const useAgentComposerStyles = makeStyles({
  root: {
    flexShrink: 0,
    padding: `${tokens.spacingVerticalS} ${tokens.spacingHorizontalM}`,
    borderTop: `1px solid ${tokens.colorNeutralStroke2}`,
    backgroundColor: tokens.colorNeutralBackground1,
  },
  pageReference: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalS,
    minWidth: 0,
    marginBottom: tokens.spacingVerticalS,
  },
  chip: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: tokens.spacingHorizontalXS,
    boxSizing: 'border-box',
    maxWidth: '100%',
    paddingLeft: tokens.spacingHorizontalS,
    border: `1px solid ${tokens.colorNeutralStroke2}`,
    borderRadius: tokens.borderRadiusMedium,
    backgroundColor: tokens.colorNeutralBackground3,
    color: tokens.colorNeutralForeground2,
    fontSize: tokens.fontSizeBase200,
    lineHeight: tokens.lineHeightBase200,
  },
  chipIcon: {
    display: 'inline-flex',
    flexShrink: 0,
    fontSize: tokens.fontSizeBase400,
  },
  chipLabel: {
    minWidth: 0,
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  remove: {
    flexShrink: 0,
    minWidth: 'auto',
    ...mobileTouchTarget,
  },
  share: {
    ...mobileTouchTargetHeight,
  },
  messageBox: {
    boxSizing: 'border-box',
    width: '100%',
    resize: 'none',
    overflowY: 'auto',
    padding: `${VERTICAL_PADDING} ${tokens.spacingHorizontalS}`,
    minHeight: `calc(2 * ${LINE_HEIGHT} + 2 * ${VERTICAL_PADDING})`,
    maxHeight: `calc(8 * ${LINE_HEIGHT} + 2 * ${VERTICAL_PADDING})`,
    fontFamily: tokens.fontFamilyBase,
    fontSize: tokens.fontSizeBase300,
    lineHeight: LINE_HEIGHT,
    color: tokens.colorNeutralForeground1,
    backgroundColor: tokens.colorNeutralBackground1,
    border: `1px solid ${tokens.colorNeutralStroke1}`,
    borderRadius: tokens.borderRadiusMedium,
    outline: 'none',
    ':focus-visible': { outline: `2px solid ${tokens.colorStrokeFocus2}`, outlineOffset: '-2px' },
    '::placeholder': {
      color: tokens.colorNeutralForeground4,
    },
    ...mobileTouchTargetHeight,
  },
  footer: {
    display: 'flex',
    alignItems: 'center',
    gap: tokens.spacingHorizontalS,
    marginTop: tokens.spacingVerticalS,
  },
  hint: {
    flex: 1,
    minWidth: 0,
    color: tokens.colorNeutralForeground3,
  },
  send: {
    flexShrink: 0,
    ...mobileTouchTarget,
  },
})
