import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTargetHeight } from '@/styles/touchTargets'

const LINE_HEIGHT = tokens.lineHeightBase300
const VERTICAL_PADDING = tokens.spacingVerticalS

export const useAgentComposerStyles = makeStyles({
  root: {
    flexShrink: 0,
    padding: `${tokens.spacingVerticalS} ${tokens.spacingHorizontalM}`,
    borderTop: `1px solid ${tokens.colorNeutralStroke2}`,
    backgroundColor: tokens.colorNeutralBackground1,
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
})
