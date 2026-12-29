import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget } from '@/styles/touchTargets'

export const useCapabilityTagsStyles = makeStyles({
  tags: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: tokens.spacingHorizontalXS,
  },
  tag: {
    fontWeight: tokens.fontWeightRegular,
    whiteSpace: 'nowrap',
  },
  // A soft fill instead of an outline, since the tags repeat on every row and aren't buttons.
  supported: {
    color: tokens.colorNeutralForeground2,
    backgroundColor: tokens.colorNeutralBackground6,
  },
  unsupported: {
    color: tokens.colorNeutralForegroundDisabled,
    // High contrast replaces the color above, so keep unsupported capabilities gray there too.
    '@media (forced-colors: active)': { color: 'GrayText' },
  },
  more: {
    minWidth: 'auto',
    paddingInline: tokens.spacingHorizontalXXS,
    paddingBlock: 0,
    fontSize: tokens.fontSizeBase200,
    whiteSpace: 'nowrap',
    ...mobileTouchTarget,
  },
  surface: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalS,
    maxWidth: 'min(24rem, calc(100vw - 2rem))',
    boxSizing: 'border-box',
    overflowY: 'auto',
  },
  group: {
    whiteSpace: 'normal',
  },
  // Lighter than the supported group but readable, since its heading already says it isn't supported.
  unsupportedGroup: {
    color: tokens.colorNeutralForeground3,
  },
  list: {
    margin: 0,
    paddingInlineStart: tokens.spacingHorizontalL,
  },
})
