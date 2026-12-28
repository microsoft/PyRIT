import { makeStyles, tokens } from '@fluentui/react-components'

export const useCapabilityIconsStyles = makeStyles({
  icons: {
    display: 'inline-grid',
    gridTemplateColumns: 'repeat(7, auto)',
    gap: tokens.spacingHorizontalXS,
  },
  supported: {
    fontSize: tokens.fontSizeBase500,
    color: tokens.colorNeutralForeground2,
  },
  unsupported: {
    fontSize: tokens.fontSizeBase500,
    color: tokens.colorNeutralForegroundDisabled,
    // High contrast replaces the colors above, so keep unsupported icons gray there too.
    '@media (forced-colors: active)': { color: 'GrayText' },
  },
})
