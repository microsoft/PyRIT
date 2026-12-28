import { makeStyles, tokens } from '@fluentui/react-components'
import { mobileTouchTargetHeight } from '@/styles/touchTargets'

export const useSearchableMultiComboboxStyles = makeStyles({
  option: {
    ...mobileTouchTargetHeight,
  },
  describedListbox: {
    minWidth: 'min(22rem, calc(100vw - 2rem))',
    maxWidth: 'min(28rem, calc(100vw - 2rem))',
  },
  describedOption: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalXXS,
    minWidth: 0,
  },
  description: {
    color: tokens.colorNeutralForeground3,
    fontSize: tokens.fontSizeBase200,
    lineHeight: tokens.lineHeightBase200,
    whiteSpace: 'normal',
  },
})
