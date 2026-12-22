import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget } from '@/styles/touchTargets'

export const useRegistrySuiteMemberTableStyles = makeStyles({
  secondary: {
    color: tokens.colorNeutralForeground3,
  },
  issue: {
    color: tokens.colorStatusWarningForeground1,
  },
  touchTarget: {
    ...mobileTouchTarget,
  },
})
