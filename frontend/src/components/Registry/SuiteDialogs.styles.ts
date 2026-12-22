import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget, NARROW_VIEWPORT_QUERY } from '@/styles/touchTargets'

export const useSuiteDialogStyles = makeStyles({
  // Wide enough for a new scenario's dataset table; the content scrolls between the title and actions.
  surface: {
    width: '100%',
    minWidth: 0,
    maxWidth: '48rem',
    [NARROW_VIEWPORT_QUERY]: {
      maxWidth: '100vw',
    },
  },
  body: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalM,
    minWidth: 0,
  },
  control: {
    width: '100%',
  },
  touchTarget: {
    ...mobileTouchTarget,
  },
})
