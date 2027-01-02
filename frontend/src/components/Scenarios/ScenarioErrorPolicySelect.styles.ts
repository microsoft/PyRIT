import { makeStyles } from '@fluentui/react-components'

export const useScenarioErrorPolicySelectStyles = makeStyles({
  // Without a minimum, a long choice doesn't push the field past a narrow card.
  select: {
    width: '100%',
    minWidth: 0,
    maxWidth: '100%',
  },
})
