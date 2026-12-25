import { makeStyles, tokens } from '@fluentui/react-components'

export const useRegistryIdentityRowStyles = makeStyles({
  row: {
    backgroundColor: tokens.colorNeutralBackground1,
  },
  name: {
    paddingBlock: tokens.spacingVerticalS,
  },
  nameCell: {
    minWidth: 0,
  },
  // The name and its indicators (such as the Adversarial badge) on one line, wrapping under the name when the
  // column is too narrow for both.
  nameLine: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    columnGap: tokens.spacingHorizontalXS,
    minWidth: 0,
  },
  nameIndicators: {
    display: 'inline-flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: tokens.spacingHorizontalXS,
  },
})
