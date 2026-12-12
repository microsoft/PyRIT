import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget } from '@/styles/touchTargets'

export const useDatasetNotLoadedStyles = makeStyles({
  notLoaded: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'flex-start',
    gap: tokens.spacingVerticalS,
    padding: `${tokens.spacingVerticalL} ${tokens.spacingHorizontalL}`,
    border: `1px dashed ${tokens.colorNeutralStroke1}`,
    borderRadius: tokens.borderRadiusLarge,
    backgroundColor: tokens.colorNeutralBackground1,
    minWidth: 0,
  },
  notLoadedTitle: {
    margin: 0,
    fontSize: tokens.fontSizeBase400,
    lineHeight: tokens.lineHeightBase400,
    fontWeight: tokens.fontWeightSemibold,
  },
  paragraph: {
    margin: 0,
    maxWidth: '70ch',
    overflowWrap: 'anywhere',
  },
  // A provider's error can be one long token, such as a URL, so it breaks anywhere to stay inside the card.
  errorBody: {
    overflowWrap: 'anywhere',
  },
  touchTarget: {
    ...mobileTouchTarget,
  },
})
