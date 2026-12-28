import { makeStyles, tokens } from '@fluentui/react-components'

export const useModalityIconsStyles = makeStyles({
  row: {
    display: 'inline-flex',
    alignItems: 'center',
    justifyContent: 'center',
    gap: tokens.spacingHorizontalXS,
    flexWrap: 'wrap',
  },
  labeledRow: {
    justifyContent: 'flex-start',
    columnGap: tokens.spacingHorizontalM,
    rowGap: tokens.spacingVerticalXS,
  },
  labeled: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: tokens.spacingHorizontalXS,
  },
  icon: {
    fontSize: tokens.fontSizeBase500,
    color: tokens.colorNeutralForeground2,
  },
  compositeIcon: {
    position: 'relative',
    display: 'inline-flex',
    lineHeight: 0,
  },
  compositeBadge: {
    position: 'absolute',
    top: '-4px',
    right: '-6px',
    fontSize: tokens.fontSizeBase300,
    color: tokens.colorNeutralForeground2,
  },
})
