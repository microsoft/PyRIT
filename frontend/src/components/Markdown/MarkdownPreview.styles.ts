import { makeStyles, tokens } from '@fluentui/react-components'

export const useMarkdownPreviewStyles = makeStyles({
  root: {
    '& code': {
      fontFamily: tokens.fontFamilyMonospace,
      backgroundColor: tokens.colorNeutralBackground3,
      padding: `0 ${tokens.spacingHorizontalXS}`,
      borderRadius: tokens.borderRadiusSmall,
    },
  },
  block: { display: 'block' },
  // The browser numbers list items itself, starting over in each list.
  numbers: { display: 'block', listStyleType: 'decimal', counterReset: 'list-item' },
  bullets: { display: 'block', listStyleType: 'disc' },
  item: {
    display: 'list-item',
    listStylePosition: 'inside',
    // Keeps an item's first paragraph beside its number.
    '& > span': { display: 'inline' },
  },
})
