import { makeStyles, tokens } from '@fluentui/react-components'

import { NARROW_VIEWPORT_QUERY } from '@/styles/touchTargets'

/** The width of every tray row's name column, which the Fluent fields in a tray match. */
export const TRAY_LABEL_WIDTH = '15rem'

export const useTrayRowStyles = makeStyles({
  row: {
    display: 'grid',
    gridTemplateColumns: `${TRAY_LABEL_WIDTH} 1fr`,
    columnGap: tokens.spacingHorizontalM,
    alignItems: 'start',
    [NARROW_VIEWPORT_QUERY]: { gridTemplateColumns: '1fr', rowGap: tokens.spacingVerticalXS },
  },
  label: {
    paddingTop: tokens.spacingVerticalSNudge,
    paddingBottom: tokens.spacingVerticalSNudge,
  },
  required: { color: tokens.colorPaletteRedForeground1, paddingLeft: tokens.spacingHorizontalXXS },
  content: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: tokens.spacingHorizontalS,
    minWidth: 0,
  },
  // Keeps a row without a name lined up with the ones that have one.
  contentWithoutLabel: {
    gridColumnStart: 2,
    [NARROW_VIEWPORT_QUERY]: { gridColumnStart: 1 },
  },
})

/** Lines a tray's horizontal Fluent fields up with the tray rows, and stacks them on a narrow screen. */
export const useTrayFieldStyles = makeStyles({
  fields: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalM,
    // The same name column and gap as a tray row, so every control starts at the same place.
    '& .fui-Field': { gridTemplateColumns: `${TRAY_LABEL_WIDTH} 1fr`, columnGap: tokens.spacingHorizontalM },
    // A field without a name leaves the name column empty.
    '& .fui-Field:not(:has(> .fui-Field__label))': {
      gridTemplateColumns: '1fr',
      paddingLeft: `calc(${TRAY_LABEL_WIDTH} + ${tokens.spacingHorizontalM})`,
    },
    [NARROW_VIEWPORT_QUERY]: {
      '& .fui-Field': { gridTemplateColumns: '1fr' },
      '& .fui-Field:not(:has(> .fui-Field__label))': { paddingLeft: 0 },
    },
  },
})
