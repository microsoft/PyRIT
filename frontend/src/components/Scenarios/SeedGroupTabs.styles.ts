import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTarget, NARROW_VIEWPORT_QUERY } from '@/styles/touchTargets'

export const useSeedGroupTabsStyles = makeStyles({
  root: { display: 'flex', flexDirection: 'column', minWidth: 0 },
  // The tabs cover the tray's top border, so the chosen one opens into it.
  tabs: {
    position: 'relative',
    zIndex: 1,
    alignSelf: 'flex-start',
    maxWidth: '100%',
    gap: tokens.spacingHorizontalXXS,
    overflowX: 'auto',
    marginBottom: `calc(-1 * ${tokens.strokeWidthThin})`,
  },
  tab: {
    ...mobileTouchTarget,
    flexShrink: 0,
    padding: `${tokens.spacingVerticalSNudge} ${tokens.spacingHorizontalM} ${tokens.spacingVerticalS}`,
    borderTopLeftRadius: tokens.borderRadiusMedium,
    borderTopRightRadius: tokens.borderRadiusMedium,
    borderBottomLeftRadius: 0,
    borderBottomRightRadius: 0,
    borderTop: `${tokens.strokeWidthThin} solid transparent`,
    borderLeft: `${tokens.strokeWidthThin} solid transparent`,
    borderRight: `${tokens.strokeWidthThin} solid transparent`,
    // The tray shows which tab is chosen, so the line under it isn't needed.
    '::before': { display: 'none' },
    '::after': { display: 'none' },
    // On a phone, the names need the room that the icons take. They scroll if they still don't fit.
    [NARROW_VIEWPORT_QUERY]: {
      paddingLeft: tokens.spacingHorizontalXS,
      paddingRight: tokens.spacingHorizontalXS,
      '& .fui-Tab__icon': { display: 'none' },
      '& .fui-Tab__content': { paddingLeft: 0, paddingRight: 0 },
    },
  },
  selectedTab: {
    backgroundColor: tokens.colorNeutralBackground1,
    borderTopColor: tokens.colorNeutralStroke2,
    borderLeftColor: tokens.colorNeutralStroke2,
    borderRightColor: tokens.colorNeutralStroke2,
  },
  tray: {
    display: 'flex',
    flexDirection: 'column',
    gap: tokens.spacingVerticalM,
    minWidth: 0,
    padding: `${tokens.spacingVerticalM} ${tokens.spacingHorizontalL} ${tokens.spacingVerticalL}`,
    border: `${tokens.strokeWidthThin} solid ${tokens.colorNeutralStroke2}`,
    borderRadius: tokens.borderRadiusMedium,
    backgroundColor: tokens.colorNeutralBackground1,
    [NARROW_VIEWPORT_QUERY]: {
      paddingLeft: tokens.spacingHorizontalS,
      paddingRight: tokens.spacingHorizontalS,
    },
  },
  // Square under the first tab when it is the chosen one.
  trayUnderFirstTab: { borderTopLeftRadius: 0 },
})
