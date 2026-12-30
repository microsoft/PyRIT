import { tokens } from '@fluentui/react-components'

import type { BadgeColor } from '@/utils/findingFields'

import { OUTCOME_PALETTE } from './outcomePalette'

/**
 * A solid fill for each badge color, for charts. Unlike Fluent's filled badges, the red and orange
 * can be told apart side by side, and every fill stands out from a card in both themes.
 */
export const BADGE_FILL = {
  danger: OUTCOME_PALETTE.failure.color,
  severe: tokens.colorStatusWarningBackground3,
  warning: tokens.colorPaletteMarigoldBackground3,
  success: OUTCOME_PALETTE.success.color,
  brand: tokens.colorBrandForeground1,
  informative: tokens.colorNeutralForeground3,
  important: tokens.colorNeutralForeground1,
  subtle: tokens.colorNeutralStroke1,
} as const satisfies Record<BadgeColor, string>
