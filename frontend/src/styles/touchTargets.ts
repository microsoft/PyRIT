// Screen width only - for layout/reflow decisions (wrapping, stacking,
// hiding columns).
export const NARROW_SCREEN_QUERY = '(max-width: 600px)'
export const NARROW_VIEWPORT_QUERY = `@media ${NARROW_SCREEN_QUERY}`

// Tablet and compact desktop widths where an expanded sidebar plus an inline
// conversation drawer leave too little width for the chat transcript.
export const COMPACT_WIDTH_SCREEN_QUERY = '(max-width: 900px)'

// Short windows (e.g., 1024x700) where chat chrome above and below the
// transcript should stay compact so messages keep most of the height.
export const SHORT_VIEWPORT_QUERY = '@media (max-height: 760px)'

// Short viewports that are still wide enough (> 600px) to lay composer action
// groups out horizontally without squeezing the prompt input on small phones.
export const SHORT_WIDE_VIEWPORT_QUERY = '@media (max-height: 760px) and (min-width: 601px)'

// Input mechanism only - for sizing hit areas for a finger vs. a cursor.
export const TOUCH_INPUT_QUERY = '@media (pointer: coarse)'

export const MINIMUM_TOUCH_TARGET_SIZE = '2.75rem'

export const mobileTouchTarget = {
  [TOUCH_INPUT_QUERY]: {
    minWidth: MINIMUM_TOUCH_TARGET_SIZE,
    minHeight: MINIMUM_TOUCH_TARGET_SIZE,
  },
}

export const mobileTouchTargetHeight = {
  [TOUCH_INPUT_QUERY]: {
    minHeight: MINIMUM_TOUCH_TARGET_SIZE,
  },
}
