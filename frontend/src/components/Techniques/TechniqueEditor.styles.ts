import { makeStyles, tokens } from '@fluentui/react-components'

import { mobileTouchTargetHeight, NARROW_VIEWPORT_QUERY } from '@/styles/touchTargets'

export const useTechniqueEditorStyles = makeStyles({
  surface: {
    width: '100%', minWidth: 0, maxWidth: '37.5rem', maxHeight: '90vh',
    [NARROW_VIEWPORT_QUERY]: {
      maxWidth: `calc(100vw - ${tokens.spacingHorizontalXXL} - ${tokens.spacingHorizontalXXL})`,
    },
  },
  // The surface's height less its padding and border, so the form scrolls instead of pushing the actions out.
  body: { minHeight: 0, maxHeight: 'calc(90vh - 50px)' },
  content: { minWidth: 0, minHeight: 0, overflowY: 'auto', maxHeight: '65vh' },
  // DialogBody is a grid with the actions in its third row; while the warning shows, it takes that row and the
  // actions move below it.
  temporaryWarning: { gridRowStart: 3, gridRowEnd: 3, gridColumnStart: 1, gridColumnEnd: 4 },
  // The whole row, so Create as Temporary stays on one line and the dialog keeps its size while a check runs.
  actionsBelowWarning: { gridRowStart: 4, gridRowEnd: 4, gridColumnStart: 1, gridColumnEnd: -1, justifySelf: 'end' },
  form: {
    display: 'flex', flexDirection: 'column', width: '100%', minWidth: 0,
    maxWidth: '100%', gap: tokens.spacingVerticalL,
  },
  select: { width: '100%', minWidth: 0, '& select': { width: '100%', minWidth: 0 } },
  section: { display: 'flex', flexDirection: 'column', gap: tokens.spacingVerticalS },
  prompt: { minHeight: '7rem' },
  // Prefilled adversarial prompts hold long effective prompts, so they start at the 30vh other prompt boxes use and
  // can be dragged taller. Empty ones, as in the New technique form, keep the prompt minimum.
  adversarialPrompt: { height: '30vh', minHeight: '7rem', maxHeight: 'none' },
  // Reset keeps its place whether or not Edited shows, so the prompt doesn't move while typing.
  promptControls: { display: 'flex', alignItems: 'center', justifyContent: 'flex-end', flexWrap: 'wrap', gap: tokens.spacingHorizontalS },
  edited: { color: tokens.colorNeutralForeground3 },
  templateVariable: { whiteSpace: 'nowrap' },
  action: { ...mobileTouchTargetHeight },
})
