import { makeStyles, tokens } from '@fluentui/react-components'

export const usePaneResizeHandleStyles = makeStyles({
  // The drawer clips its contents, so the edge sits inside the pane, over its 12px padding.
  handle: {
    position: 'absolute',
    top: 0,
    bottom: 0,
    left: 0,
    zIndex: 1,
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    width: '12px',
    cursor: 'col-resize',
    touchAction: 'none',
    userSelect: 'none',
    outline: 'none',
    '::before': {
      content: '""',
      width: '4px',
      height: '32px',
      borderRadius: tokens.borderRadiusCircular,
      backgroundColor: tokens.colorNeutralStroke1,
    },
    ':hover::before': {
      backgroundColor: tokens.colorCompoundBrandStroke,
    },
    ':focus-visible': {
      outline: `2px solid ${tokens.colorStrokeFocus2}`,
      outlineOffset: '-2px',
    },
    ':focus-visible::before': {
      backgroundColor: tokens.colorCompoundBrandStroke,
    },
  },
  announcement: {
    position: 'absolute',
    width: '1px',
    height: '1px',
    overflow: 'hidden',
    clip: 'rect(0, 0, 0, 0)',
    whiteSpace: 'nowrap',
  },
})
