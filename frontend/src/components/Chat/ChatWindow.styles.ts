import { makeStyles, tokens } from '@fluentui/react-components'
import { mobileTouchTarget, NARROW_VIEWPORT_QUERY, SHORT_VIEWPORT_QUERY } from '../../styles/touchTargets'

import { WORKSPACE_CANVAS_BACKGROUND } from '@/styles/workspaceBackground'

export const CHAT_NOTICE_FADE_DURATION_MS = 200

export const useChatWindowStyles = makeStyles({
  infoNotice: {
    opacity: 1,
    transitionProperty: 'opacity',
    transitionDuration: `${CHAT_NOTICE_FADE_DURATION_MS}ms`,
    transitionTimingFunction: 'ease-out',
    '@media (prefers-reduced-motion: reduce)': {
      transitionDuration: '0ms',
    },
  },
  fadingInfoNotice: {
    opacity: 0,
  },
  savedTranscriptControls: {
    display: 'flex',
    flexDirection: 'column',
    flexShrink: 0,
    minWidth: 0,
    padding: `${tokens.spacingVerticalS} ${tokens.spacingHorizontalL}`,
    gap: tokens.spacingVerticalXS,
    borderTop: `1px solid ${tokens.colorNeutralStroke2}`,
    backgroundColor: tokens.colorNeutralBackground3,
    overflowAnchor: 'none',
  },
  savedChatArea: {
    [NARROW_VIEWPORT_QUERY]: {
      overflowY: 'auto',
    },
  },
  savedTranscriptActions: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalM,
    [NARROW_VIEWPORT_QUERY]: {
      flexDirection: 'column',
      alignItems: 'stretch',
    },
  },
  root: {
    display: 'flex',
    // Anchors the compact conversations flyout to the chat section.
    position: 'relative',
    height: '100%',
    width: '100%',
    overflow: 'hidden',
    [NARROW_VIEWPORT_QUERY]: {
      flexShrink: 0,
    },
  },
  pageHeading: {
    position: 'absolute',
    width: '1px',
    height: '1px',
    padding: 0,
    margin: '-1px',
    overflow: 'hidden',
    clipPath: 'inset(50%)',
    whiteSpace: 'nowrap',
    border: 0,
  },
  chatArea: {
    display: 'flex',
    flexDirection: 'column',
    flex: 1,
    minWidth: 0,
    backgroundColor: WORKSPACE_CANVAS_BACKGROUND,
    overflow: 'hidden',
  },
  breadcrumbBar: {
    display: 'flex',
    alignItems: 'center',
    flexShrink: 0,
    minHeight: '36px',
    paddingInline: tokens.spacingHorizontalL,
    borderBottom: `1px solid ${tokens.colorNeutralStroke2}`,
    backgroundColor: tokens.colorNeutralBackground3,
    overflowX: 'auto',
    [SHORT_VIEWPORT_QUERY]: {
      minHeight: '28px',
    },
  },
  breadcrumbLink: {
    color: tokens.colorBrandForegroundLink,
    textDecorationLine: 'none',
    whiteSpace: 'nowrap',
    ':hover': {
      textDecorationLine: 'underline',
    },
    ':focus-visible': {
      outline: `2px solid ${tokens.colorStrokeFocus2}`,
      outlineOffset: '2px',
    },
  },
  conversationDrawer: {
    width: '280px',
    minWidth: '280px',
    height: '100%',
  },
  narrowConversationDrawer: {
    width: '320px',
    minWidth: 0,
    maxWidth: '100vw',
  },
  // Compact widths: flyout stays within the chat section instead of a
  // viewport-height modal, matching the converter panel's extent.
  compactConversationDrawer: {
    position: 'absolute',
    top: 0,
    right: 0,
    height: '100%',
    maxWidth: '100%',
    zIndex: 10,
    boxShadow: tokens.shadow16,
  },
  ribbon: {
    minHeight: '48px',
    flexWrap: 'wrap',
    flexShrink: 0,
    backgroundColor: tokens.colorNeutralBackground3,
    borderBottom: `1px solid ${tokens.colorNeutralStroke1}`,
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    padding: `0 ${tokens.spacingHorizontalL}`,
    gap: tokens.spacingHorizontalM,
    [SHORT_VIEWPORT_QUERY]: {
      minHeight: '36px',
    },
  },
  conversationInfo: {
    display: 'flex',
    alignItems: 'center',
    gap: tokens.spacingHorizontalS,
    color: tokens.colorNeutralForeground2,
    fontSize: tokens.fontSizeBase300,
    flex: '0 1 auto',
    minWidth: 0,
    overflow: 'hidden',
  },
  sharedToolbar: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexGrow: 1,
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalM,
    minWidth: 0,
    maxWidth: '100%',
  },
  conversationControls: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: tokens.spacingHorizontalM,
    marginRight: 'auto',
    minWidth: 0,
    maxWidth: '100%',
  },
  editActions: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: tokens.spacingHorizontalXS,
  },
  sharedTarget: {
    maxWidth: '240px',
    [NARROW_VIEWPORT_QUERY]: {
      flexBasis: '100%',
      maxWidth: '100%',
      justifyContent: 'flex-start',
    },
  },
  noTarget: {
    color: tokens.colorNeutralForeground3,
    fontStyle: 'italic',
    flexShrink: 0,
  },
  ribbonActions: {
    display: 'flex',
    alignItems: 'center',
    gap: tokens.spacingHorizontalS,
    flexShrink: 0,
  },
  sharedActions: {
    flexShrink: 1,
    flexWrap: 'wrap',
    justifyContent: 'flex-end',
    minWidth: 0,
    marginLeft: 'auto',
  },
  ribbonAction: {
    ...mobileTouchTarget,
  },
  newAttackButton: {
    flexShrink: 0,
    [NARROW_VIEWPORT_QUERY]: {
      minWidth: '32px',
    },
    ...mobileTouchTarget,
  },
  newAttackLabel: {
    [NARROW_VIEWPORT_QUERY]: {
      display: 'none',
    },
  },
})
