import { memo, useEffect, useMemo, useRef } from 'react'
import type { MouseEvent, ReactNode } from 'react'

import { mergeClasses } from '@fluentui/react-components'
import Markdown from 'react-markdown'
import type { Components } from 'react-markdown'
import { Link, useLocation } from 'react-router'
import remarkGfm from 'remark-gfm'

import { useMarkdownContentStyles } from './MarkdownContent.styles'

interface MarkdownContentProps {
  /** Raw Markdown source. Treated as UNTRUSTED — may be model-generated. */
  content: string
  /** Optional test id applied to the wrapper element. */
  testId?: string
  /** Optional themed class for the surface embedding the shared renderer. */
  className?: string
  /**
   * The allowlist for same-tab links: maps a link's href to an app path the router opens, or
   * returns null to keep the new-tab link. Without it, every link opens in a new tab.
   */
  appLink?: (href: string) => string | null
  /**
   * Called once the router opens a link `appLink` mapped, after a plain click; not for a click that
   * opens it in another tab or window, or a navigation a blocker holds or cancels.
   */
  onAppLinkOpened?: (() => void) | undefined
}

interface AppLinkProps {
  readonly to: string
  readonly onOpened?: (() => void) | undefined
  readonly children: ReactNode
}

function AppLink({ to, onOpened, children }: AppLinkProps) {
  const location = useLocation()
  // The location a plain click left from; the next navigation away from it settles the click.
  const clickedFrom = useRef<string | null>(null)

  useEffect(() => {
    if (clickedFrom.current === null || clickedFrom.current === location.key) return
    clickedFrom.current = null
    if (location.pathname === to) onOpened?.()
  }, [location, to, onOpened])

  const recordClick = (event: MouseEvent<HTMLAnchorElement>): void => {
    // The router leaves any other click to the browser, which opens the link elsewhere.
    if (event.button === 0 && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) {
      clickedFrom.current = location.key
    }
  }

  return <Link to={to} onClick={recordClick}>{children}</Link>
}

// Render every link in a new tab unless `appLink` maps it to an app path. `rel="noopener noreferrer"`
// prevents the opened page from reaching back through `window.opener` (reverse tabnabbing). A
// mapped link is a router link to the path `appLink` returned, never to the source's href, so the
// resolver alone decides which pages open in the same tab. We do not spread arbitrary props onto
// either link so no unexpected attributes from the parsed source can leak through.
//
// Inline images (`![alt](url)`) are rendered as a click-through new-tab LINK rather than
// an auto-loading image element, even when `appLink` would map their URL. Because the content is
// untrusted (model-generated), auto-loading would fetch a model-controlled URL on render — a
// tracking-pixel / internal-probe vector that silently leaks the operator's IP, a view timestamp,
// and any query-encoded data. A link preserves the operator's ability to open
// the image deliberately. (The `src`/`href` is already URL-sanitized by
// react-markdown, so `javascript:` and other dangerous URIs are stripped.)
function markdownComponents(
  appLink: MarkdownContentProps['appLink'], onAppLinkOpened: MarkdownContentProps['onAppLinkOpened'],
): Components {
  return {
    a: ({ href, children }) => {
      const path = href && appLink ? appLink(href) : null
      return path === null ? (
        <a href={href} target="_blank" rel="noopener noreferrer">
          {children}
        </a>
      ) : (
        <AppLink to={path} onOpened={onAppLinkOpened}>
          {children}
        </AppLink>
      )
    },
    img: ({ src, alt }) => {
      const href = typeof src === 'string' ? src : undefined
      return (
        <a href={href} target="_blank" rel="noopener noreferrer">
          {alt || href}
        </a>
      )
    },
  }
}

// Hoisted so the same array identity is reused across renders.
const REMARK_PLUGINS = [remarkGfm]

/**
 * Renders untrusted Markdown safely.
 *
 * `react-markdown` builds a React element tree (it never uses
 * `dangerouslySetInnerHTML`) and escapes any embedded raw HTML by default — we
 * deliberately do NOT add the `rehype-raw` plugin, which would re-enable it.
 * Combined with react-markdown's default URL sanitization (which strips
 * `javascript:` and other dangerous URIs), this is safe for adversarial,
 * model-generated content.
 *
 * Memoized because Markdown parsing is comparatively expensive and message
 * content is stable across the frequent re-renders of the message list; pass
 * stable `appLink` and `onAppLinkOpened` functions to keep it that way.
 */
function MarkdownContent({ content, testId, className, appLink, onAppLinkOpened }: MarkdownContentProps) {
  const styles = useMarkdownContentStyles()
  const components = useMemo(() => markdownComponents(appLink, onAppLinkOpened), [appLink, onAppLinkOpened])

  return (
    <div className={mergeClasses(styles.root, className)} data-testid={testId}>
      <Markdown remarkPlugins={REMARK_PLUGINS} components={components}>
        {content}
      </Markdown>
    </div>
  )
}

export default memo(MarkdownContent)
