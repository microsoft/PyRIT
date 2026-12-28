import { UUID_PATTERN } from './routeParams'

// Conversation IDs aren't always UUIDs, so one qualifies when it uses only URL-safe characters the
// router reads back unchanged. It can't start with a dot, so no segment is `.` or `..`.
const CONVERSATION_ID_PATTERN = /^[A-Za-z0-9_~-][A-Za-z0-9._~-]*$/

type RouteSegment = string | RegExp

const APP_LINK_ROUTES: ReadonlyArray<readonly RouteSegment[]> = [
  ['attack', 'chat', UUID_PATTERN],
  ['attack', 'chat', UUID_PATTERN, 'conversations', CONVERSATION_ID_PATTERN],
  ['scanner', 'history', UUID_PATTERN],
  ['scanner', 'history', UUID_PATTERN, UUID_PATTERN],
  ['operations', UUID_PATTERN],
]

function matchesRoute(segments: readonly string[], route: readonly RouteSegment[]): boolean {
  return segments.length === route.length && route.every((part: RouteSegment, index: number) => {
    const segment = segments[index] ?? ''
    return typeof part === 'string' ? segment === part : part.test(segment)
  })
}

/**
 * The Co-PyRIT path a link in an agent reply opens in the same tab, or null to keep it a new-tab
 * link. Replies are untrusted, so only an attack and its conversations, a scan and its attacks, and
 * an operation qualify, each by an ID in the format Co-PyRIT gives it. `href` must be a
 * root-relative path or an absolute URL on `origin`, written exactly as the URL parser reads it:
 * a dot segment, backslash, or character the parser drops refuses the link rather than resolving
 * to another path. A trailing slash is allowed; a query or fragment is dropped.
 */
export function agentAppLink(href: string, origin: string = window.location.origin): string | null {
  let url: URL
  try {
    url = new URL(href, origin)
  } catch {
    return null
  }
  if (url.origin !== origin) return null
  const written = href.startsWith(`${origin}/`) ? href.slice(origin.length) : href
  if (written.split(/[?#]/, 1)[0] !== url.pathname) return null
  const path = url.pathname.endsWith('/') ? url.pathname.slice(0, -1) : url.pathname
  const segments = path.split('/').slice(1)
  return APP_LINK_ROUTES.some((route: readonly RouteSegment[]) => matchesRoute(segments, route)) ? path : null
}
