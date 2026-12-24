import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { RefObject, UIEvent } from 'react'

const FOLLOW_LATEST_THRESHOLD_PX = 48

export interface FollowLatest<T extends HTMLElement> {
  readonly ref: RefObject<T | null>
  readonly onScroll: (event: UIEvent<T>) => void
  /** Whether the reader is near the end, so new content keeps it in view. */
  readonly following: boolean
  readonly jumpToLatest: () => void
  /** Keeps the reader's place, e.g. when they open or close a long message, until they scroll back near the end. */
  readonly stopFollowing: () => void
}

interface FollowLatestOptions {
  /** Changes when new content arrives, such as the message list. */
  readonly content: unknown
  /** Off for saved views, which keep the reader's position. */
  readonly enabled?: boolean
}

/**
 * Keeps a scrolling transcript at its newest content while the reader stays near the end, and
 * stops once they scroll up to read earlier content.
 */
export function useFollowLatest<T extends HTMLElement>({ content, enabled = true }: FollowLatestOptions): FollowLatest<T> {
  const ref = useRef<T>(null)
  const followedRef = useRef<T | null>(null)
  // A ref for the scroll effect, which must see a scroll from the same tick; state to show controls.
  const followingRef = useRef(true)
  const [following, setFollowing] = useState(true)
  // Where the list last scrolled itself; a scroll event at that spot is ours, not the reader's.
  const autoScrollTopRef = useRef<number | null>(null)

  const follow = useCallback((next: boolean): void => {
    followingRef.current = next
    setFollowing(next)
  }, [])

  const scrollToLatest = useCallback((element: T): void => {
    element.scrollTop = element.scrollHeight
    autoScrollTopRef.current = element.scrollTop
  }, [])

  useLayoutEffect(() => {
    const element = ref.current
    if (!element || !enabled) return
    if (element !== followedRef.current) {
      followedRef.current = element
      follow(true)
      // The hook keeps the end in view itself; the browser's own scroll anchoring would move the list as well,
      // and its scroll events can't be told apart from the reader's.
      element.style.setProperty('overflow-anchor', 'none')
    }
    if (followingRef.current) scrollToLatest(element)
  }, [content, enabled, follow, scrollToLatest])

  // Images and rendered Markdown can reach their final height after the first layout, and the list itself can
  // show less when the content below it grows; keep the end in view through both.
  useEffect(() => {
    const element = ref.current
    if (!element || !enabled || typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(() => {
      if (followingRef.current) scrollToLatest(element)
    })
    observer.observe(element)
    for (const child of Array.from(element.children)) observer.observe(child)
    return () => observer.disconnect()
  }, [content, enabled, scrollToLatest])

  const onScroll = useCallback((event: UIEvent<T>): void => {
    const element = event.currentTarget
    // Content can grow between our own scroll and its event; that event must not stop following.
    if (autoScrollTopRef.current !== null && Math.abs(element.scrollTop - autoScrollTopRef.current) < 1) return
    autoScrollTopRef.current = null
    follow(element.scrollHeight - element.clientHeight - element.scrollTop <= FOLLOW_LATEST_THRESHOLD_PX)
  }, [follow])

  const jumpToLatest = useCallback((): void => {
    const element = ref.current
    if (element) scrollToLatest(element)
    follow(true)
  }, [follow, scrollToLatest])

  const stopFollowing = useCallback((): void => {
    autoScrollTopRef.current = null
    follow(false)
  }, [follow])

  return { ref, onScroll, following, jumpToLatest, stopFollowing }
}
