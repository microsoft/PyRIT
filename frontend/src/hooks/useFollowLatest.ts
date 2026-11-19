import { useCallback, useLayoutEffect, useRef, useState } from 'react'
import type { RefObject, UIEvent } from 'react'

const FOLLOW_LATEST_THRESHOLD_PX = 48

export interface FollowLatest<T extends HTMLElement> {
  /** Attach to the scrolling element. */
  readonly ref: RefObject<T | null>
  readonly onScroll: (event: UIEvent<T>) => void
  /** Whether the reader is near the end, so new content keeps it in view. */
  readonly following: boolean
  /** Scrolls to the end and follows new content again. */
  readonly jumpToLatest: () => void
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

  const follow = useCallback((next: boolean): void => {
    followingRef.current = next
    setFollowing(next)
  }, [])

  useLayoutEffect(() => {
    const element = ref.current
    if (!element || !enabled) return
    if (element !== followedRef.current) {
      followedRef.current = element
      follow(true)
    }
    if (followingRef.current) element.scrollTop = element.scrollHeight
  }, [content, enabled, follow])

  const onScroll = useCallback((event: UIEvent<T>): void => {
    const element = event.currentTarget
    follow(element.scrollHeight - element.clientHeight - element.scrollTop <= FOLLOW_LATEST_THRESHOLD_PX)
  }, [follow])

  const jumpToLatest = useCallback((): void => {
    const element = ref.current
    if (element) element.scrollTop = element.scrollHeight
    follow(true)
  }, [follow])

  return { ref, onScroll, following, jumpToLatest }
}
