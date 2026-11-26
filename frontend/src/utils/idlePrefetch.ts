/** A module loader such as `() => import('./Screen')`. */
export type ModuleLoader = () => Promise<unknown>

interface NetworkInformationLike {
  saveData?: boolean
  effectiveType?: string
}

interface IdleDeadlineLike {
  timeRemaining: () => number
  didTimeout: boolean
}

interface IdleScheduler {
  requestIdleCallback?: (callback: (deadline: IdleDeadlineLike) => void, options?: { timeout: number }) => number
  cancelIdleCallback?: (handle: number) => void
  setTimeout: (callback: () => void, ms: number) => unknown
  clearTimeout: (handle: never) => void
}

export interface IdlePrefetchOptions {
  /** Longest wait for an idle period before a load starts anyway. */
  idleTimeoutMs?: number
  /** Delay between loads when the browser has no `requestIdleCallback`. */
  fallbackDelayMs?: number
  /** Connection to check for data saver and slow links. Defaults to `navigator.connection`. */
  connection?: NetworkInformationLike | null
  /** Timer source. Defaults to `window`. */
  scheduler?: IdleScheduler
}

const SLOW_CONNECTION_TYPES = new Set(['slow-2g', '2g'])

/** Whether background prefetch should be skipped for this connection. */
export function shouldSkipPrefetch(connection: NetworkInformationLike | null | undefined): boolean {
  if (!connection) return false
  if (connection.saveData === true) return true
  return connection.effectiveType !== undefined && SLOW_CONNECTION_TYPES.has(connection.effectiveType)
}

function defaultConnection(): NetworkInformationLike | null {
  if (typeof navigator === 'undefined') return null
  return (navigator as Navigator & { connection?: NetworkInformationLike }).connection ?? null
}

/**
 * Load modules one at a time during idle periods, after the current screen is usable.
 *
 * Only code is fetched: the loaders are the same functions React.lazy uses, so nothing is mounted
 * and no screen data is requested. One load runs at a time and the next waits for another idle
 * period, so prefetch does not compete with user interaction. A failed load stops the queue
 * quietly; the screen still loads, and shows its own error, when the user opens it. Data saver
 * and 2G connections skip prefetch entirely.
 *
 * Returns a function that cancels the loads that have not started.
 */
export function scheduleIdlePrefetch(loaders: readonly ModuleLoader[], options: IdlePrefetchOptions = {}): () => void {
  const {
    idleTimeoutMs = 2_000,
    fallbackDelayMs = 200,
    connection = defaultConnection(),
    scheduler = typeof window === 'undefined' ? undefined : (window as unknown as IdleScheduler),
  } = options

  if (!scheduler || loaders.length === 0 || shouldSkipPrefetch(connection)) {
    return () => {}
  }

  let cancelled = false
  let idleHandle: number | null = null
  let timeoutHandle: unknown = null
  let index = 0

  const runNext = () => {
    idleHandle = null
    timeoutHandle = null
    if (cancelled || index >= loaders.length) return
    const loader = loaders[index]
    index += 1
    if (!loader) return
    let pending: Promise<unknown>
    try {
      pending = loader()
    } catch {
      return
    }
    pending.then(
      () => scheduleNext(),
      () => {
        // Stop on the first failure: a stale deploy or an offline server fails the rest too.
      },
    )
  }

  const scheduleNext = () => {
    if (cancelled || index >= loaders.length) return
    if (typeof scheduler.requestIdleCallback === 'function') {
      idleHandle = scheduler.requestIdleCallback(runNext, { timeout: idleTimeoutMs })
    } else {
      timeoutHandle = scheduler.setTimeout(runNext, fallbackDelayMs)
    }
  }

  scheduleNext()

  return () => {
    cancelled = true
    if (idleHandle !== null && typeof scheduler.cancelIdleCallback === 'function') {
      scheduler.cancelIdleCallback(idleHandle)
    }
    if (timeoutHandle !== null) {
      scheduler.clearTimeout(timeoutHandle as never)
    }
  }
}
