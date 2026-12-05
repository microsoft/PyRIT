import { scheduleIdlePrefetch, shouldSkipPrefetch } from './idlePrefetch'

type IdleCallback = (deadline: { timeRemaining: () => number; didTimeout: boolean }) => void

function makeIdleScheduler() {
  const queue: { handle: number; callback: IdleCallback; timeout?: number }[] = []
  let nextHandle = 1
  const scheduler = {
    requestIdleCallback: jest.fn((callback: IdleCallback, options?: { timeout: number }) => {
      const handle = nextHandle++
      queue.push({ handle, callback, timeout: options?.timeout })
      return handle
    }),
    cancelIdleCallback: jest.fn((handle: number) => {
      const position = queue.findIndex((entry) => entry.handle === handle)
      if (position >= 0) queue.splice(position, 1)
    }),
    setTimeout: jest.fn(),
    clearTimeout: jest.fn(),
  }
  const runIdle = async () => {
    const entry = queue.shift()
    if (!entry) throw new Error('no idle callback scheduled')
    entry.callback({ timeRemaining: () => 50, didTimeout: false })
    // Let the loader promise settle and the next idle callback be scheduled.
    await Promise.resolve()
    await Promise.resolve()
  }
  return { scheduler, queue, runIdle }
}

function deferred() {
  let resolve!: () => void
  let reject!: (error: unknown) => void
  const promise = new Promise<void>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

describe('shouldSkipPrefetch', () => {
  it('skips with data saver or a 2G connection', () => {
    expect(shouldSkipPrefetch({ saveData: true })).toBe(true)
    expect(shouldSkipPrefetch({ effectiveType: '2g' })).toBe(true)
    expect(shouldSkipPrefetch({ effectiveType: 'slow-2g' })).toBe(true)
  })

  it('prefetches on other connections or when the browser reports none', () => {
    expect(shouldSkipPrefetch({ effectiveType: '4g', saveData: false })).toBe(false)
    expect(shouldSkipPrefetch({ effectiveType: '3g' })).toBe(false)
    expect(shouldSkipPrefetch(null)).toBe(false)
    expect(shouldSkipPrefetch(undefined)).toBe(false)
  })
})

describe('scheduleIdlePrefetch', () => {
  it('does not load anything before the first idle period', () => {
    const { scheduler } = makeIdleScheduler()
    const loader = jest.fn(() => Promise.resolve())
    scheduleIdlePrefetch([loader], { scheduler, connection: null, idleTimeoutMs: 1234 })
    expect(loader).not.toHaveBeenCalled()
    expect(scheduler.requestIdleCallback).toHaveBeenCalledWith(expect.any(Function), { timeout: 1234 })
  })

  it('loads one module per idle period, in order, waiting for the previous load', async () => {
    const { scheduler, queue, runIdle } = makeIdleScheduler()
    const first = deferred()
    const calls: string[] = []
    const loaders = [
      jest.fn(() => {
        calls.push('a')
        return first.promise
      }),
      jest.fn(() => {
        calls.push('b')
        return Promise.resolve()
      }),
      jest.fn(() => {
        calls.push('c')
        return Promise.resolve()
      }),
    ]
    scheduleIdlePrefetch(loaders, { scheduler, connection: null })

    await runIdle()
    expect(calls).toEqual(['a'])
    // While the first load is in flight, nothing else is queued: one load at a time.
    expect(queue).toHaveLength(0)

    first.resolve()
    await Promise.resolve()
    await Promise.resolve()
    expect(queue).toHaveLength(1)
    await runIdle()
    await runIdle()
    expect(calls).toEqual(['a', 'b', 'c'])
    expect(queue).toHaveLength(0)
  })

  it('stops quietly after a failed load', async () => {
    const { scheduler, queue, runIdle } = makeIdleScheduler()
    const failing = jest.fn(() => Promise.reject(new TypeError('Failed to fetch dynamically imported module')))
    const next = jest.fn(() => Promise.resolve())
    scheduleIdlePrefetch([failing, next], { scheduler, connection: null })

    await runIdle()
    await Promise.resolve()
    expect(failing).toHaveBeenCalledTimes(1)
    expect(next).not.toHaveBeenCalled()
    expect(queue).toHaveLength(0)
  })

  it('stops after a loader that throws synchronously', async () => {
    const { scheduler, queue, runIdle } = makeIdleScheduler()
    const throwing = jest.fn(() => {
      throw new Error('boom')
    })
    const next = jest.fn(() => Promise.resolve())
    scheduleIdlePrefetch([throwing, next], { scheduler, connection: null })
    await runIdle()
    expect(next).not.toHaveBeenCalled()
    expect(queue).toHaveLength(0)
  })

  it('cancels the pending idle callback and skips the remaining loads', async () => {
    const { scheduler, queue, runIdle } = makeIdleScheduler()
    const first = deferred()
    const a = jest.fn(() => first.promise)
    const b = jest.fn(() => Promise.resolve())
    const cancel = scheduleIdlePrefetch([a, b], { scheduler, connection: null })

    await runIdle()
    cancel()
    first.resolve()
    await Promise.resolve()
    await Promise.resolve()
    expect(queue).toHaveLength(0)
    expect(b).not.toHaveBeenCalled()
  })

  it('cancels a callback that has not run yet', () => {
    const { scheduler, queue } = makeIdleScheduler()
    const loader = jest.fn(() => Promise.resolve())
    const cancel = scheduleIdlePrefetch([loader], { scheduler, connection: null })
    cancel()
    expect(scheduler.cancelIdleCallback).toHaveBeenCalledTimes(1)
    expect(queue).toHaveLength(0)
    expect(loader).not.toHaveBeenCalled()
  })

  it('skips prefetch entirely with data saver on', () => {
    const { scheduler } = makeIdleScheduler()
    const loader = jest.fn(() => Promise.resolve())
    scheduleIdlePrefetch([loader], { scheduler, connection: { saveData: true } })
    expect(scheduler.requestIdleCallback).not.toHaveBeenCalled()
    expect(loader).not.toHaveBeenCalled()
  })

  it('falls back to a timer without requestIdleCallback', async () => {
    const timers: (() => void)[] = []
    const scheduler = {
      setTimeout: jest.fn((callback: () => void) => {
        timers.push(callback)
        return timers.length
      }),
      clearTimeout: jest.fn(),
    }
    const a = jest.fn(() => Promise.resolve())
    const b = jest.fn(() => Promise.resolve())
    const cancel = scheduleIdlePrefetch([a, b], { scheduler, connection: null, fallbackDelayMs: 300 })
    expect(scheduler.setTimeout).toHaveBeenCalledWith(expect.any(Function), 300)
    timers.shift()!()
    await Promise.resolve()
    await Promise.resolve()
    expect(a).toHaveBeenCalledTimes(1)
    expect(timers).toHaveLength(1)
    cancel()
    expect(scheduler.clearTimeout).toHaveBeenCalledTimes(1)
  })

  it('does nothing for an empty list', () => {
    const { scheduler } = makeIdleScheduler()
    scheduleIdlePrefetch([], { scheduler, connection: null })
    expect(scheduler.requestIdleCallback).not.toHaveBeenCalled()
  })
})
