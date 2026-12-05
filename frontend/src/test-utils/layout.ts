import { act } from '@testing-library/react'
import { jest } from '@jest/globals'

interface MockedQuery {
  readonly media: string
  readonly matches: () => boolean
  readonly listeners: Set<(event: MediaQueryListEvent) => void>
}

/**
 * Match `(max-width: Npx)` media queries against an app width, as the browser would.
 * The returned function changes the width and notifies each query whose match changed.
 */
export function mockAppWidth(width: number): (nextWidth: number) => void {
  let appWidth = width
  const queries: MockedQuery[] = []
  jest.spyOn(window, 'matchMedia').mockImplementation((media: string) => {
    const maxWidth = Number(/\(max-width:\s*(\d+)px\)/.exec(media)?.[1] ?? Number.NaN)
    const query: MockedQuery = { media, matches: () => appWidth <= maxWidth, listeners: new Set() }
    queries.push(query)
    return {
      get matches() { return query.matches() },
      media,
      onchange: null,
      addListener: jest.fn(),
      removeListener: jest.fn(),
      addEventListener: (_type: string, listener: (event: MediaQueryListEvent) => void) => {
        query.listeners.add(listener)
      },
      removeEventListener: (_type: string, listener: (event: MediaQueryListEvent) => void) => {
        query.listeners.delete(listener)
      },
      dispatchEvent: jest.fn(),
    } as unknown as MediaQueryList
  })
  return (nextWidth: number) => {
    const before = queries.map((query: MockedQuery) => query.matches())
    appWidth = nextWidth
    act(() => {
      queries.forEach((query: MockedQuery, index: number) => {
        if (query.matches() === before[index]) return
        const event = { matches: query.matches(), media: query.media } as MediaQueryListEvent
        query.listeners.forEach((listener: (changed: MediaQueryListEvent) => void) => { listener(event) })
      })
    })
  }
}

/**
 * Report one width for every observed element, such as the area beside a drawer.
 * The returned function changes that width and notifies the connected observers.
 */
export function mockElementWidth(width: number): (nextWidth: number) => void {
  let currentWidth = width
  const connected = new Set<() => void>()
  // Fluent's positioning replaces the global observer in tests, so spy on the current one.
  jest.spyOn(globalThis, 'ResizeObserver').mockImplementation((
    callback: (entries: ResizeObserverEntry[], observer: ResizeObserver) => void,
  ) => {
    const observed: Element[] = []
    const report = (element: Element): void => {
      callback([{ target: element, contentRect: { width: currentWidth } } as unknown as ResizeObserverEntry], observer)
    }
    const notify = (): void => { observed.forEach(report) }
    const observer: ResizeObserver = {
      observe: (element: Element) => {
        observed.push(element)
        report(element)
      },
      unobserve: () => {},
      disconnect: () => { connected.delete(notify) },
    }
    connected.add(notify)
    return observer
  })
  return (nextWidth: number) => {
    currentWidth = nextWidth
    act(() => { connected.forEach((notify: () => void) => { notify() }) })
  }
}
