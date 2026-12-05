import { readFileSync } from 'fs'
import { join } from 'path'

import { PREFETCH_ORDER, screenLoaders } from './screenLoaders'

const importedPaths = (source: string, pattern: RegExp) =>
  [...source.matchAll(pattern)].map((match) => match[1]).sort()

describe('screenLoaders', () => {
  it('prefetches only known screens, each once', () => {
    for (const name of PREFETCH_ORDER) {
      expect(typeof screenLoaders[name]).toBe('function')
    }
    expect(new Set(PREFETCH_ORDER).size).toBe(PREFETCH_ORDER.length)
    expect(PREFETCH_ORDER[0]).toBe('chatWindow')
  })

  it('has App render every lazy screen through these loaders', () => {
    const app = readFileSync(join(__dirname, 'App.tsx'), 'utf8')
    // A screen that builds its own import() would not reuse prefetched code.
    expect(app).not.toMatch(/lazy\(\s*\(\)\s*=>\s*import\(/)
    const lazyNames = [...app.matchAll(/lazy\(screenLoaders\.(\w+)\)/g)].map((match) => match[1]).sort()
    expect(lazyNames).toEqual(Object.keys(screenLoaders).sort())
  })

  it('stays in step with the test preload list', () => {
    const loaders = readFileSync(join(__dirname, 'screenLoaders.ts'), 'utf8')
    const preload = readFileSync(join(__dirname, 'test-utils', 'preloadLazyScreens.ts'), 'utf8')
    expect(importedPaths(loaders, /import\('\.\/(components\/[^']+)'\)/g)).toEqual(
      importedPaths(preload, /import '@\/(components\/[^']+)'/g),
    )
  })
})
