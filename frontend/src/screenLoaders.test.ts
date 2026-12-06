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
  })

  it('stays in step with the test preload list', () => {
    const loaders = readFileSync(join(__dirname, 'screenLoaders.ts'), 'utf8')
    const preload = readFileSync(join(__dirname, 'test-utils', 'preloadLazyScreens.ts'), 'utf8')
    expect(importedPaths(loaders, /import\('\.\/(components\/[^']+)'\)/g)).toEqual(
      importedPaths(preload, /import '@\/(components\/[^']+)'/g),
    )
  })
})
