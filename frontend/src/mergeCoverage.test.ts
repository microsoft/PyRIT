import { spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const LINE_COUNT = 10

describe('mergeCoverage', () => {
  let folder: string

  beforeEach(() => {
    folder = mkdtempSync(join(tmpdir(), 'merge-coverage-'))
    writeFileSync(join(folder, 'source.ts'), 'run()\n'.repeat(LINE_COUNT))
  })

  afterEach(() => {
    rmSync(folder, { recursive: true, force: true })
  })

  /** Write a shard's coverage of source.ts, where only the given lines ran. */
  function writeShard(name: string, coveredLines: number[]): void {
    const path = join(folder, 'source.ts')
    const lines = Array.from({ length: LINE_COUNT }, (_, index: number) => index + 1)
    const coverage = {
      path,
      statementMap: Object.fromEntries(lines.map((line: number) => [
        line, { start: { line, column: 0 }, end: { line, column: 5 } },
      ])),
      s: Object.fromEntries(lines.map((line: number) => [line, coveredLines.includes(line) ? 1 : 0])),
      fnMap: {}, f: {}, branchMap: {}, b: {},
    }
    mkdirSync(join(folder, 'shards', name), { recursive: true })
    writeFileSync(join(folder, 'shards', name, 'coverage-final.json'), JSON.stringify({ [path]: coverage }))
  }

  function mergeCoverage(shardCount: number): { status: number | null; stderr: string } {
    return spawnSync(
      process.execPath,
      [join(__dirname, '..', 'mergeCoverage.ts'), String(shardCount), 'shards'],
      { cwd: folder, encoding: 'utf8' },
    )
  }

  it('should pass and write the reports when the shards meet the thresholds together', () => {
    writeShard('unit-coverage-1', [1, 2, 3, 4, 5])
    writeShard('unit-coverage-2', [5, 6, 7, 8, 9])

    const result = mergeCoverage(2)

    expect(result.stderr).toBe('')
    expect(result.status).toBe(0)
    expect(existsSync(join(folder, 'coverage', 'lcov-report', 'index.html'))).toBe(true)
  })

  it('should fail when the combined coverage is below a threshold', () => {
    writeShard('unit-coverage-1', [1, 2, 3, 4])
    writeShard('unit-coverage-2', [5, 6, 7, 8])

    const result = mergeCoverage(2)

    expect(result.status).toBe(1)
    expect(result.stderr).toContain('Coverage for lines (80%) does not meet the global threshold (90%).')
  })

  it('should fail when a shard is missing', () => {
    writeShard('unit-coverage-1', Array.from({ length: LINE_COUNT }, (_, index: number) => index + 1))

    const result = mergeCoverage(2)

    expect(result.status).toBe(1)
    expect(result.stderr).toContain('Expected coverage from 2 shards; found 1.')
  })
})
