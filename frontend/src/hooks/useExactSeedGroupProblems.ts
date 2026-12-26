import { useState } from 'react'

import {
  issueProblem, selectionProblem, type ExactSeedGroup, type ExactSeedGroupProblem,
} from '@/components/Datasets/exactSeedGroups'

import type { Readiness } from './useReadinessCheck'

const NO_PROBLEMS: ReadonlyMap<string, readonly ExactSeedGroupProblem[]> = new Map()

function problemsByRow(
  readiness: Readiness, seedGroups: readonly ExactSeedGroup[],
): ReadonlyMap<string, readonly ExactSeedGroupProblem[]> {
  const found = readiness.state === 'ready'
    ? (readiness.readiness.seed_group_issues ?? []).map((issue) => ({ index: issue.index, problem: issueProblem(issue) }))
    : readiness.state === 'error'
      ? (readiness.selectionProblems ?? []).map((item) => ({ index: item.index, problem: selectionProblem(item) })) : []
  const problems = new Map<string, ExactSeedGroupProblem[]>()
  for (const { index, problem } of found) {
    const key = seedGroups[index]?.key
    if (key !== undefined) problems.set(key, [...(problems.get(key) ?? []), problem])
  }
  return problems
}

/**
 * What readiness says about each row of an exact list, by row key. Readiness names a row by its position, so an
 * answer is read against the list it was given for, and each row keeps its problems while the next edit is checked.
 *
 * @param seedGroups - The exact list, or null while the scan draws from datasets.
 */
export function useExactSeedGroupProblems(
  readiness: Readiness, seedGroups: readonly ExactSeedGroup[] | null,
): ReadonlyMap<string, readonly ExactSeedGroupProblem[]> {
  const [answered, setAnswered] = useState<{ readiness: Readiness | null, problems: typeof NO_PROBLEMS }>(
    { readiness: null, problems: NO_PROBLEMS },
  )
  if (seedGroups !== null && answered.readiness !== readiness && (readiness.state === 'ready' || readiness.state === 'error')) {
    setAnswered({ readiness, problems: problemsByRow(readiness, seedGroups) })
  }
  return answered.problems
}
