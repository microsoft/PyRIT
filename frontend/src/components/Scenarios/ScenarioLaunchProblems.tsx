import type { Ref } from 'react'

import { Link, Text } from '@fluentui/react-components'
import { WarningRegular } from '@fluentui/react-icons'

import { fluentRef } from '@/utils/fluentRef'

import { useScenarioDetailStyles } from './ScenarioDetail.styles'
import type { LaunchProblem, LaunchProblemField } from './scenarioLaunchRequest'

const GO_TO_LABELS: Readonly<Record<LaunchProblemField, string>> = {
  target: 'Go to Objective Target',
  techniques: 'Go to techniques',
  datasets: 'Go to datasets',
}

interface ScenarioLaunchProblemsProps {
  problems: readonly LaunchProblem[]
  onGoTo: (problem: LaunchProblem) => void
  /** The first problem's Go to link, or the list itself when that problem has no field to go to. */
  firstEntryRef?: Ref<HTMLElement>
}

/** Everything that keeps the scan from launching, each with a link to its field when it has one. */
export default function ScenarioLaunchProblems({ problems, onGoTo, firstEntryRef }: ScenarioLaunchProblemsProps) {
  const styles = useScenarioDetailStyles()
  if (problems.length === 0) return null
  // The list takes the ref only when its first problem has no link; a ref to any element can hold the div.
  const listRef = problems[0]?.field == null ? firstEntryRef as Ref<HTMLDivElement> | undefined : undefined
  return (
    <div ref={listRef} className={styles.launchProblems} role="alert" tabIndex={-1} data-testid="launch-problems">
      <Text weight="semibold">This scan can&apos;t launch yet:</Text>
      <ul className={styles.launchProblemList}>
        {problems.map((problem, index) => (
          <li key={`${problem.field ?? ''}:${problem.message}`} className={styles.launchProblem}>
            <WarningRegular className={styles.launchProblemIcon} aria-hidden />
            <Text className={styles.errorText}>{problem.message}</Text>
            {problem.field && <Link as="button" type="button" className={styles.touchTarget}
              ref={index === 0 ? fluentRef(firstEntryRef) : undefined} onClick={() => onGoTo(problem)}>
              {GO_TO_LABELS[problem.field]}
            </Link>}
          </li>
        ))}
      </ul>
    </div>
  )
}
