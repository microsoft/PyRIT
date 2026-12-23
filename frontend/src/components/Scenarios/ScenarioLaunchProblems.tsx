import type { Ref } from 'react'

import { Link, Text, mergeClasses } from '@fluentui/react-components'
import { WarningRegular } from '@fluentui/react-icons'

import { fluentRef } from '@/utils/fluentRef'

import { useScenarioDetailStyles } from './ScenarioDetail.styles'
import type { LaunchProblem, LaunchProblemField } from './scenarioLaunchRequest'

const GO_TO_LABELS: Readonly<Record<LaunchProblemField, string>> = {
  target: 'Go to Objective Target',
  scorer: 'Go to Objective scorer',
  techniques: 'Go to techniques',
  datasets: 'Go to datasets',
  adversarialTarget: 'Go to Adversarial Target',
}

interface ScenarioLaunchProblemsProps {
  problems: readonly LaunchProblem[]
  onGoTo: (problem: LaunchProblem) => void
  containerRef?: Ref<HTMLDivElement>
  /** The first problem's Go to link; it stays unset when that problem has no field to go to. */
  firstLinkRef?: Ref<HTMLElement>
  /** Whether readiness is checking an edit, so the list is what its last answer found. */
  checking?: boolean
}

/** Everything that keeps the scan from launching, each with a link to its field when it has one. */
export default function ScenarioLaunchProblems({
  problems, onGoTo, containerRef, firstLinkRef, checking = false,
}: ScenarioLaunchProblemsProps) {
  const styles = useScenarioDetailStyles()
  if (problems.length === 0) return null
  return (
    <>
      {/* Outside the alert, so each edit's check isn't announced as the list again. */}
      {checking && <Text role="status">Checking whether this scan can launch...</Text>}
      <div ref={containerRef} className={styles.launchProblems} role="alert" tabIndex={-1}
        data-testid="launch-problems">
        <Text weight="semibold">This scan can&apos;t launch yet:</Text>
        <ul className={styles.launchProblemList}>
          {problems.map((problem, index) => (
            <li key={`${problem.field ?? ''}:${problem.message}`} className={styles.launchProblem}>
              <WarningRegular className={styles.launchProblemIcon} aria-hidden />
              <Text className={mergeClasses(styles.errorText, styles.launchProblemMessage)}>{problem.message}</Text>
              {problem.field && <Link as="button" type="button" className={styles.touchTarget}
                ref={index === 0 ? fluentRef(firstLinkRef) : undefined} onClick={() => onGoTo(problem)}>
                {GO_TO_LABELS[problem.field]}
              </Link>}
            </li>
          ))}
        </ul>
      </div>
    </>
  )
}
