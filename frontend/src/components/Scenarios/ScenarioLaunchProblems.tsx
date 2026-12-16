import type { Ref } from 'react'

import { Link, Text } from '@fluentui/react-components'
import { WarningRegular } from '@fluentui/react-icons'

import { useScenarioDetailStyles } from './ScenarioDetail.styles'
import type { LaunchProblem, LaunchProblemField } from './scenarioLaunchRequest'

const GO_TO_LABELS: Readonly<Record<LaunchProblemField, string>> = {
  target: 'Go to Objective Target',
  techniques: 'Go to techniques',
  datasets: 'Go to datasets',
}

interface ScenarioLaunchProblemsProps {
  problems: readonly LaunchProblem[]
  onGoTo: (field: LaunchProblemField) => void
  /** Takes focus when the first problem has no field to go to. */
  containerRef?: Ref<HTMLDivElement>
}

/** Everything that keeps the scan from launching, each with a link to its field when it has one. */
export default function ScenarioLaunchProblems({ problems, onGoTo, containerRef }: ScenarioLaunchProblemsProps) {
  const styles = useScenarioDetailStyles()
  if (problems.length === 0) return null
  return (
    <div ref={containerRef} className={styles.launchProblems} role="alert" tabIndex={-1}
      data-testid="launch-problems">
      <Text weight="semibold">This scan can&apos;t launch yet:</Text>
      <ul className={styles.launchProblemList}>
        {problems.map(({ field, message }) => (
          <li key={`${field ?? ''}:${message}`} className={styles.launchProblem}>
            <WarningRegular className={styles.launchProblemIcon} aria-hidden />
            <Text className={styles.errorText}>{message}</Text>
            {field && <Link as="button" type="button" className={styles.touchTarget} onClick={() => onGoTo(field)}>
              {GO_TO_LABELS[field]}
            </Link>}
          </li>
        ))}
      </ul>
    </div>
  )
}
