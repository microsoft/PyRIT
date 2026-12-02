import type { ReactNode } from 'react'

import { Spinner, Text } from '@fluentui/react-components'

import {
  DatasetSummary,
  ScannerRow,
  type ScannerColumnLabels,
} from '@/components/Scenarios/ScenarioCatalogTable'
import { ScenarioRunEstimateSummary } from '@/components/Scenarios/ScenarioRunEstimate'
import { mapScenarioRunEstimate } from '@/components/Scenarios/scenarioRunEstimateAdapter'

import { useSuiteCardStyles } from './SuiteCard.styles'
import {
  memberDatasetNames,
  memberDescription,
  memberScenarioName,
  memberTechniqueNames,
  MEMBER_COLUMNS,
  type SuiteMember,
} from './suiteMembers'

interface SuiteMemberRowProps {
  member: SuiteMember
  estimatesLoading: boolean
  /** Defaults to `MEMBER_COLUMNS`; pass labels with `actions` to show `actions`. */
  columns?: ScannerColumnLabels
  /** Extra always-visible notes under the configuration name, such as issues. */
  details?: ReactNode
  actions?: ReactNode
}

/** One scenario of a preset, shown the same way in the Scanner and the Registry. */
export default function SuiteMemberRow({
  member,
  estimatesLoading,
  columns = MEMBER_COLUMNS,
  details,
  actions,
}: SuiteMemberRowProps) {
  const styles = useSuiteCardStyles()
  const runSize = member.preset?.run_size ?? null
  const description = memberDescription(member)

  return (
    <ScannerRow
      columns={columns}
      testId={`suite-member-${member.entryId}`}
      name={memberScenarioName(member)}
      path={null}
      summary={(
        <>
          <Text size={200} className={styles.secondaryText}>Configuration: {member.presetName}</Text>
          {details}
        </>
      )}
      description={description === null ? null : (
        <Text size={200} className={styles.purpose}>{description}</Text>
      )}
      descriptionKey={description ?? ''}
      datasets={(
        <DatasetSummary
          datasets={runSize?.datasets ?? []}
          declaredDatasets={memberDatasetNames(member)}
          datasetSize={runSize?.dataset_size ?? null}
        />
      )}
      techniques={memberTechniqueNames(member)}
      runSize={estimatesLoading ? (
        <Spinner size="tiny" label="Calculating..." labelPosition="after" />
      ) : runSize ? (
        <ScenarioRunEstimateSummary state={mapScenarioRunEstimate(runSize, 'request')} compact />
      ) : (
        <Text size={200} className={styles.secondaryText}>—</Text>
      )}
      actions={actions}
      attention={member.status.issues.length > 0}
    />
  )
}
