import { Button, Text, Tooltip } from '@fluentui/react-components'
import { PlayRegular } from '@fluentui/react-icons'

import CollapsibleCard from '@/components/CollapsibleCard'
import ScenarioCatalogTable from '@/components/Scenarios/ScenarioCatalogTable'
import type { ScenarioSuiteResponse } from '@/types'

import { useSuiteCardStyles } from './SuiteCard.styles'
import SuiteMemberRow from './SuiteMemberRow'
import { formatScenarioCount, MEMBER_COLUMNS, type SuiteMember } from './suiteMembers'

interface SuiteCardProps {
  item: ScenarioSuiteResponse
  members: SuiteMember[]
  estimatesLoading: boolean
  /** Why Launch is unavailable, shown in its tooltip; null when the preset can launch. */
  launchBlockedReason: string | null
  onLaunch: (item: ScenarioSuiteResponse) => void
}

/** A launchable preset in the Scanner: what it runs and one button to launch it all. */
export default function SuiteCard({ item, members, estimatesLoading, launchBlockedReason, onLaunch }: SuiteCardProps) {
  const styles = useSuiteCardStyles()
  const { suite } = item
  const meta = formatScenarioCount(members.length)
  const launchButton = (
    <Button
      className={styles.launch}
      appearance="primary"
      icon={<PlayRegular />}
      disabledFocusable={launchBlockedReason !== null}
      aria-label={`Launch ${suite.name}`}
      onClick={() => onLaunch(item)}
      data-testid={`launch-suite-${suite.name}`}
    >
      Launch
    </Button>
  )

  return (
    <CollapsibleCard
      title={suite.name}
      meta={meta}
      description={suite.description ?? null}
      testId={`suite-card-${suite.name}`}
      actions={launchBlockedReason === null ? launchButton : (
        <Tooltip relationship="description" content={launchBlockedReason}>
          {launchButton}
        </Tooltip>
      )}
    >
      {members.length === 0 ? (
        <Text size={200}>This preset has no scenarios yet.</Text>
      ) : (
        <ScenarioCatalogTable label={`Scenarios in ${suite.name}`} columns={MEMBER_COLUMNS}>
          {members.map((member) => (
            <SuiteMemberRow key={member.entryId} member={member} estimatesLoading={estimatesLoading} />
          ))}
        </ScenarioCatalogTable>
      )}
    </CollapsibleCard>
  )
}
