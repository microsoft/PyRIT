import { useState } from 'react'

import { Table, TableBody, Text } from '@fluentui/react-components'

import RegistryIdentityRow from '@/components/Registry/RegistryIdentityRow'
import type { ScenarioProgressHeader } from '@/types'

import { useScenarioRunPageStyles } from './ScenarioRunPage.styles'

interface ScenarioRunConfigurationSectionProps {
  readonly run: ScenarioProgressHeader
}

/** The saved scenario identity the scan ran with, and what its draw of seed groups kept and skipped. */
export default function ScenarioRunConfigurationSection({ run }: ScenarioRunConfigurationSectionProps) {
  const styles = useScenarioRunPageStyles()
  const [identityExpanded, setIdentityExpanded] = useState(false)
  const [seedGroupsExpanded, setSeedGroupsExpanded] = useState(false)
  return (
    <section className={styles.section} aria-labelledby="configuration-heading">
      <Text as="h2" id="configuration-heading" size={500} weight="semibold">Scenario configuration</Text>
      {(run.scenario_identity || run.seed_group_draw) && <Table size="small" aria-label="Scenario configuration"><TableBody>
        {run.scenario_identity && <RegistryIdentityRow name={run.scenario_registry_name ?? run.scenario_name}
          identity={run.scenario_identity} columns={1} expanded={identityExpanded}
          onToggle={() => { setIdentityExpanded((value: boolean) => !value) }} />}
        {run.seed_group_draw && <RegistryIdentityRow name="Seed groups" label="Seed groups"
          identity={run.seed_group_draw} columns={1} expanded={seedGroupsExpanded}
          onToggle={() => { setSeedGroupsExpanded((value: boolean) => !value) }} />}
      </TableBody></Table>}
      {!run.scenario_identity && <Text className={styles.sectionHint}>No saved scenario identity.</Text>}
    </section>
  )
}
