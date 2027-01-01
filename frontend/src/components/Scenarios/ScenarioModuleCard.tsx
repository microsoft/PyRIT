import { Spinner, Text } from '@fluentui/react-components'

import CollapsibleCard from '@/components/CollapsibleCard'
import MarkdownContent from '@/components/Markdown/MarkdownContent'
import type { RegisteredScenario, ScenarioRequirementsSummary } from '@/types'

import ScenarioCatalogTable, {
  CellSummary,
  DatasetSummary,
  ScannerRow,
  type ScannerColumnLabels,
} from './ScenarioCatalogTable'
import { useScenarioModuleCardStyles } from './ScenarioModuleCard.styles'
import { requiresDatasetSelection } from './scenarioLaunchRequest'
import { normalizeScenarioMarkdown } from './scenarioMarkdown'
import { type ScenarioModuleGroup, shortScenarioName } from './scenarioModules'
import type { ScenarioLaunchNavigationState } from './scenarioRunNavigation'

/** The Launch table shows what each scenario needs and what it runs by default. */
const SCENARIO_DEFAULT_COLUMNS: ScannerColumnLabels = {
  scenario: 'Scenario / purpose',
  requirements: 'Requirements',
  datasets: 'Default datasets',
  techniques: 'Default techniques',
}

/**
 * Each part of a run that a scenario can require something of, with its heading. The baseline is left
 * out: groups that fail its requirements only stay out of the baseline, so they never block a run.
 */
const REQUIREMENT_PARTS: ReadonlyArray<[keyof ScenarioRequirementsSummary, string]> = [
  ['objective_target', 'Objective target'],
  ['seed_group', 'Datasets'],
  ['objective_scorer', 'Objective scorer'],
  // Some scenarios need these for every run, others only for certain techniques; the catalog doesn't say which.
  ['adversarial_chat', 'Adversarial chat (may depend on techniques)'],
  ['required_techniques', 'Techniques'],
]

function scenarioCount(count: number): string {
  return `${count} scenario${count === 1 ? '' : 's'}`
}

interface RequirementsSummaryProps {
  requirements: ScenarioRequirementsSummary | undefined
}

/** What the scenario itself requires, in the library's words. Its techniques can still have their own needs. */
function RequirementsSummary({ requirements }: RequirementsSummaryProps) {
  const styles = useScenarioModuleCardStyles()
  const parts = REQUIREMENT_PARTS
    .map(([part, heading]) => ({ heading, required: requirements?.[part] ?? [] }))
    .filter(({ required }) => required.length > 0)

  if (parts.length === 0) {
    return <Text weight="semibold">None of its own</Text>
  }
  return (
    <div className={styles.requirements}>
      {parts.map(({ heading, required }) => (
        <CellSummary
          key={heading}
          heading={heading}
          detail={required.map((requirement) => requirement.description).join('; ')}
        />
      ))}
    </div>
  )
}

interface ScenarioLaunchRowProps {
  scenario: RegisteredScenario
  estimatesLoading: boolean
  linkState: ScenarioLaunchNavigationState
}

function ScenarioLaunchRow({ scenario, estimatesLoading, linkState }: ScenarioLaunchRowProps) {
  const styles = useScenarioModuleCardStyles()
  const descriptionMarkdown = normalizeScenarioMarkdown(
    scenario.description_markdown || scenario.description,
  )
  // Only the estimate lists datasets a scenario builds itself, so without it the scenario may still have some.
  // A scenario that needs datasets selected has declared that it has none by default.
  const datasetsUnknown = scenario.default_datasets.length === 0
    && scenario.default_run_size.status === 'unavailable'
    && !requiresDatasetSelection(scenario)

  return (
    <ScannerRow
      columns={SCENARIO_DEFAULT_COLUMNS}
      testId={`scenario-card-${scenario.scenario_name}`}
      name={shortScenarioName(scenario)}
      nameTitle={scenario.scenario_name}
      path={`/scanner/launch/${encodeURIComponent(scenario.scenario_name)}`}
      linkState={linkState}
      description={(
        <MarkdownContent
          content={descriptionMarkdown}
          className={styles.purposePreview}
          testId={`scenario-description-${scenario.scenario_name}`}
        />
      )}
      descriptionKey={descriptionMarkdown}
      requirements={<RequirementsSummary requirements={scenario.requirements} />}
      datasets={datasetsUnknown ? (
        estimatesLoading
          ? <Spinner className={styles.calculating} size="tiny" label="Calculating..." labelPosition="after" />
          : <Text weight="semibold">Default datasets unavailable</Text>
      ) : (
        <DatasetSummary
          datasets={scenario.default_run_size.datasets}
          declaredDatasets={scenario.default_datasets}
          datasetSize={estimatesLoading ? null : scenario.default_run_size.dataset_size}
        />
      )}
      techniques={[...new Set(scenario.default_techniques)].map((name) => ({ name, converters: [] }))}
    />
  )
}

interface ScenarioModuleCardProps {
  group: ScenarioModuleGroup
  /** The scenarios to list: the whole module, or the ones matching a search. */
  scenarios: RegisteredScenario[]
  open: boolean
  onOpenChange: (open: boolean) => void
  estimatesLoading: boolean
  /** Carried by each scenario link so the configure page can return to this view. */
  linkState: ScenarioLaunchNavigationState
}

/** One module on the Launch tab: its scenarios in a collapsible card, each row opening the scenario. */
export default function ScenarioModuleCard({
  group,
  scenarios,
  open,
  onOpenChange,
  estimatesLoading,
  linkState,
}: ScenarioModuleCardProps) {
  const total = group.scenarios.length
  const meta = scenarios.length === total ? scenarioCount(total) : `${scenarios.length} of ${scenarioCount(total)}`

  return (
    <CollapsibleCard
      title={group.title}
      meta={meta}
      description={group.description}
      open={open}
      onOpenChange={onOpenChange}
      testId={`scenario-module-${group.key}`}
    >
      <ScenarioCatalogTable label={`Scenarios in ${group.title}`} columns={SCENARIO_DEFAULT_COLUMNS}>
        {scenarios.map((scenario) => (
          <ScenarioLaunchRow
            key={scenario.scenario_name}
            scenario={scenario}
            estimatesLoading={estimatesLoading}
            linkState={linkState}
          />
        ))}
      </ScenarioCatalogTable>
    </CollapsibleCard>
  )
}
