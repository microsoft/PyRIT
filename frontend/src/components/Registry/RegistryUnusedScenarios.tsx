import {
  Button,
  Menu,
  MenuButton,
  MenuItem,
  MenuList,
  MenuPopover,
  MenuTrigger,
  Table,
  TableBody,
  TableCell,
  TableHeader,
  TableHeaderCell,
  TableRow,
  Text,
  mergeClasses,
  useRestoreFocusTarget,
} from '@fluentui/react-components'
import { AddRegular, DeleteRegular, EditRegular } from '@fluentui/react-icons'

import CollapsibleCard from '@/components/CollapsibleCard'
import {
  formatScenarioCount,
  memberDescription,
  memberTechniqueNames,
} from '@/components/ScenarioSuites/suiteMembers'
import type { RegisteredScenario, ScenarioPresetResponse, ScenarioSuiteResponse } from '@/types'

import { useRegistrySuiteMemberTableStyles } from './RegistrySuiteMemberTable.styles'
import { useRegistryUnusedScenariosStyles } from './RegistryUnusedScenarios.styles'

interface RegistryUnusedScenariosProps {
  /** Stored scenarios that no preset references. */
  items: ScenarioPresetResponse[]
  scenarios: ReadonlyMap<string, RegisteredScenario>
  /** Presets a scenario can be added to; presets defined in code are left out. */
  targets: ScenarioSuiteResponse[]
  open: boolean
  busy: boolean
  onOpenChange: (open: boolean) => void
  onEdit: (item: ScenarioPresetResponse) => void
  onAddTo: (item: ScenarioPresetResponse, target: ScenarioSuiteResponse) => void
  onDelete: (item: ScenarioPresetResponse) => void
}

/**
 * Stored scenarios that no preset uses, such as scenario presets saved before presets
 * could hold several scenarios. The Scanner launches only presets, so these are listed
 * here to be added to a preset, edited, or deleted.
 */
export default function RegistryUnusedScenarios({
  items,
  scenarios,
  targets,
  open,
  busy,
  onOpenChange,
  onEdit,
  onAddTo,
  onDelete,
}: RegistryUnusedScenariosProps) {
  const styles = useRegistrySuiteMemberTableStyles()
  const ownStyles = useRegistryUnusedScenariosStyles()
  // Delete opens a confirmation that returns focus here when it closes.
  const restoreFocusTarget = useRestoreFocusTarget()

  return (
    <CollapsibleCard
      title="Not in any preset"
      meta={formatScenarioCount(items.length)}
      description={
        'Saved scenarios that no preset uses, such as ones saved by an earlier PyRIT version. '
        + 'Add one to a preset to launch it from the Scanner.'
      }
      open={open}
      onOpenChange={onOpenChange}
      headingLevel="h2"
      testId="registry-unused-scenarios"
    >
      <div className={styles.container}>
        <Table className={styles.table} size="small" aria-label="Scenarios not in any preset">
          <TableHeader className={styles.header}>
            <TableRow>
              <TableHeaderCell className={styles.scenarioColumn}>Scenario</TableHeaderCell>
              <TableHeaderCell>Techniques</TableHeaderCell>
              <TableHeaderCell className={ownStyles.actionsColumn}>Actions</TableHeaderCell>
            </TableRow>
          </TableHeader>
          <TableBody className={styles.body}>
            {items.map((item) => {
              const { name, scenario_name: scenarioName } = item.preset
              const saved = { preset: item, scenario: scenarios.get(scenarioName) }
              const description = memberDescription(saved)
              const techniques = memberTechniqueNames(saved)
              return (
                <TableRow
                  key={name}
                  className={mergeClasses(styles.row, item.issues.length > 0 && styles.brokenRow)}
                  data-testid={`unused-scenario-${name}`}
                >
                  <TableCell className={styles.cell}>
                    <div className={styles.stack}>
                      <Text weight="semibold">{scenarioName}</Text>
                      <Text size={200} className={styles.secondary}>Saved as {name}</Text>
                      {description && <Text size={200}>{description}</Text>}
                      {item.issues.map((issue) => (
                        <Text key={`${issue.field}:${issue.message}`} size={200} className={styles.issue}>
                          {issue.message}
                        </Text>
                      ))}
                    </div>
                  </TableCell>
                  <TableCell className={styles.cell}>
                    <div className={styles.stack}>
                      <Text>{techniques.length} technique{techniques.length === 1 ? '' : 's'}</Text>
                      {techniques.length > 0 && (
                        <Text size={200} className={styles.secondary}>{techniques.join(' · ')}</Text>
                      )}
                    </div>
                  </TableCell>
                  <TableCell className={styles.cell}>
                    <div className={styles.actions}>
                      <Button
                        className={styles.touchTarget}
                        appearance="subtle"
                        icon={<EditRegular />}
                        disabledFocusable={busy}
                        aria-label={`Edit ${name}`}
                        onClick={() => onEdit(item)}
                      >
                        Edit
                      </Button>
                      {targets.length > 0 && (
                        <Menu>
                          <MenuTrigger disableButtonEnhancement>
                            <MenuButton
                              className={styles.touchTarget}
                              appearance="subtle"
                              icon={<AddRegular />}
                              disabledFocusable={busy}
                              aria-label={`Add ${name} to a preset`}
                            >
                              Add to preset
                            </MenuButton>
                          </MenuTrigger>
                          <MenuPopover>
                            <MenuList>
                              {targets.map((target) => (
                                <MenuItem key={target.suite.name} onClick={() => onAddTo(item, target)}>
                                  {target.suite.name}
                                </MenuItem>
                              ))}
                            </MenuList>
                          </MenuPopover>
                        </Menu>
                      )}
                      <Button
                        className={styles.touchTarget}
                        appearance="subtle"
                        icon={<DeleteRegular />}
                        {...restoreFocusTarget}
                        disabledFocusable={busy}
                        aria-label={`Delete ${name}`}
                        onClick={() => onDelete(item)}
                      >
                        Delete
                      </Button>
                    </div>
                  </TableCell>
                </TableRow>
              )
            })}
          </TableBody>
        </Table>
      </div>
    </CollapsibleCard>
  )
}
