import { useCallback, useId } from 'react'

import {
  Button,
  Menu,
  MenuButton,
  MenuItem,
  MenuList,
  MenuPopover,
  MenuTrigger,
  MessageBar,
  MessageBarBody,
  Text,
  mergeClasses,
  useRestoreFocusTarget,
} from '@fluentui/react-components'
import { AddRegular, DeleteRegular, EditRegular } from '@fluentui/react-icons'

import CollapsibleCard from '@/components/CollapsibleCard'
import { TechniqueSummary } from '@/components/Scenarios/ScenarioCatalogTable'
import {
  formatScenarioCount,
  memberDescription,
  memberTechniques,
} from '@/components/ScenarioSuites/suiteMembers'
import type { RegisteredScenario, ScenarioPresetResponse, ScenarioSuiteResponse } from '@/types'

import { useRegistryUnusedScenariosStyles } from './RegistryUnusedScenarios.styles'
import { addBlockedReason } from './scenarioSource'

const NO_TARGET_HINT = 'Create a preset with New preset first, then add this scenario to it.'

/** Why the last delete of one listed scenario was refused. */
export interface ScenarioRefusal {
  name: string
  error: string
  /** Changes on every refusal, so a repeated one is announced again. */
  key: number
}

interface RegistryUnusedScenariosProps {
  /** Stored scenarios that no preset references. */
  items: ScenarioPresetResponse[]
  scenarios: ReadonlyMap<string, RegisteredScenario>
  /** Presets a scenario can be added to; presets defined in code are left out. */
  targets: ScenarioSuiteResponse[]
  open: boolean
  busy: boolean
  /** Shown in the row of the scenario whose delete was refused, where focus stays. */
  refusal: ScenarioRefusal | null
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
  refusal,
  onOpenChange,
  onEdit,
  onAddTo,
  onDelete,
}: RegistryUnusedScenariosProps) {
  const styles = useRegistryUnusedScenariosStyles()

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
      <ul className={styles.list} aria-label="Scenarios not in any preset">
        {items.map((item) => (
          <UnusedScenarioRow
            key={item.preset.name}
            item={item}
            scenario={scenarios.get(item.preset.scenario_name)}
            targets={targets}
            busy={busy}
            refusal={refusal?.name === item.preset.name ? refusal : null}
            onEdit={onEdit}
            onAddTo={onAddTo}
            onDelete={onDelete}
          />
        ))}
      </ul>
    </CollapsibleCard>
  )
}

interface UnusedScenarioRowProps {
  item: ScenarioPresetResponse
  scenario: RegisteredScenario | undefined
  targets: ScenarioSuiteResponse[]
  busy: boolean
  refusal: ScenarioRefusal | null
  onEdit: (item: ScenarioPresetResponse) => void
  onAddTo: (item: ScenarioPresetResponse, target: ScenarioSuiteResponse) => void
  onDelete: (item: ScenarioPresetResponse) => void
}

function UnusedScenarioRow({ item, scenario, targets, busy, refusal, onEdit, onAddTo, onDelete }: UnusedScenarioRowProps) {
  const styles = useRegistryUnusedScenariosStyles()
  const hintId = useId()
  // Delete opens a confirmation that returns focus here when it closes.
  const restoreFocusTarget = useRestoreFocusTarget()
  const { name, scenario_name: scenarioName } = item.preset
  const description = memberDescription({ preset: item, scenario })
  const techniques = memberTechniques({ preset: item, scenario })
  const addHint = addBlockedReason(item, 'row') ?? (targets.length === 0 ? NO_TARGET_HINT : null)
  const addLabel = `Add ${name} to a preset`
  // The reason shows under the Delete button that keeps focus; scrolling, not focus, reveals it.
  // Only while the row holds focus: a refresh that brings the row back must not move the page.
  // A fixed multiline layout keeps the bar from growing after this measures it.
  const revealRefusal = useCallback((element: HTMLDivElement | null): void => {
    if (element?.closest('li')?.contains(document.activeElement)) element.scrollIntoView({ block: 'nearest' })
  }, [])

  return (
    <li
      className={mergeClasses(styles.row, item.issues.length > 0 && styles.issueRow)}
      data-testid={`unused-scenario-${name}`}
    >
      <div className={styles.details}>
        <Text weight="semibold">{scenarioName}</Text>
        <Text size={200} className={styles.secondary}>Configuration: {name}</Text>
        {description && <Text size={200}>{description}</Text>}
        {item.issues.map((issue) => (
          <Text key={`${issue.field}:${issue.message}`} size={200} className={styles.issue}>
            {issue.message}
          </Text>
        ))}
      </div>
      <div className={styles.techniques}>
        <TechniqueSummary techniques={techniques} expanded />
      </div>
      <div className={styles.actions}>
        <div className={styles.buttons}>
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
          {addHint === null ? (
            <Menu>
              <MenuTrigger disableButtonEnhancement>
                <MenuButton
                  className={styles.touchTarget}
                  appearance="subtle"
                  icon={<AddRegular />}
                  disabledFocusable={busy}
                  aria-label={addLabel}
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
          ) : (
            <MenuButton
              className={styles.touchTarget}
              appearance="subtle"
              icon={<AddRegular />}
              disabledFocusable
              aria-label={addLabel}
              aria-describedby={hintId}
            >
              Add to preset
            </MenuButton>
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
        {refusal !== null && (
          <MessageBar
            key={refusal.key}
            ref={revealRefusal}
            intent="error"
            layout="multiline"
            className={styles.refusal}
            data-testid={`unused-scenario-refusal-${name}`}
          >
            <MessageBarBody className={styles.refusalBody}>{refusal.error}</MessageBarBody>
          </MessageBar>
        )}
        {addHint !== null && (
          <Text id={hintId} size={200} className={styles.secondary}>{addHint}</Text>
        )}
      </div>
    </li>
  )
}
