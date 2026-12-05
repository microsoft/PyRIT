import { Button, Text, Tooltip, useRestoreFocusTarget } from '@fluentui/react-components'
import { EditRegular, SubtractCircleRegular } from '@fluentui/react-icons'

import ScenarioCatalogTable, { type ScannerColumnLabels } from '@/components/Scenarios/ScenarioCatalogTable'
import SuiteMemberRow from '@/components/ScenarioSuites/SuiteMemberRow'
import { MEMBER_COLUMNS, type SuiteMember } from '@/components/ScenarioSuites/suiteMembers'

import { useRegistrySuiteMemberTableStyles } from './RegistrySuiteMemberTable.styles'

const EDITABLE_COLUMNS: ScannerColumnLabels = { ...MEMBER_COLUMNS, actions: 'Actions' }

interface RegistrySuiteMemberTableProps {
  suiteName: string
  members: SuiteMember[]
  /** Names of the other presets that use each stored scenario, by its stored name. */
  sharedWith: (presetName: string) => string[]
  estimatesLoading: boolean
  /** False for a preset defined in code, which lists its scenarios without actions. */
  editable: boolean
  busy: boolean
  onEdit: (member: SuiteMember) => void
  onRemove: (member: SuiteMember) => void
}

function canEdit(member: SuiteMember): boolean {
  return member.preset?.origin === 'stored'
}

/**
 * What the user can do about a scenario's issues, or null when the server's message is
 * all there is to say. A missing scenario may only be unreadable for now (storage down),
 * so it gets no advice to remove it; an unregistered scenario can't be changed in the
 * editor, so removing it is the only fix here.
 */
function fixHint(member: SuiteMember): string | null {
  const { issues } = member.status
  if (member.preset === undefined || issues.length === 0) {
    return null
  }
  if (issues.some((issue) => issue.field === 'scenario_name') || !canEdit(member)) {
    return 'Remove it from this preset.'
  }
  return 'Edit it to fix this, or remove it from this preset.'
}

/** The scenarios in one Registry preset, each with its own Edit and Remove. */
export default function RegistrySuiteMemberTable({
  suiteName,
  members,
  sharedWith,
  estimatesLoading,
  editable,
  busy,
  onEdit,
  onRemove,
}: RegistrySuiteMemberTableProps) {
  const styles = useRegistrySuiteMemberTableStyles()
  // Edit may open the shared-scenario warning, which returns focus here when it closes.
  const restoreFocusTarget = useRestoreFocusTarget()

  // An empty preset needs attention; this is its fix, since it has no scenario issues to show.
  if (members.length === 0) {
    return (
      <Text size={200} className={styles.issue}>
        {editable
          ? 'This preset has no scenarios. Add one to launch it from the Scanner.'
          : "This preset has no scenarios, so the Scanner can't launch it."}
      </Text>
    )
  }

  const columns = editable ? EDITABLE_COLUMNS : MEMBER_COLUMNS
  return (
    <ScenarioCatalogTable label={`Scenarios in ${suiteName}`} columns={columns}>
      {members.map((member) => {
        const others = sharedWith(member.presetName)
        const hint = fixHint(member)
        return (
          <SuiteMemberRow
            key={member.entryId}
            member={member}
            estimatesLoading={estimatesLoading}
            columns={columns}
            details={(
              <>
                {others.length > 0 && (
                  <Text size={200} className={styles.secondary}>
                    Also in {others.length} other preset{others.length === 1 ? '' : 's'}
                  </Text>
                )}
                {member.status.issues.map((issue) => (
                  <Text key={`${issue.field}:${issue.message}`} size={200} className={styles.issue}>
                    {issue.message}
                  </Text>
                ))}
                {hint && <Text size={200} className={styles.issue}>{hint}</Text>}
              </>
            )}
            // Icon buttons, as on the preset's own header, keep both on one line beside the row.
            actions={editable && (
              <>
                {canEdit(member) && (
                  <Tooltip relationship="label" content={`Edit ${member.presetName}`}>
                    <Button
                      className={styles.touchTarget}
                      appearance="subtle"
                      icon={<EditRegular />}
                      {...restoreFocusTarget}
                      disabledFocusable={busy}
                      onClick={() => onEdit(member)}
                    />
                  </Tooltip>
                )}
                <Tooltip relationship="label" content={`Remove ${member.presetName} from ${suiteName}`}>
                  <Button
                    className={styles.touchTarget}
                    appearance="subtle"
                    icon={<SubtractCircleRegular />}
                    disabledFocusable={busy}
                    onClick={() => onRemove(member)}
                  />
                </Tooltip>
              </>
            )}
          />
        )
      })}
    </ScenarioCatalogTable>
  )
}
