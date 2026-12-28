import ChatScorerPicker from '@/components/Chat/ChatScorerPicker'
import type { RegisteredScenario, ScorerInstance } from '@/types'
import { scorerNameReference } from '@/utils/scorerPresentation'

interface PresetObjectiveScorerPickerProps {
  scenario: RegisteredScenario
  /** The registered scorer name the scenario preset stores, or null for the scenario default. */
  value: string | null
  scorers: ScorerInstance[]
  scorersLoading?: boolean | undefined
  scorersError?: string | null | undefined
  disabled: boolean
  onChange: (name: string | null) => void
}

/**
 * Picks the objective scorer a scenario preset stores by name in `launch_defaults`, shared by
 * the scenario editor and the dialogs that configure a new scenario. Renders nothing for a
 * scenario that does not take an objective scorer.
 */
export default function PresetObjectiveScorerPicker({
  scenario,
  value,
  scorers,
  scorersLoading,
  scorersError,
  disabled,
  onChange,
}: PresetObjectiveScorerPickerProps) {
  if (!scenario.supports_objective_scorer) return null
  return (
    <ChatScorerPicker
      label="Objective scorer"
      usage="scenario"
      value={scorerNameReference(value, scorers)}
      scorers={scorers}
      loading={scorersLoading}
      error={scorersError}
      disabled={disabled}
      onChange={(reference) => onChange(reference?.registry_name ?? null)}
    />
  )
}
