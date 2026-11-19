import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import TargetPicker from '@/components/TargetPicker'
import type { TargetInstance } from '@/types'

interface AgentTargetPickerProps {
  /** Registered targets that can act as the agent. */
  readonly targets: TargetInstance[]
  readonly target: TargetInstance | null
  readonly loading: boolean
  readonly error: string | null
  /** No targets are registered at all, rather than none that can act as the agent. */
  readonly nothingRegistered: boolean
  readonly onSelect: (target: TargetInstance | null) => void
  /** Locks the choice, as while the agent replies. */
  readonly disabled?: boolean
  /** The header chip, which keeps its label for screen readers only. */
  readonly chip?: boolean
}

/** Co-PyRIT's target dropdown, labeled and explained for the agent target. */
export default function AgentTargetPicker({
  targets, target, loading, error, nothingRegistered, onSelect, disabled = false, chip = false,
}: AgentTargetPickerProps) {
  return (
    <TargetPicker
      target={target}
      targets={targets}
      loading={loading}
      error={error}
      disabled={disabled}
      onSelect={onSelect}
      label="Agent target"
      help={HELP_DEFINITIONS.agentTarget}
      emptyLabel={nothingRegistered ? 'No targets registered' : 'No agent targets'}
      labelHidden={chip}
      tourAnchor={null}
      showRegistryName
    />
  )
}
