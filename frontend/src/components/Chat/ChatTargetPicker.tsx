import { useId, type ChangeEvent } from 'react'

import { mergeClasses } from '@fluentui/react-components'
import { ChevronDownRegular } from '@fluentui/react-icons'

import ContextualHelpLabel from '@/components/ContextualHelpLabel'
import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import type { TargetInstance } from '@/types'
import { targetModelName } from '@/utils/targetIdentity'

import TargetBadge from './TargetBadge'
import { useChatTargetPickerStyles } from './ChatTargetPicker.styles'

interface ChatTargetPickerProps {
  target: TargetInstance | null
  targets: TargetInstance[]
  loading: boolean
  error: string | null
  disabled: boolean
  onSelect: (target: TargetInstance | null) => void
  disabledReason?: ((target: TargetInstance) => string | undefined) | undefined
  /** The role the chosen target plays, with its help; the objective target by default. */
  label?: string
  help?: string
  /** Shown when there are no targets to choose. */
  emptyLabel?: string
  /** Keeps the label for screen readers only, where a chip has little room. */
  labelHidden?: boolean
  /** The guided tour's anchor; null for pickers the tour doesn't point at. */
  tourAnchor?: string | null
  /** Shows the chosen target's registry name, for lists where every choice shares a type. */
  showRegistryName?: boolean
}

export default function ChatTargetPicker({
  target, targets, loading, error, disabled, onSelect, disabledReason,
  label = 'Objective target', help = HELP_DEFINITIONS.objectiveTarget, emptyLabel = 'No targets registered',
  labelHidden = false, tourAnchor = 'chat-prerequisite', showRegistryName = false,
}: ChatTargetPickerProps) {
  const styles = useChatTargetPickerStyles()
  const selectId = useId()
  const placeholder = loading ? 'Loading targets...'
    : error ? 'Targets unavailable'
    : targets.length === 0 ? emptyLabel : 'Select a target'
  const picker = (
    <>
      <ChevronDownRegular aria-hidden="true" />
      <select
        id={selectId}
        className={styles.select}
        value={target?.target_registry_name ?? ''}
        disabled={disabled || loading || Boolean(error) || targets.length === 0}
        onChange={(event: ChangeEvent<HTMLSelectElement>) => {
          onSelect(targets.find((item: TargetInstance) => item.target_registry_name === event.target.value) ?? null)
        }}
      >
        <option value="">{placeholder}</option>
        {targets.map((item: TargetInstance) => (
          <option key={item.target_registry_name} value={item.target_registry_name}
            disabled={Boolean(disabledReason?.(item))} title={disabledReason?.(item)}>
            {item.target_registry_name}{targetModelName(item) ? ` (${targetModelName(item)})` : ''}
            {disabledReason?.(item) ? ` - ${disabledReason(item)}` : ''}
          </option>
        ))}
      </select>
    </>
  )

  return (
    <span className={mergeClasses(styles.root, labelHidden && styles.labelHidden)} data-tour={tourAnchor ?? undefined}>
      <ContextualHelpLabel term={label} labelProps={{ size: 'small', htmlFor: selectId }} termHidden={labelHidden}>
        {help}
      </ContextualHelpLabel>
      <TargetBadge target={target} picker={picker} emptyLabel={placeholder} showRegistryName={showRegistryName} />
    </span>
  )
}
