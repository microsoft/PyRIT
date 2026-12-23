import type { Ref } from 'react'

import { type FieldProps, Select, Text } from '@fluentui/react-components'

import HelpField from '@/components/HelpField'
import type { RegisteredComponentReference, ScorerInstance } from '@/types'
import { fluentRef } from '@/utils/fluentRef'
import { findRegisteredScorer, isEligibleChatScorer } from '@/utils/scorerPresentation'

import { useChatScorerPickerStyles } from './ChatScorerPicker.styles'

interface ChatScorerPickerProps {
  value: RegisteredComponentReference | null | undefined
  scorers: ScorerInstance[]
  onChange: (value: RegisteredComponentReference | null) => void
  onUseLastUsed?: () => void
  label?: string
  disabled?: boolean
  loading?: boolean | undefined
  error?: string | null | undefined
  inherited?: boolean
  usage?: 'chat' | 'scenario'
  /** Label of the no-selection option, when the default wording does not describe it. */
  emptyOptionLabel?: string
  help?: string
  /** Why the selection can't launch, shown on the field. */
  validationMessage?: FieldProps['validationMessage']
  /** The scorer select, so a problem's Go to link can focus it. */
  selectRef?: Ref<HTMLSelectElement>
}

function scorerOptionLabel(scorer: ScorerInstance): string {
  return `${scorer.scorer_registry_name} - ${scorer.display_type ?? scorer.identifier.class_name}`
}

export default function ChatScorerPicker({
  value, scorers, onChange, onUseLastUsed, label = 'Chat scorer', disabled, loading, error, inherited = false, usage = 'chat',
  emptyOptionLabel, help, validationMessage, selectRef,
}: ChatScorerPickerProps) {
  const styles = useChatScorerPickerStyles()
  const selectedScorer = findRegisteredScorer(value ?? null, scorers, inherited)
  // A saved value can only be judged unavailable once the registered scorers have loaded successfully.
  const listKnown = !loading && !error
  const available = !value || !listKnown || selectedScorer !== undefined
  const eligibleScorers = scorers.filter((scorer: ScorerInstance) => usage === 'scenario'
    ? scorer.identifier.scorer_type === 'true_false' : isEligibleChatScorer(scorer))
  const selected = value === undefined && onUseLastUsed ? 'last-used'
    : selectedScorer && eligibleScorers.includes(selectedScorer)
    ? `registered:${selectedScorer.scorer_registry_name}` : value ? (listKnown ? 'unavailable' : 'unknown') : ''
  return (
    <HelpField label={label} help={help ?? (usage === 'scenario'
      ? 'Evaluates whether the target response meets the objective. The attack decides what to do with the result.'
      : 'Evaluates the latest target response against your objective. Off disables automatic scoring.')}
      validationMessage={validationMessage} validationState={validationMessage ? 'error' : 'none'}>
      <Select ref={fluentRef(selectRef)} className={styles.select} aria-label={label} value={selected}
        disabled={disabled || loading}
        title={selectedScorer ? scorerOptionLabel(selectedScorer) : undefined}
        onChange={(_event, data) => {
          if (data.value === 'last-used') { onUseLastUsed?.(); return }
          if (!data.value) { onChange(null); return }
          const scorer = eligibleScorers.find((item: ScorerInstance) => `registered:${item.scorer_registry_name}` === data.value)
          if (scorer) onChange({ registry_name: scorer.scorer_registry_name, identifier_hash: scorer.identifier.hash })
        }}>
        {onUseLastUsed && <option value="last-used">Use last used</option>}
        <option value="">{emptyOptionLabel ?? (usage === 'scenario' ? 'Use scenario default' : 'Off')}</option>
        {selected === 'unknown' && value && <option value="unknown" hidden disabled>{value.registry_name}</option>}
        {selected === 'unavailable' && value && <option value="unavailable" hidden disabled>
          {selectedScorer ? scorerOptionLabel(selectedScorer) : `Unavailable: ${value.registry_name}`}
        </option>}
        {eligibleScorers.map((scorer: ScorerInstance) => (
          <option key={scorer.scorer_registry_name} value={`registered:${scorer.scorer_registry_name}`}>
            {scorerOptionLabel(scorer)}
          </option>
        ))}
      </Select>
      {loading && <Text>Loading scorers...</Text>}
      {error && <Text role="alert">Could not load scorers: {error}</Text>}
      {!available && <Text role="alert">The saved scorer is unavailable or its configuration changed. Select a scorer or {usage === 'scenario' ? 'use the scenario default' : 'turn scoring off'}.</Text>}
    </HelpField>
  )
}
