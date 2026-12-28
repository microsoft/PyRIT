import { Text, Tooltip } from '@fluentui/react-components'
import {
  ArrowReplyRegular,
  BracesVariableRegular,
  BracesRegular,
  ChatMultipleRegular,
  DataHistogramRegular,
  GlobeSearchRegular,
  HistoryRegular,
  PersonSettingsRegular,
  PuzzlePieceRegular,
  SoundWaveCircleRegular,
  TemperatureRegular,
  TextContinuousRegular,
  TextGrammarCheckmarkRegular,
  WrenchRegular,
  type FluentIcon,
} from '@fluentui/react-icons'

import type { TargetInstance } from '@/types'

import { useCapabilityIconsStyles } from './CapabilityIcons.styles'
import { CAPABILITIES, type CapabilityKey } from './targetFilters'

const CAPABILITY_ICONS: Readonly<Record<CapabilityKey, FluentIcon>> = {
  supports_multi_turn: ChatMultipleRegular,
  supports_editable_history: HistoryRegular,
  supports_system_prompt: PersonSettingsRegular,
  supports_multi_message_pieces: PuzzlePieceRegular,
  supports_prefill: TextContinuousRegular,
  supports_json_output: BracesRegular,
  supports_json_schema: BracesVariableRegular,
  supports_grammar: TextGrammarCheckmarkRegular,
  supports_temperature: TemperatureRegular,
  supports_logprobs: DataHistogramRegular,
  supports_web_search: GlobeSearchRegular,
  supports_function_tools: WrenchRegular,
  supports_streaming_audio: SoundWaveCircleRegular,
  supports_responses: ArrowReplyRegular,
}

interface CapabilityIconsProps {
  /** What the target supports, or null or undefined when that is unknown. */
  readonly capabilities: TargetInstance['capabilities']
}

/** One icon per capability, always in the same place, named on hover and gray when the target lacks it. */
export default function CapabilityIcons({ capabilities }: CapabilityIconsProps) {
  const styles = useCapabilityIconsStyles()
  if (!capabilities) {
    return <Text size={200}>—</Text>
  }
  return (
    <div className={styles.icons}>
      {CAPABILITIES.map(({ key, label, description }) => {
        const supported = capabilities[key] === true
        const Icon = CAPABILITY_ICONS[key]
        return (
          <Tooltip
            key={key}
            content={`${label}: ${supported ? 'supports' : 'does not support'} ${description}`}
            relationship="label"
          >
            <Icon className={supported ? styles.supported : styles.unsupported} />
          </Tooltip>
        )
      })}
    </div>
  )
}
