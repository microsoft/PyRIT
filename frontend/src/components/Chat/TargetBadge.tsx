import type { ReactNode } from 'react'

import { Badge, Text, Tooltip, mergeClasses } from '@fluentui/react-components'
import type { TargetInstance } from '../../types'
import { describeFileTypes } from '../../utils/fileTypes'
import { targetEndpoint, targetModelName, targetType, targetUnderlyingModelName } from '../../utils/targetIdentity'
import { formatTargetParams } from '../../utils/targetParams'
import { useTargetBadgeStyles } from './TargetBadge.styles'

interface TargetBadgeProps {
  target: TargetInstance | null
  picker?: ReactNode
  emptyLabel?: string
  hasError?: boolean | undefined
  fixedForAttack?: boolean
  /** Shows only the registry name, without the model suffix, for a chip with little room. */
  showRegistryName?: boolean
}

const CAPABILITY_LABELS: Array<{ key: keyof NonNullable<TargetInstance['capabilities']>; label: string }> = [
  { key: 'supports_multi_turn', label: 'Multi-turn' },
  { key: 'supports_multi_message_pieces', label: 'Multi-piece' },
  { key: 'supports_json_schema', label: 'JSON schema' },
  { key: 'supports_json_output', label: 'JSON output' },
  { key: 'supports_editable_history', label: 'Editable history' },
  { key: 'supports_system_prompt', label: 'System prompt' },
]

const formatParams = (params?: Record<string, unknown> | null): string => formatTargetParams(params, 2)

export default function TargetBadge({
  target, picker, emptyLabel = 'No target selected', hasError = false, fixedForAttack = false, showRegistryName = false,
}: TargetBadgeProps) {
  const styles = useTargetBadgeStyles()
  const innerTargets = target?.inner_targets ?? []
  const isRoundRobin = innerTargets.length > 0

  const targetTypeName = target ? targetType(target) : ''
  const targetName = target
    ? target.target_registry_name || target.binding?.source_name || targetTypeName || 'Unnamed target'
    : ''
  const modelName = target ? targetModelName(target) : null
  const underlyingModelName = target ? targetUnderlyingModelName(target) : null
  const endpoint = target ? targetEndpoint(target) : null

  // For RoundRobinTarget, prefer underlying_model_name because inner targets share
  // the same underlying model but may have different deployment names (model_name).
  // For regular targets, use model_name as before.
  const badgeModel = isRoundRobin
    ? (underlyingModelName ?? modelName)
    : modelName
  const modelSuffix = isRoundRobin
    ? badgeModel
      ? ` (${badgeModel} ×${innerTargets.length})`
      : ` (×${innerTargets.length})`
    : modelName
      ? ` (${modelName})`
      : ''
  const displayName = `${targetName}${modelSuffix}`

  const showUnderlying =
    underlyingModelName &&
    modelName &&
    underlyingModelName !== modelName
  const caps = target?.capabilities
  const supportedCaps = caps
    ? CAPABILITY_LABELS.filter(c => caps[c.key]).map(c => c.label)
    : []
  const inputModalities = target?.capabilities?.supported_input_modalities ?? []
  const fileTypes = target?.capabilities?.input_file_types
  const outputModalities = target?.capabilities?.supported_output_modalities ?? []
  const params = formatParams({
    reasoning_effort: target?.identifier.reasoning_effort,
    ...target?.target_specific_params,
  })

  // Extract weights from params so we can show them next to each inner target
  const weights = target?.target_specific_params?.weights as number[] | undefined

  const tooltipContent = (
    <div className={styles.tooltipBody}>
      <div className={styles.tooltipHeader}>
        <Text weight="semibold">{targetName}</Text>
        <Text size={200}>{`${targetTypeName}${modelSuffix}`}</Text>
        {fixedForAttack && (
          <Text size={200}>
            To use another target, start a new attack.
          </Text>
        )}
        {showUnderlying && (
          <Text size={200} italic>
            Underlying model: {underlyingModelName}
          </Text>
        )}
      </div>
      {endpoint && (
        <div className={styles.tooltipSection}>
          <span className={styles.sectionLabel}>Endpoint</span>
          <Text className={styles.endpointText}>{endpoint}</Text>
        </div>
      )}
      {(inputModalities.length > 0 || outputModalities.length > 0) && (
        <div className={styles.tooltipSection}>
          <span className={styles.sectionLabel}>Modalities</span>
          {inputModalities.length > 0 && (
            <Text size={200}>In: {inputModalities.join(', ')}</Text>
          )}
          {inputModalities.includes('binary_path') && fileTypes && (
            <Text size={200}>Files: {describeFileTypes(fileTypes)}</Text>
          )}
          {outputModalities.length > 0 && (
            <Text size={200}>Out: {outputModalities.join(', ')}</Text>
          )}
        </div>
      )}
      {target?.capabilities && (
        <div className={styles.tooltipSection}>
          <span className={styles.sectionLabel}>Capabilities</span>
          <div className={styles.flagsRow}>
            {supportedCaps.length > 0 ? (
              supportedCaps.map(cap => (
                <Badge key={cap} appearance="outline" size="small">
                  {cap}
                </Badge>
              ))
            ) : (
              <Text size={200} italic>None</Text>
            )}
          </div>
        </div>
      )}
      {/* Inner targets section — only shown for composite targets like RoundRobinTarget */}
      {isRoundRobin && (
        <div className={styles.tooltipSection}>
          <span className={styles.sectionLabel}>Inner Targets ({innerTargets.length})</span>
          {innerTargets.map((inner, idx) => (
            <div key={inner.target_registry_name} className={styles.innerTargetItem}>
              <Text size={200} weight="semibold">
                #{idx + 1}{weights?.[idx] != null ? ` (weight: ${weights[idx]})` : ''}
              </Text>
              <Text size={200}>
                {targetType(inner)}
                {targetModelName(inner) ? ` — ${targetModelName(inner)}` : ''}
              </Text>
              {targetEndpoint(inner) && (
                <Text className={styles.endpointText} size={200}>
                  {targetEndpoint(inner)}
                </Text>
              )}
            </div>
          ))}
        </div>
      )}
      {params && (
        <div className={styles.tooltipSection}>
          <span className={styles.sectionLabel}>Parameters</span>
          <pre className={styles.paramsBlock}>{params}</pre>
        </div>
      )}
    </div>
  )

  const badge = (
    <Tooltip
      content={{ children: target ? tooltipContent : emptyLabel, className: target ? styles.tooltipSurface : undefined }}
      relationship="description"
      withArrow
      positioning="below-start"
    >
      <span
        className={mergeClasses(styles.badge, hasError && styles.badgeError)}
        data-testid={target ? 'target-badge' : undefined}
        aria-label={target ? `Active target: ${targetName}` : undefined}
        tabIndex={picker ? undefined : 0}
      >
        <Text className={mergeClasses(styles.badgeText, hasError && styles.badgeTextError)} size={200} weight="semibold">
          {target ? (showRegistryName ? targetName : displayName) : emptyLabel}
        </Text>
        {picker}
      </span>
    </Tooltip>
  )

  return fixedForAttack ? (
    <span className={styles.fixedTarget}>
      {badge}
      <Text className={styles.fixedNote} size={200}>Fixed for this attack</Text>
    </span>
  ) : badge
}
