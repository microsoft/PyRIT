import { useState, useEffect, useRef } from 'react'
import {
  Text,
  Button,
  MessageBar,
  MessageBarBody,
} from '@fluentui/react-components'
import { ChatRegular } from '@fluentui/react-icons'
import { useRuntime } from '@/hooks/useRuntime'
import { labelsApi, operationsApi } from '../../services/api'
import { toApiError } from '../../services/errors'
import type { FilterOption, TargetInstance } from '../../types'
import type { ViewName } from '../Sidebar/Navigation'
import { filtersToSearchParams, type HistoryFilters } from './historyFilters'
import { useAttackHistoryStyles } from './AttackHistory.styles'
import AttackHistoryList from './AttackHistoryList'
import HistoryFiltersBar from './HistoryFiltersBar'

interface AttackHistoryProps {
  onOpenAttack: (attackResultId: string) => void
  filters: HistoryFilters
  onFiltersChange: (filters: HistoryFilters) => void
  activeTarget: TargetInstance | null
  targets?: TargetInstance[]
  targetsError?: string | null
  onNavigate: (view: ViewName) => void
  showTitle?: boolean
}

function buildOtherLabelOptions(labels: Record<string, string[]>): string[] {
  const options: string[] = []
  for (const [key, values] of Object.entries(labels)) {
    if (key === 'operator' || key === 'operation') continue
    for (const value of values) {
      options.push(`${key}:${value}`)
    }
  }
  return options.sort()
}

export default function AttackHistory({
  onOpenAttack,
  filters,
  onFiltersChange,
  activeTarget,
  targets = [],
  targetsError,
  onNavigate,
  showTitle = true,
}: AttackHistoryProps) {
  const styles = useAttackHistoryStyles()
  const runtime = useRuntime()
  const optionsPending = useRef(false)

  // Filter options
  const [optionsRevision, setOptionsRevision] = useState(0)
  const [optionsError, setOptionsError] = useState<string | null>(null)
  const [narrowedOptionsError, setNarrowedOptionsError] = useState<{
    filterKey: string
    error: string | null
  } | null>(null)
  const [operatorOptions, setOperatorOptions] = useState<string[]>([])
  const [operationOptions, setOperationOptions] = useState<FilterOption[]>([])
  const [allOtherLabelOptions, setAllOtherLabelOptions] = useState<string[]>([])
  const [narrowedOtherLabelOptions, setNarrowedOtherLabelOptions] = useState<{
    filterKey: string
    options: string[]
  } | null>(null)
  const [optionsGeneration, setOptionsGeneration] = useState(runtime.generation)

  // Reset before paint so the new runtime never offers the previous runtime's options.
  if (optionsGeneration !== runtime.generation) {
    setOptionsGeneration(runtime.generation)
    setOperatorOptions([])
    setOperationOptions([])
    setAllOtherLabelOptions([])
    setNarrowedOtherLabelOptions(null)
    setOptionsError(null)
    setNarrowedOptionsError(null)
  }

  const labelOptionFilterKey = JSON.stringify([
    filters.operator,
    filters.otherLabels,
  ])
  const hasLabelOptionFilters = filters.operator.length > 0
    || filters.otherLabels.length > 0
  const otherLabelOptions = hasLabelOptionFilters
    && narrowedOtherLabelOptions?.filterKey === labelOptionFilterKey
    ? narrowedOtherLabelOptions.options
    : allOtherLabelOptions
  const displayedOptionsError = hasLabelOptionFilters && narrowedOptionsError?.filterKey === labelOptionFilterKey
    ? narrowedOptionsError.error ?? optionsError
    : optionsError

  useEffect(() => {
    if (!runtime.ready) return
    let cancelled = false
    let failed = false
    optionsPending.current = true
    const fail = (cause: unknown): void => {
      failed = true
      if (!cancelled) setOptionsError(toApiError(cause).detail)
    }
    const reads = [labelsApi.getLabels()
      .then(resp => {
        if (cancelled) return
        // TODO(PyRIT 1.4): Remove the labels.* fallbacks with legacy attribution aliases.
        setOperatorOptions([...(resp.operators ?? resp.labels.operator ?? [])].sort())
        setAllOtherLabelOptions(buildOtherLabelOptions(resp.labels))
      })
      .catch(fail),
    operationsApi.list()
      .then(resp => {
        if (!cancelled) setOperationOptions(resp.items.map(operation => ({ value: operation.id, label: operation.name })))
      })
      .catch(fail)]
    void Promise.allSettled(reads).then(() => {
      if (!cancelled) {
        optionsPending.current = false
        if (!failed) setOptionsError(null)
      }
    })
    return () => { cancelled = true; optionsPending.current = false }
  }, [optionsRevision, runtime.ready, runtime.generation])

  // Arbitrary label options are narrowed by the active indexed attribution filters.
  useEffect(() => {
    if (!runtime.ready || !hasLabelOptionFilters) return
    let cancelled = false
    labelsApi.getLabels('attacks', {
      ...(filters.operator.length > 0 ? { operator: filters.operator } : {}),
      ...(filters.otherLabels.length > 0 ? { label: filters.otherLabels } : {}),
    })
      .then(resp => {
        if (cancelled) return
        setNarrowedOtherLabelOptions({
          filterKey: labelOptionFilterKey,
          options: buildOtherLabelOptions(resp.labels),
        })
        setNarrowedOptionsError({ filterKey: labelOptionFilterKey, error: null })
      })
      .catch((cause: unknown) => {
        if (!cancelled) setNarrowedOptionsError({ filterKey: labelOptionFilterKey, error: toApiError(cause).detail })
      })
    return () => {
      cancelled = true
    }
  }, [
    filters.operator,
    filters.otherLabels,
    hasLabelOptionFilters,
    labelOptionFilterKey,
    optionsRevision,
    runtime.ready,
    runtime.generation,
  ])

  const filterSearch = filtersToSearchParams(filters).toString()
  const hasActiveFilters =
    filters.outcome ||
    !filters.includeScenarioAttacks ||
    filters.operator.length > 0 || filters.operationId.length > 0 || filters.otherLabels.length > 0
  const emptyStateGuidance = activeTarget
    ? {
        text: 'Start an attack to see it here.',
        label: 'Start attack',
        icon: <ChatRegular />,
        view: 'chat' as const,
      }
    : {
        text: 'Select a target in Chat to start an attack.',
        label: 'Open Chat',
        icon: <ChatRegular />,
        view: 'chat' as const,
      }

  return (
    <div className={styles.root}>
      <div className={styles.header}>
        {showTitle && <div className={styles.headerRow}>
          <Text as="h1" size={500} weight="semibold">Attack History</Text>
        </div>}
        <HistoryFiltersBar
          filters={filters}
          onFiltersChange={onFiltersChange}
          operatorOptions={operatorOptions}
          operationOptions={operationOptions}
          otherLabelOptions={otherLabelOptions}
        />
        {displayedOptionsError && <MessageBar intent="error"><MessageBarBody>{displayedOptionsError}</MessageBarBody></MessageBar>}
      </div>

      <AttackHistoryList
        filters={filters}
        targets={targets}
        targetsError={targetsError}
        onOpenAttack={onOpenAttack}
        scanLinkState={{ attackHistorySearch: filterSearch && `?${filterSearch}` }}
        onAutoRefresh={() => {
          if (!optionsPending.current) setOptionsRevision((revision: number) => revision + 1)
        }}
        emptyState={<>
          <Text size={400}>No attacks found</Text>
          <Text size={200}>
            {hasActiveFilters ? 'Try adjusting your filters.' : emptyStateGuidance.text}
          </Text>
          {!hasActiveFilters && (
            <Button
              className={styles.touchTargetHeight}
              appearance="primary"
              icon={emptyStateGuidance.icon}
              onClick={() => onNavigate(emptyStateGuidance.view)}
            >
              {emptyStateGuidance.label}
            </Button>
          )}
        </>}
      />
    </div>
  )
}
