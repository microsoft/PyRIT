import { Fragment, useEffect, useRef, useState, type MouseEvent } from 'react'

import {
  Button, Divider, mergeClasses, Table, TableBody, TableCell, TableHeader, TableHeaderCell, TableRow, Text, Tooltip,
  useRestoreFocusTarget,
} from '@fluentui/react-components'
import { AddRegular } from '@fluentui/react-icons'

import ChatScorerPicker from '@/components/Chat/ChatScorerPicker'
import ContextualHelpLabel from '@/components/ContextualHelpLabel'
import { useUserPreferences } from '@/hooks/useUserPreferences'
import { useAutoRefresh } from '@/hooks/useAutoRefresh'
import type { RegisteredComponentReference, ScorerInstance } from '@/types'
import { fluentRef } from '@/utils/fluentRef'
import { originHeading } from '@/utils/registryOrigin'
import {
  formatScorerComparisonMetric, scorerComparisonValue, scorerEvidenceLabel, scorerMetricDescription, scorerMetricLabel,
} from '@/utils/scorerPresentation'

import DeleteEntryButton from './DeleteEntryButton'
import { useRegistryActionStyles } from './DeleteEntryButton.styles'
import { useConverterRegistryStyles } from './Registry.styles'
import RegistryIdentityRow from './RegistryIdentityRow'
import CreateScorerDialog from './CreateScorerDialog'
import { useScorerRegistryStyles } from './ScorerRegistry.styles'

interface ScorerRegistryProps {
  scorers: ScorerInstance[]
  loading: boolean
  error: string | null
  onRefresh: () => void
}

type ScorerFamily = 'true_false' | 'float_scale' | 'other'

interface ScorerTableSection {
  family: ScorerFamily
  title: string
  metrics: string[]
}

interface ScorerTableProps extends ScorerTableSection {
  scorers: ScorerInstance[]
  onDeleted: () => void
}

interface ScorerTableSort {
  column: string
  direction: 'ascending' | 'descending'
}

const TABLE_SECTIONS: ScorerTableSection[] = [
  { family: 'true_false', title: 'True/false scorers', metrics: ['precision', 'recall', 'accuracy', 'f1_score'] },
  { family: 'float_scale', title: 'Float-scale scorers', metrics: ['mean_absolute_error', 'krippendorff_alpha_combined'] },
  { family: 'other', title: 'Other scorers', metrics: [] },
]

function scorerFamily(scorer: ScorerInstance): ScorerFamily {
  const type = scorer.identifier.scorer_type
  return type === 'true_false' || type === 'float_scale' ? type : 'other'
}

function MetricCell({ name, value }: { name: string; value: unknown }) {
  const styles = useScorerRegistryStyles()
  const display = formatScorerComparisonMetric(name, value)
  return (
    <TableCell>
      {display === 'n/a' ? (
        <span className={mergeClasses(styles.numeric, styles.subtitle)}>n/a</span>
      ) : (
        <Tooltip relationship="description"
          content={`${scorerMetricDescription(name)} Recorded value: ${String(value)}`}>
          {/* eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- focusable so keyboard users can reach the metric description tooltip */}
          <span className={styles.numeric} tabIndex={0}>{display}</span>
        </Tooltip>
      )}
    </TableCell>
  )
}

function ScorerTable({ title, family, metrics, scorers, onDeleted }: ScorerTableProps) {
  const styles = useConverterRegistryStyles()
  const scorerStyles = useScorerRegistryStyles()
  const actionStyles = useRegistryActionStyles()
  const [expanded, setExpanded] = useState<Set<string>>(new Set())
  const [sort, setSort] = useState<ScorerTableSort>({ column: 'name', direction: 'ascending' })
  const toggleSort = (column: string): void => {
    setSort((current: ScorerTableSort) => ({
      column,
      direction: current.column === column
        ? current.direction === 'ascending' ? 'descending' : 'ascending'
        : column === 'name' || column === 'average_score_time_seconds' || column === 'mean_absolute_error'
          ? 'ascending' : 'descending',
    }))
  }
  const sorted = [...scorers].sort((left: ScorerInstance, right: ScorerInstance): number => {
    const byName = left.scorer_registry_name.localeCompare(right.scorer_registry_name, 'en', { numeric: true })
    const direction = sort.direction === 'ascending' ? 1 : -1
    if (sort.column === 'name') return direction * byName
    const a = scorerComparisonValue(sort.column, left.metrics?.[sort.column])
    const b = scorerComparisonValue(sort.column, right.metrics?.[sort.column])
    if (a === undefined) return b === undefined ? byName : 1
    if (b === undefined) return -1
    return direction * (a - b) || byName
  })
  const toggleDetails = (name: string): void => {
    setExpanded((current) => {
      const next = new Set(current)
      if (next.has(name)) next.delete(name)
      else next.add(name)
      return next
    })
  }
  return (
    <section className={scorerStyles.section}>
      <Text as="h2" size={400} weight="semibold" className={scorerStyles.heading}>{title}</Text>
      <div className={styles.tableContainer}>
        <Table className={mergeClasses(styles.table, scorerStyles.comparisonTable)} aria-label={title}>
          <TableHeader><TableRow>
            <TableHeaderCell className={scorerStyles.nameColumn} sortable
              {...(sort.column === 'name' ? { sortDirection: sort.direction } : {})}
              button={{ className: scorerStyles.sortButton, onClick: () => toggleSort('name') }}>Name</TableHeaderCell>
            <TableHeaderCell className={scorerStyles.typeColumn}>Type</TableHeaderCell>
            <TableHeaderCell aria-label="Scorable" className={scorerStyles.scorableColumn}>
              <ContextualHelpLabel term="Scorable">Evidence the scorer evaluates, such as a message, conversation, or trace.</ContextualHelpLabel>
            </TableHeaderCell>
            {metrics.map((name: string) => (
              <TableHeaderCell key={name}
                sortable
                {...(sort.column === name ? { sortDirection: sort.direction } : {})}
                button={{ className: scorerStyles.sortButton, onClick: () => toggleSort(name) }}
                className={family === 'float_scale' ? scorerStyles.scaleMetricColumn : scorerStyles.binaryMetricColumn}>
                <Tooltip content={scorerMetricDescription(name)} relationship="description">
                  <span className={scorerStyles.numeric}>
                    {name === 'f1_score' ? 'F1' : name === 'mean_absolute_error' ? 'MAE'
                      : name === 'krippendorff_alpha_combined' ? 'Combined alpha' : scorerMetricLabel(name)}
                  </span>
                </Tooltip>
              </TableHeaderCell>
            ))}
            <TableHeaderCell className={scorerStyles.timeColumn} sortable
              {...(sort.column === 'average_score_time_seconds' ? { sortDirection: sort.direction } : {})}
              button={{ className: scorerStyles.sortButton, onClick: () => toggleSort('average_score_time_seconds') }}>
              <span className={scorerStyles.numeric}>Avg time</span>
            </TableHeaderCell>
            <TableHeaderCell className={actionStyles.actionColumn} aria-label="Actions" />
          </TableRow></TableHeader>
          <TableBody>{sorted.map((scorer: ScorerInstance) => (
            <RegistryIdentityRow key={scorer.scorer_registry_name}
              name={scorer.scorer_registry_name} identity={scorer.identifier} columns={metrics.length + 5}
              expanded={expanded.has(scorer.scorer_registry_name)}
              onToggle={() => toggleDetails(scorer.scorer_registry_name)}
              identityHeading={originHeading(scorer.origin, 'scorer')}>
              <TableCell>
                <Text className={scorerStyles.type}>
                  {(scorer.display_type ?? scorer.identifier.class_name).split('(').map((part: string, index: number) => (
                    <Fragment key={`${index}-${part}`}>
                      {index > 0 && <>{'('}<wbr /></>}
                      {part}
                    </Fragment>
                  ))}
                </Text>
              </TableCell>
              <TableCell>{scorerEvidenceLabel(scorer)}</TableCell>
              {metrics.map((name: string) => <MetricCell key={name} name={name} value={scorer.metrics?.[name]} />)}
              <MetricCell name="average_score_time_seconds" value={scorer.metrics?.average_score_time_seconds} />
              <TableCell className={actionStyles.actionCell}>
                <DeleteEntryButton kind="scorers" name={scorer.scorer_registry_name} iconOnly onDeleted={onDeleted} />
              </TableCell>
            </RegistryIdentityRow>
          ))}</TableBody>
        </Table>
      </div>
    </section>
  )
}

export default function ScorerRegistry({ scorers, loading, error, onRefresh }: ScorerRegistryProps) {
  const [creating, setCreating] = useState(false)
  const [focusRestore, setFocusRestore] = useState<{ trigger: HTMLElement | null } | null>(null)
  const restoreFocusTarget = useRestoreFocusTarget()
  const createButtonRef = useRef<HTMLButtonElement>(null)
  const triggerRef = useRef<HTMLElement | null>(null)
  const styles = useConverterRegistryStyles()
  const scorerStyles = useScorerRegistryStyles()
  const { preferences, updatePreferences } = useUserPreferences()
  useAutoRefresh(onRefresh, !loading)

  // Return the keyboard to the control that opened the dialog once the closing
  // render commits. The header button is the fallback: it is always mounted,
  // unlike the empty-state button a successful create removes.
  useEffect(() => {
    if (!focusRestore || creating) return
    const target = focusRestore.trigger?.isConnected ? focusRestore.trigger : createButtonRef.current
    target?.focus()
  }, [focusRestore, creating])

  const openCreateDialog = (event: MouseEvent<HTMLButtonElement>): void => {
    triggerRef.current = event.currentTarget
    setCreating(true)
  }
  const closeCreateDialog = (): void => {
    setCreating(false)
    setFocusRestore({ trigger: triggerRef.current })
  }
  const handleCreated = (): void => {
    triggerRef.current = createButtonRef.current
    onRefresh()
  }
  const handleDeleted = (): void => {
    // The deleted scorer's row, or its whole table, is about to unmount, so focus goes to New Scorer.
    setFocusRestore({ trigger: createButtonRef.current })
    onRefresh()
  }
  return (
    <div className={styles.root}>
      <div className={styles.header}>
        <div className={styles.headerText}>
          <Text as="h1" aria-label="Scorer Registry" size={600} weight="semibold">
            <ContextualHelpLabel term="Scorer Registry" labelProps={{ weight: 'semibold' }}>
              Components that evaluate evidence and return a score or verdict. The attack decides what to do with that result.
            </ContextualHelpLabel>
          </Text>
          <Text>Browse configured scorers.</Text>
        </div>
        <div className={styles.actions}>
          <Button {...restoreFocusTarget} ref={fluentRef(createButtonRef)} className={styles.action}
            appearance="primary" icon={<AddRegular />} onClick={openCreateDialog}>
            New Scorer
          </Button>
        </div>
      </div>
      <div className={scorerStyles.defaultPicker}>
        <ChatScorerPicker label="Default objective scorer for chats" value={preferences.chatScorer}
          scorers={scorers} loading={loading} error={error}
          onUseLastUsed={() => updatePreferences((current) => ({ ...current, chatScorer: undefined }))}
          onChange={(chatScorer: RegisteredComponentReference | null) => updatePreferences((current) => ({ ...current, chatScorer }))} />
      </div>
      <Divider className={scorerStyles.separator} aria-label="Scorer registry" />
      {/* One caption for every table, since their Name headers are sort buttons and can't hold a help button. */}
      {scorers.length > 0 && (
        <ContextualHelpLabel term="Expand a name to view its identity"
          labelProps={{ size: 'small', className: scorerStyles.caption }}>
          It also shows where the scorer comes from: saved_scorer comes back after the backend restarts or is reinitialized, from_configuration comes back because the server registers it again, and temporary_scorer is gone.
        </ContextualHelpLabel>
      )}
      {TABLE_SECTIONS.map(({ family, title, metrics }: ScorerTableSection) => {
        const items = scorers.filter((scorer: ScorerInstance) => scorerFamily(scorer) === family)
        return items.length > 0
          ? <ScorerTable key={family} family={family} title={title} metrics={metrics} scorers={items}
            onDeleted={handleDeleted} /> : null
      })}
      {!loading && !error && scorers.length === 0 && (
        <div className={styles.state}>
          <Text size={500} weight="semibold">No Scorers Registered</Text>
          <Text>Add a configured scorer to the registry.</Text>
          <Button {...restoreFocusTarget} appearance="primary" icon={<AddRegular />} onClick={openCreateDialog}>
            Create First Scorer
          </Button>
        </div>
      )}
      {creating && <CreateScorerDialog onClose={closeCreateDialog} onCreated={handleCreated} />}
    </div>
  )
}
