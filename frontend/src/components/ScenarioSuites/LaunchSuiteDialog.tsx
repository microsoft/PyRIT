import { type SubmitEvent, useCallback, useEffect, useEffectEvent, useMemo, useState } from 'react'

import {
  Badge,
  Button,
  Dialog,
  DialogActions,
  DialogBody,
  DialogContent,
  DialogSurface,
  DialogTitle,
  MessageBar,
  MessageBarActions,
  MessageBarBody,
  Text,
  mergeClasses,
} from '@fluentui/react-components'
import { useNavigate } from 'react-router'

import ChatScorerPicker from '@/components/Chat/ChatScorerPicker'
import TargetSelect from '@/components/Config/TargetSelect'
import HelpField from '@/components/HelpField'
import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import { useUserPreferences } from '@/hooks/useUserPreferences'
import { useRuntime } from '@/hooks/useRuntime'
import { type Readiness, readinessRetryable, useReadinessCheck } from '@/hooks/useReadinessCheck'
import SingleStepSpinButton from '@/components/Parameters/SingleStepSpinButton'
import {
  DEFAULT_MAX_CONCURRENCY,
  DEFAULT_MAX_RETRIES,
  MAX_MAX_CONCURRENCY,
  MAX_MAX_RETRIES,
  MIN_MAX_CONCURRENCY,
  MIN_MAX_RETRIES,
  resolveSpinButtonValue,
} from '@/components/Scenarios/scenarioRunLimits'
import { scenarioSuitesApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type {
  LaunchScenarioSuiteRequest,
  RegisteredComponentReference,
  ScenarioConfigurationIssue,
  ScenarioSuiteEntryStatus,
  ScenarioSuiteReadinessRequest,
  ScenarioSuiteResponse,
  ScorerInstance,
  TargetInstance,
} from '@/types'

import { useLaunchSuiteDialogStyles } from './LaunchSuiteDialog.styles'
import { memberLaunchEntry, type SuiteMember } from './suiteMembers'
import { suiteExecutionRoutePath } from './suiteRoutes'

interface LaunchSuiteDialogProps {
  suite: ScenarioSuiteResponse
  /** The scenarios as the card showed them; their versions are what the launch runs. */
  members: SuiteMember[]
  targets: TargetInstance[]
  defaultObjectiveTarget: TargetInstance | null
  defaultAdversarialTarget: TargetInstance | null
  labels: Record<string, string>
  /** The saved Operation that every child run joins, or null for none. */
  operationId: string | null
  /** False while server defaults or the global Operation selection are unresolved. */
  defaultsReady: boolean
  scorers?: ScorerInstance[] | undefined
  scorersLoading?: boolean | undefined
  scorersError?: string | null | undefined
  onDismiss: () => void
  onSuiteChanged: () => void
}

/**
 * Present the library's resolution of one entry's objective scorer as name, source and status. The
 * server owns precedence and binding; reasons and remediation appear once, in the issue bar.
 */
function entryScorerLabel(
  entry: ScenarioSuiteEntryStatus,
  readiness: Readiness,
  override: RegisteredComponentReference | null,
): string {
  if (readiness.state === 'idle' || readiness.state === 'loading') return 'Resolving...'
  if (readiness.state === 'error') return 'Could not resolve'
  const forEntry = (item: { entry_id?: string | null }) => item.entry_id === entry.entry_id
  const matches = (item: { entry_id?: string | null; role: string }) =>
    forEntry(item) && item.role === 'objective_scorer'
  const binding = readiness.readiness.bindings.find(matches)
  const issue = readiness.readiness.issues.find(matches)
  if (!binding && !issue) {
    // A scenario that picks from compatible scorers reports candidates instead of one scorer.
    if (readiness.readiness.bindings.some(
      (item) => forEntry(item) && item.role.startsWith('objective_scorer_candidate:'),
    )) {
      return 'Scenario default scorer'
    }
    // Readiness could not configure the entry far enough to resolve a scorer.
    return 'Unresolved'
  }
  const source = binding?.source ?? issue?.source
  if (source === 'unsupported') return 'Scenario default scorer (selected scorer not applicable)'
  const configured = source === 'launch'
    ? { name: override?.registry_name, origin: 'launch override' }
    : source === 'preset'
      ? { name: entry.launch_defaults?.objective_scorer, origin: 'from scenario' }
      : null
  const name = configured?.name ?? 'Scenario default scorer'
  const details = [configured?.origin, issue ? 'unavailable' : undefined].filter(Boolean)
  return details.length > 0 ? `${name} (${details.join('; ')})` : name
}

// Scorer and configuration issues belong to their entry's preset, so they keep its attribution.
const ENTRY_OWNED_ROLES = new Set(['objective_scorer', 'configuration'])

/**
 * List the library's readiness issues for display. The suite service prefixes each issue with
 * "Entry N (preset): "; a launch-level issue (e.g. a missing target) that several entries report with
 * the same role, reason and remediation is listed once without that prefix.
 */
function suiteIssueMessages(
  issues: ScenarioConfigurationIssue[],
  entries: ScenarioSuiteEntryStatus[],
): string[] {
  const prefixes = new Map(entries.map((entry, index) => [entry.entry_id, `Entry ${index + 1} (${entry.preset_name}): `]))
  const sharedKey = (issue: ScenarioConfigurationIssue) => JSON.stringify([issue.role, issue.reason, issue.remediation])
  const reporters = new Map<string, Set<string>>()
  for (const issue of issues) {
    if (!issue.entry_id || ENTRY_OWNED_ROLES.has(issue.role)) continue
    const key = sharedKey(issue)
    reporters.set(key, (reporters.get(key) ?? new Set()).add(issue.entry_id))
  }
  return [...new Set(issues.map((issue) => {
    const prefix = issue.entry_id ? prefixes.get(issue.entry_id) : undefined
    const shared = !ENTRY_OWNED_ROLES.has(issue.role) && (reporters.get(sharedKey(issue))?.size ?? 0) > 1
    const component = shared && prefix && issue.component.startsWith(prefix)
      ? issue.component.slice(prefix.length)
      : issue.component
    return `${component}: ${issue.reason} ${issue.remediation}`
  }))]
}

function initialTargetName(
  candidate: TargetInstance | null,
  available: TargetInstance[],
): string {
  if (!candidate) {
    return ''
  }
  const match = available.some(
    (target) => target.target_registry_name === candidate.target_registry_name,
  )
  return match ? candidate.target_registry_name : ''
}

export default function LaunchSuiteDialog({
  suite,
  members,
  targets,
  defaultObjectiveTarget,
  defaultAdversarialTarget,
  labels,
  operationId,
  defaultsReady,
  scorers,
  scorersLoading,
  scorersError,
  onDismiss,
  onSuiteChanged,
}: LaunchSuiteDialogProps) {
  const styles = useLaunchSuiteDialogStyles()
  const navigate = useNavigate()
  const runtime = useRuntime()
  const [openedGeneration] = useState(runtime.generation)
  const staleSelection = openedGeneration !== runtime.generation
  const { rememberScanTargets } = useUserPreferences()
  const adversarialTargets = targets.filter(
    (target) => target.capabilities?.supports_multi_turn === true,
  )
  const [selectedTargetName, setTargetName] = useState<string>()
  const [selectedAdversarialTargetName, setAdversarialTargetName] = useState<string>()
  const targetName = initialTargetName(
    selectedTargetName === undefined ? defaultObjectiveTarget
      : targets.find((target: TargetInstance) => target.target_registry_name === selectedTargetName) ?? null,
    targets,
  )
  const adversarialTargetName = initialTargetName(
    selectedAdversarialTargetName === undefined ? defaultAdversarialTarget
      : adversarialTargets.find((target: TargetInstance) => target.target_registry_name === selectedAdversarialTargetName) ?? null,
    adversarialTargets,
  )
  const [maxConcurrency, setMaxConcurrency] = useState(DEFAULT_MAX_CONCURRENCY)
  const [maxRetries, setMaxRetries] = useState(DEFAULT_MAX_RETRIES)
  const [scorerOverride, setScorerOverride] = useState<RegisteredComponentReference | null>(null)
  // Readiness checks the scenario versions the card showed, which are also what the launch runs.
  const readinessRequest = useMemo<ScenarioSuiteReadinessRequest>(() => ({
    expected_version: suite.version,
    entries: members.map(memberLaunchEntry),
    ...(targetName === '' ? {} : { target_name: targetName }),
    ...(adversarialTargetName === '' ? {} : { adversarial_target_name: adversarialTargetName }),
    ...(scorerOverride ? { objective_scorer: scorerOverride } : {}),
  }), [suite.version, members, targetName, adversarialTargetName, scorerOverride])
  const suiteName = suite.suite.name
  const readinessKey = useMemo(() => JSON.stringify([suiteName, readinessRequest]), [suiteName, readinessRequest])
  const checkSuiteReadiness = useCallback(
    (request: ScenarioSuiteReadinessRequest, signal: AbortSignal) =>
      scenarioSuitesApi.getReadiness(suiteName, request, signal),
    [suiteName],
  )
  const { readiness, retry: retryReadiness } = useReadinessCheck({
    request: readinessRequest,
    requestKey: readinessKey,
    check: checkSuiteReadiness,
    enabled: !staleSelection && runtime.ready,
  })
  // A 409 means the reviewed suite or a preset changed; the catalog refreshes instead of reporting an error.
  const suiteChanged = readiness.state === 'error' && readiness.status === 409
  // The library reports these for the current selection; launching would refuse them.
  const blockingIssues = readiness.state === 'ready' ? readiness.readiness.issues : []
  // The empty Target field already asks for a target; the library's hint stays only when none exists to select.
  const shownIssues = targetName === '' && targets.length > 0
    ? blockingIssues.filter((issue) => issue.role !== 'objective_target')
    : blockingIssues
  const issueMessages = suiteIssueMessages(shownIssues, suite.entry_statuses)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // Launching requires a successful, issue-free readiness check for the current selection.
  const canLaunch = !staleSelection && runtime.ready && defaultsReady && targetName !== '' && !submitting
    && readiness.state === 'ready' && blockingIssues.length === 0

  useEffect(() => {
    if (staleSelection) onDismiss()
  }, [staleSelection, onDismiss])

  const reportSuiteChanged = useEffectEvent(onSuiteChanged)
  useEffect(() => {
    if (suiteChanged) reportSuiteChanged()
  }, [suiteChanged])

  const handleSubmit = async (event: SubmitEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault()
    if (!canLaunch) return

    const request: LaunchScenarioSuiteRequest = {
      ...readinessRequest,
      target_name: targetName,
      max_concurrency: maxConcurrency,
      max_retries: maxRetries,
      ...(operationId ? { operation_id: operationId } : {}),
      ...(Object.keys(labels).length > 0 ? { labels } : {}),
    }

    setSubmitting(true)
    setError(null)
    try {
      const execution = await scenarioSuitesApi.launch(suite.suite.name, request)
      rememberScanTargets(targets, request)
      void navigate(suiteExecutionRoutePath(execution.suite_execution_id))
    } catch (err: unknown) {
      const apiError = toApiError(err)
      if (apiError.status === 409) {
        onSuiteChanged()
        return
      }
      setError(apiError.detail)
      setSubmitting(false)
    }
  }

  if (staleSelection) return null

  return (
    <Dialog open onOpenChange={(_, data) => { if (!data.open) onDismiss() }}>
      <DialogSurface>
        <form onSubmit={(event) => { void handleSubmit(event) }}>
          <DialogBody>
            <DialogTitle>Launch {suite.suite.name}</DialogTitle>
            <DialogContent className={styles.body}>
              <div className={styles.summary}>
                <Text size={200} className={styles.summaryText}>
                  Queues {suite.suite.entries.length} scenario run
                  {suite.suite.entries.length === 1 ? '' : 's'} in this order.
                </Text>
                <ol className={styles.entryList} data-testid="launch-suite-entries">
                  {suite.entry_statuses.map((entry) => (
                    <li key={entry.entry_id}>
                      <span className={styles.entryIdentity}>
                        <Text size={200}>{entry.preset_name}</Text>
                        {entry.origin === 'registered' && (
                          <Badge appearance="tint" color="informative" size="small">
                            Defined in code
                          </Badge>
                        )}
                      </span>
                      <Text
                        as="p"
                        size={200}
                        className={mergeClasses(
                          styles.entryScorer,
                          blockingIssues.some((issue) => issue.entry_id === entry.entry_id && issue.role === 'objective_scorer')
                            ? styles.entryIssue : styles.summaryText,
                        )}
                        data-testid={`launch-suite-entry-scorer-${entry.entry_id}`}
                      >
                        Scorer: {entryScorerLabel(entry, readiness, scorerOverride)}
                      </Text>
                    </li>
                  ))}
                </ol>
              </div>
              {shownIssues.length > 0 && (
                <MessageBar intent="warning" aria-label="Preset configuration issues" className={styles.issueBar}>
                  <MessageBarBody>
                    <ul className={styles.issueList}>
                      {issueMessages.map((message) => (
                        <li key={message}>{message}</li>
                      ))}
                    </ul>
                  </MessageBarBody>
                </MessageBar>
              )}
              {readiness.state === 'error' && !suiteChanged && (
                <MessageBar intent="error" aria-label="Preset readiness error" className={styles.issueBar}>
                  <MessageBarBody>Could not check whether this preset can launch: {readiness.detail}</MessageBarBody>
                  {readinessRetryable(readiness) && (
                    <MessageBarActions>
                      <Button className={styles.touchTarget} onClick={retryReadiness}>Retry</Button>
                    </MessageBarActions>
                  )}
                </MessageBar>
              )}
              {error && (
                <MessageBar intent="error">
                  <MessageBarBody>{error}</MessageBarBody>
                </MessageBar>
              )}
              <TargetSelect
                targets={targets}
                value={targetName}
                onChange={(target) => setTargetName(target?.target_registry_name ?? '')}
                label="Target"
                help={HELP_DEFINITIONS.objectiveTarget}
                hint="The registered target every scenario in this preset attacks."
                placeholder="Select a target"
                disabled={submitting}
              />
              <TargetSelect
                targets={adversarialTargets}
                value={adversarialTargetName}
                onChange={(target) => setAdversarialTargetName(target?.target_registry_name ?? '')}
                label="Adversarial Target"
                help={HELP_DEFINITIONS.adversarialTarget}
                hint="Only used by scenarios that require a second target."
                placeholder="Use server default"
                disabled={submitting}
              />
              <ChatScorerPicker
                label="Objective scorer override"
                usage="scenario"
                emptyOptionLabel="Use each scenario's scorer"
                help="Replaces the objective scorer of every scenario that accepts one, for this launch only. Other scenarios use their default scorer."
                value={scorerOverride}
                scorers={scorers ?? []}
                loading={scorersLoading}
                error={scorersError}
                disabled={submitting}
                onChange={setScorerOverride}
              />
              <HelpField label="Max concurrency per run" help={HELP_DEFINITIONS.maxConcurrency}>
                <SingleStepSpinButton
                  className={styles.numberInput}
                  value={maxConcurrency}
                  min={MIN_MAX_CONCURRENCY}
                  max={MAX_MAX_CONCURRENCY}
                  disabled={submitting}
                  onChange={(_, data) => setMaxConcurrency(resolveSpinButtonValue(data, maxConcurrency))}
                  data-testid="suite-max-concurrency-input"
                />
              </HelpField>
              <HelpField label="Max retries per run" help={HELP_DEFINITIONS.maxRetries}>
                <SingleStepSpinButton
                  className={styles.numberInput}
                  value={maxRetries}
                  min={MIN_MAX_RETRIES}
                  max={MAX_MAX_RETRIES}
                  disabled={submitting}
                  onChange={(_, data) => setMaxRetries(resolveSpinButtonValue(data, maxRetries))}
                  data-testid="suite-max-retries-input"
                />
              </HelpField>
            </DialogContent>
            <DialogActions>
              <Button appearance="secondary" onClick={onDismiss} disabled={submitting}>
                Cancel
              </Button>
              <Button
                appearance="primary"
                type="submit"
                disabled={!canLaunch}
                data-testid="confirm-launch-suite"
              >
                {submitting ? 'Launching...' : 'Launch'}
              </Button>
            </DialogActions>
          </DialogBody>
        </form>
      </DialogSurface>
    </Dialog>
  )
}
