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
  MessageBarBody,
  Text,
} from '@fluentui/react-components'

import type { ParameterFormValue } from '@/components/Parameters/parameterForm'
import SelectedSeedGroupsList from '@/components/Datasets/SelectedSeedGroupsList'
import type { ReadinessFailure } from '@/hooks/useReadinessCheck'
import type { Parameter, ScenarioRunEstimateState, SeedGroupSelection, TechniqueOverride } from '@/types'

import ReadinessMessages from './ReadinessMessages'
import { useScenarioDetailStyles } from './ScenarioDetail.styles'
import { ScenarioRunEstimateDetails } from './ScenarioRunEstimate'
import { estimateFromState, formatEffectiveParameterPreview } from './scenarioLaunchPresentation'

/** Which datasets a confirmed run would replace, and how sure the backend answer is. */
export interface DatasetRefreshPreview {
  checking: boolean
  unconfirmed: boolean
  refreshed: string[]
  /** The refreshed datasets that run generation again with their saved settings. */
  regenerated: string[]
  edited: string[]
  unchecked: string[]
}

/** The library's answer to whether the previewed scan can launch. */
export interface ReadinessPreview {
  checking: boolean
  /** The failed check of the current request, or null. */
  failure: ReadinessFailure | null
  /** Why the scan can't launch yet, as Launch scan lists them, from the current answer only. */
  issues: string[]
  onRetry: () => void
}

/** The datasets section of the run preview, or null when the scenario takes no dataset input. */
export interface DatasetSelectionPreview {
  names: string[]
  custom: boolean
  sizeLabel: string
  harmCategories: string[]
  dataTypes: string[]
}

interface ScenarioRunPreviewDialogProps {
  open: boolean
  submitting: boolean
  confirmDisabled: boolean
  onOpenChange: (open: boolean) => void
  onCancel: () => void
  onConfirm: () => void
  refresh: DatasetRefreshPreview
  /** The objective target name, or null when the scenario takes no target. */
  objectiveTarget: string | null
  /** The objective scorer label, or null when the scenario takes no objective scorer. */
  objectiveScorer?: string | null
  /** The adversarial target shown, or null when the scenario has no adversarial target. */
  adversarialTarget: string | null
  /** The selected techniques, or null when the scenario takes neither techniques nor a baseline. */
  techniques: { baseline: boolean, names: string[] } | null
  techniqueOverride?: TechniqueOverride | undefined
  datasets: DatasetSelectionPreview | null
  /** The exact seed groups that replace the datasets, or null when the run uses named datasets. */
  selectedSeedGroups?: SeedGroupSelection | null
  dynamicParameters: Parameter[]
  scenarioParamValues: Record<string, ParameterFormValue>
  /** Preset parameters sent verbatim that have no rendered field, already formatted. */
  carriedParameters?: { name: string, value: string }[]
  estimateState: ScenarioRunEstimateState
  /** What readiness says about the previewed scan. The caller also disables Confirm through `confirmDisabled`. */
  readiness: ReadinessPreview
}

export default function ScenarioRunPreviewDialog({
  open,
  submitting,
  confirmDisabled,
  onOpenChange,
  onCancel,
  onConfirm,
  refresh,
  objectiveTarget,
  objectiveScorer = null,
  adversarialTarget,
  techniques,
  techniqueOverride,
  datasets,
  selectedSeedGroups = null,
  dynamicParameters,
  scenarioParamValues,
  carriedParameters = [],
  estimateState,
  readiness,
}: ScenarioRunPreviewDialogProps) {
  const styles = useScenarioDetailStyles()
  const estimate = estimateFromState(estimateState)
  return (
    <Dialog open={open} onOpenChange={(_, data) => onOpenChange(data.open)}>
      <DialogSurface>
        <DialogBody>
          <DialogTitle>Run preview</DialogTitle>
          <DialogContent className={styles.dialogContent}>
            <ReadinessMessages
              subject="this scan"
              checking={readiness.checking}
              issues={readiness.issues}
              failure={readiness.failure}
              issuesLabel="Scan configuration issues"
              errorLabel="Scan readiness error"
              onRetry={readiness.onRetry}
            />
            {refresh.checking && <Text role="status">Checking dataset refresh policies...</Text>}
            {refresh.unconfirmed && <MessageBar intent="warning">
              <MessageBarBody role="alert">
                Could not check which datasets Regenerate replaces. Replacing a dataset removes its manual edits.
              </MessageBarBody>
            </MessageBar>}
            {refresh.refreshed.length > 0 && <MessageBar intent="warning">
              <MessageBarBody role="alert">
                Regenerate replaces these datasets in full, including manual edits: {refresh.refreshed.join(', ')}.
                {refresh.regenerated.length > 0 && <Text block>
                  Generating {refresh.regenerated.join(', ')} again makes model calls and can take minutes.
                </Text>}
                {refresh.edited.length > 0 && <Text block>
                  Includes user or unknown-origin data: {refresh.edited.join(', ')}.
                </Text>}
                {refresh.unchecked.length > 0 && <Text block>
                  Could not check existing data for: {refresh.unchecked.join(', ')}.
                </Text>}
              </MessageBarBody>
            </MessageBar>}
            <dl className={styles.previewList}>
              <div className={styles.previewGroup}>
                {objectiveTarget !== null && <>
                  <dt>Objective Target</dt>
                  <dd>{objectiveTarget}</dd>
                  {objectiveScorer !== null && <>
                    <dt>Objective scorer</dt>
                    <dd>{objectiveScorer}</dd>
                  </>}
                </>}
                {adversarialTarget !== null && (
                  <>
                    <dt>Adversarial Target</dt>
                    <dd>{adversarialTarget}</dd>
                  </>
                )}
              </div>
              {techniques && <div className={styles.previewGroup}>
                <dt>Techniques</dt>
                <dd>
                  <div className={styles.previewBadges}>
                    {techniques.baseline && <Badge appearance="outline">baseline</Badge>}
                    {techniques.names.map((name) => (
                      <Badge key={name} appearance="outline">{name}</Badge>
                    ))}
                  </div>
                </dd>
              </div>}
              {techniqueOverride && <div className={styles.previewGroup}>
                <dt>Run-local technique edits</dt>
                <dd><Text>The registered {techniqueOverride.source_name} stays unchanged.</Text>
                  <pre className={styles.techniquePreview} aria-label="Technique edit preview">{JSON.stringify(techniqueOverride.changes, null, 2)}</pre>
                </dd>
              </div>}
              {selectedSeedGroups !== null && <div className={styles.previewGroup}>
                <dt>Datasets</dt>
                <dd>
                  <div className={styles.previewStack}>
                    <Text>
                      {selectedSeedGroups.seed_groups.length === 1
                        ? '1 selected seed group'
                        : `${selectedSeedGroups.seed_groups.length} selected seed groups`}
                    </Text>
                    <SelectedSeedGroupsList selection={selectedSeedGroups} problems={readiness.failure?.selectionProblems} />
                    <Text size={200} className={styles.hint}>
                      Runs these seed groups without dataset limits or filters
                    </Text>
                  </div>
                </dd>
              </div>}
              {datasets && <>
              <div className={styles.previewGroup}>
                <dt>Datasets</dt>
                <dd>
                  <div className={styles.previewStack}>
                    <Text>
                      {datasets.names.length > 0
                        ? datasets.names.join(', ')
                        : 'No datasets declared'}
                    </Text>
                    <Text size={200} className={styles.hint}>
                      {datasets.custom ? 'Custom override' : 'Scenario defaults'}
                      {` - dataset selection limit: ${datasets.sizeLabel}`}
                    </Text>
                  </div>
                </dd>
              </div>
              <div className={styles.previewGroup}>
                <dt>Dataset filters</dt>
                <dd>
                  {datasets.harmCategories.length > 0 || datasets.dataTypes.length > 0 ? (
                    <dl className={styles.parameterPreview}>
                      {datasets.harmCategories.length > 0 && (
                        <div className={styles.parameterPreviewRow}>
                          <dt>Harm categories</dt>
                          <dd>{datasets.harmCategories.join(', ')}</dd>
                        </div>
                      )}
                      {datasets.dataTypes.length > 0 && (
                        <div className={styles.parameterPreviewRow}>
                          <dt>Data types</dt>
                          <dd>{datasets.dataTypes.join(', ')}</dd>
                        </div>
                      )}
                    </dl>
                  ) : (
                    'None'
                  )}
                </dd>
              </div>
              </>}
              <div className={styles.previewGroup}>
                <dt>Parameters</dt>
                <dd>
                  {dynamicParameters.length > 0 || carriedParameters.length > 0 ? (
                    <dl className={styles.parameterPreview}>
                      {dynamicParameters.map((parameter) => (
                        <div className={styles.parameterPreviewRow} key={parameter.name}>
                          <dt>{parameter.name}</dt>
                          <dd>
                            {formatEffectiveParameterPreview(
                              parameter.name,
                              scenarioParamValues[parameter.name],
                              estimate,
                            )}
                          </dd>
                        </div>
                      ))}
                      {carriedParameters.map((parameter) => (
                        <div className={styles.parameterPreviewRow} key={parameter.name}>
                          <dt>{parameter.name}</dt>
                          <dd>{parameter.value}</dd>
                        </div>
                      ))}
                    </dl>
                  ) : (
                    'No scenario-specific parameters'
                  )}
                </dd>
              </div>
            </dl>
            <ScenarioRunEstimateDetails state={estimateState} />
          </DialogContent>
          <DialogActions>
            <Button
              className={styles.touchTarget}
              appearance="secondary"
              disabled={submitting}
              onClick={onCancel}
            >
              Cancel
            </Button>
            <Button
              className={styles.touchTarget}
              appearance="primary"
              disabled={confirmDisabled}
              onClick={onConfirm}
              data-testid="confirm-launch-scenario-btn"
            >
              {submitting ? 'Launching...' : 'Launch scan'}
            </Button>
          </DialogActions>
        </DialogBody>
      </DialogSurface>
    </Dialog>
  )
}
