import { useCallback, useEffect, useMemo, useState } from 'react'

import type { ParameterFormValue } from '@/components/Parameters/parameterForm'
import { EMPTY_SOURCE, type ScenarioSourceDraft } from '@/components/Registry/scenarioSource'
import { buildPresetScenarioConfig, configToPresetSettings } from '@/components/ScenarioPresets/scenarioPresetForm'
import {
  initialScenarioConfigState,
  type ScenarioConfigFields,
  type ScenarioConfigFormState,
} from '@/components/Scenarios/scenarioConfigForm'
import type { SuiteScenarioSource } from '@/hooks/useScenarioSuiteMutations'
import { scenariosApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { RegisteredScenario } from '@/types'

/** The chosen scenario in full, with the configuration edited for it so far. */
interface NewScenarioConfiguration {
  readonly scenario: RegisteredScenario
  readonly config: ScenarioConfigFormState
  /** The registered objective scorer name, or null for the scenario default. */
  readonly objectiveScorer: string | null
}

export interface ScenarioSourceDraftState {
  readonly value: ScenarioSourceDraft
  /** Null until the chosen scenario has loaded. */
  readonly configuration: NewScenarioConfiguration | null
  readonly loading: boolean
  readonly loadError: string | null
  /** Loads the chosen scenario again after a failed load. */
  readonly retryLoad: () => void
  /** Why the last Add or Create was refused, until the configuration changes. */
  readonly validationError: string | null
  /** The configuration as it would be saved, or null while it is invalid. */
  readonly estimateRequest: ScenarioConfigFields | null
  /** A saved configuration is picked, or the new scenario's configuration has loaded. */
  readonly complete: boolean
  readonly onChange: (value: ScenarioSourceDraft) => void
  readonly updateConfig: (patch: Partial<ScenarioConfigFormState>) => void
  readonly updateScenarioParam: (parameterName: string, value: ParameterFormValue) => void
  readonly updateObjectiveScorer: (name: string | null) => void
  readonly setDatasetError: (error: string | null) => void
  /**
   * Checks a new scenario's configuration with the scenario editor's rules. Returns the source
   * to add, or null after recording why it can't be added yet.
   */
  readonly resolve: () => SuiteScenarioSource | null
}

interface LoadedConfiguration extends NewScenarioConfiguration {
  readonly scenarioName: string
}

interface LoadFailure {
  readonly scenarioName: string
  readonly error: string
}

/**
 * The scenario chosen in the New preset and Add scenario dialogs. A new scenario starts from
 * its defaults, loaded when it is picked, and every edit stays here until the dialog saves it.
 */
export function useScenarioSourceDraft(): ScenarioSourceDraftState {
  const [value, setValue] = useState<ScenarioSourceDraft>(EMPTY_SOURCE)
  const [loaded, setLoaded] = useState<LoadedConfiguration | null>(null)
  const [loadFailure, setLoadFailure] = useState<LoadFailure | null>(null)
  const [datasetError, setDatasetError] = useState<string | null>(null)
  const [validationError, setValidationError] = useState<string | null>(null)
  const [loadAttempt, setLoadAttempt] = useState(0)
  const { scenarioName } = value

  // The full scenario carries the dataset defaults and limits the configuration starts from.
  useEffect(() => {
    if (!scenarioName) return
    let ignore = false
    scenariosApi.getScenario(scenarioName)
      .then((scenario) => {
        if (ignore) return
        // Picking the scenario still on screen again keeps its edits.
        setLoaded((current) => (current?.scenarioName === scenarioName
          ? current
          : { scenarioName, scenario, config: initialScenarioConfigState(scenario), objectiveScorer: null }))
        setLoadFailure(null)
      })
      .catch((err: unknown) => {
        if (!ignore) setLoadFailure({ scenarioName, error: toApiError(err).detail })
      })
    return () => { ignore = true }
  }, [scenarioName, loadAttempt])

  const configuration = loaded !== null && loaded.scenarioName === scenarioName ? loaded : null
  const loadError = configuration === null && loadFailure?.scenarioName === scenarioName ? loadFailure.error : null
  const built = useMemo(
    () => (configuration ? buildPresetScenarioConfig(configuration.scenario, configuration.config, null) : null),
    [configuration],
  )

  const retryLoad = useCallback((): void => {
    setLoadFailure(null)
    setLoadAttempt((current) => current + 1)
  }, [])

  const onChange = useCallback((next: ScenarioSourceDraft): void => {
    setValue(next)
    setValidationError(null)
  }, [])

  const updateConfig = useCallback((patch: Partial<ScenarioConfigFormState>): void => {
    setLoaded((current) => (current ? { ...current, config: { ...current.config, ...patch } } : current))
    setValidationError(null)
  }, [])

  const updateScenarioParam = useCallback((parameterName: string, paramValue: ParameterFormValue): void => {
    setLoaded((current) => (current
      ? {
        ...current,
        config: {
          ...current.config,
          scenarioParamValues: { ...current.config.scenarioParamValues, [parameterName]: paramValue },
        },
      }
      : current))
    setValidationError(null)
  }, [])

  const updateObjectiveScorer = useCallback((objectiveScorer: string | null): void => {
    setLoaded((current) => (current ? { ...current, objectiveScorer } : current))
    setValidationError(null)
  }, [])

  const resolve = (): SuiteScenarioSource | null => {
    if (value.kind === 'saved') return value.presetName ? { kind: 'saved', presetName: value.presetName } : null
    if (configuration === null || built === null) return null
    if (!built.ok) {
      setValidationError(built.error)
      return null
    }
    if (datasetError) {
      setValidationError(datasetError)
      return null
    }
    return {
      kind: 'new',
      scenarioName,
      settings: configToPresetSettings(
        {
          description: '',
          // Like the scenario editor, a scenario that takes no objective scorer never stores one.
          objectiveScorer: configuration.scenario.supports_objective_scorer ? configuration.objectiveScorer : null,
        },
        built.config,
        { scenario: configuration.scenario, previous: null },
      ),
    }
  }

  return {
    value,
    configuration,
    loading: value.kind === 'new' && scenarioName !== '' && configuration === null && loadError === null,
    loadError,
    retryLoad,
    validationError,
    estimateRequest: built?.ok ? built.config : null,
    complete: value.kind === 'saved' ? value.presetName !== '' : configuration !== null,
    onChange,
    updateConfig,
    updateScenarioParam,
    updateObjectiveScorer,
    setDatasetError,
    resolve,
  }
}
