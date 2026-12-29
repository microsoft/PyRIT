import {
  buildParametersFromForm,
  getInitialFormValues,
  type ParameterFormValue,
} from '@/components/Parameters/parameterForm'
import type {
  Parameter,
  RegisteredScenario,
  ScenarioTechniqueSummary,
  SeedGroupQuery,
} from '@/types'

import { scenarioDynamicParameters } from './scenarioLaunchRequest'

export const BASELINE_TECHNIQUE: ScenarioTechniqueSummary = {
  name: 'baseline',
  description: 'Sends each seed group directly to the target for comparison.',
  tags: ['baseline', 'single_turn'],
}

/** A technique checkbox, including the baseline pseudo-technique the scenario may forbid. */
export interface SelectableTechnique extends ScenarioTechniqueSummary {
  isBaseline: boolean
  disabled: boolean
}

/** The scenario-owned configuration the preset editor collects. */
export interface ScenarioConfigFormState {
  techniques: string[]
  includeBaseline: boolean
  seed_groups: SeedGroupQuery
  scenarioParamValues: Record<string, ParameterFormValue>
}

/** The resolved scenario-owned fields shared by an estimate request, a run request, and a preset. */
export interface ScenarioConfigFields {
  techniques: string[]
  include_baseline: boolean
  seed_groups?: SeedGroupQuery
  scenario_params?: Record<string, unknown>
}

export type BuildScenarioConfigResult =
  | { ok: true; config: ScenarioConfigFields }
  | { ok: false; error: string }

interface TechniqueOptions {
  techniques: ScenarioTechniqueSummary[]
  defaultTechniques: string[]
}

/**
 * Whether a query carries nothing the scenario would not already do. A preset that says
 * nothing about seed groups should stay silent about them.
 */
function seedGroupQueryIsEmpty(query: SeedGroupQuery): boolean {
  return (
    (query.dataset_names ?? []).length === 0 &&
    query.harm_categories == null &&
    query.data_types == null &&
    query.max_seed_groups == null
  )
}

export function uniqueTechniqueOptions(scenario: RegisteredScenario): TechniqueOptions {
  const aggregateNames = new Set(scenario.aggregate_techniques)
  const summariesByName = new Map(
    scenario.technique_summaries.map((summary) => [summary.name, summary]),
  )
  const techniques: ScenarioTechniqueSummary[] = []
  const seen = new Set<string>()
  for (const name of scenario.all_techniques) {
    if (!aggregateNames.has(name) && !seen.has(name)) {
      techniques.push(summariesByName.get(name) ?? { name, description: null, tags: [] })
      seen.add(name)
    }
  }
  const concreteNames = new Set(techniques.map((technique) => technique.name))
  const defaultTechniques = scenario.default_techniques.filter((name) => concreteNames.has(name))
  if (defaultTechniques.length === 0 && concreteNames.has(scenario.default_technique)) {
    defaultTechniques.push(scenario.default_technique)
  }
  return { techniques, defaultTechniques }
}

export function buildSelectableTechniques(
  techniqueOptions: ScenarioTechniqueSummary[],
  isBaselineForbidden: boolean,
): SelectableTechnique[] {
  return [
    { ...BASELINE_TECHNIQUE, isBaseline: true, disabled: isBaselineForbidden },
    ...techniqueOptions.map((technique) => ({ ...technique, isBaseline: false, disabled: false })),
  ]
}

export function initialScenarioConfigState(scenario: RegisteredScenario): ScenarioConfigFormState {
  return {
    techniques: uniqueTechniqueOptions(scenario).defaultTechniques,
    includeBaseline: scenario.baseline_policy !== 'forbidden' && scenario.include_baseline_by_default,
    seed_groups: {},
    scenarioParamValues: getInitialFormValues(scenarioDynamicParameters(scenario)),
  }
}

interface BuildScenarioConfigInput {
  techniques: string[]
  dynamicParameters: Parameter[]
  scenarioParamValues: Record<string, ParameterFormValue>
  seed_groups: SeedGroupQuery
  includeBaseline: boolean
}

/**
 * Resolves the scenario-owned form state into the fields an estimate, a run, or a preset carries.
 * Fields the operator left blank are omitted rather than sent as an empty value, so the scenario's
 * own default still applies downstream.
 */
export function buildScenarioConfig({
  techniques,
  dynamicParameters,
  scenarioParamValues,
  seed_groups: seedGroups,
  includeBaseline,
}: BuildScenarioConfigInput): BuildScenarioConfigResult {
  if (techniques.length === 0) {
    return { ok: false, error: 'Select at least one technique.' }
  }

  let scenarioParams: Record<string, unknown> | null = null
  if (dynamicParameters.length > 0) {
    const result = buildParametersFromForm(dynamicParameters, scenarioParamValues)
    if (!result.ok) {
      return result
    }
    scenarioParams = result.parameters
  }

  const config: ScenarioConfigFields = { techniques, include_baseline: includeBaseline }
  if (!seedGroupQueryIsEmpty(seedGroups)) {
    config.seed_groups = seedGroups
  }
  if (scenarioParams) {
    config.scenario_params = scenarioParams
  }
  return { ok: true, config }
}
