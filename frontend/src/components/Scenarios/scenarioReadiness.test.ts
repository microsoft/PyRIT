import type { RegisteredScenario, ScenarioConfigurationIssue } from '@/types'

import { readinessProblems, withReadinessProblems } from './scenarioReadiness'

const SCENARIO = {
  scenario_name: 'airt.jailbreak',
  supported_parameter_names: ['objective_target', 'scenario_techniques', 'dataset_config'],
  all_techniques: ['crescendo'],
  supports_objective_scorer: false,
  uses_default_adversarial_target: false,
} as unknown as RegisteredScenario

function issue(role: string, reason: string, component = 'airt.jailbreak'): ScenarioConfigurationIssue {
  return { role, component, reason, remediation: 'Fix it.' }
}

describe('readinessProblems', () => {
  it('keeps issues the form has no field for in the launch list only', () => {
    const problems = readinessProblems({
      scenario: SCENARIO, targetName: 'target-a', datasetNames: ['harmbench'], datasetsShown: true, issues: [
        issue('objective_scorer', 'The scorer cannot judge images.', 'harmbench'),
        issue('adversarial_target', 'Not multi-turn.'),
        issue('scoring_target', 'The judge needs JSON output.'),
      ],
    })

    expect(problems).toEqual([
      { field: null, message: 'harmbench: The scorer cannot judge images. Fix it.' },
      { field: null, message: 'Not multi-turn. Fix it.' },
      { field: null, message: 'The judge needs JSON output. Fix it.' },
    ])
  })

  it('leaves a missing target to the form and drops repeated issues', () => {
    const issues = [issue('configuration', 'Needs crescendo.'), issue('configuration', 'Needs crescendo.')]

    expect(readinessProblems({
      scenario: SCENARIO, targetName: '', datasetNames: [], datasetsShown: true,
      issues: [issue('objective_target', 'No objective target is selected.'), ...issues],
    })).toEqual([{ field: null, message: 'Needs crescendo. Fix it.' }])
  })

  it.each([
    [true, 'datasets'],
    [false, null],
  ])('places a datasets issue at the Datasets section only when the form shows it (%s)', (datasetsShown, field) => {
    expect(readinessProblems({
      scenario: SCENARIO, targetName: 'target-a', datasetNames: ['harmbench'], datasetsShown,
      issues: [issue('datasets', 'No selected technique can use it.', 'harmbench')],
    })).toEqual([{ field, message: 'harmbench: No selected technique can use it. Fix it.' }])
  })
})

describe('withReadinessProblems', () => {
  it('adds readiness problems to the form result without repeating a form problem', () => {
    const result = withReadinessProblems(
      { ok: false, problems: [{ field: 'datasets', message: 'Select a dataset.' }] },
      [{ field: null, message: 'Select a dataset.' }, { field: 'target', message: 'Incompatible target.' }],
    )

    expect(result).toEqual({ ok: false, problems: [
      { field: 'target', message: 'Incompatible target.' },
      { field: 'datasets', message: 'Select a dataset.' },
    ] })
  })

  it('keeps a ready form ready when the library finds no issues', () => {
    const ready = { ok: true as const, request: { scenario_name: 'airt.jailbreak' } }

    expect(withReadinessProblems(ready as never, [])).toBe(ready)
  })
})
