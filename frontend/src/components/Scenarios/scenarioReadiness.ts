import type { RegisteredScenario, ScenarioConfigurationIssue, ScenarioReadiness } from '@/types'

import {
  type BuildRunRequestResult,
  type LaunchProblem,
  type LaunchProblemField,
  orderedProblems,
  supportsParameter,
} from './scenarioLaunchRequest'

interface ReadinessProblemsInput {
  scenario: RegisteredScenario
  issues: readonly ScenarioConfigurationIssue[]
  /** The selected objective target; an empty one is already reported as "Select a target." */
  targetName: string
  /** Dataset names in the current selection, so an issue about one of them can name it. */
  datasetNames: readonly string[]
  /** Whether the form shows a Datasets section, where an issue about the selected datasets belongs. */
  datasetsShown: boolean
}

/** The form section that owns an issue's role; null when the form has no section for it. */
function issueField(
  scenario: RegisteredScenario,
  issue: ScenarioConfigurationIssue,
  datasetsShown: boolean,
): LaunchProblemField | null {
  if (supportsParameter(scenario, 'scenario_techniques') && scenario.all_techniques.includes(issue.component)) {
    return 'techniques'
  }
  switch (issue.role) {
    case 'objective_target':
      return supportsParameter(scenario, 'objective_target') ? 'target' : null
    case 'objective_scorer':
      return scenario.supports_objective_scorer ? 'scorer' : null
    case 'adversarial_target':
      return scenario.uses_default_adversarial_target ? 'adversarialTarget' : null
    // A scenario that writes its own seed groups writes them with its adversarial target; others name one under Datasets.
    case 'generation_target':
      if (scenario.generates_default_seed_groups) return 'adversarialTarget'
      return datasetsShown ? 'datasets' : null
    case 'datasets':
      return datasetsShown ? 'datasets' : null
    default:
      return null
  }
}

/**
 * The library's readiness issues as launch problems, each placed with the form section of its role. The GUI only
 * places and words them; the library decides what can launch. An issue about one technique or dataset names it.
 */
export function readinessProblems({
  scenario, issues, targetName, datasetNames, datasetsShown,
}: ReadinessProblemsInput): LaunchProblem[] {
  const problems: LaunchProblem[] = []
  const seen = new Set<string>()
  for (const issue of issues) {
    if (issue.role === 'objective_target' && targetName === '') continue
    const named = (scenario.all_techniques.includes(issue.component) || datasetNames.includes(issue.component))
      && !issue.reason.includes(issue.component)
    const message = `${named ? `${issue.component}: ` : ''}${issue.reason} ${issue.remediation}`.trim()
    if (seen.has(message)) continue
    seen.add(message)
    problems.push({ field: issueField(scenario, issue, datasetsShown), message })
  }
  return problems
}

/** The form's own result with the library's readiness problems added, so Launch scan lists them all together. */
export function withReadinessProblems(result: BuildRunRequestResult, problems: readonly LaunchProblem[]): BuildRunRequestResult {
  if (problems.length === 0) return result
  const formProblems = result.ok ? [] : result.problems
  const formMessages = new Set(formProblems.map((problem) => problem.message))
  return {
    ok: false,
    problems: orderedProblems([...formProblems, ...problems.filter((problem) => !formMessages.has(problem.message))]),
  }
}

/**
 * Readiness roles a preset is always held to. A preset names no objective, default adversarial, or generation target,
 * so readiness's issues about those belong to whoever launches it. A benchmark's `adversarial_targets` is a parameter
 * the preset stores, so its issues are the preset's.
 */
const PRESET_ISSUE_ROLES = new Set(['configuration', 'datasets', 'adversarial_targets'])

interface PresetReadinessInput {
  readiness: ScenarioReadiness
  /** The preset's techniques. An issue about one of them, such as its own adversarial target, is the preset's. */
  techniques: readonly string[]
  /** Whether the request named the preset's objective scorer, whose issues are then the preset's too. */
  namesObjectiveScorer: boolean
}

/** Why readiness says a preset's configuration can't launch, one message per issue the preset can fix. */
export function presetReadinessProblems({ readiness, techniques, namesObjectiveScorer }: PresetReadinessInput): string[] {
  return readiness.issues
    .filter((issue) => PRESET_ISSUE_ROLES.has(issue.role) || techniques.includes(issue.component)
      || (namesObjectiveScorer && issue.role === 'objective_scorer'))
    .map((issue) => {
      const named = techniques.includes(issue.component) && !issue.reason.includes(issue.component)
      return `${named ? `${issue.component}: ` : ''}${issue.reason} ${issue.remediation}`.trim()
    })
}
