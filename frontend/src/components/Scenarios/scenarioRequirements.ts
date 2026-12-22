import type { ScenarioRequirementsSummary } from '@/types'

/**
 * The roles whose requirements block a run, with the words around each one's descriptions.
 * An unconfigured scenario reports every technique's adversarial chat needs, so that clause names its condition.
 */
const BLOCKING_ROLES: ReadonlyArray<[keyof ScenarioRequirementsSummary, string, string]> = [
  ['seed_group', 'datasets with', ''],
  ['objective_target', 'an objective target with', ''],
  ['objective_scorer', 'an objective scorer with', ''],
  ['adversarial_chat', 'an adversarial chat with', ' (for the techniques that require these)'],
]

function joinPhrases(phrases: string[]): string {
  if (phrases.length <= 1) {
    return phrases[0] ?? ''
  }
  return `${phrases.slice(0, -1).join(', ')} and ${phrases[phrases.length - 1]}`
}

/**
 * Words the library's requirement descriptions into the scenario card's one "Requires" line.
 * The baseline's needs are left out: groups that fail them only stay out of the baseline.
 * Returns null when nothing would block a run.
 */
export function describeScenarioRequirements(requirements: ScenarioRequirementsSummary | undefined): string | null {
  if (!requirements) {
    return null
  }
  const clauses = BLOCKING_ROLES.flatMap(([role, noun, condition]) => {
    const descriptions = requirements[role].map((requirement) => requirement.description)
    return descriptions.length > 0 ? [`${noun} ${joinPhrases(descriptions)}${condition}`] : []
  })
  const techniques = requirements.required_techniques.map((requirement) => requirement.description)
  if (techniques.length > 0) {
    clauses.push(joinPhrases(techniques))
  }
  return clauses.length > 0 ? `${clauses.join('; ')}.` : null
}
