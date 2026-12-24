import type { RegisteredComponentReference, ScorerInstance } from '@/types'

/** Match full configuration identity; only inherited references can use a different registry alias. */
export function findRegisteredScorer(
  reference: RegisteredComponentReference | null, scorers: ScorerInstance[], inherited = false,
): ScorerInstance | undefined {
  if (!reference) return undefined
  return scorers.find((scorer: ScorerInstance) => scorer.scorer_registry_name === reference.registry_name
    && scorer.identifier.hash === reference.identifier_hash)
    ?? (inherited ? scorers.find((scorer: ScorerInstance) => scorer.identifier.hash === reference.identifier_hash) : undefined)
}

/**
 * Bind a preset's portable scorer name to this deployment's current registration, as a launch does.
 * An unregistered name keeps an empty hash, so it matches no scorer and reads as unavailable.
 */
export function scorerNameReference(
  name: string | null | undefined, scorers: ScorerInstance[],
): RegisteredComponentReference | null {
  if (!name) return null
  const scorer = scorers.find((item: ScorerInstance) => item.scorer_registry_name === name)
  return { registry_name: name, identifier_hash: scorer?.identifier.hash ?? '' }
}

/** A preset's scorer name as a reference readiness can check, or null when no scorer here has the name. */
export function registeredScorerReference(
  name: string | null | undefined, scorers: ScorerInstance[],
): RegisteredComponentReference | null {
  const reference = scorerNameReference(name, scorers)
  return reference?.identifier_hash ? reference : null
}

export function isEligibleChatScorer(scorer: ScorerInstance): boolean {
  return scorer.identifier.scorer_type === 'true_false' && !scorer.chat_scoring_disabled_reason
}

/** Validate automatic last-use references; explicit overrides retain their unavailable-state feedback. */
export function resolveChatScorerReference(
  reference: RegisteredComponentReference | null | undefined, scorers: ScorerInstance[],
): RegisteredComponentReference | null | undefined {
  if (reference == null) return reference
  const scorer = findRegisteredScorer(reference, scorers)
  return scorer && isEligibleChatScorer(scorer) ? reference : undefined
}

const METRIC_LABELS: Record<string, string> = {
  accuracy: 'Accuracy',
  accuracy_standard_error: 'Accuracy std error',
  f1_score: 'F1 score',
  precision: 'Precision',
  recall: 'Recall',
  mean_absolute_error: 'Mean absolute error',
  mae_standard_error: 'MAE std error',
  krippendorff_alpha_combined: 'Combined alpha (humans + trials)',
  krippendorff_alpha_gold_model: 'Gold vs model alpha',
  average_score_time_seconds: 'Average score time',
  num_responses: 'Responses scored',
  num_input_responses: 'Responses supplied',
}

// Shown as percentages. F1 stays on its 0-to-1 scale, like the other scores, and
// standard errors stay raw decimals (as percentages they would need a percentage-points label).
const PERCENT_METRICS = new Set(['precision', 'recall', 'accuracy'])
const METRIC_DESCRIPTIONS: Record<string, string> = {
  precision: 'The share of positive predictions that are correct.',
  recall: 'The share of actual positives detected by the scorer.',
  accuracy: 'The share of evaluated cases scored correctly.',
  f1_score: 'The harmonic mean of precision and recall.',
  mean_absolute_error: 'The average absolute difference from human ratings. Lower is better.',
  krippendorff_alpha_combined: 'Agreement among human raters and all model scoring trials pooled together. '
    + 'Each trial counts as a separate rater, so repeating identical model answers changes the relative weight of '
    + 'model and human ratings and can inflate this value. It is not guaranteed to increase with trial count. '
    + "Use `krippendorff_alpha_gold_model` to compare gold labels with the model's per-response median score.",
  krippendorff_alpha_gold_model: "Krippendorff's alpha between the gold (median human) label and the scorer's median score "
    + "per response. Unlike the combined alpha, more trials with the same answers don't change it.",
  average_score_time_seconds: 'The average seconds per scored item during the recorded evaluation.',
}

export function scorerMetricLabel(name: string): string {
  return METRIC_LABELS[name] ?? name.replace(/_/g, ' ').replace(/^./, (letter: string) => letter.toUpperCase())
}

export function formatScorerMetric(name: string, value: unknown, fallback = 'n/a'): string {
  if (typeof value === 'string') return value
  if (typeof value !== 'number' || !Number.isFinite(value)) return fallback
  if (name === 'average_score_time_seconds') {
    // Older evaluation records default an unmeasured duration to zero.
    return value > 0 ? `${value.toFixed(2)}s` : fallback
  }
  if (PERCENT_METRICS.has(name)) return `${(value * 100).toFixed(2)}%`
  if (name.startsWith('num_')) return String(value)
  return value.toFixed(4)
}

/** Compact comparison values without changing the detailed metric views. */
export function formatScorerComparisonMetric(name: string, value: unknown): string {
  const numeric = scorerComparisonValue(name, value)
  if (numeric === undefined) return 'n/a'
  return PERCENT_METRICS.has(name) ? `${(numeric * 100).toFixed(1)}%` : formatScorerMetric(name, numeric)
}

/** Keep display and sorting consistent about missing and unmeasured values. */
export function scorerComparisonValue(name: string, value: unknown): number | undefined {
  if (typeof value !== 'number' || !Number.isFinite(value)) return undefined
  return name === 'average_score_time_seconds' && value <= 0 ? undefined : value
}

export function scorerMetricDescription(name: string): string {
  return METRIC_DESCRIPTIONS[name] ?? scorerMetricLabel(name)
}

/** Describe the evidence, not the scorer's transport or the type of its target. */
export function scorerEvidenceLabel(scorer: ScorerInstance): string {
  const types = new Set(scorer.scorable_types ?? [])
  const labels: string[] = []
  if (types.has('conversation')) labels.push('Conversation')
  else if (types.has('message')) labels.push('Message')
  else if (types.has('content') || types.has('content_entry')) labels.push('Content')
  if (types.has('trace')) labels.push('Trace')
  if (types.has('surface')) labels.push('Surface')
  const label = labels.join(' / ') || 'n/a'
  return scorer.condition_types?.includes('ToolsCalled') ? `${label} (Tool calls)` : label
}
