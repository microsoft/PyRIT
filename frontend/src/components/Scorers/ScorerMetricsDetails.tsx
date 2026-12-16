import { Text } from '@fluentui/react-components'

import type { ScorerEvaluationMetrics } from '@/types'
import { formatScorerMetric, scorerMetricLabel } from '@/utils/scorerPresentation'

import { useScorerMetricsDetailsStyles } from './ScorerMetricsDetails.styles'

const COUNT_METRICS = ['num_responses', 'num_input_responses']

interface ScorerMetricsDetailsProps {
  metrics?: ScorerEvaluationMetrics | null
  scoreType?: string | null | undefined
  fallback?: string
}

export default function ScorerMetricsDetails({
  metrics, scoreType, fallback = 'n/a',
}: ScorerMetricsDetailsProps) {
  const styles = useScorerMetricsDetailsStyles()
  if (!metrics) return <Text>{fallback}</Text>
  const { num_responses: scored, num_input_responses: supplied } = metrics
  const coverage = typeof scored === 'number' && typeof supplied === 'number'
    ? `${scored} / ${supplied} scored`
    : undefined
  const full = scoreType === 'float_scale'
    ? ['mean_absolute_error', 'mae_standard_error', 'krippendorff_alpha_combined', 'average_score_time_seconds']
    : ['accuracy', 'accuracy_standard_error', 'f1_score', 'precision', 'recall', 'average_score_time_seconds']
  // Keep the response counts beside the metric they qualify.
  full.splice(1, 0, ...(coverage === undefined ? COUNT_METRICS.filter(name => metrics[name] != null) : ['coverage']))
  const additional = Object.keys(metrics).filter(name => !full.includes(name) && !COUNT_METRICS.includes(name))
  const renderMetric = (name: string) => (
    <div key={name} className={styles.metric} role="group" aria-label={scorerMetricLabel(name)}>
      <Text size={200} className={styles.label}>{scorerMetricLabel(name)}</Text>
      <Text weight="semibold" className={styles.value}>
        {formatScorerMetric(name, name === 'coverage' ? coverage : metrics[name], fallback)}
      </Text>
    </div>
  )
  return (
    <div className={styles.metrics}>
      {[...full, ...additional].map(renderMetric)}
    </div>
  )
}
