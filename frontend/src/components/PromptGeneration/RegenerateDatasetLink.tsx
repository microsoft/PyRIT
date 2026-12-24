import { Button, Text } from '@fluentui/react-components'
import { ArrowRepeatAllRegular } from '@fluentui/react-icons'
import { Link } from 'react-router'

import { useGenerationRequestFromDataset } from '@/hooks/useGenerationRequestFromDataset'

import { newPromptGenerationRoutePath } from './promptGenerationRoutes'
import { usePromptGenerationStyles } from './PromptGeneration.styles'

interface RegenerateDatasetLinkProps {
  /** The dataset's name; null for the seeds stored without one, which no generator made. */
  readonly datasetName: string | null
  /** Shows the action turned off, as while the dataset reloads. */
  readonly disabled?: boolean
}

/** Links to a pre-filled generation form, shown only for datasets a known generator made. */
export default function RegenerateDatasetLink({ datasetName, disabled = false }: RegenerateDatasetLinkProps) {
  const styles = usePromptGenerationStyles()
  const lookup = useGenerationRequestFromDataset(datasetName)
  if (lookup.error !== null) {
    return (
      <Text size={200} className={styles.muted} data-testid="regenerate-dataset-unavailable">
        Couldn't check whether this dataset can be regenerated: {lookup.error}{' '}
        <Button appearance="transparent" size="small" onClick={lookup.retry}>
          Check again
        </Button>
      </Text>
    )
  }
  if (lookup.source === null) return null
  if (disabled) {
    return (
      <Button className={styles.touchTarget} icon={<ArrowRepeatAllRegular />} disabledFocusable>
        Edit &amp; regenerate
      </Button>
    )
  }
  return (
    <Link
      className={styles.secondaryLink}
      to={newPromptGenerationRoutePath({ generator: lookup.source.generator, ...(datasetName !== null ? { sourceDatasetName: datasetName } : {}) })}
      data-testid="regenerate-dataset-link"
    >
      <ArrowRepeatAllRegular aria-hidden /> Edit &amp; regenerate
    </Link>
  )
}
