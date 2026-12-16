import type { DatasetExampleReference, DatasetExampleSelection } from '@/types'

const NAMED_DATASET_SELECTION_PREFIX = 'dataset:named:'

/** The dataset a browse selection key scopes an example to, or the key itself when it names no dataset. */
function selectionKeyDataset(selectionKey: string): string {
  if (selectionKey.startsWith(NAMED_DATASET_SELECTION_PREFIX)
    && selectionKey.length > NAMED_DATASET_SELECTION_PREFIX.length) {
    return selectionKey.slice(NAMED_DATASET_SELECTION_PREFIX.length)
  }
  return selectionKey === 'dataset:unnamed' ? 'Unnamed seeds' : selectionKey
}

/** One selected example, named by the dataset it was browsed under and its stored id. */
export function selectedExampleIdentity(example: DatasetExampleReference): string {
  return `${selectionKeyDataset(example.selection_key)} · ${example.example_id}`
}

interface SelectedExamplesListProps {
  selection: DatasetExampleSelection
}

/** The exact examples a scan runs, listed read-only so operators can review which ones are meant. */
export default function SelectedExamplesList({ selection }: SelectedExamplesListProps) {
  return (
    <ul aria-label="Selected examples" data-testid="selected-examples-list">
      {selection.examples.map((example) => (
        <li key={JSON.stringify([example.selection_key, example.example_id])}>{selectedExampleIdentity(example)}</li>
      ))}
    </ul>
  )
}
