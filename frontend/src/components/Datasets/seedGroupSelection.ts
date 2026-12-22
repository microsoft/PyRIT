/**
 * The one seed group chosen for a later chat import.
 * Multi-select is a later milestone and must not concatenate independent seed groups.
 */
export interface SeedGroupChoice {
  /** The dataset's name; empty for the seeds stored without one. */
  readonly datasetName: string
  readonly groupId: string
}

export function singleSeedGroupChoice(datasetName: string, groupId: string): SeedGroupChoice {
  return { datasetName, groupId }
}
