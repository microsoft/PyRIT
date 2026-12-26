import { Text } from '@fluentui/react-components'

import type { SeedGroupSelectionEntry, SeedGroupSelectionProblem } from '@/types'

import { useSelectedSeedGroupsListStyles } from './SelectedSeedGroupsList.styles'

interface SeedGroupTurn {
  role?: string
  text?: string | null
  media?: { data_type?: string }[]
}

/** One turn of a typed seed group in a line, with its files named by kind. */
function turnSummary({ role = 'user', text, media = [] }: SeedGroupTurn): string {
  const files = media.map((item) => (item.data_type === 'image_path' ? '[image]' : '[audio]'))
  return `${role}: ${[...(text ? [text] : []), ...files].join(' ')}`
}

function SeedGroupEntry({ entry }: { entry: SeedGroupSelectionEntry }) {
  if (!('objective' in entry)) return <>{`${entry.dataset_name ?? 'Unnamed seeds'} \u00b7 ${entry.group_id}`}</>
  const turns = (entry.turns ?? []).filter((turn): turn is SeedGroupTurn => typeof turn === 'object' && turn !== null)
  return (
    <>
      {entry.objective}
      {turns.map((turn, index) => <Text key={index} block size={200}>{turnSummary(turn)}</Text>)}
    </>
  )
}

interface SelectedSeedGroupsListProps {
  selection: readonly SeedGroupSelectionEntry[]
  /** Entries the server can't use, each marked on its row. */
  problems?: readonly SeedGroupSelectionProblem[] | undefined
}

/** The exact seed groups a scan runs, listed read-only so operators can review which ones are meant. */
export default function SelectedSeedGroupsList({ selection, problems = [] }: SelectedSeedGroupsListProps) {
  const styles = useSelectedSeedGroupsListStyles()
  return (
    <div className={styles.scroll} role="region" aria-label="Selected seed groups" tabIndex={0}>
      <ul>
        {selection.map((entry, index) => (
          <li key={index}>
            <SeedGroupEntry entry={entry} />
            {problems.filter((problem) => problem.index === index).map((problem) => (
              <Text key={problem.detail} block className={styles.problem}>{problem.detail}</Text>
            ))}
          </li>
        ))}
      </ul>
    </div>
  )
}
