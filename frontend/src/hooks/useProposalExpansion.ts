import { useState } from 'react'

/** A manual toggle lasts until the proposal moves into history or is completed. */
export function useProposalExpansion(
  completed: boolean, current: boolean,
): readonly [boolean, (expanded: boolean) => void] {
  const mode = completed ? 'completed' : current ? 'current' : 'compact'
  const [toggle, setToggle] = useState<{ mode: typeof mode; expanded: boolean }>()
  const expanded = toggle?.mode === mode ? toggle.expanded : mode === 'current'
  return [expanded, (next: boolean) => { setToggle({ mode, expanded: next }) }]
}
