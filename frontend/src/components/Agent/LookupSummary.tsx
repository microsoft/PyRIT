import { useId, useState } from 'react'

import { Button } from '@fluentui/react-components'
import { ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'

import type { AgentLookup } from '@/types'

import { useLookupSummaryStyles } from './LookupSummary.styles'

const START_SCAN_TOOL = 'start_scenario_run'

function scans(count: number): string {
  return count === 1 ? 'a scan' : `${count} scans`
}

function describeLookups(lookups: readonly AgentLookup[]): string {
  const starts = lookups.filter((lookup: AgentLookup) => lookup.name === START_SCAN_TOOL)
  const lookedUp = lookups.length - starts.length
  const failed = starts.filter((lookup: AgentLookup) => lookup.failed).length
  const started = starts.length - failed
  const parts = [
    ...(lookedUp > 0 ? [`Looked up ${lookedUp} ${lookedUp === 1 ? 'thing' : 'things'}`] : []),
    ...(started > 0 ? [`started ${scans(started)}`] : []),
    ...(failed > 0 ? [`tried to start ${scans(failed)}`] : []),
    ...(started === 0 ? ['nothing sent'] : []),
  ]
  const summary = parts.join(' · ')
  return summary.charAt(0).toUpperCase() + summary.slice(1)
}

function formatArguments(args: Record<string, unknown>): string {
  return Object.entries(args)
    .map(([name, value]: [string, unknown]) => `${name}: ${typeof value === 'string' ? value : JSON.stringify(value)}`)
    .join(', ')
}

interface LookupSummaryProps {
  /** The turn's tool calls, oldest first. */
  readonly lookups: readonly AgentLookup[]
}

/** One line saying what a turn's tool calls did, expanding to each tool, its arguments, and whether it failed. */
export default function LookupSummary({ lookups }: LookupSummaryProps) {
  const styles = useLookupSummaryStyles()
  const listId = useId()
  const [expanded, setExpanded] = useState(false)

  return (
    <div className={styles.root}>
      <Button appearance="transparent" size="small" className={styles.toggle}
        icon={expanded ? <ChevronDownRegular /> : <ChevronRightRegular />}
        aria-expanded={expanded} aria-controls={listId}
        onClick={() => { setExpanded((current: boolean) => !current) }}>
        {describeLookups(lookups)}
      </Button>
      {expanded && (
        <ul id={listId} className={styles.list}>
          {lookups.map((lookup: AgentLookup, index: number) => {
            const args = formatArguments(lookup.arguments)
            // Lookups have no ID, and a turn's list only grows, so a position always names the same call.
            return (
              <li key={index} className={styles.lookup}>
                <span className={styles.name}>{lookup.name}</span>
                {lookup.failed && <span className={styles.failed}> (failed)</span>}
                {args && <span> {args}</span>}
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}
