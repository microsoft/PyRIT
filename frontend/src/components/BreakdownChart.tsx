import { useId } from 'react'

import { Text } from '@fluentui/react-components'

import { useBreakdownChartStyles } from './BreakdownChart.styles'

const RADIUS = 48
const WIDTH = 16
const SIZE = 2 * RADIUS + WIDTH
/** The space between slices, as a percentage of the ring. */
const GAP = 1
/** The least of the ring a part takes, gap included, so one attack among thousands still shows. */
const MIN_SPAN = 1.75
/** How strongly each further part with the same color is drawn, so they can be told apart. */
const REPEAT_OPACITIES = [1, 0.55, 0.3]

export interface BreakdownPart {
  readonly key: string
  readonly label: string
  readonly count: number
  readonly color: string
}

interface BreakdownChartProps {
  readonly title: string
  readonly total: number
  /** What the total is made of, in the order to show it. Parts with no count are left out. */
  readonly parts: readonly BreakdownPart[]
  /** Shown instead of the parts when there are none. */
  readonly emptyText: string
}

/** A total and what it is made of: a ring for the proportions, and a list with every part's name and count. */
export default function BreakdownChart({ title, total, parts, emptyText }: BreakdownChartProps) {
  const styles = useBreakdownChartStyles()
  const titleId = useId()
  const shown = parts.filter((part: BreakdownPart) => part.count > 0)
  const sum = shown.reduce((result: number, part: BreakdownPart) => result + part.count, 0)
  const spans = shown.map((part: BreakdownPart) => Math.max((part.count / sum) * 100, MIN_SPAN))
  // Widening the smallest parts can pass 100, so every part shrinks to fit and none covers another.
  const scale = 100 / spans.reduce((result: number, span: number) => result + span, 0)
  const slices = shown.map((part: BreakdownPart, index: number) => {
    const start = spans.slice(0, index).reduce((result: number, span: number) => result + span, 0)
    const repeats = shown.slice(0, index).filter((other: BreakdownPart) => other.color === part.color).length
    return {
      ...part,
      start: start * scale,
      length: shown.length === 1 ? 100 : (spans[index] ?? 0) * scale - GAP,
      opacity: REPEAT_OPACITIES[Math.min(repeats, REPEAT_OPACITIES.length - 1)],
    }
  })
  const circle = { cx: SIZE / 2, cy: SIZE / 2, r: RADIUS, fill: 'none', strokeWidth: WIDTH }
  return (
    <div role="group" aria-labelledby={titleId} className={styles.root}>
      <div className={styles.ring}>
        <svg className={styles.svg} viewBox={`0 0 ${SIZE} ${SIZE}`} aria-hidden="true">
          <circle {...circle} className={styles.track} />
          {slices.map((slice: typeof slices[number]) => (
            <circle key={slice.key} {...circle} pathLength={100} strokeDasharray={`${slice.length} ${100 - slice.length}`}
              strokeDashoffset={-slice.start} opacity={slice.opacity} style={{ stroke: slice.color }}>
              <title>{`${slice.label}: ${slice.count.toLocaleString()}`}</title>
            </circle>
          ))}
        </svg>
        <span className={styles.total}>{total.toLocaleString()}</span>
      </div>
      <div className={styles.details}>
        <Text id={titleId} size={400} weight="semibold">{title}</Text>
        {slices.length === 0 ? <Text className={styles.muted}>{emptyText}</Text> : (
          <ul className={styles.list}>
            {slices.map((slice: typeof slices[number]) => (
              <li key={slice.key} className={styles.item}>
                <span aria-hidden="true" className={styles.swatch}
                  style={{ backgroundColor: slice.color, opacity: slice.opacity }} />
                <span className={styles.label}>{slice.label}</span>
                <span className={styles.count}>{slice.count.toLocaleString()}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  )
}
