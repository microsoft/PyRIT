import { render, screen, within } from '@testing-library/react'

import BreakdownChart, { type BreakdownPart } from './BreakdownChart'

const PARTS: BreakdownPart[] = [
  { key: 'critical', label: 'Critical', count: 1, color: 'red' },
  { key: 'important', label: 'Important', count: 1998, color: 'orange' },
  { key: 'moderate', label: 'Moderate', count: 1, color: 'orange' },
  { key: 'low', label: 'Low', count: 0, color: 'gray' },
]

function slices(container: HTMLElement): SVGCircleElement[] {
  return [...container.querySelectorAll<SVGCircleElement>('circle[stroke-dasharray]')]
}

describe('BreakdownChart', () => {
  it('names the total and lists each part that has a count, in order', () => {
    render(<BreakdownChart title="Findings" total={2000} parts={PARTS} emptyText="None" />)
    const chart = screen.getByRole('group', { name: 'Findings' })
    expect(within(chart).getByText((2000).toLocaleString())).toBeInTheDocument()
    expect(within(chart).getAllByRole('listitem').map((item: HTMLElement) => item.textContent)).toEqual([
      'Critical1', `Important${(1998).toLocaleString()}`, 'Moderate1',
    ])
  })

  it('draws every part where no other covers it, even one among thousands', () => {
    const { container } = render(<BreakdownChart title="Findings" total={2000} parts={PARTS} emptyText="None" />)
    const drawn = slices(container).map((slice: SVGCircleElement) => {
      const start = -Number.parseFloat(slice.getAttribute('stroke-dashoffset') ?? '')
      const length = Number.parseFloat(slice.getAttribute('stroke-dasharray') ?? '')
      return { start, length, end: start + length }
    })
    expect(drawn).toHaveLength(3)
    for (const [index, slice] of drawn.entries()) {
      expect(slice.length).toBeGreaterThan(0.5)
      expect(slice.end).toBeLessThan(drawn[index + 1]?.start ?? 100)
    }
  })

  it('tells apart parts that share a color', () => {
    const { container } = render(<BreakdownChart title="Findings" total={2000} parts={PARTS} emptyText="None" />)
    const drawn = slices(container)
    expect(drawn[1]?.getAttribute('opacity')).toBe('1')
    expect(drawn[2]?.getAttribute('opacity')).toBe('0.55')
  })

  it('closes the ring when there is only one part', () => {
    const { container } = render(<BreakdownChart title="Runs" total={3} emptyText="None"
      parts={[{ key: 'completed', label: 'Completed', count: 3, color: 'green' }]} />)
    expect(slices(container)[0]).toHaveAttribute('stroke-dasharray', '100 0')
  })

  it('shows the hint when nothing is counted', () => {
    const { container } = render(<BreakdownChart title="Runs" total={0} parts={[]} emptyText="No runs yet" />)
    expect(screen.getByText('No runs yet')).toBeInTheDocument()
    expect(screen.queryByRole('list')).not.toBeInTheDocument()
    expect(slices(container)).toHaveLength(0)
  })
})
