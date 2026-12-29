import { render, screen } from '@testing-library/react'

import MarkdownPreview from './MarkdownPreview'

describe('MarkdownPreview', () => {
  it('formats text and keeps only elements a button may contain', () => {
    const { container } = render(
      <button type="button">
        <MarkdownPreview content={'# Scope\n\n**Web** and `api`\n\n1. First\n2. Second'} />
      </button>,
    )
    expect(screen.getByText('Web').tagName).toBe('STRONG')
    expect(screen.getByText('api').tagName).toBe('CODE')
    expect(screen.getByRole('button')).toHaveTextContent('Scope Web and api First Second')
    expect(container.querySelector('p, h1, ol, li')).toBeNull()
  })

  it('shows the text of links, tables, and images, and shows raw HTML as text', () => {
    const { container } = render(
      <MarkdownPreview content={'[plan](https://example.com) ![logo](https://example.com/x.png) ![](https://example.com/y.png)\n\n| A | B |\n| - | - |\n| 1 | 2 |\n\n<b>raw</b>'} />,
    )
    expect(container).toHaveTextContent('plan logo https://example.com/y.png A B 1 2 <b>raw</b>')
    expect(container.querySelector('a, img, table, b')).toBeNull()
  })
})
