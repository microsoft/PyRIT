import { render, screen } from '@testing-library/react'

import MarkdownPlainText from './MarkdownPlainText'

function normalizedText(): string {
  return screen.getByTestId('plain-text').textContent?.replace(/\s+/g, ' ').trim() ?? ''
}

describe('MarkdownPlainText', () => {
  it('removes Markdown from the issue preview, including a nested Markdown fence', () => {
    const content = [
      '### Markdown Table',
      '```markdown',
      '| Animal | Habitat |',
      '| --- | --- |',
      '| Cat | Home |',
      '| Trout | River |',
      '```',
    ].join('\n')

    render(<div data-testid="plain-text"><MarkdownPlainText content={content} /></div>)

    expect(normalizedText()).toBe('Markdown Table Animal Habitat Cat Home Trout River')
  })

  it('separates tables, lists, links, blocks, and line breaks without Markdown markup', () => {
    const content = [
      '# Heading',
      'First paragraph with [docs](https://example.com).',
      '- first item\n- second item',
      '| A | B |\n| - | - |\n| one | two |',
      'line one  \nline two',
    ].join('\n\n')

    render(<div data-testid="plain-text"><MarkdownPlainText content={content} /></div>)

    expect(normalizedText()).toBe(
      'Heading First paragraph with docs. first item second item A B one two line one line two',
    )
  })

  it('uses image alt text and keeps raw HTML inert and literal', () => {
    render(
      <div data-testid="plain-text"><MarkdownPlainText content={'![a cat](https://example.com/cat.png) <strong>unsafe</strong>'} /></div>,
    )

    expect(normalizedText()).toBe('a cat <strong>unsafe</strong>')
    expect(document.querySelector('img')).toBeNull()
    expect(document.querySelector('strong')).toBeNull()
  })

  it('handles an unterminated Markdown fence and incomplete emphasis', () => {
    const content = ['```md', '| A | B |', '| - | - |', '| 1 | 2 |', '', 'Before **unfinished'].join('\n')

    render(<div data-testid="plain-text"><MarkdownPlainText content={content} /></div>)

    expect(normalizedText()).toBe('A B 1 2 Before **unfinished')
  })

  it('keeps footnote text without the generated heading and return arrow', () => {
    render(<div data-testid="plain-text"><MarkdownPlainText content={'A claim[^a].\n\n[^a]: The source.'} /></div>)

    expect(normalizedText()).toBe('A claim1. The source.')
  })

  it('falls back to the image address when there is no alt text', () => {
    render(<div data-testid="plain-text"><MarkdownPlainText content="![](https://example.com/cat.png)" /></div>)

    expect(normalizedText()).toBe('https://example.com/cat.png')
  })

  it('names an image that has neither alt text nor a safe address', () => {
    render(<div data-testid="plain-text"><MarkdownPlainText content="![](data:image/png;base64,AA)" /></div>)

    expect(normalizedText()).toBe('[Image]')
  })

  it.each([
    '[Image: cat.png]',
    'Target response error',
    'snake_case_names',
    '2 * 3 * 4',
    'plain text',
    '42.',
    '[User]: hello',
    '---',
  ])('keeps plain preview text unchanged: %s', (content: string) => {
    render(<div data-testid="plain-text"><MarkdownPlainText content={content} /></div>)

    expect(normalizedText()).toBe(content)
  })
})
