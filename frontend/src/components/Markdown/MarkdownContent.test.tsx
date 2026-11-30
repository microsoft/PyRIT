import React from 'react'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router'

import MarkdownContent from './MarkdownContent'

function TestWrapper({ children }: { children: React.ReactNode }) {
  return <FluentProvider theme={webLightTheme}>{children}</FluentProvider>
}

const RAW_IMAGE_HTML = ['<', 'img src=x onerror="alert(1)">'].join('')

describe('MarkdownContent', () => {
  it('renders bold text as a <strong> element', () => {
    render(
      <TestWrapper>
        <MarkdownContent content="Hello **world**" />
      </TestWrapper>,
    )
    const strong = screen.getByText('world')
    expect(strong.tagName).toBe('STRONG')
  })

  it('renders headings with the correct semantic level', () => {
    render(
      <TestWrapper>
        <MarkdownContent content="# Title" />
      </TestWrapper>,
    )
    expect(screen.getByRole('heading', { level: 1, name: 'Title' })).toBeInTheDocument()
  })

  it('renders GitHub-flavored tables via remark-gfm', () => {
    const table = ['| A | B |', '| - | - |', '| 1 | 2 |'].join('\n')
    render(
      <TestWrapper>
        <MarkdownContent content={table} />
      </TestWrapper>,
    )
    expect(screen.getByRole('table')).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: 'A' })).toBeInTheDocument()
  })

  it('opens links in a new tab with a safe rel attribute', () => {
    render(
      <TestWrapper>
        <MarkdownContent content="[docs](https://example.com)" />
      </TestWrapper>,
    )
    const link = screen.getByRole('link', { name: 'docs' })
    expect(link).toHaveAttribute('href', 'https://example.com')
    expect(link).toHaveAttribute('target', '_blank')
    expect(link).toHaveAttribute('rel', 'noopener noreferrer')
  })

  it('escapes embedded raw HTML instead of executing it (XSS guard)', () => {
    render(
      <TestWrapper>
        <MarkdownContent content={`${RAW_IMAGE_HTML}hi`} />
      </TestWrapper>,
    )
    // The image markup must not become a real element; react-markdown escapes it.
    expect(document.querySelector('img')).toBeNull()
    // The raw markup is shown as literal text instead.
    expect(screen.getByText((content: string) => content.includes(`${RAW_IMAGE_HTML}hi`))).toBeInTheDocument()
  })

  it('strips dangerous javascript: link URIs', () => {
    render(
      <TestWrapper>
        <MarkdownContent content="[click](javascript:alert(1))" />
      </TestWrapper>,
    )
    // react-markdown sanitizes the URI to an empty href, so the anchor no
    // longer exposes the "link" role — query by its text instead.
    const link = screen.getByText('click').closest('a')
    expect(link).not.toBeNull()
    expect(link?.getAttribute('href') ?? '').not.toContain('javascript:')
  })

  it('renders inline images as a click-through link, not an auto-loading element', () => {
    render(
      <TestWrapper>
        <MarkdownContent content="![a cat](https://example.com/cat.png)" />
      </TestWrapper>,
    )
    // No image element is emitted, so the untrusted URL is not fetched on render.
    expect(document.querySelector('img')).toBeNull()
    // Instead the operator gets a safe link they can choose to open.
    const link = screen.getByRole('link', { name: 'a cat' })
    expect(link).toHaveAttribute('href', 'https://example.com/cat.png')
    expect(link).toHaveAttribute('target', '_blank')
    expect(link).toHaveAttribute('rel', 'noopener noreferrer')
  })

  it('opens an app path in a new tab when no in-app link resolver is given', () => {
    render(
      <TestWrapper>
        <MarkdownContent content="[attack](/attack/chat/a1)" />
      </TestWrapper>,
    )
    const link = screen.getByRole('link', { name: 'attack' })
    expect(link).toHaveAttribute('href', '/attack/chat/a1')
    expect(link).toHaveAttribute('target', '_blank')
    expect(link).toHaveAttribute('rel', 'noopener noreferrer')
  })

  describe('with an in-app link resolver', () => {
    const appLink = (href: string): string | null => (
      href === '/attack/chat/a1' || href === 'http://localhost/attack/chat/a1' ? '/attack/chat/a1' : null
    )

    function renderWithRouter(content: string) {
      render(
        <MemoryRouter initialEntries={['/']}>
          <Routes>
            <Route path="*" element={<Page content={content} />} />
          </Routes>
        </MemoryRouter>,
        { wrapper: TestWrapper },
      )
    }

    function Page({ content }: { content: string }) {
      return (
        <>
          <main>{useLocation().pathname}</main>
          <MarkdownContent content={content} appLink={appLink} />
        </>
      )
    }

    it('renders a link the resolver maps as a same-tab router link to its path', async () => {
      const user = userEvent.setup()
      renderWithRouter('[attack](http://localhost/attack/chat/a1)')

      const link = screen.getByRole('link', { name: 'attack' })
      expect(link).toHaveAttribute('href', '/attack/chat/a1')
      expect(link).not.toHaveAttribute('target')
      await user.click(link)

      expect(screen.getByRole('main')).toHaveTextContent('/attack/chat/a1')
    })

    it('keeps every link the resolver refuses a new-tab link', () => {
      renderWithRouter('[docs](https://example.com) and [config](/config)')

      for (const name of ['docs', 'config']) {
        const link = screen.getByRole('link', { name })
        expect(link).toHaveAttribute('target', '_blank')
        expect(link).toHaveAttribute('rel', 'noopener noreferrer')
      }
    })

    it('keeps an inline image a new-tab link even when its URL is an app path', () => {
      renderWithRouter('![attack](/attack/chat/a1)')

      const link = screen.getByRole('link', { name: 'attack' })
      expect(link).toHaveAttribute('target', '_blank')
      expect(link).toHaveAttribute('rel', 'noopener noreferrer')
    })
  })
})
