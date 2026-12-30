import type { ReactNode } from 'react'

import Markdown from 'react-markdown'
import type { Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'

import { useMarkdownPreviewStyles } from './MarkdownPreview.styles'

/** Shows a block of the source as a styled span, since a control can't contain paragraphs or lists. */
function previewPart(slot: keyof ReturnType<typeof useMarkdownPreviewStyles>) {
  return function PreviewPart({ children }: { children?: ReactNode }) {
    return <span className={useMarkdownPreviewStyles()[slot]}>{children}</span>
  }
}

const Block = previewPart('block')

const PREVIEW_COMPONENTS: Components = {
  p: Block,
  h1: Block,
  h2: Block,
  h3: Block,
  h4: Block,
  h5: Block,
  h6: Block,
  ol: previewPart('numbers'),
  ul: previewPart('bullets'),
  li: previewPart('item'),
  img: ({ src, alt }) => <span>{alt || src}</span>,
}

const PREVIEW_ELEMENTS = [...Object.keys(PREVIEW_COMPONENTS), 'strong', 'em', 'del', 'code']
const REMARK_PLUGINS = [remarkGfm]

interface MarkdownPreviewProps {
  /** Raw Markdown source. Treated as UNTRUSTED. */
  readonly content: string
}

/**
 * Markdown for a card or row that is itself a control: text formatting and lists. Headings, links, tables,
 * and code blocks show only their text, and images their description, so nothing inside is clickable. Use
 * `MarkdownContent` for the full text.
 */
export default function MarkdownPreview({ content }: MarkdownPreviewProps) {
  const styles = useMarkdownPreviewStyles()
  return (
    <span className={styles.root}>
      <Markdown remarkPlugins={REMARK_PLUGINS} components={PREVIEW_COMPONENTS} allowedElements={PREVIEW_ELEMENTS}
        unwrapDisallowed>
        {content}
      </Markdown>
    </span>
  )
}
