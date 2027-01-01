import { memo } from 'react'
import type { ComponentPropsWithoutRef } from 'react'

import Markdown from 'react-markdown'
import type { Components, Options } from 'react-markdown'
import remarkGfm from 'remark-gfm'

interface MarkdownPlainTextProps {
  /** Raw Markdown source. Treated as UNTRUSTED — may be model-generated. */
  content: string
}

// The parser adds a "Footnotes" heading and return arrows that the source does not have.
const FOOTNOTE_OPTIONS = { footnoteLabel: ' ', footnoteBackContent: ' ' }

interface ParsedNode {
  type: string
  tagName?: string
  value?: string
  children?: ParsedNode[]
}

// Every other element is unwrapped to its text.
const PLAIN_TEXT_ELEMENTS = ['code', 'img']
const REMARK_PLUGINS = [remarkGfm]
const MARKDOWN_FENCE_CLASS = /^language-(?:markdown|md)$/i

function hasText(node: ParsedNode): boolean {
  return node.tagName === 'img' || Boolean(node.value?.trim()) || Boolean(node.children?.some(hasText))
}

// Short replies such as `42.` parse as markup with no text, so they are shown as written.
const REHYPE_PLUGINS: NonNullable<Options['rehypePlugins']> = [
  () => (tree: ParsedNode, file: { toString(): string }) => {
    if (!hasText(tree)) tree.children = [{ type: 'text', value: file.toString() }]
  },
]

// A fence tagged as Markdown holds markup too, so its text is parsed again.
function PlainTextCode({ children, className }: ComponentPropsWithoutRef<'code'>) {
  return typeof children === 'string' && MARKDOWN_FENCE_CLASS.test(className ?? '')
    ? <MarkdownPlainText content={children} />
    : <>{children}</>
}

const PLAIN_TEXT_COMPONENTS: Components = {
  code: PlainTextCode,
  img: ({ src, alt }) => <>{alt || src || '[Image]'}</>,
}

/** Renders the text of Markdown source without its markup, for one-line previews. Raw HTML stays literal text. */
function MarkdownPlainText({ content }: MarkdownPlainTextProps) {
  return (
    <Markdown
      allowedElements={PLAIN_TEXT_ELEMENTS}
      components={PLAIN_TEXT_COMPONENTS}
      remarkPlugins={REMARK_PLUGINS}
      remarkRehypeOptions={FOOTNOTE_OPTIONS}
      rehypePlugins={REHYPE_PLUGINS}
      unwrapDisallowed
    >
      {content}
    </Markdown>
  )
}

export default memo(MarkdownPlainText)
