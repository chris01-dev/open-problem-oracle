import katex from 'katex'
import 'katex/dist/katex.min.css'
import { Fragment, type ReactNode } from 'react'

const MATH = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\$([^$\n]+?)\$|\\\((.+?)\\\)/g
const INLINE = /\*\*(.+?)\*\*|`([^`]+)`|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>)\]]+)/g

function tex(source: string, display: boolean, key: number): ReactNode {
  let html: string
  try {
    html = katex.renderToString(source, { displayMode: display, throwOnError: false, strict: 'ignore' })
  } catch {
    return <code key={key}>{source}</code>
  }
  const Tag = display ? 'div' : 'span'
  return <Tag key={key} className={display ? 'math-block' : undefined} dangerouslySetInnerHTML={{ __html: html }} />
}

function inline(text: string, keyBase: string): ReactNode[] {
  const out: ReactNode[] = []
  let last = 0
  let n = 0
  for (const m of text.matchAll(INLINE)) {
    if (m.index > last) out.push(text.slice(last, m.index))
    const key = `${keyBase}-${n++}`
    if (m[1] !== undefined) out.push(<strong key={key}>{m[1]}</strong>)
    else if (m[2] !== undefined) out.push(<code key={key}>{m[2]}</code>)
    else if (m[3] !== undefined)
      out.push(
        <a key={key} href={m[4]} target="_blank" rel="noreferrer">
          {m[3]}
        </a>,
      )
    else
      out.push(
        <a key={key} href={m[5]} target="_blank" rel="noreferrer">
          {m[5]}
        </a>,
      )
    last = m.index + m[0].length
  }
  if (last < text.length) out.push(text.slice(last))
  return out
}

function paragraph(text: string, key: number): ReactNode {
  const parts: ReactNode[] = []
  let last = 0
  let n = 0
  for (const m of text.matchAll(MATH)) {
    if (m.index > last) parts.push(...inline(text.slice(last, m.index), `${key}-t${n}`))
    const display = m[1] !== undefined || m[2] !== undefined
    parts.push(tex(m[1] ?? m[2] ?? m[3] ?? m[4], display, n++))
    last = m.index + m[0].length
  }
  if (last < text.length) parts.push(...inline(text.slice(last), `${key}-t${n}`))
  return <p key={key}>{parts.map((p, i) => <Fragment key={i}>{p}</Fragment>)}</p>
}

/** Prose with LaTeX between dollar signs, as problem statements are written. */
export function MathText({ text, className }: { text: string; className?: string }) {
  const blocks = text
    .replace(/\r\n/g, '\n')
    .split(/\n{2,}/)
    .map((b) => b.trim())
    .filter(Boolean)
  return <div className={className ? `prose ${className}` : 'prose'}>{blocks.map(paragraph)}</div>
}

/** One line of text with its LaTeX rendered in place, for titles. */
export function MathLine({ text }: { text: string }) {
  const parts: ReactNode[] = []
  let last = 0
  let n = 0
  for (const m of text.matchAll(MATH)) {
    if (m.index > last) parts.push(text.slice(last, m.index))
    parts.push(tex(m[1] ?? m[2] ?? m[3] ?? m[4], false, n++))
    last = m.index + m[0].length
  }
  if (last < text.length) parts.push(text.slice(last))
  return (
    <>
      {parts.map((p, i) => (
        <Fragment key={i}>{p}</Fragment>
      ))}
    </>
  )
}
