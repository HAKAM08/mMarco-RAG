import { Fragment, type ReactNode } from 'react'

const inlineMarkup = /(\x60[^\x60\n]+\x60|\*\*[^*\n]+\*\*|__[^_\n]+__|\*[^*\n]+\*|_[^_\n]+_|\[S[1-9][0-9]?\])/g
const fence = /^ {0,3}\x60{3,}[\w+-]*\s*$/
const heading = /^ {0,3}(#{1,6})\s+(.+)$/
const listItem = /^ {0,3}([-+*]|\d+[.)])\s+(.+)$/
const tableRule = /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/
const cells = (line: string) => line.trim().replace(/^\||\|$/g, '').split('|').map(cell => cell.trim())

function inline(text: string, citation?: (id: string) => ReactNode) {
  return text.split(inlineMarkup).map((part, index) => {
    const match = /^\[(S[1-9][0-9]?)\]$/.exec(part)
    if (match && citation) return <Fragment key={index}>{citation(match[1]) ?? part}</Fragment>
    if (part.startsWith('\x60') && part.endsWith('\x60') && part.length > 2) return <code key={index}>{part.slice(1, -1)}</code>
    if (/^(\*\*|__)/.test(part) && part.length > 4 && part.endsWith(part.slice(0, 2))) {
      return <strong key={index}>{part.slice(2, -2)}</strong>
    }
    if (/^[*_]/.test(part) && part.length > 2 && part.endsWith(part[0])) return <em key={index}>{part.slice(1, -1)}</em>
    return <Fragment key={index}>{part}</Fragment>
  })
}

function isTable(lines: string[], index: number) {
  return lines[index].includes('|') && tableRule.test(lines[index + 1] ?? '') &&
    cells(lines[index]).length === cells(lines[index + 1]).length
}

/** Render the supported Markdown subset as React text and elements. There are no links or HTML nodes from input. */
export function AnswerMarkdown({ text, citation }: { text: string; citation?: (id: string) => ReactNode }) {
  const lines = text.replace(/\r\n?/g, '\n').split('\n')
  const nodes: ReactNode[] = []
  for (let index = 0; index < lines.length;) {
    const start = index
    const line = lines[index++]
    if (!line.trim()) continue
    if (fence.test(line)) {
      const code: string[] = []
      while (index < lines.length && !fence.test(lines[index])) code.push(lines[index++])
      if (index < lines.length) index++
      nodes.push(<pre key={start}><code>{code.join('\n')}</code></pre>)
      continue
    }
    const title = heading.exec(line)
    if (title) {
      const Tag = title[1].length === 1 ? 'h3' : title[1].length === 2 ? 'h4' : 'h5'
      nodes.push(<Tag key={start}>{inline(title[2], citation)}</Tag>)
      continue
    }
    if (isTable(lines, start)) {
      const headers = cells(line)
      const rows: string[][] = []
      index++
      while (index < lines.length && lines[index].includes('|')) {
        const row = cells(lines[index])
        if (row.length !== headers.length) break
        rows.push(row)
        index++
      }
      nodes.push(<div key={start} className="table-wrap"><table>
        <thead><tr>{headers.map((cell, column) => <th key={column} scope="col">{inline(cell, citation)}</th>)}</tr></thead>
        <tbody>{rows.map((row, position) => <tr key={position}>
          {row.map((cell, column) => <td key={column}>{inline(cell, citation)}</td>)}
        </tr>)}</tbody>
      </table></div>)
      continue
    }
    const first = listItem.exec(line)
    if (first) {
      const ordered = /^\d/.test(first[1])
      const Tag = ordered ? 'ol' : 'ul'
      const items = [first[2]]
      while (index < lines.length) {
        const next = listItem.exec(lines[index])
        if (!next || /^\d/.test(next[1]) !== ordered) break
        items.push(next[2])
        index++
      }
      nodes.push(<Tag key={start} start={ordered ? Number.parseInt(first[1], 10) : undefined}>
        {items.map((item, position) => <li key={position}>{inline(item, citation)}</li>)}
      </Tag>)
      continue
    }
    const paragraph = [line]
    while (index < lines.length && lines[index].trim() && !fence.test(lines[index]) &&
           !heading.test(lines[index]) && !listItem.test(lines[index]) && !isTable(lines, index)) {
      paragraph.push(lines[index++])
    }
    nodes.push(<p className="excerpt" key={start}>{inline(paragraph.join('\n'), citation)}</p>)
  }
  return <div className="answer-markdown">{nodes}</div>
}
