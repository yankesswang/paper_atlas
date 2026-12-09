import { useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import MarkdownMath from './MarkdownMath'
import { getNoteIndex } from '../api/client'

/* Obsidian 筆記 → 網頁:
   - YAML frontmatter 拆出來,改顯示成 meta 列 + tag 標籤(不再以原始文字出現在正文)
   - ![[檔名]] 嵌圖 → /figs/<檔名>
   - [[wiki 連結]] → 有對應筆記/主題時變成站內連結(點擊走 router),否則純文字
   - > [!warning] 等 callout → 帶類別的 blockquote(由 MarkdownMath 的 callout 後處理上色) */

type Front = Record<string, string | string[]>

function splitFrontmatter(src: string): { fm: Front; body: string } {
  const m = src.match(/^---\n([\s\S]*?)\n---\n?/)
  if (!m) return { fm: {}, body: src }
  const fm: Front = {}
  let listKey = ''
  for (const ln of m[1].split('\n')) {
    const item = ln.match(/^\s+-\s+(.*)$/)
    if (item && listKey) {
      ;(fm[listKey] as string[]).push(item[1].replace(/^"|"$/g, ''))
      continue
    }
    const kv = ln.match(/^([\w-]+):\s*(.*)$/)
    if (!kv) continue
    listKey = ''
    if (kv[2] === '') {
      listKey = kv[1]
      fm[kv[1]] = []
    } else {
      fm[kv[1]] = kv[2].replace(/^"|"$/g, '')
    }
  }
  return { fm, body: src.slice(m[0].length) }
}

function obsidianToMd(body: string, index: Record<string, string>): string {
  return body
    .replace(/\[\[([^\]]*?)\\\|([^\]]*)\]\]/g, '[[$1|$2]]')   // 表格內的 [[a\|b]](只在 wikilink 內還原)
    .replace(/!\[\[([^\]|]+)(?:\|[^\]]*)?\]\]/g, (_, name: string) =>
      `![${name}](/figs/${encodeURIComponent(name.trim())})`)
    .replace(/(?<!!)\[\[([^\]|]+)(?:\|([^\]]*))?\]\]/g, (_, target: string, label?: string) => {
      const text = (label || target).replace(/[[\]]/g, '')
      const href = index[target.trim()]
      return href ? `[${text}](${encodeURI(href)})` : text
    })
}

const asList = (v: string | string[] | undefined) => (Array.isArray(v) ? v : v ? [v] : [])

export default function ObsidianNote({ src }: { src: string }) {
  const nav = useNavigate()
  const { data: index } = useQuery({ queryKey: ['note-index'], queryFn: getNoteIndex, staleTime: 5 * 60_000 })
  const { fm, body } = splitFrontmatter(src)
  const tags = asList(fm.tags)
  const domains = asList(fm.domains)
  const provisional = fm.tag_status === 'provisional'
  const meta = [fm.source, fm.date, fm.authors, fm.sector].filter(Boolean) as string[]
  return (
    <div className="obs-note" onClick={(e) => {
      // 站內 [[wikilink]] 走 SPA router,不整頁重載
      const a = (e.target as HTMLElement).closest('a')
      const href = a?.getAttribute('href') ?? ''
      if (href.startsWith('/') && !href.startsWith('//') && !e.metaKey && !e.ctrlKey) {
        e.preventDefault()
        nav(decodeURI(href))
      }
    }}>
      {(meta.length > 0 || tags.length > 0) && (
        <div className="obs-meta">
          {meta.length > 0 && <div className="obs-meta-line">{meta.join(' · ')}</div>}
          {(domains.length > 0 || tags.length > 0) && (
            <div className="obs-tags">
              {domains.map((d) => <span key={`d-${d}`} className="tag tag-acc">{d}</span>)}
              {tags.map((x) => <span key={`t-${x}`} className="tag">#{x}</span>)}
              {provisional && <span className="tag tag-hl" title="tag pool 尚未正式遷移、門檻未校準">暫定 tag</span>}
            </div>
          )}
        </div>
      )}
      <MarkdownMath src={obsidianToMd(body, index ?? {})} />
    </div>
  )
}
