import { useMemo, useRef } from 'react'
import { useSearchParams } from 'react-router-dom'
import ObsidianNote, { splitFrontmatter } from './ObsidianNote'

type Chapter = { label: string; title: string; cards: string[] }

// 依標題層級切開；略過程式碼區塊裡的 #
function splitAt(md: string, heading: RegExp): string[] {
  const parts: string[][] = [[]]
  let fence = false
  for (const line of md.split('\n')) {
    if (/^\s*(```|~~~)/.test(line)) fence = !fence
    if (!fence && heading.test(line)) parts.push([])
    parts[parts.length - 1].push(line)
  }
  return parts.map((p) => p.join('\n').trim()).filter(Boolean)
}

const tabLabel = (title: string) =>
  title.replace(/^(?:[一二三四五六七八九十]+、|附[一二三]?[：:])\s*/, '').replace(/\s*[（(：:].*$/, '')

// Obsidian 螢光筆 ==重點==
const highlight = (md: string) => md.replace(/==(?=\S)([^=\n]+?)(?<=\S)==/g, '<mark>$1</mark>')

/** 每節附「重點框＋可展開分析」的長筆記才分區；其他筆記回傳 null，維持單頁閱讀 */
export function noteChapters(src: string): Chapter[] | null {
  const body = splitFrontmatter(src).body
  const parts = splitAt(body, /^# /)
  if (parts.filter((p) => p.startsWith('# ')).length < 3 || (body.match(/^<details>/gm)?.length ?? 0) < 3) return null
  const chapters = parts.map((part) => {
    const title = /^# (.+)/.exec(part)?.[1].trim() ?? ''
    const cards = splitAt(title ? part.replace(/^# .+\n?/, '') : part, /^## /)
    return { label: tabLabel(title), title, cards }
  })
  // 開頭摘要與緊接的短章節合成「總覽」，左右並排
  const [intro, first] = chapters
  if (!intro.title) {
    intro.label = '總覽'
    if (first.cards.length === 1 && !first.cards[0].startsWith('## ')) {
      intro.cards.push(`## ${first.title}\n\n${first.cards[0]}`)
      chapters.splice(1, 1)
    }
  }
  return chapters
}

const DETAIL = /<details>\s*<summary>詳細分析<\/summary>([\s\S]*?)<\/details>/

// 「## 標題 / 重點框 / 圖 / 詳細分析」→ 左側清單項目與右側內容
function parseSection(md: string) {
  return {
    title: /^## (.+)/.exec(md)?.[1].trim() ?? '',
    takeaway: /^> \[!tip\]\s*(.+)/m.exec(md)?.[1].trim() ?? '',
    head: md.replace(DETAIL, '').trim(),
    detail: DETAIL.exec(md)?.[1].trim() ?? '',
  }
}

export default function NoteSections({ chapters, imageMd }: { chapters: Chapter[]; imageMd: (md: string) => string }) {
  const [params, setParams] = useSearchParams()
  const root = useRef<HTMLDivElement>(null)
  const pane = useRef<HTMLElement>(null)
  const at = (name: string, length: number) => Math.min(Math.max(Math.trunc(Number(params.get(name))) || 0, 0), length - 1)
  const index = at('sec', chapters.length)
  const chapter = chapters[index]
  const cards = useMemo(() => chapter.cards.map((md) => highlight(imageMd(md))), [chapter, imageMd])
  const sections = useMemo(() => cards.length > 1 && cards.every((md) => DETAIL.test(md)) ? cards.map(parseSection) : null, [cards])
  const part = at('part', cards.length)
  const section = sections?.[part]

  function open(sec: number, nextPart = 0) {
    const next = new URLSearchParams(params)
    for (const [key, value] of [['sec', sec], ['part', nextPart]] as const) {
      if (value) next.set(key, String(value))
      else next.delete(key)
    }
    setParams(next, { replace: true, preventScrollReset: true })
    // 單欄版面的清單在內容上方，選節後直接帶到內容
    const stacked = sec === index && window.matchMedia('(max-width: 900px)').matches
    const target = stacked ? pane.current : root.current
    if (target && (stacked || target.getBoundingClientRect().top < 0)) target.scrollIntoView()
  }

  return (
    <div className="note-sections" ref={root}>
      <nav className="note-tabs" aria-label="筆記分區">
        {chapters.map((c, i) => (
          <button key={c.title || c.label} aria-current={i === index ? 'true' : undefined} onClick={() => open(i)}>{c.label}</button>
        ))}
      </nav>
      {chapter.title && <h2 className="note-chapter">{chapter.title}</h2>}
      {sections && section ? (
        <div className="note-split">
          <nav className="note-list" aria-label={`${chapter.label}各節`}>
            {sections.map((s, i) => (
              <button key={s.title} aria-current={i === part ? 'true' : undefined} onClick={() => open(index, i)}>
                <strong>{s.title}</strong>
                {s.takeaway && <span>{s.takeaway}</span>}
              </button>
            ))}
          </nav>
          <article className="panel note-card note-pane" ref={pane} key={`${index}-${part}`}>
            <div className="note-pane-head"><ObsidianNote src={section.head} meta={false} /></div>
            <ObsidianNote src={section.detail} meta={false} />
            {part + 1 < sections.length && (
              <button className="link-btn note-next" onClick={() => open(index, part + 1)}>下一節：{sections[part + 1].title}</button>
            )}
          </article>
        </div>
      ) : (
        <div className={`note-cards${cards.length === 1 ? ' is-single' : ''}`} key={index}>
          {cards.map((md, i) => <article className="panel note-card" key={i}><ObsidianNote src={md} meta={false} /></article>)}
        </div>
      )}
    </div>
  )
}
