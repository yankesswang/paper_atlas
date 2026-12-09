import { useEffect, useRef } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { ArrowsLeftRight, ArrowSquareOut, CaretLeft, CaretRight, X } from '@phosphor-icons/react'
import { getPaper, type KPaperEdge } from '../api/client'
import { relLabel, REL_COLOR_IDX, shortTitle } from './knowledge'
import { useChartTokens } from '../theme'
import ObsidianNote from './ObsidianNote'
import { PaperMeta, paperHref } from './PaperCard'
import { ErrorState, TextSkeleton } from './ui'

/* 雙欄對照:主欄是目前這篇的筆記,右欄是被點開的關聯論文。
   上方先講「兩篇的關係」(類型、合看洞見、成立條件、雙方原文證據),再接對方完整筆記。 */

export type CompareItem = {
  key: string            // "<conf>:<id>"
  conf: string
  pid: string
  title: string
  title_zh?: string
  edge?: KPaperEdge      // 已驗證的知識網關係
  sim?: number           // 只有向量相似時的分數
}

const evLoc = (section?: string, page?: number | null) =>
  [section === 'abstract/insight' ? '摘要' : (section ?? '').slice(0, 28), page ? `p.${page}` : '']
    .filter(Boolean).join(' · ')

export default function ComparePane({ meKey, item, items, onSelect, onClose }: {
  meKey: string
  item: CompareItem
  items: CompareItem[]
  onSelect: (key: string) => void
  onClose: () => void
}) {
  const nav = useNavigate()
  const cat = useChartTokens().cat
  const box = useRef<HTMLElement>(null)
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['paper', item.conf, item.pid], queryFn: () => getPaper(item.conf, item.pid),
  })
  useEffect(() => { box.current?.scrollTo({ top: 0 }) }, [item.key])

  const idx = items.findIndex((x) => x.key === item.key)
  const step = (d: number) => {
    if (!items.length) return
    const n = items[(Math.max(idx, 0) + d + items.length) % items.length]
    onSelect(n.key)
  }
  const e = item.edge
  // 邊的 A 端 = source。目前這篇是 source 時,證據 A 是「本篇」
  const mine = e && (e.outgoing ? { t: e.evidence_a, loc: evLoc(e.section_a, e.page_a) } : { t: e.evidence_b, loc: evLoc(e.section_b, e.page_b) })
  const theirs = e && (e.outgoing ? { t: e.evidence_b, loc: evLoc(e.section_b, e.page_b) } : { t: e.evidence_a, loc: evLoc(e.section_a, e.page_a) })
  const otherHref = paperHref(item.conf, item.pid)

  return (
    <aside className="cmp" ref={box} aria-label="對照筆記">
      <div className="cmp-bar">
        <button className="icon-btn" onClick={() => step(-1)} disabled={items.length < 2} aria-label="上一條關聯" title="上一條 ( [ )">
          <CaretLeft size={16} />
        </button>
        <select className="cmp-jump" value={item.key} onChange={(ev) => onSelect(ev.target.value)} aria-label="跳到其他關聯">
          {idx < 0 && <option value={item.key}>{item.title_zh || shortTitle(item.title)}</option>}
          {items.map((x, i) => (
            <option key={x.key} value={x.key}>
              {i + 1}/{items.length} · {x.edge ? relLabel(x.edge.relation, x.edge.outgoing) : '相似'} · {x.title_zh || shortTitle(x.title)}
            </option>
          ))}
        </select>
        <button className="icon-btn" onClick={() => step(1)} disabled={items.length < 2} aria-label="下一條關聯" title="下一條 ( ] )">
          <CaretRight size={16} />
        </button>
        <span className="cmp-bar-gap" />
        <button className="icon-btn" title="互換:把這篇當主頁,原本那篇移到右欄"
          onClick={() => nav(`${otherHref}?link=${encodeURIComponent(meKey)}`)} aria-label="互換兩欄">
          <ArrowsLeftRight size={16} />
        </button>
        <Link className="icon-btn" to={otherHref} title="開成主頁" aria-label="開成主頁"><ArrowSquareOut size={16} /></Link>
        <button className="icon-btn" onClick={onClose} title="關閉 (Esc)" aria-label="關閉對照"><X size={16} /></button>
      </div>

      {e ? (
        <section className="cmp-rel" style={{ ['--rel' as string]: cat[REL_COLOR_IDX[e.relation] ?? 3] }}>
          <div className="cmp-rel-type">
            <span className="cmp-rel-chip">{relLabel(e.relation, e.outgoing)}</span>
            {e.confidence != null && <span className="cmp-dim">信心 {Math.round(e.confidence * 100)}%</span>}
          </div>
          {e.insight && <p className="cmp-insight">{e.insight}</p>}
          {e.conditions.length > 0 && (
            <ul className="cmp-cond">{e.conditions.map((c, i) => <li key={i}>{c}</li>)}</ul>
          )}
          {(mine?.t || theirs?.t) && (
            <details className="cmp-ev">
              <summary>原文證據</summary>
              {mine?.t && <blockquote><b>本篇</b>{mine.loc && <span className="cmp-dim"> · {mine.loc}</span>}<br />{mine.t}</blockquote>}
              {theirs?.t && <blockquote><b>對方</b>{theirs.loc && <span className="cmp-dim"> · {theirs.loc}</span>}<br />{theirs.t}</blockquote>}
            </details>
          )}
        </section>
      ) : item.sim != null ? (
        <section className="cmp-rel cmp-rel-plain">
          <span className="cmp-dim">向量相似 {item.sim.toFixed(2)} · 尚無已驗證的關係,僅供對照</span>
        </section>
      ) : null}

      {isLoading && <TextSkeleton lines={10} />}
      {error && <ErrorState error={error} onRetry={() => refetch()} />}
      {data && (
        <>
          <header className="cmp-head">
            <PaperMeta venue={data.venue} type={data.type} topic={data.category || data.topic} note={!!data.note_md} />
            <h2><Link to={otherHref}>{data.title_zh || data.title}</Link></h2>
            {data.title_zh && <p className="paper-en">{data.title}</p>}
          </header>
          {data.note_md ? <ObsidianNote src={data.note_md} />
            : data.abstract ? <p className="abstract">{data.abstract}</p>
            : <p className="cmp-dim">這篇還沒有筆記或摘要。</p>}
        </>
      )}
    </aside>
  )
}
