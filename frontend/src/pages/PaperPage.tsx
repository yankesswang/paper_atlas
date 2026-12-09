import { useEffect, useMemo, useRef, useState } from 'react'
import { useParams, useNavigate, useSearchParams, Link } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import ComparePane, { type CompareItem } from '../components/ComparePane'
import { ArrowLeft, ArrowUpRight, CaretDown, DotsThree, FilePdf, Graph, Lightbulb, NotePencil, TextAlignLeft } from '@phosphor-icons/react'
import { getPaper, getPaperLinks, topicHref } from '../api/client'
import { relLabel, REL_COLOR_IDX, shortTitle } from '../components/knowledge'
import { useChartTokens } from '../theme'
import MarkdownMath from '../components/MarkdownMath'
import ObsidianNote from '../components/ObsidianNote'
import PaperNoteGenerator from '../components/PaperNoteGenerator'
import { PaperMeta } from '../components/PaperCard'
import { Empty, ErrorState, TextSkeleton } from '../components/ui'
import { NotePanel, PaperLibraryActions, useLibraryItem } from '../components/library'

export default function PaperPage() {
  const { conf = '', id = '' } = useParams()
  const nav = useNavigate()
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['paper', conf, id], queryFn: () => getPaper(conf, id),
    staleTime: 0, refetchOnWindowFocus: true,
  })
  const mine = useLibraryItem(data ? { conf, id } : null)
  const links = useQuery({ queryKey: ['paper-links', conf, id], queryFn: () => getPaperLinks(conf, id) })
  const cat = useChartTokens().cat
  const [showPdf, setShowPdf] = useState(true)
  const actions = useRef<HTMLDetailsElement>(null)
  const qc = useQueryClient()
  const [sp, setSp] = useSearchParams()
  const linkKey = sp.get('link')
  const meKey = `${conf}:${id}`

  // 對照清單:已驗證關係在前(依後端排序),再接向量相似(去重)
  const items = useMemo<CompareItem[]>(() => {
    // 同一對論文可能有兩條邊(A→B、B→A)→ 每篇只列一次,保留排序在前(有筆記、信心高)的那條
    const out: CompareItem[] = []
    const seen = new Set<string>()
    for (const e of links.data?.edges ?? []) {
      if (seen.has(e.other.id)) continue
      seen.add(e.other.id)
      out.push({ key: e.other.id, conf: e.other.conf, pid: e.other.pid, title: e.other.title, title_zh: e.other.title_zh, edge: e })
    }
    for (const r of data?.related ?? []) {
      const key = `${r.conf}:${r.id}`
      if (!seen.has(key)) {
        seen.add(key)
        out.push({ key, conf: r.conf, pid: String(r.id), title: r.title, title_zh: r.title_zh, sim: r.score })
      }
    }
    return out
  }, [links.data, data?.related])
  const current = useMemo<CompareItem | null>(() => {
    if (!linkKey) return null
    const hit = items.find((x) => x.key === linkKey)
    if (hit) return hit
    const [c, ...rest] = linkKey.split(':')
    return { key: linkKey, conf: c, pid: rest.join(':'), title: linkKey }
  }, [linkKey, items])

  const openLink = (key: string, replace = false) => setSp({ link: key }, { replace })
  const closeLink = () => setSp({}, { replace: false })
  const prefetch = (c: string, pid: string) =>
    qc.prefetchQuery({ queryKey: ['paper', c, pid], queryFn: () => getPaper(c, pid), staleTime: 60_000 })

  useEffect(() => {
    const dismissActions = (event: PointerEvent) => {
      const details = actions.current
      if (details?.open && !event.composedPath().includes(details)) details.open = false
    }
    document.addEventListener('pointerdown', dismissActions)
    return () => document.removeEventListener('pointerdown', dismissActions)
  }, [])

  useEffect(() => {
    if (!current) return
    const onKey = (ev: KeyboardEvent) => {
      const t = ev.target as HTMLElement
      if (t.closest('input, textarea, select, [contenteditable="true"]') || ev.metaKey || ev.ctrlKey || ev.altKey) return
      if (ev.key === 'Escape') { closeLink(); return }
      if ((ev.key === '[' || ev.key === ']') && items.length > 1) {
        const i = items.findIndex((x) => x.key === current.key)
        const n = items[((i < 0 ? 0 : i) + (ev.key === ']' ? 1 : -1) + items.length) % items.length]
        openLink(n.key, true)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })
  const anth = /^\d{4}\.[a-z0-9-]+\.\d+$|^[A-Z]\d{2}-\d{4}$/.test(id)
  const pdfSrc = anth ? `/api/pdf/${encodeURIComponent(conf)}/${encodeURIComponent(id)}` : ''

  const back = (
    <button className="back" onClick={() => (window.history.length > 1 ? nav(-1) : nav('/browse'))}>
      <ArrowLeft size={16} />返回
    </button>
  )

  if (isLoading) {
    return (
      <div className="paper-layout">
        <div>
          {back}
          <div className="sk" style={{ width: 160, height: 22 }} />
          <div className="sk" style={{ width: '85%', height: 28, margin: '16px 0 8px' }} />
          <div className="sk" style={{ width: '55%', height: 28, marginBottom: 32 }} />
          <TextSkeleton lines={8} />
        </div>
      </div>
    )
  }
  if (error) return <div className="page-narrow">{back}<ErrorState error={error} onRetry={() => refetch()} /></div>
  if (!data) return null

  const related = data.related ?? []
  const kEdges = links.data?.edges ?? []
  const kTopics = links.data?.topics ?? []
  const nothing = !data.insight && !data.abstract && !data.note_md
  const pdfHref = pdfSrc || data.pdf_url

  return (
    <div className={`paper-layout fade-in${current ? ' compare' : ''}`}>
      <article className="paper-main">
        <div className="paper-toolbar">
          {back}
          <div className="paper-actions">
            {pdfHref ? (
              <a className="btn btn-primary btn-sm" href={pdfHref} target="_blank" rel="noreferrer">
                <FilePdf size={14} />開啟 PDF
              </a>
            ) : data.url && (
              <a className="btn btn-primary btn-sm" href={data.url} target="_blank" rel="noreferrer">
                會議頁面<ArrowUpRight size={15} />
              </a>
            )}
            <PaperLibraryActions key={meKey} paper={{ ...data, conf, id }} variant="btn" />
            {pdfHref && data.url && (
              <details className="paper-more" key={meKey} ref={actions}
                onBlur={(event) => {
                  if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) event.currentTarget.open = false
                }}
                onKeyDown={(event) => {
                  if (event.key !== 'Escape' || !event.currentTarget.open) return
                  event.stopPropagation()
                  event.currentTarget.open = false
                  event.currentTarget.querySelector('summary')?.focus()
                }}>
                <summary className="btn btn-quiet" aria-label="更多操作" title="更多操作">
                  <DotsThree size={22} weight="bold" aria-hidden="true" />
                </summary>
                <div className="paper-more-panel">
                  <a className="btn btn-quiet" href={data.url} target="_blank" rel="noreferrer" onClick={() => {
                    if (!actions.current) return
                    actions.current.open = false
                    actions.current.querySelector('summary')?.focus()
                  }}>
                    <ArrowUpRight size={16} />會議頁面
                  </a>
                </div>
              </details>
            )}
          </div>
        </div>
        <header className="paper-head">
          <PaperMeta venue={data.venue} type={data.type} topic={data.category || data.topic}
            llm={data.llm_related === 'yes'} />
          <h1>{data.title_zh || data.title}</h1>
          {data.title_zh && <p className="paper-en">{data.title}</p>}
        </header>

        {data.abstract && (
          <details className="paper-abstract" key={`abstract:${meKey}`}>
            <summary>
              <TextAlignLeft size={17} aria-hidden="true" />摘要
              <CaretDown className="paper-abstract-caret" size={16} aria-hidden="true" />
            </summary>
            <p className="abstract">{data.abstract}</p>
          </details>
        )}
        {mine && <NotePanel key={mine.key} paper={{ ...data, conf, id }} item={mine} />}

        {data.insight && (
          <section>
            <h2><Lightbulb size={16} />核心洞見</h2>
            <div className="insight"><MarkdownMath src={data.insight} /></div>
          </section>
        )}
        {data.note_md ? (
          <section>
            <h2><NotePencil size={16} />深度筆記</h2>
            <ObsidianNote src={data.note_md} />
          </section>
        ) : <PaperNoteGenerator key={meKey} conf={conf} id={id} />}
        {pdfSrc && (
          <section>
            <h2 style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <FilePdf size={16} />論文原文
              <button className="btn btn-ghost btn-sm" style={{ marginLeft: 'auto' }}
                aria-expanded={showPdf} onClick={() => setShowPdf(!showPdf)}>{showPdf ? '收合' : '展開'}</button>
            </h2>
            {showPdf && <iframe className="pdf-frame" src={pdfSrc} title={`${data.title} PDF`} />}
          </section>
        )}
        {nothing && !pdfSrc && (
          <Empty title="這篇論文尚無摘要或深度筆記">可以先透過上方連結閱讀原文。</Empty>
        )}
      </article>

      {current && (
        <ComparePane meKey={meKey} item={current} items={items}
          onSelect={(k) => openLink(k, true)} onClose={closeLink} />
      )}

      {!current && (related.length > 0 || kEdges.length > 0 || kTopics.length > 0) && (
        <aside className="related" aria-label="相關論文">
          {items.length > 0 && <p className="related-hint">點一條關聯 → 右側雙欄對照，不離開本篇</p>}
          {(kEdges.length > 0 || kTopics.length > 0) && (
            <div className="klinks">
              <div className="section-title"><Graph size={15} />知識網關聯 <span className="num">{kEdges.length}</span></div>
              {kTopics.length > 0 && (
                <div className="ktopics">
                  {kTopics.map((t) => (
                    <Link key={t.id} className="tag tag-acc" to={topicHref(t.id)} title={t.summary}>
                      主題：{t.name}
                    </Link>
                  ))}
                </div>
              )}
              {kEdges.length > 0 && (
                <div className="rel-grid">
                  {kEdges.map((e) => (
                    <Link key={`${e.source}>${e.target}`} className="rel-item kedge"
                      to={{ search: `?link=${encodeURIComponent(e.other.id)}` }}
                      onMouseEnter={() => prefetch(e.other.conf, e.other.pid)}>
                      <div className="kedge-head">
                        <span className="kedge-rel" style={{ color: cat[REL_COLOR_IDX[e.relation] ?? 3] }}>
                          {relLabel(e.relation, e.outgoing)}
                        </span>
                        {e.other.has_note && <span className="tag tag-ok">筆記</span>}
                        {e.other.venue && <span className="tag tag-plain">{e.other.venue}</span>}
                      </div>
                      <div className="rel-title">{e.other.title_zh || shortTitle(e.other.title)}</div>
                      {e.insight && <p className="kedge-insight">{e.insight}</p>}
                    </Link>
                  ))}
                </div>
              )}
            </div>
          )}
          {related.length > 0 && <>
          <div className="section-title" style={{ marginTop: kEdges.length ? 24 : 0 }}>向量相似論文 <span className="num">{related.length}</span></div>
          <div className="rel-grid">
            {related.map((r) => (
              <Link key={`${r.conf}:${r.id}`} className="rel-item"
                to={{ search: `?link=${encodeURIComponent(`${r.conf}:${r.id}`)}` }}
                onMouseEnter={() => prefetch(r.conf, String(r.id))}>
                <div className="rel-title">{r.title_zh || r.title}</div>
                <PaperMeta venue={r.venue} type={r.type} note={r.note} />
              </Link>
            ))}
          </div>
          </>}
        </aside>
      )}
    </div>
  )
}
