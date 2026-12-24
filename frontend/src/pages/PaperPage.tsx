import { useEffect, useMemo, useRef, useState } from 'react'
import { useParams, useNavigate, useSearchParams, Link } from 'react-router-dom'
import Crumbs, { SCOPE_LABEL } from '../components/Crumbs'
import { useQueries, useQuery, useQueryClient } from '@tanstack/react-query'
import ComparePane, { type CompareItem } from '../components/ComparePane'
import { ArrowLeft, CaretDown, DotsThree, FilePdf, Graph, Lightbulb, NotePencil, TextAlignLeft } from '@phosphor-icons/react'
import { getAreas, getPaper, getPaperLinks, getTopics, topicHref } from '../api/client'
import { relLabel, REL_COLOR_IDX, shortTitle } from '../components/knowledge'
import { useChartTokens } from '../theme'
import NoteEditor from '../components/NoteEditor'
import NoteChat from '../components/NoteChat'
import NotePair from '../components/NotePair'
import MarkdownMath from '../components/MarkdownMath'
import ObsidianNote, { splitFrontmatter } from '../components/ObsidianNote'
import PaperNoteGenerator from '../components/PaperNoteGenerator'
import { PaperMeta, paperHref } from '../components/PaperCard'
import { Empty, ErrorState, TextSkeleton } from '../components/ui'
import { noteVersions } from '../fullNotes'
import { NotePanel, PaperLibraryActions, useLibraryItem } from '../components/library'

/* 筆記沒引用、但這篇其實有抽出來的圖(v1 筆記常把「六、關鍵圖表解讀」寫成「Fig 1 → 2.1」索引行而沒嵌圖):
   「一圖看懂」總覽圖卡補在第一個 ## 標題(TL;DR)底下;其餘圖補進「六、…圖表…」章節開頭,沒有這章就在文末新開一章。
   只改顯示,不動筆記檔。 */
function withUnusedFigs(md: string, figs?: string[]): string {
  if (!figs?.length || md.includes('<!-- official-figures -->')) return md
  const card = figs.filter((f) => f.includes('_overview'))
  const rest = figs.filter((f) => !f.includes('_overview'))
  let out = md
  if (card.length) {
    const block = card.map((f) => `![[${f}]]\n*一圖看懂（科普總覽圖卡）*`).join('\n\n')
    const h = /^##\s+[^\n]+\n/m.exec(out)
    out = h ? out.slice(0, h.index + h[0].length) + '\n' + block + '\n\n' + out.slice(h.index + h[0].length) : block + '\n\n' + out
  }
  if (rest.length) {
    const label = (f: string) => {
      const n = /fig(?:ure)?_?0*(\d+)/i.exec(f)?.[1]
      return n ? `Figure ${n}` : '論文圖表'
    }
    const block = rest.map((f) => `![[${f}]]\n*${label(f)}*`).join('\n\n')
    const h6 = /^#{1,3}\s*六、[^\n]*\n/m.exec(out)
    if (h6) out = out.slice(0, h6.index + h6[0].length) + '\n' + block + '\n\n' + out.slice(h6.index + h6[0].length)
    else {
      // 放在「相關論文 / 所屬主題」這類自動附加區塊之前
      const tail = /^##\s*(相關論文|所屬主題)/m.exec(out)
      const sec = `# 論文圖表\n\n${block}\n\n`
      out = tail ? out.slice(0, tail.index) + sec + out.slice(tail.index) : out.trimEnd() + '\n\n' + sec
    }
  }
  return out
}

/* 關係說明裡的 A / B → 本篇 / 該篇(卡片標題已寫明是哪篇)。A 是關係的來源論文;
   outgoing = 本篇是來源 → A = 本篇;否則 A = 該篇 */
const abToNames = (text: string, outgoing: boolean) =>
  text.replace(/(?<![A-Za-z0-9_])([AB])(?![A-Za-z0-9_])/g, (_m, k: string) => ((k === 'A') === outgoing ? '本篇' : '該篇'))
    .replace(/(本篇|該篇)\s+(?=[\u4e00-\u9fff])/g, '$1').replace(/(?<=[\u4e00-\u9fff，；。、：])\s+(?=本篇|該篇)/g, '')

/* 筆記「附二、跨文獻知識融合」是寫筆記當下的快照;之後跑完關係驗證,右側「知識網關聯」可能已有結果 →
   把過時的「沒有通過驗證的相關論文」換成指向右側的說明 */
const freshFusion = (md: string, nLinked: number) => nLinked > 0
  ? md.replace(/目前論文庫中沒有通過證據驗證的相關論文[。.]?/g, `（寫筆記時尚無驗證結果；目前已有 ${nLinked} 篇相關論文通過證據驗證，見右側「知識網關聯」。）`)
  : md

export default function PaperPage() {
  const { conf = '', id = '' } = useParams()
  const nav = useNavigate()
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['paper', conf, id], queryFn: () => getPaper(conf, id),
    staleTime: 0, refetchOnWindowFocus: true,
  })
  const mine = useLibraryItem(data ? { conf, id } : null)
  const links = useQuery({ queryKey: ['paper-links', conf, id], queryFn: () => getPaperLinks(conf, id) })
  // 麵包屑要知道子主題所屬的大主題 → 與主題整合頁共用同一份快取
  const allTopics = useQuery({ queryKey: ['ktopics'], queryFn: getTopics, staleTime: 60_000 })
  const allAreas = useQuery({ queryKey: ['kareas'], queryFn: getAreas, staleTime: 60_000 })
  const cat = useChartTokens().cat
  const [edit, setEdit] = useState<{ paper: string; append: string; instruction?: string; model?: string } | null>(null)
  const [myNotePaper, setMyNotePaper] = useState<string | null>(null)
  const [showPdf, setShowPdf] = useState(true)
  const actions = useRef<HTMLDetailsElement>(null)
  const qc = useQueryClient()
  const [sp, setSp] = useSearchParams()
  const linkKey = sp.get('link')
  const meKey = `${conf}:${id}`
  const versions = noteVersions(conf, id)
  const noteView = versions.length ? sp.get('note') : null
  // 左右各放哪一版(?pair=patch-full);有兩種擴充版時預設直接比這兩版
  const sideKeys = ['original', ...versions.map(v => v.key)]
  const pairKeys = [0, 1].map(i => sideKeys.find(k => k === sp.get('pair')?.split('-')[i]) ?? sideKeys[sideKeys.length - 2 + i])
  const noteTexts = useQueries({ queries: versions.map(v => ({
    queryKey: ['full-note', conf, id, v.key], queryFn: v.load, staleTime: Infinity, enabled: noteView === v.key || (noteView === 'both' && pairKeys.includes(v.key)),
  })) })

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

  // 只改指定的參數,對照與筆記版本才不會互相洗掉
  const withParam = (name: string, value: string | null) => {
    const next = new URLSearchParams(sp)
    if (value === null) next.delete(name)
    else next.set(name, value)
    return next
  }
  const openLink = (key: string, replace = false) => setSp(withParam('link', key), { replace })
  const closeLink = () => setSp(withParam('link', null), { replace: false })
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
  // 筆記「相關論文與關係」卡片的論文名稱 → 連到該論文頁(新分頁開):候選來自知識網關聯與相似論文
  const notePapers = [
    ...kEdges.map((e) => ({ title: e.other.title, href: paperHref(e.other.conf, e.other.pid) })),
    ...related.map((r) => ({ title: r.title, href: paperHref(r.conf, String(r.id)) })),
  ]
  // 「向量相似論文」不重複列出已在「知識網關聯」的論文
  const linkedIds = new Set(kEdges.map((e) => e.other.id))
  const relatedShown = related.filter((r) => !linkedIds.has(`${r.conf}:${r.id}`))
  const fm = data.note_md ? splitFrontmatter(data.note_md).fm : {}
  const fmAuthors = typeof fm.authors === 'string' ? fm.authors : ''
  const fmTags = (Array.isArray(fm.tags) ? fm.tags : fm.tags ? [fm.tags] : []).filter(Boolean)
  /* 完整路徑:論文歸在本會議的子主題時 → 主題整合 › 會議 › 大主題 › 子主題 › 本篇;
     沒有歸類時 → 篩選瀏覽 › 會議 › 本篇 */
  const paperCrumbs = () => {
    const confLabel = SCOPE_LABEL[conf] ?? data.venue ?? conf
    const sub = kTopics.find((t) => t.id.startsWith(`topic:${conf}:`))
      ?? kTopics.find((t) => t.id.startsWith('topic:') && !t.id.startsWith('topic:all:'))
      ?? kTopics.find((t) => t.id.startsWith('topic:'))
    if (!sub) {
      return [
        { label: '篩選瀏覽', to: '/browse' },
        { label: confLabel, to: `/browse?confs=${encodeURIComponent(conf)}` },
      ]
    }
    const ts = allTopics.data?.find((t) => t.id === sub.id)
    const scope = ts?.scope ?? sub.id.split(':')[1] ?? ''
    const area = ts?.area ? allAreas.data?.find((a) => a.id === ts.area) : undefined
    return [
      { label: '主題整合', to: '/topics' },
      { label: SCOPE_LABEL[scope] ?? scope, to: `/topics?scope=${encodeURIComponent(scope)}` },
      ...(area ? [{ label: area.name, to: topicHref(area.id) }] : []),
      { label: sub.name, to: topicHref(sub.id) },
    ]
  }
  const pdfHref = pdfSrc || data.pdf_url
  // 編輯器改的是原始版,編輯時一律顯示原始版;右欄開著另一篇論文時沒有空間再並排兩個版本
  const editing = edit?.paper === meKey
  const shown = editing ? -1 : versions.findIndex(v => v.key === noteView)
  const showPair = noteView === 'both' && !editing && !current
  const originalNote = withUnusedFigs(freshFusion(data.note_md ?? '', kEdges.length), data.note_figs)
  const noteText = (key: string) => key === 'original' ? originalNote : noteTexts[versions.findIndex(v => v.key === key)]?.data
  const noteLabel = (key: string) => versions.find(v => v.key === key)?.label ?? '原始版'
  const noteFailed = noteTexts.find(q => q.error)
  const pairSide = (i: 0 | 1) => ({
    label: noteLabel(pairKeys[i]), md: noteText(pairKeys[i])!,
    head: sideKeys.length < 3 ? noteLabel(pairKeys[i]) : (
      <select aria-label={i ? '右欄版本' : '左欄版本'} value={pairKeys[i]}
        onChange={e => setSp(withParam('pair', (i ? [pairKeys[0], e.target.value] : [e.target.value, pairKeys[1]]).join('-')), { replace: true })}>
        {sideKeys.map(k => <option key={k} value={k}>{noteLabel(k)}</option>)}
      </select>
    ),
  })

  return (
    <div className={`paper-layout fade-in${current ? ' compare' : showPair ? ' pair' : ''}`}>
      <article className="paper-main">
        <div className="paper-toolbar">
          {back}
          <div className="paper-actions">
            {versions.length > 0 && data.note_md && !editing && (
              <div className="seg" role="group" aria-label="筆記版本">
                <button type="button" aria-pressed={shown < 0 && !showPair} onClick={() => setSp(withParam('note', null), { replace: true })}>原始版</button>
                {versions.map((v, i) => <button key={v.key} type="button" aria-pressed={shown === i} onClick={() => setSp(withParam('note', v.key), { replace: true })}>{v.label}</button>)}
                {!current && <button type="button" className="note-pair-toggle" aria-pressed={showPair}
                  onClick={() => setSp(withParam('note', 'both'), { replace: true })}>左右對照</button>}
              </div>
            )}
            {pdfHref && (
              <a className="btn btn-primary btn-sm" href={pdfHref} target="_blank" rel="noreferrer">
                <FilePdf size={14} />開啟 PDF
              </a>
            )}
            <PaperLibraryActions key={meKey} paper={{ ...data, conf, id }} variant="btn" action="save" />
            {mine && (
              <button
                type="button"
                className={`btn btn-sm btn-ghost mynote-trigger${myNotePaper === meKey ? ' active' : ''}`}
                onClick={() => setMyNotePaper(myNotePaper === meKey ? null : meKey)}
                aria-expanded={myNotePaper === meKey}
                title="閱讀狀態、分類、標籤與個人筆記"
              >
                <NotePencil size={15} />我的筆記
                {mine.note.trim() && <span className="mynote-dot" aria-label="已有筆記" />}
              </button>
            )}
            <details className="paper-more" key={`more:${meKey}`} ref={actions}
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
              <div className="paper-more-panel" onClick={(event) => {
                if (!(event.target instanceof Element) || !event.target.closest('a, button') || !actions.current) return
                actions.current.open = false
                actions.current.querySelector('summary')?.focus()
              }}>
                <PaperLibraryActions paper={{ ...data, conf, id }} variant="btn" action="read" />
                {data.note_md && <button className="btn btn-quiet" onClick={() => setEdit({ paper: meKey, append: '' })}>
                  編輯筆記
                </button>}
                {data.code_url && <>
                  <a className="btn btn-quiet" href={data.code_url} target="_blank" rel="noreferrer">GitHub</a>
                  <Link className="btn btn-quiet" to={`/repos?repo=${encodeURIComponent(data.code_url.match(/github\.com\/([^/]+\/[^/?#]+)/i)?.[1] || data.code_url)}`}>
                    解析 Repo
                  </Link>
                </>}
                <Link className="btn btn-quiet"
                  to={`/x-articles?conf=${encodeURIComponent(conf)}&id=${encodeURIComponent(id)}&title=${encodeURIComponent(data.title_zh || data.title)}`}>
                  寫文章
                </Link>
                {data.url && <a className="btn btn-quiet" href={data.url} target="_blank" rel="noreferrer">會議頁面</a>}
              </div>
            </details>
          </div>
        </div>
        <header className="paper-head">
          <Crumbs items={paperCrumbs()} linkLast />
          {/* 頁首只放一次的資訊:會議 · 類型 · 領域 → 標題 → 英文標題 → 作者 → 關鍵字。
              筆記 frontmatter 的來源 / 日期 / 領域與這裡重複,不再於筆記開頭顯示 */}
          <div className="ph-kicker">
            <span className="ph-venue">{data.venue}</span>
            {data.type && <span>{data.type.charAt(0).toUpperCase() + data.type.slice(1)}</span>}
            {(data.category || data.topic) && <span>{(data.category || data.topic || '').split('->')[0]}</span>}
            {data.llm_related === 'yes' && <span className="ph-badge">LLM</span>}
          </div>
          <h1>{data.title_zh || data.title}</h1>
          {data.title_zh && <p className="paper-en">{data.title}</p>}
          {(fmAuthors || fmTags.length > 0) && (
            <div className="ph-info">
              {fmAuthors && <p className="ph-authors">{fmAuthors}</p>}
              {fmTags.length > 0 && (
                <ul className="ph-tags" aria-label="關鍵字">
                  {fmTags.map((t) => <li key={t}>{t.replace(/-/g, ' ')}</li>)}
                </ul>
              )}
            </div>
          )}
        </header>

        {/* 有深度筆記時不顯示摘要摺疊列與「深度筆記」標題,直接進入筆記;沒有筆記才顯示摘要 */}
        {data.abstract && !data.note_md && (
          <details className="paper-abstract" key={`abstract:${meKey}`}>
            <summary>
              <TextAlignLeft size={17} aria-hidden="true" />摘要
              <CaretDown className="paper-abstract-caret" size={16} aria-hidden="true" />
            </summary>
            <p className="abstract">{data.abstract}</p>
          </details>
        )}
        {mine && myNotePaper === meKey && (
          <NotePanel key={mine.key} paper={{ ...data, conf, id }} item={mine} onClose={() => setMyNotePaper(null)} />
        )}

        {data.insight && (
          <section>
            <h2><Lightbulb size={16} />核心洞見</h2>
            <div className="insight"><MarkdownMath src={data.insight} /></div>
          </section>
        )}
        {data.note_md ? (
          <section className="paper-note-content">
            {editing && <NoteEditor conf={conf} id={id} title={data.title}
              append={edit.append} initialInstruction={edit.instruction} initialModel={edit.model} close={() => setEdit(null)} />}
            <NoteChat key={meKey} conf={conf} id={id} title={data.title}
              onEdit={append => setEdit({ paper: meKey, append })}
              onRevise={(instruction, model) => setEdit({ paper: meKey, append: '', instruction, model })} />
            {shown < 0 && !showPair
              ? <ObsidianNote src={originalNote} meta={false} papers={notePapers} />
              : noteFailed ? <ErrorState error={noteFailed.error} onRetry={() => noteFailed.refetch()} />
                : (showPair ? pairKeys : [versions[shown].key]).some(k => noteText(k) === undefined) ? <TextSkeleton lines={8} />
                  : showPair ? <NotePair papers={notePapers} sides={[pairSide(0), pairSide(1)]} />
                    : <ObsidianNote src={noteText(versions[shown].key)!} meta={false} papers={notePapers} />}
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
                      to={{ search: `?${withParam('link', e.other.id)}` }}
                      onMouseEnter={() => prefetch(e.other.conf, e.other.pid)}>
                      <div className="kedge-head">
                        <span className="kedge-rel" style={{ color: cat[REL_COLOR_IDX[e.relation] ?? 3] }}>
                          {relLabel(e.relation, e.outgoing)}
                        </span>
                        {e.other.has_note && <span className="tag tag-ok">筆記</span>}
                        {e.other.venue && <span className="tag tag-plain">{e.other.venue}</span>}
                      </div>
                      <div className="rel-title">{e.other.title_zh || shortTitle(e.other.title)}</div>
                      {e.insight && <p className="kedge-insight">{abToNames(e.insight, e.outgoing)}</p>}
                    </Link>
                  ))}
                </div>
              )}
            </div>
          )}
          {relatedShown.length > 0 && <>
          <div className="section-title" style={{ marginTop: kEdges.length ? 24 : 0 }}>向量相似論文 <span className="num">{relatedShown.length}</span></div>
          <div className="rel-grid">
            {relatedShown.map((r) => (
              <Link key={`${r.conf}:${r.id}`} className="rel-item"
                to={{ search: `?${withParam('link', `${r.conf}:${r.id}`)}` }}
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
