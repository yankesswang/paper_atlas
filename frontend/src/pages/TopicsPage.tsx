import { useDeferredValue, useEffect, useMemo, useState } from 'react'
import { Link, useLocation, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { ArrowLeft, Books, CaretRight, CheckCircle, MagnifyingGlass, Plus, ShieldCheck, Warning } from '@phosphor-icons/react'
import {
  getArea, getAreas, getKnowledgeLint, getTopic, getTopics, isAreaId, topicHref,
  type AreaSummary, type TopicDetail, type TopicPaper, type TopicSummary,
} from '../api/client'
import FusionBuilder from '../components/FusionBuilder'
import TopicGraph from '../components/TopicGraph'
import SynthesisView from '../components/SynthesisView'
import TopicDigest, { topicMap } from '../components/TopicDigest'
import { RoutePaperRow, headline } from '../components/PaperDigest'
import ObsidianNote from '../components/ObsidianNote'
import { paperHref } from '../components/PaperCard'
import { Empty, ErrorState, PageHead, TextSkeleton, fmt } from '../components/ui'

/* 主題整合:三層 —— 大主題(area)→ 子主題(topic)→ 個別論文筆記。
   左欄是可收合的樹;右欄依選取顯示:
   - 大主題:子主題地圖 + 領域總覽(跨子主題整合)
   - 子主題:「依方法」(每類做法一區,底下是論文,點開看精讀)、「依發現」(每條發現附依據論文)、「整合摘要」
   筆記內的 [[論文]] / [[子主題]] 由 ObsidianNote 轉成站內連結。 */

const SCOPE_LABEL: Record<string, string> = { emnlp2026: 'EMNLP 2026' }
const scopeOf = (t: { scope?: string }) => SCOPE_LABEL[t.scope ?? ''] ?? (t.scope || '早期主題（v2 筆記）')
// 正文去掉 frontmatter、重複的 # 標題與「系統生成」說明框(頁首已呈現)
const stripHead = (md: string) => md.replace(/^---\n[\s\S]*?\n---\n\s*(?:# [^\n]*\n+)?(?:> [^\n]*\n)*/, '')

function Crumbs({ items }: { items: { label: string; to?: string }[] }) {
  return (
    <nav className="topic-crumbs" aria-label="位置">
      {items.map((it, i) => (
        <span key={i}>
          {i > 0 && <CaretRight size={11} aria-hidden />}
          {it.to ? <Link to={it.to}>{it.label}</Link> : <span>{it.label}</span>}
        </span>
      ))}
    </nav>
  )
}

/* ───────── 大主題頁 ───────── */
function AreaReader({ aid }: { aid: string }) {
  const { data, isLoading, error, refetch } = useQuery({ queryKey: ['area', aid], queryFn: () => getArea(aid) })
  useEffect(() => { window.scrollTo({ top: 0 }) }, [aid])
  if (isLoading) return <TextSkeleton lines={14} />
  if (error) return <ErrorState error={error} onRetry={() => refetch()} />
  if (!data) return null
  return (
    <article className="topic-read fade-in">
      <header className="topic-read-head">
        <Crumbs items={[{ label: scopeOf(data), to: '/topics' }, { label: '大主題' }]} />
        <h1>{data.name}</h1>
        {data.summary && <p className="topic-read-sum">{data.summary}</p>}
        <div className="meta">
          <span className="tag">{data.topics.length} 個子主題</span>
          <span className="tag">{fmt(data.n_papers)} 篇論文</span>
        </div>
      </header>

      {(() => {
        // 子主題卡片:依「子主題地圖」的順序與說明(沒有總覽時用原摘要)
        const map = topicMap(data.md)
        const desc = new Map(map.map((m) => [m.name, m.desc]))
        const order = new Map(map.map((m, i) => [m.name, i]))
        const ts = [...data.topics].sort((a, b) => (order.get(a.name) ?? 99) - (order.get(b.name) ?? 99))
        const grid = (
          <>
            <h2>子主題 <span className="dg-h-n">{ts.length} 個</span></h2>
            <div className="topic-cards">
              {ts.map((t) => (
                <Link key={t.id} to={topicHref(t.id)} className="panel topic-card">
                  <div className="topic-card-head"><h3>{t.name}</h3><span className="num">{t.n_papers} 篇</span></div>
                  <p>{desc.get(t.name) || t.summary}</p>
                </Link>
              ))}
            </div>
          </>
        )
        return data.md
          ? <TopicDigest md={stripHead(data.md)}>{grid}</TopicDigest>
          : <section className="topic-sec">{grid}<p className="dim" style={{ marginTop: 16 }}>這個大主題的跨子主題總覽尚在產生中。</p></section>
      })()}
    </article>
  )
}

/* ───────── 子主題:依方法 ───────── */
type Group = { name: string; intro: string; papers: TopicPaper[]; auto: TopicPaper[] }

function methodGroups(data: TopicDetail): Group[] {
  const byId = new Map(data.papers.map((p) => [p.id, p]))
  const pick = (ids: string[]) => ids.map((x) => byId.get(x)).filter(Boolean) as TopicPaper[]
  const inRoute = new Set(data.routes.flatMap((r) => [...r.papers, ...r.auto]))
  const rest = data.papers.filter((p) => !inRoute.has(p.id))
  return [
    ...data.routes.map((r) => ({ name: r.name, intro: r.intro, papers: pick(r.papers), auto: pick(r.auto) })),
    ...(rest.length ? [{ name: data.routes.length ? '其他論文' : '全部論文', intro: '', papers: rest, auto: [] }] : []),
  ]
}

function PaperList({ data, papers }: { data: TopicDetail; papers: TopicPaper[] }) {
  return (
    <ul className="mlist">
      {papers.map((p) => (
        <RoutePaperRow key={p.id} p={p} line={data.cards[p.id] ? headline(data.cards[p.id]) : ''}
          tldr={undefined} d={data.digests[p.id]} />
      ))}
    </ul>
  )
}

function MethodsView({ data }: { data: TopicDetail }) {
  const groups = methodGroups(data)
  return (
    <div className="mview">
      <p className="mview-hint">這個子主題的論文依「做法」分成 {groups.length} 類。每類先說明思路與代價，下面是屬於它的論文：點一篇在原地展開精讀，或點「完整筆記」看全文。</p>
      <nav className="mchips" aria-label="方法">
        {groups.map((g, i) => (
          <a key={g.name} href={`#m-${i}`}>{g.name} <span className="num">{g.papers.length + g.auto.length}</span></a>
        ))}
      </nav>
      {groups.map((g, i) => (
        <section key={g.name} id={`m-${i}`} className="msec">
          <h2><span className="msec-n">{i + 1}</span>{g.name} <span className="dg-h-n">{g.papers.length + g.auto.length} 篇</span></h2>
          {g.intro && <p className="msec-idea">{g.intro}</p>}
          <PaperList data={data} papers={g.papers} />
          {g.auto.length > 0 && (
            <>
              <div className="pnote-auto">相近論文（依內容相似度歸入這一類）</div>
              <PaperList data={data} papers={g.auto} />
            </>
          )}
        </section>
      ))}
    </div>
  )
}

/* ───────── 子主題:依發現 ───────── */
const KINDS: { k: string; label: string; hint: string }[] = [
  { k: 'core', label: '核心問題', hint: '這群論文共同在處理的問題' },
  { k: 'consensus', label: '多篇一致', hint: '多篇論文獨立得到的相同結論' },
  { k: 'conflict', label: '看似矛盾', hint: '結果衝突的地方，以及是條件不同還是真的衝突' },
  { k: 'insight', label: '合看洞見', hint: '單看任一篇得不到、合在一起才看得出的結論' },
  { k: 'open', label: '尚未解決', hint: '還沒有人解決、可以當研究題目的問題' },
]

function FindingCard({ data, f, n }: { data: TopicDetail; f: TopicDetail['findings'][number]; n: number }) {
  const [open, setOpen] = useState(false)
  const byId = new Map(data.papers.map((p) => [p.id, p]))
  const ps = f.papers.map((x) => byId.get(x)).filter(Boolean) as TopicPaper[]
  return (
    <div className="fcard">
      <div className="fcard-head">
        <span className="fcard-n">{n}</span>
        <div className="fcard-main">
          {f.title && <h3>{f.title}</h3>}
          {f.text && <ObsidianNote src={f.text} />}
        </div>
      </div>
      {ps.length > 0 && (
        <>
          <button className="fcard-toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
            <CaretRight size={12} className={open ? 'rot' : ''} />依據論文 {ps.length} 篇
          </button>
          {open && <PaperList data={data} papers={ps} />}
        </>
      )}
    </div>
  )
}

function FindingsView({ data }: { data: TopicDetail }) {
  const groups = KINDS.map((x) => ({ ...x, fs: data.findings.filter((f) => f.kind === x.k) })).filter((g) => g.fs.length)
  if (!groups.length) return <p className="dim">這個子主題還沒有整理出發現；等 agent 精讀版產生後就會出現。</p>
  return (
    <div className="mview">
      <p className="mview-hint">把整個子主題的結論按「發現」分區。每條發現下面列出依據的論文，展開後可以逐篇查證。</p>
      <nav className="mchips" aria-label="發現類型">
        {groups.map((g) => <a key={g.k} href={`#f-${g.k}`}>{g.label} <span className="num">{g.fs.length}</span></a>)}
      </nav>
      {groups.map((g) => (
        <section key={g.k} id={`f-${g.k}`} className="msec">
          <h2>{g.label} <span className="dg-h-n">{g.fs.length} 條</span></h2>
          <p className="msec-idea">{g.hint}</p>
          <div className="fcards">{g.fs.map((f, i) => <FindingCard key={i} data={data} f={f} n={i + 1} />)}</div>
        </section>
      ))}
    </div>
  )
}

/* ───────── 子主題頁 ───────── */
type Tab = 'methods' | 'findings' | 'synth'

function TopicReader({
  tid,
  onAugment,
  railCollapsed,
  onToggleRail,
}: {
  tid: string
  onAugment: (t: TopicDetail) => void
  railCollapsed: boolean
  onToggleRail: () => void
}) {
  const { data, isLoading, error, refetch } = useQuery({ queryKey: ['topic', tid], queryFn: () => getTopic(tid) })
  const { hash } = useLocation()
  const navigate = useNavigate()
  // 舊網址指向已被合併的子主題時,API 回傳合併後的主題 → 換成新網址
  useEffect(() => { if (data && data.id !== tid) navigate(topicHref(data.id), { replace: true }) }, [data, tid, navigate])
  const [tab, setTab] = useState<Tab>('methods')
  useEffect(() => { window.scrollTo({ top: 0 }); setTab('methods') }, [tid])
  // 左欄點方法 → #m-<i>:切到「依方法」並捲到該區
  useEffect(() => {
    if (!data || !hash.startsWith('#m-')) return
    setTab('methods')
    const t = setTimeout(() => document.getElementById(hash.slice(1))?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 60)
    return () => clearTimeout(t)
  }, [hash, data])
  if (isLoading) return <TextSkeleton lines={14} />
  if (error) return <ErrorState error={error} onRetry={() => refetch()} />
  if (!data) return null
  if (data.style === 'synthesis-v2') {
    return (
      <SynthesisView
        data={data}
        onAugment={() => onAugment(data)}
        railCollapsed={railCollapsed}
        onToggleRail={onToggleRail}
      />
    )
  }
  const lead = data.md.match(/^## 一句話[^\n]*\n+([\s\S]*?)(?=^## |$(?![\s\S]))/m)?.[1]?.trim()
  const nGroups = methodGroups(data).length
  return (
    <article className="topic-read fade-in">
      <header className="topic-read-head">
        <Crumbs items={[
          { label: scopeOf(data), to: '/topics' },
          ...(data.area ? [{ label: data.area.name, to: topicHref(data.area.id) }] : []),
        ]} />
        <h1>{data.name}</h1>
        <div className="meta">
          <span className="tag">{fmt(data.papers.length)} 篇論文</span>
          <span className="tag">{nGroups} 類方法</span>
          {data.findings.length > 0 && <span className="tag">{data.findings.length} 條發現</span>}
          {data.style === 'agent' && data.agent && (
            <span className="tag tag-agent" title={`agent 讀了 ${data.agent.papers_read} 篇、${data.agent.tool_calls} 次工具呼叫`}>Agent 精讀版</span>
          )}
        </div>
        {lead && <div className="dg-lead topic-lead"><ObsidianNote src={lead} /></div>}
      </header>
      <div className="seg topic-tabs" role="tablist">
        <button role="tab" aria-selected={tab === 'methods'} className={tab === 'methods' ? 'on' : ''} onClick={() => setTab('methods')}>
          依方法 <span className="num">{nGroups}</span>
        </button>
        <button role="tab" aria-selected={tab === 'findings'} className={tab === 'findings' ? 'on' : ''} onClick={() => setTab('findings')}>
          依發現 <span className="num">{data.findings.length}</span>
        </button>
        <button role="tab" aria-selected={tab === 'synth'} className={tab === 'synth' ? 'on' : ''} onClick={() => setTab('synth')}>整合摘要</button>
      </div>
      {tab === 'methods' && <MethodsView data={data} />}
      {tab === 'findings' && <FindingsView data={data} />}
      {tab === 'synth' && <TopicDigest md={stripHead(data.md)} papers={data.papers} cards={data.cards} digests={data.digests} />}
    </article>
  )
}

/* ───────── 左欄:大主題 → 子主題 樹 ───────── */
type Scope = { scope: string; areas: { a: AreaSummary | null; ts: TopicSummary[] }[] }

function buildTree(topics: TopicSummary[], areas: AreaSummary[], term: string): Scope[] {
  const tById = new Map(topics.map((t) => [t.id, t]))
  const hit = (s: string) => !term || s.toLowerCase().includes(term)
  const tHit = (t: TopicSummary) => hit(`${t.name} ${t.summary} ${t.papers.map((p) => p.title).join(' ')}`)
  const scopes = new Map<string, Scope>()
  const scopeEntry = (label: string) => {
    if (!scopes.has(label)) scopes.set(label, { scope: label, areas: [] })
    return scopes.get(label)!
  }
  const placed = new Set<string>()
  for (const a of areas) {
    const all = a.topics.map((x) => tById.get(x)).filter(Boolean) as TopicSummary[]
    all.forEach((t) => placed.add(t.id))
    const ts = hit(`${a.name} ${a.summary}`) ? all : all.filter(tHit)
    if (ts.length) scopeEntry(scopeOf(a)).areas.push({ a, ts })
  }
  const loose = new Map<string, TopicSummary[]>()
  for (const t of topics) {
    if (placed.has(t.id) || t.style === 'synthesis-v2' || !tHit(t)) continue
    loose.set(scopeOf(t), [...(loose.get(scopeOf(t)) ?? []), t])
  }
  for (const [label, ts] of loose) scopeEntry(label).areas.push({ a: null, ts })
  return [...scopes.values()]
}

function Rail({ sel, onPick, onCreateFusion }: { sel?: string; onPick?: () => void; onCreateFusion: () => void }) {
  const topics = useQuery({ queryKey: ['ktopics'], queryFn: getTopics, staleTime: 60_000 })
  const areas = useQuery({ queryKey: ['kareas'], queryFn: getAreas, staleTime: 60_000 })
  const [q, setQ] = useState('')
  const term = useDeferredValue(q.trim().toLowerCase())
  const tree = useMemo(() => buildTree(topics.data ?? [], areas.data ?? [], term), [topics.data, areas.data, term])
  const synthTopics = useMemo(
    () => (topics.data ?? []).filter((t) => t.style === 'synthesis-v2' && (!term || `${t.name} ${t.question ?? ''} ${t.summary}`.toLowerCase().includes(term))),
    [topics.data, term],
  )
  // 搜尋時直接列出標題符合的論文(標明所在子主題),不必先猜它在哪個主題
  const paperHits = useMemo(() => {
    if (term.length < 2) return []
    const out: { p: { id: string; title: string }; t: TopicSummary }[] = []
    for (const t of topics.data ?? []) {
      for (const p of t.papers) {
        if (p.title.toLowerCase().includes(term)) out.push({ p, t })
        if (out.length >= 30) return out
      }
    }
    return out
  }, [topics.data, term])
  const [open, setOpen] = useState<Set<string>>(new Set())
  // 選到子主題時,自動展開它所屬的大主題
  const selArea = sel && (isAreaId(sel) ? sel : topics.data?.find((t) => t.id === sel)?.area)
  useEffect(() => {
    if (selArea) setOpen((s) => (s.has(selArea) ? s : new Set(s).add(selArea)))
  }, [selArea])
  const toggle = (id: string) => setOpen((s) => { const n = new Set(s); if (n.has(id)) n.delete(id); else n.add(id); return n })

  return (
    <aside className="topics-rail" aria-label="主題清單">
      <div className="topics-rail-head">
        <div className="topics-rail-top">
          <h2><Books size={16} />主題整合 {areas.data && <span className="num">{areas.data.length} 大主題 · {fmt(topics.data?.length ?? 0)} 子主題</span>}</h2>
          <button type="button" className="btn btn-primary btn-sm" onClick={onCreateFusion}>
            <Plus size={14} />新建融合
          </button>
        </div>
        <div className="input-icon">
          <MagnifyingGlass size={16} />
          <input className="input" type="search" value={q} onChange={(e) => setQ(e.target.value)}
            placeholder="搜尋主題或論文標題…" aria-label="搜尋主題" />
        </div>
      </div>
      {(topics.isLoading || areas.isLoading) && <TextSkeleton lines={8} />}
      {topics.error && <ErrorState error={topics.error} onRetry={() => topics.refetch()} />}
      {topics.data && tree.length === 0 && paperHits.length === 0 && (
        <p className="topics-none">沒有符合「{q.trim()}」的主題或論文；試試英文關鍵字或較短的詞。</p>
      )}
      {paperHits.length > 0 && (
        <div className="topics-hits">
          <div className="topics-scope">論文 · {paperHits.length >= 30 ? '30+' : paperHits.length}</div>
          {paperHits.map(({ p, t }) => {
            const [conf, ...rest] = p.id.split(':')
            return (
              <Link key={p.id + t.id} to={paperHref(conf, rest.join(':'))} className="topics-hit" onClick={onPick}>
                <span className="topics-hit-t">{p.title}</span>
                <span className="topics-hit-in">在「{t.name}」</span>
              </Link>
            )
          })}
          <div className="topics-scope">主題</div>
        </div>
      )}
      {synthTopics.length > 0 && (
        <div>
          <div className="topics-scope">問題融合（Synthesis v2）</div>
          {synthTopics.map((t) => (
            <Link key={t.id} to={topicHref(t.id)} className={`topics-item${t.id === sel ? ' on' : ''}`} onClick={onPick}
              aria-current={t.id === sel ? 'page' : undefined} title={t.question || t.summary}>
              <span className="topics-item-name">{t.name}</span>
              <span className="topics-agent">v{t.revision ?? 1}</span>
              <span className="topics-item-n">{t.papers.length}</span>
            </Link>
          ))}
        </div>
      )}
      {tree.map((s) => (
        <div key={s.scope}>
          <div className="topics-scope">{s.scope}</div>
          {s.areas.map(({ a, ts }) => {
            if (!a) return ts.map((t) => <TopicItem key={t.id} t={t} on={t.id === sel} onPick={onPick} />)
            const isOpen = !!term || open.has(a.id)
            return (
              <div key={a.id} className="topics-area">
                <div className={`topics-area-row${a.id === sel ? ' on' : ''}`}>
                  <button className="topics-caret" aria-expanded={isOpen} aria-label={isOpen ? '收合' : '展開'} onClick={() => toggle(a.id)}>
                    <CaretRight size={12} className={isOpen ? 'rot' : ''} />
                  </button>
                  <Link to={topicHref(a.id)} className="topics-area-name" title={a.summary}
                    aria-current={a.id === sel ? 'page' : undefined}
                    onClick={() => { setOpen((x) => new Set(x).add(a.id)); onPick?.() }}>
                    {a.name}
                  </Link>
                  <span className="topics-item-n">{ts.length}</span>
                </div>
                {isOpen && <div className="topics-sub">{ts.map((t) => <TopicItem key={t.id} t={t} on={t.id === sel} onPick={onPick} />)}</div>}
              </div>
            )
          })}
        </div>
      ))}
    </aside>
  )
}

function TopicItem({ t, on, onPick }: { t: TopicSummary; on: boolean; onPick?: () => void }) {
  // 選到的子主題:下方列出它的方法(與主題頁共用同一份查詢快取)
  const { data } = useQuery({ queryKey: ['topic', t.id], queryFn: () => getTopic(t.id), enabled: on })
  const groups = on && data ? methodGroups(data) : []
  return (
    <>
      <Link to={topicHref(t.id)} className={`topics-item${on ? ' on' : ''}`} onClick={onPick}
        aria-current={on ? 'page' : undefined} title={t.summary}>
        <span className="topics-item-name">{t.name}</span>
        {t.style === 'agent' && <span className="topics-agent" title="Agent 精讀版">Agent</span>}
        <span className="topics-item-n">{t.papers.length}</span>
      </Link>
      {groups.length > 0 && (
        <div className="topics-methods" aria-label="方法">
          {groups.map((g, i) => (
            <Link key={g.name} to={`${topicHref(t.id)}#m-${i}`} className="topics-method" onClick={onPick}>
              <span>{g.name}</span><span className="topics-item-n">{g.papers.length + g.auto.length}</span>
            </Link>
          ))}
        </div>
      )}
    </>
  )
}

/* ───────── 首頁:大主題卡片 ───────── */
function Landing({ onCreateFusion }: { onCreateFusion: () => void }) {
  const topics = useQuery({ queryKey: ['ktopics'], queryFn: getTopics, staleTime: 60_000 })
  const areas = useQuery({ queryKey: ['kareas'], queryFn: getAreas, staleTime: 60_000 })
  const [showLint, setShowLint] = useState(false)
  const lintQ = useQuery({ queryKey: ['klint'], queryFn: getKnowledgeLint, enabled: showLint })
  const tById = new Map((topics.data ?? []).map((t) => [t.id, t]))
  const synthList = (topics.data ?? []).filter((t) => t.style === 'synthesis-v2')
  const [sp, setSp] = useSearchParams()
  const view = sp.get('view') === 'graph' ? 'graph' : 'map'
  const setView = (v: 'map' | 'graph') => setSp(v === 'graph' ? { view: 'graph' } : {}, { replace: true })
  return (
    <>
      <PageHead title="主題整合">
        主動針對研究問題挑選筆記建立四層融合（綜合矩陣 × 論證關係 × SKOS 概念 × 待驗證假說），或瀏覽會議主題地圖。
      </PageHead>
      <div className="toolbar" style={{ marginBottom: 18 }}>
        <div className="seg" role="tablist" aria-label="檢視方式">
          <button role="tab" aria-selected={view === 'map'} className={view === 'map' ? 'on' : ''} onClick={() => setView('map')}>主題地圖</button>
          <button role="tab" aria-selected={view === 'graph'} className={view === 'graph' ? 'on' : ''} onClick={() => setView('graph')}>關係網</button>
        </div>
        <button type="button" className="btn btn-primary" onClick={onCreateFusion}>
          <Plus size={16} />新建問題融合
        </button>
        <button type="button" className="btn btn-ghost" onClick={() => { setShowLint(true); lintQ.refetch() }}>
          <ShieldCheck size={16} />知識庫稽核（Lint）
        </button>
      </div>

      {view === 'graph' && <TopicGraph />}

      {view === 'map' && showLint && (
        <div className="panel syn-lint-panel fade-in">
          <div className="syn-drawer-head">
            <h3>知識庫稽核報告</h3>
            <button type="button" className="btn btn-quiet btn-sm" onClick={() => setShowLint(false)}>關閉</button>
          </div>
          {lintQ.isLoading && <TextSkeleton lines={3} />}
          {lintQ.data && (
            <>
              <div className="meta" style={{ marginBottom: 10 }}>
                <span className="tag">融合頁 {lintQ.data.checked_syntheses}</span>
                <span className="tag">權威概念 {lintQ.data.checked_concepts}</span>
                <span className="tag">帶條件主張 {lintQ.data.checked_claims}</span>
                <span className={`tag ${lintQ.data.ok ? 'tag-agent' : ''}`}>
                  {lintQ.data.ok ? '0 異常 · 全部通過' : `${lintQ.data.problems.length} 項問題`}
                </span>
              </div>
              {lintQ.data.ok ? (
                <p className="syn-ver ok"><CheckCircle size={15} />所有 wikilink、別名唯一性、來源依據與數字核對皆正常。</p>
              ) : (
                <ul className="syn-lint-list">
                  {lintQ.data.problems.map((pr, idx) => (
                    <li key={idx}><Warning size={14} /><span>{pr.message}</span></li>
                  ))}
                </ul>
              )}
            </>
          )}
        </div>
      )}

      {view === 'map' && synthList.length > 0 && (
        <section style={{ marginBottom: 28 }}>
          <h2 style={{ fontSize: 16, fontWeight: 650, marginBottom: 10 }}>問題導向融合筆記（Synthesis v2）</h2>
          <div className="area-cards">
            {synthList.map((t) => (
              <Link key={t.id} to={topicHref(t.id)} className="panel topic-card area-card">
                <div className="topic-card-head">
                  <h3>{t.name}</h3>
                  <span className="topics-agent">v{t.revision ?? 1}</span>
                  <span className="num">{t.papers.length} 篇</span>
                </div>
                {t.question && <p className="syn-card-q">問題：{t.question}</p>}
                {t.summary && <p>{t.summary}</p>}
              </Link>
            ))}
          </div>
        </section>
      )}

      {view === 'map' && topics.data && topics.data.length === 0 && <Empty icon={<Books size={22} />} title="還沒有主題整合筆記" />}
      {view === 'map' && <div className="area-cards">
        {areas.data?.map((a) => (
          <Link key={a.id} to={topicHref(a.id)} className="panel topic-card area-card">
            <div className="topic-card-head"><h3>{a.name}</h3><span className="num">{fmt(a.n_papers)} 篇</span></div>
            {a.summary && <p>{a.summary}</p>}
            <ul>
              {a.topics.slice(0, 5).map((x) => tById.get(x)).filter(Boolean).map((t) => <li key={t!.id}>{t!.name}</li>)}
              {a.topics.length > 5 && <li className="dim">…還有 {a.topics.length - 5} 個子主題</li>}
            </ul>
          </Link>
        ))}
      </div>}
    </>
  )
}

export default function TopicsPage() {
  const { tid } = useParams()
  const [sp] = useSearchParams()
  // 「關係網」分頁本身就能導覽所有主題,收起左側清單,把寬度留給圖
  const graphView = !tid && sp.get('view') === 'graph'
  const [builderOpen, setBuilderOpen] = useState(false)
  const [augmentTarget, setAugmentTarget] = useState<{ id: string; name: string; question: string; paperIds: string[] } | undefined>(undefined)
  const [railCollapsed, setRailCollapsed] = useState(() => Boolean(tid?.startsWith('fusion:')))

  useEffect(() => {
    setRailCollapsed(Boolean(tid?.startsWith('fusion:')))
  }, [tid])

  const openCreate = () => {
    setAugmentTarget(undefined)
    setBuilderOpen(true)
  }
  const openAugment = (t: TopicDetail) => {
    setAugmentTarget({
      id: t.id,
      name: t.name,
      question: t.question || t.name,
      paperIds: t.papers.map((p) => p.id),
    })
    setBuilderOpen(true)
  }

  return (
    <div className={`topics-layout${tid ? ' has-sel' : ''}${(railCollapsed && tid) || graphView ? ' rail-collapsed' : ''}`}>
      {!(railCollapsed && tid) && !graphView && <Rail sel={tid} onCreateFusion={openCreate} />}
      <div className="topics-main">
        {tid ? (
          <>
            <Link className="back topics-back" to="/topics"><ArrowLeft size={16} />所有主題</Link>
            {isAreaId(tid) ? (
              <AreaReader key={tid} aid={tid} />
            ) : (
              <TopicReader
                key={tid}
                tid={tid}
                onAugment={openAugment}
                railCollapsed={railCollapsed}
                onToggleRail={() => setRailCollapsed((c) => !c)}
              />
            )}
          </>
        ) : <Landing onCreateFusion={openCreate} />}
      </div>
      <FusionBuilder
        open={builderOpen}
        onClose={() => setBuilderOpen(false)}
        existingTopic={augmentTarget}
      />
    </div>
  )
}
