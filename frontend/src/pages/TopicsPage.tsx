import { useDeferredValue, useEffect, useMemo, useState } from 'react'
import { Link, Navigate, useLocation, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { ArrowLeft, Books, CaretRight, CheckCircle, MagnifyingGlass, Plus, ShieldCheck, SidebarSimple, Warning } from '@phosphor-icons/react'
import {
  getArea, getAreas, getFusionUpdateCounts, getKnowledgeLint, getTopic, getTopics, isAreaId, topicHref,
  type AreaSummary, type TopicDetail, type TopicPaper, type TopicSummary,
} from '../api/client'
import FusionBuilder from '../components/FusionBuilder'
import { parseCompare, type ComparePreset } from '../compareLink'
import TopicGraph from '../components/TopicGraph'
import { AtlasLanesMindMap, AtlasRadialMindMap, type MindMapGroup } from '../components/AtlasMindMaps'
import TopicGraphStudio from '../components/TopicGraphStudio'
import SynthesisView from '../components/SynthesisView'
import TopicCompare from '../components/TopicCompare'
import TopicDigest, { Toc, topicMap } from '../components/TopicDigest'
import { FindingBody, findingTitle } from '../components/TopicNoteInline'
import { RoutePaperRow, headline } from '../components/PaperDigest'
import ObsidianNote from '../components/ObsidianNote'
import Crumbs, { SCOPE_LABEL } from '../components/Crumbs'
import { paperHref } from '../components/PaperCard'
import { Empty, ErrorState, PageHead, TextSkeleton, fmt } from '../components/ui'

/* 主題整合:三層 —— 大主題(area)→ 子主題(topic)→ 個別論文筆記。
   左欄是可收合的樹;右欄依選取顯示:
   - 大主題:子主題地圖 + 領域總覽(跨子主題整合)
   - 子主題:「依方法」(每類做法一區,底下是論文,點開看精讀)、「依發現」(每條發現附依據論文)、「整合摘要」
   筆記內的 [[論文]] / [[子主題]] 由 ObsidianNote 轉成站內連結。 */

// 主題地圖的會議分頁順序:有列在這裡的照順序,其餘排後面
const RAIL_KEY = 'pa.topicsRail'
const SCOPE_ORDER = ['emnlp2026', 'neurips2026', 'icml2026', 'cvpr2026', 'iclr2026', 'acl2026', 'all']
const scopeOf = (t: { scope?: string }) => SCOPE_LABEL[t.scope ?? ''] ?? (t.scope || '早期主題（v2 筆記）')
// 正文去掉 frontmatter、重複的 # 標題與「系統生成」說明框(頁首已呈現)
const stripHead = (md: string) => md.replace(/^---\n[\s\S]*?\n---\n\s*(?:# [^\n]*\n+)?(?:> [^\n]*\n)*/, '')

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
        <Crumbs items={[
          { label: '主題整合', to: '/topics' },
          { label: scopeOf(data), to: `/topics?scope=${encodeURIComponent(data.scope ?? '')}` },
          { label: data.name },
        ]} />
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
            <div className="tl-grid tl-grid-sub">
              {ts.map((t) => (
                <Link key={t.id} to={topicHref(t.id)} className="tl-card tl-card-sub">
                  <div className="tl-card-head"><h3>{t.name}</h3><span className="num">{t.n_papers} 篇</span></div>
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
  const toc = useMemo(() => groups.map((g, i) => ({ id: `m-${i}`, label: g.name })), [data])  // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="dg-wrap">
      <div className="tr-view">
        {groups.map((g, i) => (
          <section key={g.name} id={`m-${i}`} className="tr-sec">
            <header className="tr-sec-h">
              <span className="tr-sec-n" aria-hidden>{i + 1}</span>
              <h2>{g.name}</h2>
              <span className="tr-sec-count">{g.papers.length + g.auto.length} 篇</span>
            </header>
            {g.intro && <p className="tr-sec-idea">{g.intro}</p>}
            <PaperList data={data} papers={g.papers} />
            {g.auto.length > 0 && (
              <>
                <div className="tr-sub-h">相近論文 <span>依內容相似度歸入這一類</span></div>
                <PaperList data={data} papers={g.auto} />
              </>
            )}
          </section>
        ))}
      </div>
      <Toc items={toc} />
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

/* 一條發現 = 一列:平常只看標題(好掃讀),點開才看結構化說明(結論 / 依據逐條)與依據論文 */
function FindingRow({ data, f, open, onToggle }: {
  data: TopicDetail; f: TopicDetail['findings'][number]; open: boolean; onToggle: () => void
}) {
  const byId = new Map(data.papers.map((p) => [p.id, p]))
  const ps = f.papers.map((x) => byId.get(x)).filter(Boolean) as TopicPaper[]
  return (
    <li className={`tr-f${open ? ' is-open' : ''}`}>
      <button className="tr-f-h" aria-expanded={open} onClick={onToggle}>
        <CaretRight size={14} className="tr-f-caret" aria-hidden />
        <span className="tr-f-t">{findingTitle(f.title, f.text)}</span>
        {ps.length > 0 && <span className="tr-f-n">{ps.length} 篇</span>}
      </button>
      {open && (
        <div className="tr-f-body">
          {f.text && <FindingBody text={f.text} />}
          {ps.length > 0 && (
            <>
              <div className="tr-sub-h">依據論文</div>
              <PaperList data={data} papers={ps} />
            </>
          )}
        </div>
      )}
    </li>
  )
}

function FindingsView({ data }: { data: TopicDetail }) {
  const groups = KINDS.map((x) => ({ ...x, fs: data.findings.filter((f) => f.kind === x.k) })).filter((g) => g.fs.length)
  const [open, setOpen] = useState<Set<string>>(new Set())
  const toc = useMemo(() => groups.map((g) => ({ id: `f-${g.k}`, label: `${g.label}（${g.fs.length}）` })), [data])  // eslint-disable-line react-hooks/exhaustive-deps
  if (!groups.length) return <p className="dim">這個子主題還沒有整理出發現；等 agent 精讀版產生後就會出現。</p>
  const all = groups.flatMap((g) => g.fs.map((_f, i) => `${g.k}-${i}`))
  const allOpen = all.every((k) => open.has(k))
  const toggle = (k: string) => setOpen((o) => { const n = new Set(o); if (n.has(k)) n.delete(k); else n.add(k); return n })
  return (
    <div className="dg-wrap">
      <div className="tr-view">
        <div className="tr-tools">
          <button className="tr-tool" onClick={() => setOpen(allOpen ? new Set() : new Set(all))}>
            {allOpen ? '全部收合' : '全部展開'}
          </button>
        </div>
        {groups.map((g) => (
          <section key={g.k} id={`f-${g.k}`} className={`tr-sec tr-kind-${g.k}`}>
            <header className="tr-sec-h">
              <span className="tr-kind-dot" aria-hidden />
              <h2>{g.label}</h2>
              <span className="tr-sec-count">{g.fs.length} 條</span>
            </header>
            <p className="tr-sec-idea">{g.hint}</p>
            <ul className="tr-fs">
              {g.fs.map((f, i) => (
                <FindingRow key={i} data={data} f={f} open={open.has(`${g.k}-${i}`)} onToggle={() => toggle(`${g.k}-${i}`)} />
              ))}
            </ul>
          </section>
        ))}
      </div>
      <Toc items={toc} />
    </div>
  )
}

/* ───────── 子主題頁 ───────── */
type Tab = 'studio' | 'overview' | 'methods' | 'findings' | 'compare'

function TopicReader({
  tid,
  onAugment,
  railCollapsed,
  onToggleRail,
}: {
  tid: string
  onAugment: (t: TopicDetail, addIds?: string[]) => void
  railCollapsed: boolean
  onToggleRail: () => void
}) {
  const { data, isLoading, error, refetch } = useQuery({ queryKey: ['topic', tid], queryFn: () => getTopic(tid) })
  const { hash } = useLocation()
  const [sp] = useSearchParams()
  const navigate = useNavigate()
  // 舊網址指向已被合併的子主題時,API 回傳合併後的主題 → 換成新網址
  useEffect(() => { if (data && data.id !== tid) navigate(topicHref(data.id), { replace: true }) }, [data, tid, navigate])
  const initTab = (): Tab => (sp.get('tab') === 'compare' ? 'compare' : 'studio')
  const [tab, setTab] = useState<Tab>(initTab)
  useEffect(() => { window.scrollTo({ top: 0 }); setTab(sp.get('tab') === 'compare' ? 'compare' : 'studio') }, [tid]) // eslint-disable-line react-hooks/exhaustive-deps
  // 左欄點方法 → #m-<i>:切到「方法」並捲到該區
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
        onAugment={(ids) => onAugment(data, ids)}
        railCollapsed={railCollapsed}
        onToggleRail={onToggleRail}
      />
    )
  }
  const lead = data.md.match(/^## 一句話[^\n]*\n+([\s\S]*?)(?=^## |$(?![\s\S]))/m)?.[1]?.trim()
  const nGroups = methodGroups(data).length
  const tabs: { k: Tab; label: string; n?: number }[] = [
    { k: 'studio', label: '圖譜工作台' },
    { k: 'overview', label: '完整綜述' },
    { k: 'methods', label: '方法', n: nGroups },
    ...(data.findings.length ? [{ k: 'findings' as Tab, label: '發現', n: data.findings.length }] : []),
    ...((data.snapshot_count ?? 0) > 0 ? [{ k: 'compare' as Tab, label: '前後對比', n: (data.snapshot_count ?? 0) > 1 ? data.snapshot_count : undefined }] : []),
  ]
  const pick = (k: Tab) => { setTab(k); const top = document.querySelector('.tr-tabs')?.getBoundingClientRect().top; if (top !== undefined && top < 0) document.querySelector('.tr-tabs')?.scrollIntoView({ block: 'start' }) }
  return (
    <article className={`topic-read tr fade-in${tab === 'studio' ? ' is-studio' : ''}`}>
      <header className="tr-head">
        <Crumbs items={[
          { label: '主題整合', to: '/topics' },
          { label: scopeOf(data), to: `/topics?scope=${encodeURIComponent(data.scope ?? '')}` },
          ...(data.area ? [{ label: data.area.name, to: topicHref(data.area.id) }] : []),
          { label: data.name },
        ]} />
        <h1>{data.name}</h1>
        <div className="tr-stats">
          <span><b>{fmt(data.papers.length)}</b> 篇論文</span>
          <span><b>{nGroups}</b> 類方法</span>
          {data.findings.length > 0 && <span><b>{data.findings.length}</b> 條發現</span>}
          {data.style === 'agent' && data.agent && (
            <span className="tr-badge" title={`agent 讀了 ${data.agent.papers_read} 篇、${data.agent.tool_calls} 次工具呼叫`}>
              <CheckCircle size={13} weight="fill" aria-hidden />Agent 精讀版
            </span>
          )}
        </div>
        {lead && <div className="tr-lead"><ObsidianNote src={lead} /></div>}
      </header>
      <div className="tr-tabs" role="tablist" aria-label="檢視方式">
        {tabs.map((t) => (
          <button key={t.k} role="tab" aria-selected={tab === t.k} className={tab === t.k ? 'on' : ''} onClick={() => pick(t.k)}>
            {t.label}{t.n !== undefined && <span className="num">{t.n}</span>}
          </button>
        ))}
      </div>
      <div role="tabpanel" className="tr-panel">
        {tab === 'studio' && <TopicGraphStudio data={data} lead={lead} />}
        {tab === 'overview' && (
          <TopicDigest md={stripHead(data.md)} omit={['lead', 'routes', ...(data.findings.length ? ['findings' as const] : [])]}
            papers={data.papers} cards={data.cards} digests={data.digests} />
        )}
        {tab === 'methods' && <MethodsView data={data} />}
        {tab === 'findings' && <FindingsView data={data} />}
        {tab === 'compare' && <TopicCompare topicId={data.id} />}
      </div>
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

function Rail({ sel, onPick, onCreateFusion, onCollapse }: { sel?: string; onPick?: () => void; onCreateFusion: () => void; onCollapse?: () => void }) {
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
  // 大主題一律預設收合(點箭頭才展開);閱讀子主題時,只把它所屬的大主題標成目前位置,不自動展開
  const selArea = sel && !isAreaId(sel) ? topics.data?.find((t) => t.id === sel)?.area : undefined
  const toggle = (id: string) => setOpen((s) => { const n = new Set(s); if (n.has(id)) n.delete(id); else n.add(id); return n })
  // 左欄只列「目前所在的會議」(其他會議回首頁切換);閱讀問題融合時只列問題融合
  const selTopic = sel ? topics.data?.find((t) => t.id === sel) : undefined
  const selAreaObj = sel && isAreaId(sel) ? areas.data?.find((a) => a.id === sel) : undefined
  const isSynth = selTopic?.style === 'synthesis-v2'
  const curScope = isSynth ? '' : selAreaObj ? scopeOf(selAreaObj) : selTopic ? scopeOf(selTopic) : ''
  const scopeTree = tree.filter((x) => x.scope === curScope)
  const scopeKey = selAreaObj?.scope ?? selTopic?.scope ?? ''
  const nAreas = scopeTree.reduce((n, x) => n + x.areas.filter((r) => r.a).length, 0)
  const scopePaperHits = isSynth ? [] : paperHits.filter(({ t }) => scopeOf(t) === curScope)
  void onCreateFusion  // 新建融合只放在首頁頁首(單一主要動作)

  return (
    <aside className="topics-rail" aria-label="主題清單">
      <div className="topics-rail-head">
        <Link className="rail-back" to={isSynth ? '/fusions' : scopeKey ? `/topics?scope=${encodeURIComponent(scopeKey)}` : '/topics'}>
          <ArrowLeft size={14} />{isSynth ? '所有問題融合' : '所有主題'}
        </Link>
        {onCollapse && (
          <button type="button" className="rail-close" onClick={onCollapse} aria-expanded aria-label="收合主題清單" title="收合主題清單">
            <SidebarSimple size={16} aria-hidden />
          </button>
        )}
        <div className="rail-scope">
          <h2>{isSynth ? '問題融合' : curScope || '主題'}</h2>
          <span className="num">{isSynth ? `${synthTopics.length} 篇` : `${nAreas} 個大主題`}</span>
        </div>
        <div className="input-icon">
          <MagnifyingGlass size={16} />
          <input className="input" type="search" value={q} onChange={(e) => setQ(e.target.value)}
            placeholder={isSynth ? '搜尋問題融合…' : `在 ${curScope || '這裡'} 搜尋…`} aria-label="搜尋主題" />
        </div>
      </div>
      {(topics.isLoading || areas.isLoading) && <TextSkeleton lines={8} />}
      {topics.error && <ErrorState error={topics.error} onRetry={() => topics.refetch()} />}
      {topics.data && (isSynth ? synthTopics.length === 0 : scopeTree.length === 0 && scopePaperHits.length === 0) && (
        <p className="topics-none">沒有符合「{q.trim()}」的主題或論文；試試英文關鍵字或較短的詞。</p>
      )}
      {scopePaperHits.length > 0 && (
        <div className="topics-hits">
          <div className="topics-scope">論文 · {scopePaperHits.length >= 30 ? '30+' : scopePaperHits.length}</div>
          {scopePaperHits.map(({ p, t }) => {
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
      {isSynth && synthTopics.length > 0 && (
        <div>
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
      {!isSynth && scopeTree.map((s) => (
        <div key={s.scope}>
          {s.areas.map(({ a, ts }) => {
            if (!a) return ts.map((t) => <TopicItem key={t.id} t={t} on={t.id === sel} onPick={onPick} />)
            const isOpen = !!term || open.has(a.id)
            return (
              <div key={a.id} className="topics-area">
                <div className={`topics-area-row${a.id === sel || a.id === selArea ? ' on' : ''}`}>
                  <button className="topics-caret" aria-expanded={isOpen} aria-label={isOpen ? '收合' : '展開'} onClick={() => toggle(a.id)}>
                    <CaretRight size={12} className={isOpen ? 'rot' : ''} />
                  </button>
                  <Link to={topicHref(a.id)} className="topics-area-name" title={a.summary}
                    aria-current={a.id === sel ? 'page' : undefined}
                    onClick={() => onPick?.()}>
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
/* 主題整合首頁(依 ui-ux-pro-max 重整):
   - 只有一個主要動作(新建問題融合),稽核降為次要;左側清單在首頁隱藏(內容與主區重複),進到主題頁才出現
   - 搜尋放在主區最上方,同時篩選問題融合、大主題、子主題,並直接列出標題符合的論文
   - 問題融合改成清單列(好掃讀),會議主題地圖一次看一個會議 */
function Landing() {
  const topics = useQuery({ queryKey: ['ktopics'], queryFn: getTopics, staleTime: 60_000 })
  const areas = useQuery({ queryKey: ['kareas'], queryFn: getAreas, staleTime: 60_000 })
  const [showLint, setShowLint] = useState(false)
  const lintQ = useQuery({ queryKey: ['klint'], queryFn: getKnowledgeLint, enabled: showLint })
  const tById = useMemo(() => new Map((topics.data ?? []).map((t) => [t.id, t])), [topics.data])
  const nav = useNavigate()
  const [sp, setSp] = useSearchParams()
  const rawView = sp.get('view')
  const view: 'radial' | 'lanes' | 'map' | 'graph' =
    rawView === 'graph' || rawView === 'map' || rawView === 'lanes' || rawView === 'radial'
      ? rawView
      : 'radial'
  const setView = (v: 'radial' | 'lanes' | 'map' | 'graph') => setSp((prev) => {
    const n = new URLSearchParams(prev)
    if (v === 'radial') n.delete('view')
    else n.set('view', v)
    return n
  }, { replace: true })
  const [q, setQ] = useState('')
  const [onlyCompared, setOnlyCompared] = useState(false)
  const term = useDeferredValue(q.trim().toLowerCase())
  const comparedTopics = useMemo(
    () => (topics.data ?? []).filter((t) => t.style !== 'synthesis-v2' && (t.snapshot_count ?? 0) > 0),
    [topics.data],
  )
  const hit = (s: string | undefined) => !term || (s ?? '').toLowerCase().includes(term)
  const topicHit = (t: TopicSummary) => hit(t.name) || hit(t.summary) || (term.length >= 2 && t.papers.some((p) => hit(p.title)))

  // 會議分頁:各會議的大主題數,依 SCOPE_ORDER 排;目前選的記在網址 ?scope=
  const scopes = useMemo(() => {
    const c = new Map<string, number>()
    for (const a of areas.data ?? []) c.set(a.scope || '', (c.get(a.scope || '') ?? 0) + 1)
    const rank = (x: string) => { const k = SCOPE_ORDER.indexOf(x); return k < 0 ? 99 : k }
    return [...c.entries()].sort((x, y) => rank(x[0]) - rank(y[0]))
  }, [areas.data])
  const scope = scopes.some(([x]) => x === sp.get('scope')) ? sp.get('scope')! : scopes[0]?.[0] ?? ''
  const setScope = (x: string) => setSp((prev) => { const n = new URLSearchParams(prev); n.set('scope', x); return n }, { replace: true })
  // 每個大主題:符合搜尋的子主題排前面;搜尋時跨會議顯示,分頁上的數字改成符合數
  const areaRows = useMemo(() => (areas.data ?? []).map((a) => {
    const ts = a.topics.map((x) => tById.get(x)).filter(Boolean) as TopicSummary[]
    const matched = term ? ts.filter(topicHit) : []
    const show = !term || hit(a.name) || hit(a.summary) || matched.length > 0
    return { a, ts: term ? [...matched, ...ts.filter((t) => !matched.includes(t))] : ts, matched: matched.length, show }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }), [areas.data, tById, term])
  const shownIn = (x: string) => areaRows.filter((r) => r.show && (r.a.scope || '') === x)
  const paperHits = useMemo(() => {
    if (term.length < 2) return []
    const out: { id: string; title: string; t: TopicSummary }[] = []
    for (const t of topics.data ?? []) for (const p of t.papers) {
      if (p.title.toLowerCase().includes(term) && !out.some((o) => o.id === p.id)) out.push({ ...p, t })
      if (out.length >= 8) return out
    }
    return out
  }, [topics.data, term])
  const nTopics = (topics.data ?? []).filter((t) => t.style !== 'synthesis-v2').length

  return (
    <div className="tl">
      <PageHead title="主題整合" actions={<button type="button" className="btn btn-ghost btn-sm" onClick={() => { setShowLint(true); lintQ.refetch() }} title="檢查 wikilink、別名、來源依據與數字">
            <ShieldCheck size={16} />稽核
          </button>}>{areas.data && <>{areas.data.length} 個大主題 · {fmt(nTopics)} 個子主題</>}</PageHead>

      <div className="tl-bar">
        <div className="seg" role="tablist" aria-label="檢視方式">
          <button role="tab" aria-selected={view === 'radial'} className={view === 'radial' ? 'on' : ''} onClick={() => setView('radial')}>放射心智圖</button>
          <button role="tab" aria-selected={view === 'lanes'} className={view === 'lanes' ? 'on' : ''} onClick={() => setView('lanes')}>架構泳道</button>
          <button role="tab" aria-selected={view === 'map'} className={view === 'map' ? 'on' : ''} onClick={() => setView('map')}>主題地圖</button>
          <button role="tab" aria-selected={view === 'graph'} className={view === 'graph' ? 'on' : ''} onClick={() => setView('graph')}>關係網</button>
        </div>
        {view !== 'graph' && (
          <label className="tl-search input-icon">
            <MagnifyingGlass size={16} aria-hidden />
            <input className="input" type="search" value={q} onChange={(e) => setQ(e.target.value)}
              placeholder="搜尋主題、子主題或論文標題…" aria-label="搜尋主題、子主題或論文標題" />
          </label>
        )}
        {comparedTopics.length > 0 && (
          <button type="button" className={`btn btn-sm ${onlyCompared ? 'btn-primary' : 'btn-ghost'}`}
            aria-pressed={onlyCompared} onClick={() => setOnlyCompared((v) => !v)}>
            前後對比（{comparedTopics.length}）
          </button>
        )}
      </div>

      {onlyCompared && comparedTopics.length > 0 ? (
        <section className="tl-sec">
          <ul className="tl-list">
            {comparedTopics.filter(topicHit).map((t) => (
              <li key={t.id}>
                <Link className="tl-row" to={`${topicHref(t.id)}?tab=compare`}>
                  <span className="tl-row-main">
                    <b>{t.name}</b>
                    {t.summary && <span className="tl-row-sub">{t.summary}</span>}
                  </span>
                  <span className="tl-row-meta">{t.papers.length} 篇 · {t.snapshot_count} 版快照</span>
                  <CaretRight size={14} className="tl-row-go" aria-hidden />
                </Link>
              </li>
            ))}
          </ul>
        </section>
      ) : (
        <>
      {view === 'graph' && (
        <>
          {/* 關係網依會議分開計算 → 與主題地圖共用同一組會議分頁(?scope=) */}
          <div className="map-scopes graph-scopes" role="tablist" aria-label="會議">
            {scopes.map(([x, n]) => (
              <button key={x} role="tab" aria-selected={x === scope} className={x === scope ? 'on' : ''} onClick={() => setScope(x)}>
                {SCOPE_LABEL[x] ?? x}<span className="num">{n}</span>
              </button>
            ))}
          </div>
          <TopicGraph key={scope} scope={scope} />
        </>
      )}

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

      {view === 'map' && (topics.isLoading || areas.isLoading) && <TextSkeleton lines={10} />}
      {view === 'map' && topics.data && topics.data.length === 0 && <Empty icon={<Books size={22} />} title="還沒有主題整合筆記" />}

      {view === 'map' && paperHits.length > 0 && (
        <section className="tl-sec">
          <h2 className="tl-sec-title">符合的論文 <span className="num">{paperHits.length}{paperHits.length >= 8 ? '+' : ''}</span></h2>
          <ul className="tl-list">
            {paperHits.map((p) => {
              const [c, ...rest] = p.id.split(':')
              return (
                <li key={p.id}>
                  <Link className="tl-row" to={paperHref(c, rest.join(':'))}>
                    <span className="tl-row-main"><b>{p.title}</b><span className="tl-row-sub">在「{p.t.name}」</span></span>
                    <CaretRight size={14} className="tl-row-go" aria-hidden />
                  </Link>
                </li>
              )
            })}
          </ul>
        </section>
      )}


      {(view === 'radial' || view === 'lanes') && areas.data && areas.data.length > 0 && (() => {
        const activeRows = (term ? areaRows.filter((r) => r.show) : shownIn(scope))
          .slice()
          .sort((r1, r2) => r2.a.n_papers - r1.a.n_papers)
        const groups: MindMapGroup[] = activeRows.map(({ a, ts }) => ({
          id: a.id,
          title: a.name,
          countLabel: `${fmt(a.n_papers)} 篇`,
          onClick: () => nav(topicHref(a.id)),
          items: ts.map((t) => ({
            id: t.id,
            title: t.name,
            countLabel: `${t.papers.length} 篇`,
            onClick: () => nav(topicHref(t.id)),
          })),
        }))
        const scopeTotal = activeRows.reduce((s, r) => s + r.a.n_papers, 0)
        return (
          <section className="tl-sec">
            {!term && (
              <div className="map-scopes" role="tablist" aria-label="會議">
                {scopes.map(([x, n]) => (
                  <button key={x} role="tab" aria-selected={x === scope} className={x === scope ? 'on' : ''} onClick={() => setScope(x)}>
                    {SCOPE_LABEL[x] ?? x}<span className="num">{n}</span>
                  </button>
                ))}
              </div>
            )}
            {groups.length === 0 ? (
              <Empty icon={<MagnifyingGlass size={22} />} title={`找不到「${q.trim()}」`}>換個關鍵字或切換會議。</Empty>
            ) : view === 'radial' ? (
              <AtlasRadialMindMap
                key={scope + '|' + term}
                kicker={term ? '搜尋結果' : (SCOPE_LABEL[scope] ?? scope)}
                centerValue={fmt(scopeTotal)}
                centerSub={`${groups.length} 大主題 · ${groups.reduce((s, g) => s + g.items.length, 0)} 子主題`}
                groups={groups}
                forceExpandAll={Boolean(term)}
              />
            ) : (
              <AtlasLanesMindMap key={scope + '|' + term} groups={groups} />
            )}
          </section>
        )
      })()}

      {view === 'map' && areas.data && areas.data.length > 0 && (
        <section className="tl-sec">
          <div className="tl-sec-head">
            <h2 className="tl-sec-title">會議主題地圖</h2>
          </div>
          {!term && (
            <div className="map-scopes" role="tablist" aria-label="會議">
              {scopes.map(([x, n]) => (
                <button key={x} role="tab" aria-selected={x === scope} className={x === scope ? 'on' : ''} onClick={() => setScope(x)}>
                  {SCOPE_LABEL[x] ?? x}<span className="num">{n}</span>
                </button>
              ))}
            </div>
          )}
          {(term ? scopes.map(([x]) => x) : [scope]).map((x) => {
            const rows = shownIn(x).sort((r1, r2) => (term ? r2.matched - r1.matched : 0) || r2.a.n_papers - r1.a.n_papers)
            if (!rows.length) return null
            return (
              <div key={x} className="tl-scope">
                {term && <h3 className="tl-scope-title">{SCOPE_LABEL[x] ?? x}<span className="num">{rows.length}</span></h3>}
                <div className="tl-grid">
                  {rows.map(({ a, ts, matched }) => (
                    <Link key={a.id} to={topicHref(a.id)} className="tl-card">
                      <div className="tl-card-head">
                        <h3>{a.name}</h3>
                        <span className="num">{fmt(a.n_papers)} 篇</span>
                      </div>
                      {a.summary && <p>{a.summary}</p>}
                      <div className="tl-card-foot">
                        <span className="tl-card-count">{term && matched ? `${matched} 個子主題符合` : `${ts.length} 個子主題`}</span>
                        <div className="area-chips">
                          {ts.slice(0, 3).map((t, k) => <span key={t.id} className={term && k < matched ? 'hit' : ''}>{t.name}</span>)}
                          {ts.length > 3 && <span className="more">+{ts.length - 3}</span>}
                        </div>
                      </div>
                    </Link>
                  ))}
                </div>
              </div>
            )
          })}
          {term && areaRows.every((r) => !r.show) && paperHits.length === 0 && (
            <Empty icon={<MagnifyingGlass size={22} />} title={`找不到「${q.trim()}」`}>換個關鍵字，或用英文論文標題搜尋。</Empty>
          )}
        </section>
      )}
        </>
      )}
    </div>
  )
}

/* ───────── 問題融合列表(/fusions) ───────── */
/* 針對一個研究問題、挑幾篇論文做的四層深度融合;和自動分群的主題地圖是不同的東西,所以獨立一區 */
function FusionList({ onCreate }: { onCreate: () => void }) {
  const topics = useQuery({ queryKey: ['ktopics'], queryFn: getTopics, staleTime: 60_000 })
  // 背景還在算時每 15 秒再問一次，算完就停
  const updates = useQuery({
    queryKey: ['fusion-update-counts'], queryFn: getFusionUpdateCounts, staleTime: 5 * 60_000,
    refetchInterval: (q) => (q.state.data?.pending ? 15_000 : false),
  })
  const [q, setQ] = useState('')
  const term = useDeferredValue(q.trim().toLowerCase())
  const hit = (x?: string) => !term || (x ?? '').toLowerCase().includes(term)
  const list = (topics.data ?? []).filter((t) => t.style === 'synthesis-v2')
  const shown = list.filter((t) => hit(t.name) || hit(t.question) || hit(t.summary))
  return (
    <div className="tl">
      <header className="tl-head">
        <div className="tl-title">
          <h1>問題融合</h1>
          <p>先寫下一個研究問題、挑幾篇相關論文，系統把它們的筆記拆成主張、比對一致與衝突，整理成回答這個問題的筆記。</p>
          {topics.data && <div className="tl-stats">{list.length} 篇問題融合</div>}
        </div>
        <div className="tl-actions">
          <button type="button" className="btn btn-primary" onClick={onCreate}><Plus size={16} />新建問題融合</button>
        </div>
      </header>
      {list.length > 3 && (
        <div className="tl-bar">
          <label className="tl-search input-icon">
            <MagnifyingGlass size={16} aria-hidden />
            <input className="input" type="search" value={q} onChange={(e) => setQ(e.target.value)}
              placeholder="搜尋問題或標題…" aria-label="搜尋問題融合" />
          </label>
        </div>
      )}
      {topics.isLoading && <TextSkeleton lines={8} />}
      {topics.error && <ErrorState error={topics.error} onRetry={() => topics.refetch()} />}
      {topics.data && list.length === 0 && (
        <Empty icon={<Books size={22} />} title="還沒有問題融合">按右上角「新建問題融合」，輸入研究問題並挑選至少 2 篇論文。</Empty>
      )}
      {topics.data && list.length > 0 && shown.length === 0 && <p className="topics-none">沒有符合「{q.trim()}」的問題融合。</p>}
      {shown.length > 0 && (
        <ul className="tl-list">
          {shown.map((t) => (
            <li key={t.id}>
              <Link className="tl-row" to={topicHref(t.id)}>
                <span className="tl-row-main">
                  <b>{t.name}</b>
                  {t.question && <span className="tl-row-sub">{t.question}</span>}
                </span>
                <span className="tl-row-meta">
                  {(updates.data?.items[t.id] ?? 0) > 0 && <span className="tl-new">{updates.data!.items[t.id]} 篇新論文</span>}
                  {t.papers.length} 篇<span className="tl-ver">v{t.revision ?? 1}</span>
                </span>
                <CaretRight size={14} className="tl-row-go" aria-hidden />
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

export default function TopicsPage() {
  const { tid } = useParams()
  const { pathname } = useLocation()
  // /fusions:問題融合獨立一區(列表與融合頁);舊網址 /topics/fusion:* 轉到新位置
  const isFusionArea = pathname.startsWith('/fusions')
  const [sp, setSp] = useSearchParams()
  // 從問答「比較引用論文」帶入：/fusions?compare=conf:id,…&q=原問題。開著視窗時參數留在網址，重新整理也能接著做
  const compareKey = isFusionArea && !tid ? (sp.get('compare') ?? '') + '|' + (sp.get('q') ?? '') : ''
  const comparePreset = useMemo(
    () => (compareKey ? parseCompare(sp) : null),
    [compareKey],  // eslint-disable-line react-hooks/exhaustive-deps
  )
  // 「關係網」分頁本身就能導覽所有主題,收起左側清單,把寬度留給圖
  const graphView = !tid && sp.get('view') === 'graph'
  const [builderOpen, setBuilderOpen] = useState(false)
  const [augmentTarget, setAugmentTarget] = useState<{ id: string; name: string; question: string; paperIds: string[] } | undefined>(undefined)
  // 左側主題清單預設收起(把寬度留給閱讀),按「主題清單」展開;選擇記在 localStorage。
  // 問題融合頁一律先收起(它有自己的寬版脈絡圖與切換按鈕)
  const railPref = () => { try { return localStorage.getItem(RAIL_KEY) === 'open' } catch { return false } }
  const [railCollapsed, setRailCollapsed] = useState(() => tid?.startsWith('fusion:') || !railPref())

  useEffect(() => {
    setRailCollapsed(Boolean(tid?.startsWith('fusion:')) || !railPref())
  }, [tid])
  const toggleRail = () => setRailCollapsed((c) => {
    if (!tid?.startsWith('fusion:')) { try { localStorage.setItem(RAIL_KEY, c ? 'open' : 'closed') } catch { /* 無痕模式 */ } }
    return !c
  })

  const openCreate = () => {
    setAugmentTarget(undefined)
    setBuilderOpen(true)
  }
  useEffect(() => {
    if (comparePreset) { setAugmentTarget(undefined); setBuilderOpen(true) }
  }, [comparePreset])
  const closeBuilder = () => {
    setBuilderOpen(false)
    if (comparePreset) {
      const next = new URLSearchParams(sp)
      next.delete('compare'); next.delete('q')
      setSp(next, { replace: true })
    }
  }
  const [augmentPreset, setAugmentPreset] = useState<ComparePreset | undefined>(undefined)
  const openAugment = (t: TopicDetail, addIds?: string[]) => {
    setAugmentPreset(addIds?.length ? { question: t.question || t.name, ids: addIds, dropped: 0 } : undefined)
    setAugmentTarget({
      id: t.id,
      name: t.name,
      question: t.question || t.name,
      paperIds: t.papers.map((p) => p.id),
    })
    setBuilderOpen(true)
  }

  if (tid?.startsWith('fusion:') && !isFusionArea) return <Navigate to={topicHref(tid)} replace />
  if (tid && !tid.startsWith('fusion:') && isFusionArea) return <Navigate to={topicHref(tid)} replace />

  return (
    <div className={`topics-layout${tid ? ' has-sel' : ''}${!tid || railCollapsed ? ' rail-collapsed' : ''}${graphView ? ' is-graph' : !tid ? ' is-landing' : ''}${tid?.startsWith('fusion:') ? ' is-fusion' : ''}`}>
      {/* 首頁(主題地圖 / 關係網)本身就是完整導覽,左側清單只在進到主題頁時出現 */}
      {tid && !railCollapsed && <Rail sel={tid} onCreateFusion={openCreate} onCollapse={toggleRail} />}
      <div className="topics-main">
        {tid ? (
          <>
            {railCollapsed && !tid.startsWith('fusion:') && (
              <button type="button" className="rail-open" onClick={toggleRail} aria-expanded={false} aria-label="展開主題清單">
                <SidebarSimple size={16} aria-hidden />主題清單
              </button>
            )}
            <Link className="back topics-back" to="/topics"><ArrowLeft size={16} />所有主題</Link>
            {isAreaId(tid) ? (
              <AreaReader key={tid} aid={tid} />
            ) : (
              <TopicReader
                key={tid}
                tid={tid}
                onAugment={openAugment}
                railCollapsed={railCollapsed}
                onToggleRail={toggleRail}
              />
            )}
          </>
        ) : isFusionArea ? <FusionList onCreate={openCreate} /> : <Landing />}
      </div>
      <FusionBuilder
        open={builderOpen}
        onClose={closeBuilder}
        existingTopic={augmentTarget}
        preset={augmentTarget ? augmentPreset : comparePreset ?? undefined}
      />
    </div>
  )
}
