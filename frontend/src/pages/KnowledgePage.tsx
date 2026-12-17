import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import ReactECharts from 'echarts-for-react'
import { ArrowLeft, ArrowSquareOut, CaretDown, CaretUp, Graph } from '@phosphor-icons/react'
import {
  getKnowledgeEdges,
  getPaperLinks,
  getTopics,
  topicHref,
  type KEdge,
  type KEdgeItem,
  type KPaperBrief,
  type KPaperEdge,
} from '../api/client'
import { paperHref } from '../components/PaperCard'
import Crumbs from '../components/Crumbs'
import { openInNewTab } from '../components/newTabLinks'
import { REL_COLOR_IDX, REL_LABEL, relLabel, shortTitle } from '../components/knowledge'
import { Empty, ErrorState, PageHead, Spinner, fmt } from '../components/ui'
import { CHART_FONT, useChartTokens } from '../theme'
import './KnowledgePage.css'

const PAGE_SIZE = 80
const REL_ORDER = ['contradicts', 'builds_on', 'same_problem_diff_method', 'applies', 'complementary'] as const
const DIRECTED_RELS = new Set(['builds_on', 'applies'])
const GROUP_ORDER = ['結論相左', '延伸自', '被延伸於', '不同解法', '應用了', '被應用於', '互補']

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

function splitId(id: string): [string, string] | null {
  const i = id.indexOf(':')
  if (i <= 0 || i === id.length - 1) return null
  return [id.slice(0, i), id.slice(i + 1)]
}

function EvidenceBlock({ edge }: { edge: KEdge }) {
  const hasAny = edge.conditions.length > 0 || edge.evidence_a || edge.evidence_b
  if (!hasAny) return null
  return (
    <div className="kcard-ev">
      {edge.conditions.length > 0 && (
        <div>
          <h5>成立條件</h5>
          <ul>{edge.conditions.map((x, i) => <li key={i}>{x}</li>)}</ul>
        </div>
      )}
      {edge.evidence_a && (
        <div>
          <h5>證據 A{edge.page_a ? `（p.${edge.page_a}）` : ''}</h5>
          <blockquote>{edge.evidence_a}</blockquote>
        </div>
      )}
      {edge.evidence_b && (
        <div>
          <h5>證據 B{edge.page_b ? `（p.${edge.page_b}）` : ''}</h5>
          <blockquote>{edge.evidence_b}</blockquote>
        </div>
      )}
    </div>
  )
}

function InsightCard({
  item,
  color,
  onFocus,
  onCategory,
}: {
  item: KEdgeItem
  color: string
  onFocus: (p: KPaperBrief) => void
  onCategory: (cat: string, sub?: string) => void
}) {
  const [open, setOpen] = useState(false)
  const cross = Boolean(item.paper_a.venue && item.paper_b.venue && item.paper_a.venue !== item.paper_b.venue)
  const directed = DIRECTED_RELS.has(item.relation)
  const hasEv = item.conditions.length > 0 || Boolean(item.evidence_a) || Boolean(item.evidence_b)
  const catTags: { key: string; cat: string; sub?: string; label: string }[] = []
  for (const p of [item.paper_a, item.paper_b]) {
    if (!p.category) continue
    const sub = p.subcategory && p.subcategory !== '其他 / 綜合' ? p.subcategory : undefined
    const key = `${p.category}||${sub ?? ''}`
    if (!catTags.some((t) => t.key === key)) {
      catTags.push({ key, cat: p.category, sub, label: sub ? `${p.category} · ${sub}` : p.category })
    }
  }

  return (
    <article className="kcard" style={{ borderLeftColor: color }}>
      <div className="kcard-top">
        <span className="kcard-rel" style={{ color }}>{REL_LABEL[item.relation] ?? item.relation}</span>
        {cross && <span className="kcard-tag">跨會議</span>}
        {catTags.map((t) => (
          <button key={t.key} type="button" className="kcard-cat" title="點擊篩選此分類" onClick={() => onCategory(t.cat, t.sub)}>
            {t.label}
          </button>
        ))}
      </div>

      <div className="kpair">
        {[
          { mark: 'A', p: item.paper_a },
          { mark: directed ? '→' : 'B', p: item.paper_b },
        ].map(({ mark, p }) => (
          <div className="kpair-row" key={`${mark}-${p.id}`}>
            <span className="kpair-mark" title={mark === '→' ? '目標論文 B' : undefined}>{mark}</span>
            <div className="kpair-main">
              {p.venue && <span className="kpair-venue">{p.venue}</span>}
              <Link className="kpair-title" to={paperHref(p.conf, p.pid)}>
                {p.title_zh || p.title}
              </Link>
              {p.title_zh && p.title !== p.title_zh && (
                <div className="kpair-sub" title={p.title}>{p.title}</div>
              )}
            </div>
            <button type="button" className="kpair-btn" onClick={() => onFocus(p)}>看脈絡</button>
          </div>
        ))}
      </div>

      <p className="kcard-insight">{item.insight}</p>

      {hasEv && (
        <>
          <button type="button" className="kcard-toggle" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
            {open ? <CaretUp size={13} /> : <CaretDown size={13} />}
            {open ? '收合原文證據' : '展開原文證據與成立條件'}
          </button>
          {open && <EvidenceBlock edge={item} />}
        </>
      )}
    </article>
  )
}

function NeighborCard({
  edge,
  color,
  onFocus,
}: {
  edge: KPaperEdge
  color: string
  onFocus: (id: string) => void
}) {
  const [open, setOpen] = useState(false)
  const o = edge.other
  const hasEv = edge.conditions.length > 0 || Boolean(edge.evidence_a) || Boolean(edge.evidence_b)

  return (
    <article className="kcard" style={{ borderLeftColor: color }}>
      <div className="kcard-top">
        <span className="kcard-rel" style={{ color }}>{relLabel(edge.relation, edge.outgoing)}</span>
        {o.venue && <span className="kpair-venue">{o.venue}</span>}
      </div>
      <div className="kpair-row" style={{ gridTemplateColumns: 'minmax(0, 1fr) auto' }}>
        <div className="kpair-main">
          <Link className="kpair-title" to={paperHref(o.conf, o.pid)}>{o.title_zh || o.title}</Link>
          {o.title_zh && o.title !== o.title_zh && <div className="kpair-sub" title={o.title}>{o.title}</div>}
        </div>
        <button type="button" className="kpair-btn" onClick={() => onFocus(o.id)}>以此篇為中心</button>
      </div>
      <p className="kcard-insight">{edge.insight}</p>
      {hasEv && (
        <>
          <button type="button" className="kcard-toggle" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
            {open ? <CaretUp size={13} /> : <CaretDown size={13} />}
            {open ? '收合原文證據' : '展開原文證據與成立條件'}
          </button>
          {open && <EvidenceBlock edge={edge} />}
        </>
      )}
    </article>
  )
}

function EgoGraph({
  center,
  edges,
  onFocus,
}: {
  center: KPaperBrief
  edges: KPaperEdge[]
  onFocus: (id: string) => void
}) {
  const c = useChartTokens()
  const shown = useMemo(() => {
    const rank = (r: string) => {
      const i = REL_ORDER.indexOf(r as (typeof REL_ORDER)[number])
      return i === -1 ? 9 : i
    }
    return [...edges]
      .sort((a, b) => rank(a.relation) - rank(b.relation) || (b.confidence ?? 0) - (a.confidence ?? 0))
      .slice(0, 28)
  }, [edges])

  const option = useMemo(() => {
    const n = shown.length
    const rx = n > 14 ? 260 : 210
    const ry = n > 14 ? 135 : 115
    const nodes: object[] = [{
      id: center.id,
      name: shortTitle(center.title_zh || center.title).slice(0, 20),
      x: 0,
      y: 0,
      symbolSize: 28,
      itemStyle: { color: c.text, borderColor: c.tooltipBg, borderWidth: 3 },
      label: { show: true, position: 'bottom', fontWeight: 700, fontSize: 12, color: c.text, backgroundColor: c.tooltipBg, padding: [2, 6], borderRadius: 4 },
      raw: { kind: 'center', title: center.title_zh || center.title, venue: center.venue ?? '' },
    }]
    const links: object[] = []

    shown.forEach((e, i) => {
      const angle = (2 * Math.PI * i) / Math.max(n, 1) - Math.PI / 2
      const x = Math.cos(angle) * rx
      const y = Math.sin(angle) * ry
      const col = c.cat[REL_COLOR_IDX[e.relation] ?? 3]
      const rightSide = Math.cos(angle) >= -0.05
      const o = e.other
      nodes.push({
        id: `${o.id}#${i}`,
        name: shortTitle(o.title_zh || o.title).slice(0, 20),
        x,
        y,
        symbolSize: o.has_note ? 14 : 10,
        itemStyle: { color: col, opacity: o.has_note ? 1 : 0.6 },
        label: {
          show: true,
          position: rightSide ? 'right' : 'left',
          fontSize: 11,
          color: c.text,
          backgroundColor: c.tooltipBg,
          padding: [1, 4],
          borderRadius: 4,
        },
        raw: { kind: 'neighbor', id: o.id, title: o.title_zh || o.title, venue: o.venue ?? '', rel: relLabel(e.relation, e.outgoing), insight: e.insight },
      })
      links.push({
        source: e.outgoing ? center.id : `${o.id}#${i}`,
        target: e.outgoing ? `${o.id}#${i}` : center.id,
        lineStyle: { color: col, width: 1.6, opacity: 0.55, curveness: 0.08 },
        raw: { kind: 'edge', rel: relLabel(e.relation, e.outgoing), insight: e.insight },
      })
    })

    return {
      textStyle: { fontFamily: CHART_FONT },
      tooltip: {
        backgroundColor: c.tooltipBg,
        borderColor: c.tooltipBorder,
        textStyle: { color: c.tooltipText, fontSize: 12.5 },
        extraCssText: 'max-width:360px;white-space:normal;border-radius:8px;',
        formatter: (p: { data: { raw?: Record<string, string> } }) => {
          const r = p.data?.raw
          if (!r) return ''
          if (r.kind === 'center') return `<b>${esc(r.title)}</b><br/><span style="color:${c.faint}">${esc(r.venue)}</span>`
          if (r.kind === 'neighbor') return `<b style="color:${c.text}">${esc(r.rel)}</b> · ${esc(r.venue)}<br/><b>${esc(r.title)}</b><div style="margin-top:4px;color:${c.faint}">${esc((r.insight || '').slice(0, 140))}…</div>`
          return `<b>${esc(r.rel)}</b><br/>${esc((r.insight || '').slice(0, 160))}…`
        },
      },
      series: [{
        type: 'graph',
        layout: 'none',
        roam: true,
        left: 'center',
        top: 'middle',
        data: nodes,
        links,
        edgeSymbol: ['none', 'arrow'],
        edgeSymbolSize: 6,
        emphasis: { focus: 'adjacency', lineStyle: { width: 2.8, opacity: 0.95 } },
      }],
    }
  }, [center, shown, c])

  const onEvents = useMemo(() => ({
    click: (p: { data?: { raw?: { kind?: string; id?: string } } }) => {
      if (p.data?.raw?.kind === 'neighbor' && p.data.raw.id) onFocus(p.data.raw.id)
    },
  }), [onFocus])

  return (
    <div className="panel kego-panel">
      <span className="kego-hint">
        單篇 1-hop 關係（顯示 {shown.length} / {edges.length} 條，點任一鄰居切換中心，可拖曳縮放）
      </span>
      <ReactECharts option={option} onEvents={onEvents} style={{ height: '100%', width: '100%' }} notMerge />
    </div>
  )
}

export default function KnowledgePage() {
  const nav = useNavigate()
  const c = useChartTokens()
  const [sp, setSp] = useSearchParams()
  const focusId = sp.get('focus') || ''
  const tab: 'feed' | 'focus' | 'topics' = focusId
    ? 'focus'
    : sp.get('tab') === 'topics'
      ? 'topics'
      : sp.get('tab') === 'focus'
        ? 'focus'
        : 'feed'

  const setTab = (t: 'feed' | 'focus' | 'topics') => setSp((prev) => {
    const n = new URLSearchParams(prev)
    n.delete('focus')
    if (t === 'feed') n.delete('tab')
    else n.set('tab', t)
    return n
  }, { replace: true })

  const openFocus = (id: string) => setSp((prev) => {
    const n = new URLSearchParams(prev)
    n.set('tab', 'focus')
    n.set('focus', id)
    return n
  })

  const [relation, setRelation] = useState('')
  const [category, setCategory] = useState(() => sp.get('category') || '')
  const [subcategory, setSubcategory] = useState(() => sp.get('subcategory') || '')
  const [venue, setVenue] = useState('')
  const [crossVenue, setCrossVenue] = useState(false)
  const [includeExt, setIncludeExt] = useState(false)
  const [sort, setSort] = useState<'priority' | 'recent'>('priority')
  const [query, setQuery] = useState('')
  const [debouncedQuery, setDebouncedQuery] = useState('')
  const [extraItems, setExtraItems] = useState<KEdgeItem[]>([])
  const [loadingMore, setLoadingMore] = useState(false)

  useEffect(() => {
    const id = window.setTimeout(() => setDebouncedQuery(query.trim()), 250)
    return () => window.clearTimeout(id)
  }, [query])

  const filterKey = `${relation}|${category}|${subcategory}|${venue}|${crossVenue}|${includeExt}|${sort}|${debouncedQuery}`
  useEffect(() => { setExtraItems([]) }, [filterKey])

  const feed = useQuery({
    queryKey: ['kedges', relation, category, subcategory, venue, crossVenue, includeExt, sort, debouncedQuery],
    queryFn: () => getKnowledgeEdges({
      relation, category, subcategory, venue, crossVenue, includeExt, sort, q: debouncedQuery, offset: 0, limit: PAGE_SIZE,
    }),
    staleTime: 60_000,
    enabled: tab === 'feed' || (tab === 'focus' && !focusId),
  })

  const focusParts = useMemo(() => (focusId ? splitId(focusId) : null), [focusId])
  const focus = useQuery({
    queryKey: ['kpaper', focusParts?.[0], focusParts?.[1]],
    queryFn: () => getPaperLinks(focusParts![0], focusParts![1]),
    staleTime: 60_000,
    enabled: tab === 'focus' && focusParts !== null,
  })

  const topics = useQuery({
    queryKey: ['ktopics'],
    queryFn: getTopics,
    staleTime: 60_000,
    enabled: tab === 'topics',
  })

  const items = useMemo(() => [...(feed.data?.items ?? []), ...extraItems], [feed.data?.items, extraItems])
  const hasMore = (feed.data?.total ?? 0) > items.length

  const feedSections = useMemo(() => {
    if (category && subcategory) {
      return [{ name: '', total: feed.data?.total ?? items.length, items }]
    }
    const bySub = Boolean(category)
    const totals = new Map(
      (bySub ? feed.data?.subcategories : feed.data?.categories)?.map((x) => [x.name, x.count]) ?? [],
    )
    const map = new Map<string, KEdgeItem[]>()
    for (const item of items) {
      let key = ''
      if (bySub) {
        const matchA = item.paper_a.category === category ? item.paper_a.subcategory : ''
        const matchB = item.paper_b.category === category ? item.paper_b.subcategory : ''
        key = matchA || matchB || '其他 / 綜合'
      } else {
        key = item.paper_a.category || item.paper_b.category || '未分類'
      }
      const list = map.get(key) ?? []
      list.push(item)
      map.set(key, list)
    }
    const isTail = (k: string) => k === '其他 / 綜合' || k === '未分類'
    return [...map.entries()]
      .map(([name, list]) => ({ name, total: totals.get(name) ?? list.length, items: list }))
      .sort((a, b) => Number(isTail(a.name)) - Number(isTail(b.name)) || b.total - a.total || b.items.length - a.items.length)
  }, [items, category, subcategory, feed.data?.categories, feed.data?.subcategories, feed.data?.total])

  const loadMore = async () => {
    if (loadingMore || !hasMore) return
    setLoadingMore(true)
    try {
      const next = await getKnowledgeEdges({
        relation, category, subcategory, venue, crossVenue, includeExt, sort, q: debouncedQuery, offset: items.length, limit: PAGE_SIZE,
      })
      setExtraItems((prev) => [...prev, ...next.items])
    } finally {
      setLoadingMore(false)
    }
  }

  const focusGroups = useMemo(() => {
    const map = new Map<string, KPaperEdge[]>()
    for (const e of focus.data?.edges ?? []) {
      const label = relLabel(e.relation, e.outgoing)
      const list = map.get(label) ?? []
      list.push(e)
      map.set(label, list)
    }
    return [...map.entries()].sort(([a], [b]) => {
      const ia = GROUP_ORDER.indexOf(a)
      const ib = GROUP_ORDER.indexOf(b)
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib)
    })
  }, [focus.data?.edges])

  const counts = feed.data?.counts
  const relColor = (r: string) => c.cat[REL_COLOR_IDX[r] ?? 3]
  const centerPaper = focus.data?.paper

  return (
    <div className="page">
      <Crumbs items={[
        { label: '知識網', to: '/knowledge' },
        ...(tab === 'focus' && centerPaper
          ? [
              { label: '單篇脈絡', to: '/knowledge?tab=focus' },
              { label: shortTitle(centerPaper.title_zh || centerPaper.title) },
            ]
          : [{ label: tab === 'topics' ? '主題整合' : tab === 'focus' ? '單篇脈絡' : '關係洞見' }]),
      ]} />

      <PageHead title="知識網" crumbs={false}>
        論文之間經原文證據驗證的兩兩洞見（優先列出結論相左、延伸與不同解法），可點任一篇展開 1-hop 單篇脈絡。
        {counts && (
          <> 目前 {fmt(counts.notes)} 篇筆記、{fmt(counts.all)} 條符合條件的關係、{fmt(counts.topics)} 個主題。</>
        )}
      </PageHead>

      <div className="toolbar">
        <div className="seg" role="tablist">
          <button role="tab" aria-selected={tab === 'feed'} className={tab === 'feed' ? 'on' : ''} onClick={() => setTab('feed')}>關係洞見</button>
          <button role="tab" aria-selected={tab === 'focus'} className={tab === 'focus' ? 'on' : ''} onClick={() => setTab('focus')}>單篇脈絡</button>
          <button role="tab" aria-selected={tab === 'topics'} className={tab === 'topics' ? 'on' : ''} onClick={() => setTab('topics')}>主題整合</button>
        </div>

        {tab === 'feed' && (
          <>
            <input
              type="search"
              className="input"
              style={{ flex: '1 1 240px', maxWidth: 340, padding: '5px 10px', fontSize: 13 }}
              placeholder="搜尋標題、關鍵字或洞見（如 RAG、安全）…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {((feed.data?.categories?.length ?? 0) > 0 || category) && (
              <select
                className="input"
                aria-label="篩選論文分類"
                style={{ maxWidth: 210, padding: '5px 8px', fontSize: 13 }}
                value={category}
                onChange={(e) => { setCategory(e.target.value); setSubcategory('') }}
              >
                <option value="">全部分類</option>
                {category && !(feed.data?.categories ?? []).some((x) => x.name === category) && (
                  <option value={category}>{category} (0)</option>
                )}
                {(feed.data?.categories ?? []).map((x) => (
                  <option key={x.name} value={x.name}>{x.name} ({fmt(x.count)})</option>
                ))}
              </select>
            )}
            {category && ((feed.data?.subcategories?.length ?? 0) > 0 || subcategory) && (
              <select
                className="input"
                aria-label="篩選論文子分類"
                style={{ maxWidth: 210, padding: '5px 8px', fontSize: 13 }}
                value={subcategory}
                onChange={(e) => setSubcategory(e.target.value)}
              >
                <option value="">全部子分類</option>
                {subcategory && !(feed.data?.subcategories ?? []).some((x) => x.name === subcategory) && (
                  <option value={subcategory}>{subcategory} (0)</option>
                )}
                {(feed.data?.subcategories ?? []).map((x) => (
                  <option key={x.name} value={x.name}>{x.name} ({fmt(x.count)})</option>
                ))}
              </select>
            )}
            {(feed.data?.venues?.length ?? 0) > 1 && (
              <select
                className="input"
                aria-label="篩選會議"
                style={{ width: 150, padding: '5px 8px', fontSize: 13 }}
                value={venue}
                onChange={(e) => setVenue(e.target.value)}
              >
                <option value="">全部會議</option>
                {feed.data!.venues.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            )}
            <select
              className="input"
              aria-label="排序方式"
              style={{ width: 120, padding: '5px 8px', fontSize: 13 }}
              value={sort}
              onChange={(e) => setSort(e.target.value as 'priority' | 'recent')}
            >
              <option value="priority">重點優先</option>
              <option value="recent">最新產出</option>
            </select>
            <label className="chk"><input type="checkbox" checked={crossVenue} onChange={(e) => setCrossVenue(e.target.checked)} />只看跨會議</label>
            <label className="chk"><input type="checkbox" checked={includeExt} onChange={(e) => setIncludeExt(e.target.checked)} />包含尚無筆記</label>
          </>
        )}
      </div>

      {tab === 'feed' && (
        <>
          <div className="krel-bar" role="group" aria-label="依關係類型篩選">
            <button type="button" className={`krel-chip ${relation === '' ? 'on' : ''}`} onClick={() => setRelation('')}>
              全部 {counts && <span className="krel-cnt">{fmt(counts.all)}</span>}
            </button>
            {REL_ORDER.map((r) => (
              <button
                key={r}
                type="button"
                className={`krel-chip ${relation === r ? 'on' : ''}`}
                onClick={() => setRelation(relation === r ? '' : r)}
              >
                <span className="krel-dot" style={{ background: relColor(r) }} />
                {REL_LABEL[r]}
                {counts && <span className="krel-cnt">{fmt(counts[r] ?? 0)}</span>}
              </button>
            ))}
          </div>

          {feed.isLoading && <Spinner />}
          {feed.error && <ErrorState error={feed.error} onRetry={() => feed.refetch()} />}
          {feed.data && items.length === 0 && (
            <Empty icon={<Graph size={22} />} title="找不到符合條件的關係洞見" />
          )}
          {items.length > 0 && (
            <>
              <div className="ksections">
                {feedSections.map((sec) => (
                  <section key={sec.name || '_all'}>
                    {sec.name && (
                      <div className="ksec-head">
                        <h3 className="ksec-title">
                          {sec.name}
                          <span className="ksec-sub">
                            {sec.items.length < sec.total
                              ? `已顯示 ${fmt(sec.items.length)} / 共 ${fmt(sec.total)} 條`
                              : `${fmt(sec.items.length)} 條`}
                          </span>
                        </h3>
                        {sec.name !== '未分類' && (
                          <button
                            type="button"
                            className="ksec-more"
                            onClick={() => (category ? setSubcategory(sec.name) : setCategory(sec.name))}
                          >
                            {category ? '只看此子分類 →' : '只看此分類 →'}
                          </button>
                        )}
                      </div>
                    )}
                    <div className="kfeed">
                      {sec.items.map((item) => (
                        <InsightCard
                          key={`${item.source}>${item.target}:${item.relation}`}
                          item={item}
                          color={relColor(item.relation)}
                          onFocus={(p) => openFocus(p.id)}
                          onCategory={(cat, sub) => {
                            const same = category === cat && subcategory === (sub ?? '')
                            setCategory(same ? '' : cat)
                            setSubcategory(same ? '' : (sub ?? ''))
                          }}
                        />
                      ))}
                    </div>
                  </section>
                ))}
              </div>
              {hasMore && (
                <div className="kmore">
                  <button type="button" className="btn" disabled={loadingMore} onClick={loadMore}>
                    {loadingMore ? '載入中…' : `載入更多（已顯示 ${fmt(items.length)} / ${fmt(feed.data!.total)}）`}
                  </button>
                </div>
              )}
            </>
          )}
        </>
      )}

      {tab === 'focus' && !focusId && (
        <>
          <p className="khubs-intro">
            在「關係洞見」裡點任一篇論文的「看脈絡」，或先從下方爭議／延伸較多的論文開始：
          </p>
          {feed.isLoading && <Spinner />}
          {feed.error && <ErrorState error={feed.error} onRetry={() => feed.refetch()} />}
          {feed.data && feed.data.hubs.length === 0 && <Empty icon={<Graph size={22} />} title="目前沒有可探索的論文" />}
          {feed.data && feed.data.hubs.length > 0 && (
            <div className="khubs">
              {feed.data.hubs.map((h) => (
                <button key={h.id} type="button" className="khub" onClick={() => openFocus(h.id)}>
                  <div className="khub-meta">
                    {h.venue && <span>{h.venue}</span>}
                    {h.contradicts > 0 && <span style={{ color: relColor('contradicts'), fontWeight: 600 }}>爭議 {h.contradicts}</span>}
                    {h.builds_on > 0 && <span style={{ color: relColor('builds_on'), fontWeight: 600 }}>延伸 {h.builds_on}</span>}
                    <span>共 {h.degree} 條關係</span>
                  </div>
                  <div className="khub-title">{h.title_zh || h.title}</div>
                  {h.title_zh && h.title !== h.title_zh && <div className="kpair-sub">{h.title}</div>}
                </button>
              ))}
            </div>
          )}
        </>
      )}

      {tab === 'focus' && focusId && (
        <>
          {focus.isLoading && <Spinner />}
          {focus.error && <ErrorState error={focus.error} onRetry={() => focus.refetch()} />}
          {focus.data && centerPaper && (
            <>
              <div className="panel kfocus-head">
                <div className="kfocus-head-top">
                  <button type="button" className="btn btn-sm" onClick={() => setTab('feed')}>
                    <ArrowLeft size={14} /> 返回洞見清單
                  </button>
                  <div className="kfocus-actions">
                    <button type="button" className="btn btn-primary btn-sm" onClick={() => openInNewTab(paperHref(centerPaper.conf, centerPaper.pid))}>
                      <ArrowSquareOut size={14} /> {centerPaper.has_note ? '打開筆記' : '打開論文頁'}
                    </button>
                  </div>
                </div>
                <div>
                  {centerPaper.venue && <span className="kpair-venue">{centerPaper.venue}</span>}
                  <h2>{centerPaper.title_zh || centerPaper.title}</h2>
                  {centerPaper.title_zh && centerPaper.title !== centerPaper.title_zh && (
                    <p className="kfocus-head-sub">{centerPaper.title}</p>
                  )}
                </div>
                {focus.data.topics.length > 0 && (
                  <div className="kfocus-topics">
                    {focus.data.topics.map((t) => (
                      <Link key={t.id} className="kfocus-topic" to={topicHref(t.id)}>{t.name}</Link>
                    ))}
                  </div>
                )}
              </div>

              {focus.data.edges.length === 0 ? (
                <Empty icon={<Graph size={22} />} title="這篇論文目前沒有已驗證的關係" />
              ) : (
                <>
                  <EgoGraph center={centerPaper} edges={focus.data.edges} onFocus={openFocus} />
                  <div className="kfocus-groups">
                    {focusGroups.map(([label, list]) => {
                      const col = relColor(list[0].relation)
                      return (
                        <section className="kfocus-group" key={label}>
                          <h3>
                            <span className="krel-dot" style={{ background: col }} />
                            {label}
                            <span className="krel-cnt">{list.length}</span>
                          </h3>
                          <div className="kfeed">
                            {list.map((e) => (
                              <NeighborCard
                                key={`${e.source}>${e.target}:${e.relation}`}
                                edge={e}
                                color={col}
                                onFocus={openFocus}
                              />
                            ))}
                          </div>
                        </section>
                      )
                    })}
                  </div>
                </>
              )}
            </>
          )}
        </>
      )}

      {tab === 'topics' && (
        <>
          {topics.isLoading && <Spinner />}
          {topics.data && topics.data.length === 0 && <Empty icon={<Graph size={22} />} title="還沒有主題整合筆記" />}
          <div className="concept-grid">
            {topics.data?.map((t) => (
              <Link key={t.id} className="panel concept ktopic" to={topicHref(t.id)} onClick={(e) => { if (!e.metaKey && !e.ctrlKey) { e.preventDefault(); nav(topicHref(t.id)) } }}>
                <div className="concept-head"><h3>{t.name}</h3><span className="size">{t.papers.length} 篇</span></div>
                <p>{t.summary}</p>
                <ul>{t.papers.slice(0, 6).map((p) => <li key={p.id}>{shortTitle(p.title)}</li>)}</ul>
              </Link>
            ))}
          </div>
        </>
      )}
    </div>
  )
}
