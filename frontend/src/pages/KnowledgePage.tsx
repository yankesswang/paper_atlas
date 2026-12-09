import { useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import ReactECharts from 'echarts-for-react'
import { Graph, X } from '@phosphor-icons/react'
import { getKnowledgeGraph, getTopics, topicHref, type KEdge, type KNode } from '../api/client'
import { paperHref } from '../components/PaperCard'
import { REL_COLOR_IDX, REL_LABEL, relLabel, shortTitle } from '../components/knowledge'
import { Empty, ErrorState, PageHead, Spinner, fmt } from '../components/ui'
import { CHART_FONT, useChartTokens } from '../theme'

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
const FOLDER = (f: string) => f.replace(/^\d+_/, '')

type Sel = { kind: 'node'; node: KNode } | { kind: 'edge'; edge: KEdge } | null

export default function KnowledgePage() {
  const nav = useNavigate()
  const c = useChartTokens()
  const [tab, setTab] = useState<'graph' | 'topics'>('graph')
  const [showExt, setShowExt] = useState(false)
  const [showTopics, setShowTopics] = useState(true)
  const [sel, setSel] = useState<Sel>(null)
  const g = useQuery({ queryKey: ['kgraph', showExt], queryFn: () => getKnowledgeGraph(showExt), staleTime: 60_000 })
  const topics = useQuery({ queryKey: ['ktopics'], queryFn: getTopics, staleTime: 60_000 })

  const byId = useMemo(() => new Map((g.data?.nodes ?? []).map((n) => [n.id, n])), [g.data])

  const option = useMemo(() => {
    if (!g.data) return {}
    const folders = [...new Set(g.data.nodes.filter((n) => n.kind === 'note').map((n) => n.folder ?? ''))].sort()
    const cats = [...folders.map((f) => FOLDER(f)), '尚無筆記', '主題']
    const deg = new Map<string, number>()
    g.data.edges.forEach((e) => { deg.set(e.source, (deg.get(e.source) ?? 0) + 1); deg.set(e.target, (deg.get(e.target) ?? 0) + 1) })
    const nodes = g.data.nodes
      .filter((n) => n.kind !== 'topic' || showTopics)
      .map((n) => {
        const d = deg.get(n.id) ?? 0
        if (n.kind === 'topic') {
          return { id: n.id, name: n.title, category: cats.length - 1, symbol: 'diamond', symbolSize: 22 + (n.papers?.length ?? 0) * 1.5,
            label: { show: true, fontWeight: 600 }, raw: n }
        }
        if (n.kind === 'ext') {
          return { id: n.id, name: (n.title_zh || shortTitle(n.title)), category: cats.length - 2, symbolSize: 6 + d * 1.5, raw: n,
            itemStyle: { opacity: 0.55 } }
        }
        return { id: n.id, name: (n.title_zh || shortTitle(n.title)), category: folders.indexOf(n.folder ?? ''), symbolSize: 12 + d * 2.5, raw: n,
          label: { show: d >= 3 } }
      })
    const links: object[] = g.data.edges.map((e) => ({
      source: e.source, target: e.target, raw: e,
      lineStyle: { color: c.cat[REL_COLOR_IDX[e.relation] ?? 3], width: 1.6, opacity: 0.75, curveness: 0.08 },
    }))
    if (showTopics) {
      g.data.nodes.filter((n) => n.kind === 'topic').forEach((t) => t.papers?.forEach((p) => {
        if (byId.has(p)) links.push({ source: t.id, target: p, lineStyle: { color: c.axis, type: 'dashed', width: 1, opacity: 0.6 } })
      }))
    }
    const palette = [...c.cat, '#8a8f98', '#8a8f98', '#8a8f98']
    return {
      animationDurationUpdate: 300, textStyle: { fontFamily: CHART_FONT },
      color: [...folders.map((_, i) => palette[i % c.cat.length]), c.axis, c.text],
      legend: { type: 'scroll', top: 8, left: 12, data: cats, textStyle: { color: c.text, fontSize: 12 }, inactiveColor: c.axis },
      tooltip: {
        backgroundColor: c.tooltipBg, borderColor: c.tooltipBorder, textStyle: { color: c.tooltipText, fontSize: 13 },
        extraCssText: 'max-width:380px;white-space:normal;border-radius:8px;',
        formatter: (p: { dataType: string; data: { raw?: KNode | KEdge } }) => {
          const r = p.data.raw
          if (!r) return ''
          if (p.dataType === 'edge') {
            const e = r as KEdge
            return `<b>${esc(REL_LABEL[e.relation] ?? e.relation)}</b><br/>${esc(e.insight.slice(0, 160))}…`
          }
          const n = r as KNode
          return `<div style="font-weight:600">${esc(n.title_zh || n.title)}</div><div style="color:${c.faint}">${
            n.kind === 'topic' ? esc(n.summary ?? '') : esc(n.venue ?? '') + (n.folder ? ' · ' + esc(FOLDER(n.folder)) : '')}</div>`
        },
      },
      series: [{
        type: 'graph', layout: 'force', roam: true, draggable: true, top: 48,
        categories: cats.map((name) => ({ name })),
        data: nodes, links,
        force: { repulsion: 220, edgeLength: [60, 160], gravity: 0.08 },
        label: { position: 'right', color: c.text, fontSize: 11 },
        emphasis: { focus: 'adjacency', lineStyle: { width: 3 } },
        edgeSymbol: ['none', 'arrow'], edgeSymbolSize: 6,
      }],
    }
  }, [g.data, c, showTopics, byId])

  const onEvents = useMemo(() => ({
    click: (p: { dataType: string; data: { raw?: KNode | KEdge } }) => {
      const r = p.data.raw
      if (!r) return
      setSel(p.dataType === 'edge' ? { kind: 'edge', edge: r as KEdge } : { kind: 'node', node: r as KNode })
    },
  }), [])

  const nodeEdges = sel?.kind === 'node' ? (g.data?.edges ?? []).filter((e) => e.source === sel.node.id || e.target === sel.node.id) : []

  return (
    <div className="page">
      <PageHead title="知識網">
        有筆記的論文之間經證據驗證的關係（兩邊原文都能逐字定位），以及依主題整合的跨論文洞見。
        {g.data && <> 目前 {fmt(g.data.counts.notes)} 篇筆記、{fmt(g.data.counts.edges)} 條關係、{fmt(g.data.counts.topics)} 個主題。</>}
      </PageHead>
      <div className="toolbar">
        <div className="seg" role="tablist">
          <button role="tab" aria-selected={tab === 'graph'} className={tab === 'graph' ? 'on' : ''} onClick={() => setTab('graph')}>關係網</button>
          <button role="tab" aria-selected={tab === 'topics'} className={tab === 'topics' ? 'on' : ''} onClick={() => setTab('topics')}>主題整合</button>
        </div>
        {tab === 'graph' && (
          <>
            <label className="chk"><input type="checkbox" checked={showTopics} onChange={(e) => setShowTopics(e.target.checked)} />顯示主題節點</label>
            <label className="chk"><input type="checkbox" checked={showExt} onChange={(e) => setShowExt(e.target.checked)} />包含尚無筆記的論文</label>
            <span className="klegend">
              {Object.entries(REL_LABEL).map(([k, v]) => (
                <span key={k}><i style={{ background: c.cat[REL_COLOR_IDX[k]] }} />{v}</span>
              ))}
            </span>
          </>
        )}
      </div>

      {tab === 'graph' && (
        <div className="kwrap">
          <div className="panel kgraph">
            {g.isLoading && <Spinner />}
            {g.error && <ErrorState error={g.error} onRetry={() => g.refetch()} />}
            {g.data && g.data.edges.length === 0 && <Empty icon={<Graph size={22} />} title="還沒有關係資料" />}
            {g.data && g.data.edges.length > 0 && (
              <ReactECharts option={option} onEvents={onEvents} style={{ height: '100%', width: '100%' }} notMerge />
            )}
          </div>
          {sel && (
            <aside className="panel kside">
              <button className="kside-x" aria-label="關閉" onClick={() => setSel(null)}><X size={16} /></button>
              {sel.kind === 'edge' && (() => {
                const e = sel.edge, a = byId.get(e.source), b = byId.get(e.target)
                return (
                  <>
                    <div className="kedge-rel" style={{ color: c.cat[REL_COLOR_IDX[e.relation] ?? 3] }}>{REL_LABEL[e.relation] ?? e.relation}</div>
                    <p className="kside-pair">
                      {a && <Link to={paperHref(a.conf!, a.pid!)}>{(a.title_zh || shortTitle(a.title))}</Link>} → {b && <Link to={paperHref(b.conf!, b.pid!)}>{(b.title_zh || shortTitle(b.title))}</Link>}
                    </p>
                    <h4>兩篇合看</h4><p>{e.insight}</p>
                    {e.conditions.length > 0 && (<><h4>成立條件</h4><ul>{e.conditions.map((x) => <li key={x}>{x}</li>)}</ul></>)}
                    <h4>證據 A{e.page_a ? `（p.${e.page_a}）` : ''}</h4><blockquote>{e.evidence_a}</blockquote>
                    <h4>證據 B</h4><blockquote>{e.evidence_b}</blockquote>
                    {e.confidence != null && <p className="dim">信心 {e.confidence.toFixed(2)} · {e.status}</p>}
                  </>
                )
              })()}
              {sel.kind === 'node' && sel.node.kind === 'topic' && (
                <>
                  <div className="kedge-rel">主題</div>
                  <h3>{sel.node.title}</h3>
                  <p>{sel.node.summary}</p>
                  <button className="btn btn-primary btn-sm" onClick={() => nav(topicHref(sel.node.id))}>閱讀主題整合筆記</button>
                </>
              )}
              {sel.kind === 'node' && sel.node.kind !== 'topic' && (
                <>
                  <h3>{sel.node.title_zh || sel.node.title}</h3>
                  {sel.node.title_zh && <p className="dim">{sel.node.title}</p>}
                  <p className="dim">{sel.node.venue}{sel.node.folder ? ` · ${FOLDER(sel.node.folder)}` : ''}</p>
                  <button className="btn btn-primary btn-sm" onClick={() => nav(paperHref(sel.node.conf!, sel.node.pid!))}>
                    {sel.node.kind === 'note' ? '打開筆記' : '打開論文頁'}
                  </button>
                  {nodeEdges.length > 0 && <h4>關係（{nodeEdges.length}）</h4>}
                  {nodeEdges.map((e) => {
                    const out = e.source === sel.node.id
                    const o = byId.get(out ? e.target : e.source)
                    return (
                      <button key={`${e.source}>${e.target}`} className="kside-edge" onClick={() => setSel({ kind: 'edge', edge: e })}>
                        <span style={{ color: c.cat[REL_COLOR_IDX[e.relation] ?? 3] }}>{relLabel(e.relation, out)}</span> {o ? (o.title_zh || shortTitle(o.title)) : ''}
                      </button>
                    )
                  })}
                </>
              )}
            </aside>
          )}
        </div>
      )}

      {tab === 'topics' && (
        <>
          {topics.isLoading && <Spinner />}
          {topics.data && topics.data.length === 0 && <Empty icon={<Graph size={22} />} title="還沒有主題整合筆記" />}
          <div className="concept-grid">
            {topics.data?.map((t) => (
              <Link key={t.id} className="panel concept ktopic" to={topicHref(t.id)}>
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
