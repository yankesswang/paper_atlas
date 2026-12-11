import { useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import ReactECharts from 'echarts-for-react'
import { ArrowCounterClockwise, ArrowLeft, ArrowsIn, ArrowsOut, CaretRight, Graph, X } from '@phosphor-icons/react'
import { getTopicGraph, getTopicLink, topicHref, type TopicGraphEdge, type TopicLinkPair } from '../api/client'
import { paperHref } from './PaperCard'
import { REL_COLOR_IDX, REL_LABEL } from './knowledge'
import { Empty, ErrorState, Spinner, TextSkeleton } from './ui'
import { CHART_FONT, useChartTokens, useTheme } from '../theme'

/* 主題關係網:節點=子主題(大小=論文數,顏色=大主題),邊=兩主題論文之間已驗證關係的合計(粗細=條數)。
   沿著主題樹(topic_tree.py,由資料自動分群、分層)從中心往外擴散:
   中心是目前所在的群組,第一圈是它的下一層(群組=方塊、子主題=圓點),第二圈預覽再下一層;
   點群組往下展開、點中心回上一層,圈內的弧是同一層項目之間的論文關係合計。
   每條邊的意思由 pipelines/knowledge/topic_links.py 先請 LLM 寫好(短標籤 + 摘要 + 依共同問題分組),
   右側面板以這些結論為主,論文配對只當依據。 */


const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
const clip = (s: string, n = 14) => (s.length > n ? s.slice(0, n) + '…' : s)
const splitPid = (id: string) => { const i = id.indexOf(':'); return [id.slice(0, i), id.slice(i + 1)] as const }

// 大主題多於類別色票的數量,改用平均分布的色相;深淺依主題調整
const areaColor = (i: number, n: number, dark: boolean) =>
  `hsl(${Math.round((i * 360) / Math.max(n, 1) + 215) % 360} ${dark ? 62 : 55}% ${dark ? 66 : 44}%)`

// 圈上的項目:下一層群組或子主題
type Item = { kind: 'node'; id: string } | { kind: 'topic'; id: string }
// 兩個項目之間的關係(群組之間 = 底下子主題關係的合計)
type Link2 = { a: Item; b: Item; weight: number; edges: TopicGraphEdge[] }
type Sel = { kind: 'topic'; id: string } | { kind: 'edge'; edge: TopicGraphEdge } | { kind: 'link'; link: Link2 } | null

export default function TopicGraph() {
  const c = useChartTokens()
  const dark = useTheme().resolved === 'dark'
  const [minW, setMinW] = useState(2)
  const [sel, setSel] = useState<Sel>(null)  // 右側面板:子主題 / 連線;沒選時看目前所在的群組
  const [center, setCenter] = useState<string | null>(null)
  const [viewKey, setViewKey] = useState(0)  // 換 key 讓圖重新掛載 = 重設縮放與平移
  // 圖面大小:繪圖區取正方形,四周留給名稱;用 ResizeObserver 跟著側欄、全螢幕變化
  const boxRef = useRef<HTMLDivElement>(null)
  const [box, setBox] = useState({ w: 900, h: 700 })
  useEffect(() => {
    const el = boxRef.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => {
      const { width, height } = e.contentRect
      if (width && height) setBox((b) => (Math.abs(b.w - width) > 12 || Math.abs(b.h - height) > 12 ? { w: width, h: height } : b))
    })
    ro.observe(el)
    return () => ro.disconnect()
  })
  const rootRef = useRef<HTMLDivElement>(null)
  const [full, setFull] = useState(false)
  useEffect(() => {
    const on = () => setFull(document.fullscreenElement === rootRef.current && rootRef.current !== null)
    document.addEventListener('fullscreenchange', on)
    return () => document.removeEventListener('fullscreenchange', on)
  }, [])
  const toggleFull = () => {
    if (document.fullscreenElement) document.exitFullscreen()
    else rootRef.current?.requestFullscreen().catch(() => { /* 瀏覽器拒絕時維持原樣 */ })
  }
  const q = useQuery({ queryKey: ['topic-graph'], queryFn: () => getTopicGraph(), staleTime: 60_000 })

  const d = q.data
  const tree = d?.tree ?? null
  const topicById = useMemo(() => new Map((d?.topics ?? []).map((t) => [t.id, t])), [d])
  const areaIdx = useMemo(() => new Map((d?.areas ?? []).map((a, i) => [a.id, i])), [d])
  const colorOf = (area: string) => areaColor(areaIdx.get(area) ?? 0, d?.areas.length ?? 1, dark)
  const edges = useMemo(() => (d?.edges ?? []).filter((e) => e.weight >= minW), [d, minW])
  const cid = tree && center && tree.nodes[center] ? center : tree?.root ?? ''
  const node = tree?.nodes[cid]
  // 根節點的下一層群組各給一個顏色,往下沿用祖先的顏色
  const branchColor = useMemo(() => {
    const m = new Map<string, string>()
    if (!tree) return m
    const top = tree.nodes[tree.root].children
    const walk = (id: string, col: string) => { m.set(id, col); tree.nodes[id].children.forEach((ch) => walk(ch, col)) }
    top.forEach((id, i) => walk(id, areaColor(i, top.length, dark)))
    m.set(tree.root, c.accent)
    return m
  }, [tree, dark, c.accent])
  const parentOf = useMemo(() => {
    const m = new Map<string, string>()
    if (tree) Object.values(tree.nodes).forEach((n) => n.children.forEach((ch) => m.set(ch, n.id)))
    return m
  }, [tree])
  const path = useMemo(() => {
    const p: string[] = []
    for (let x: string | undefined = cid; x; x = parentOf.get(x)) p.unshift(x)
    return p
  }, [cid, parentOf])

  const goTo = (id: string) => { if (id && id !== cid) { setCenter(id); setSel(null) } }

  // 第一圈 = 目前群組的下一層群組 + 直接掛在這層的子主題;算出項目之間的關係量
  const view = useMemo(() => {
    if (!tree || !node) return null
    const items: Item[] = [...node.children.map((id) => ({ kind: 'node' as const, id })), ...node.leaf_topics.map((id) => ({ kind: 'topic' as const, id }))]
    const owner = new Map<string, number>()
    items.forEach((it, i) => (it.kind === 'node' ? tree.nodes[it.id].topics : [it.id]).forEach((t) => owner.set(t, i)))
    const acc = new Map<string, Link2>()
    for (const e of edges) {
      const i = owner.get(e.a), j = owner.get(e.b)
      if (i === undefined || j === undefined || i === j) continue
      const [x, y] = i < j ? [i, j] : [j, i]
      const k = `${x}|${y}`
      const l = acc.get(k) ?? { a: items[x], b: items[y], weight: 0, edges: [] }
      l.weight += e.weight; l.edges.push(e)
      acc.set(k, l)
    }
    return { items, links: [...acc.values()].sort((x, y) => y.weight - x.weight) }
  }, [tree, node, edges])

  const itemKey = (it: Item) => `${it.kind}:${it.id}`
  const itemName = (it: Item) => (it.kind === 'node' ? tree?.nodes[it.id]?.name : topicById.get(it.id)?.name) ?? it.id

  const option = useMemo(() => {
    if (!tree || !node || !view) return {}
    const LABEL_X = 110, LABEL_Y = 40
    const diam = Math.max(220, Math.min(box.w - 2 * LABEL_X, box.h - 2 * LABEL_Y))
    const shrink = Math.min(1, Math.max(0.55, diam / 640))
    // 座標直接用像素(錨點放在 ±半徑,比例尺 1:1):第二圈貼近邊緣,第一圈往內,中間留給往外放射的名稱
    const EXT = diam / 2, R2 = EXT - 14
    // 項目多時第一圈往內縮,讓出放射名稱的空間;項目少時名稱橫排,第一圈可以放大
    const crowded = view.items.length > 10
    const R1 = crowded ? Math.max(85, R2 - 190) : Math.max(110, R2 * 0.5)
    const nameChars = Math.max(6, Math.min(16, Math.floor((R2 - R1 - 40) / 12.5)))
    const step = (2 * Math.PI) / Math.max(view.items.length, 1)
    const angle = new Map<string, number>(), pos = new Map<string, [number, number]>()
    view.items.forEach((it, i) => {
      const a = -Math.PI / 2 + i * step
      angle.set(itemKey(it), a)
      pos.set(itemKey(it), [R1 * Math.cos(a), R1 * Math.sin(a)])
    })
    // 項目多時名稱沿半徑放射(避免上下互疊);項目少時維持橫排比較好讀
    const radialLabel = (a: number, size = 12, bold = false) => {
      const deg = (a * 180) / Math.PI
      const cx = Math.cos(a), cy = Math.sin(a), right = cx >= 0
      const base = { show: true, distance: 6, fontSize: size, fontWeight: bold ? 700 : 400, color: c.text }
      if (crowded) return { ...base, position: right ? 'right' : 'left', rotate: right ? -deg : 180 - deg }
      return { ...base, position: cx > 0.35 ? 'right' : cx < -0.35 ? 'left' : cy < 0 ? 'top' : 'bottom', width: 150, overflow: 'break' }
    }
    const colorItem = (it: Item) => (it.kind === 'node' ? branchColor.get(it.id) ?? c.accent : branchColor.get(cid) === c.accent ? colorOf(topicById.get(it.id)?.area ?? '') : branchColor.get(cid)!)
    const nodes: object[] = [[-EXT, -EXT], [EXT, -EXT], [-EXT, EXT], [EXT, EXT]].map(([x, y], i) => ({
      id: `anchor:${i}`, name: '', x, y, symbolSize: 0, silent: true, label: { show: false }, tooltip: { show: false } }))
    const links: object[] = []
    // 第二圈:每個下一層群組底下的內容,小點預覽,排在它的方向上
    view.items.forEach((it) => {
      if (it.kind !== 'node') return
      const n = tree.nodes[it.id]
      const kids: Item[] = [...n.children.map((id) => ({ kind: 'node' as const, id })), ...n.leaf_topics.map((id) => ({ kind: 'topic' as const, id }))]
      const a0 = angle.get(itemKey(it))!, spread = Math.min(step * 0.85, 1.1)
      kids.forEach((k, j) => {
        const a = a0 + (kids.length === 1 ? 0 : -spread / 2 + (spread * j) / (kids.length - 1))
        const id = `pv:${itemKey(k)}`
        nodes.push({
          id, name: itemName(k), x: R2 * Math.cos(a), y: R2 * Math.sin(a), raw: { item: k, preview: it },
          symbol: k.kind === 'node' ? 'roundRect' : 'circle',
          symbolSize: (k.kind === 'node' ? 9 : 5 + Math.sqrt(topicById.get(k.id)?.n_papers ?? 1) * 0.8) * shrink,
          itemStyle: { color: colorItem(it), opacity: 0.6 }, label: { show: false },
        })
        links.push({ source: `it:${itemKey(it)}`, target: id, silent: true, lineStyle: { width: 0.8, color: colorItem(it), opacity: 0.3, curveness: 0 } })
      })
    })
    // 第一圈
    view.items.forEach((it) => {
      const [x, y] = pos.get(itemKey(it))!
      const size = it.kind === 'node'
        ? 14 + Math.sqrt(tree.nodes[it.id].topics.length) * 5
        : 8 + Math.sqrt(topicById.get(it.id)?.n_papers ?? 1) * 1.5
      nodes.push({
        id: `it:${itemKey(it)}`, name: crowded ? clip(itemName(it), nameChars) : itemName(it), x, y, raw: { item: it },
        symbol: it.kind === 'node' ? 'roundRect' : 'circle', symbolSize: size * shrink,
        itemStyle: { color: colorItem(it) },
        label: radialLabel(angle.get(itemKey(it))!, it.kind === 'node' ? 13 : 12, it.kind === 'node'),
      })
      links.push({ source: 'center', target: `it:${itemKey(it)}`, silent: true,
        lineStyle: { width: it.kind === 'node' ? 2 : 1, color: colorItem(it), opacity: 0.45, curveness: 0 } })
    })
    nodes.push({
      id: 'center', name: node.name, x: 0, y: 0, raw: { center: true },
      symbolSize: 30 * shrink, itemStyle: { color: branchColor.get(cid) ?? c.accent, borderColor: c.tooltipBg, borderWidth: 4, shadowBlur: 16, shadowColor: branchColor.get(cid) ?? c.accent },
      label: { show: true, position: 'bottom', distance: 8, fontSize: 15, fontWeight: 800, color: c.tooltipText, width: 180, overflow: 'break', align: 'center' },
    })
    // 第一圈項目之間的關係:往圓心彎的弧
    const towardCenter = (p1: [number, number], p2: [number, number]) => {
      const dx = p2[0] - p1[0], dy = p2[1] - p1[1], mx = (p1[0] + p2[0]) / 2, my = (p1[1] + p2[1]) / 2
      const len2 = dx * dx + dy * dy
      return len2 ? -0.75 * (mx * dy - my * dx) / len2 : 0
    }
    const wMax = Math.max(1, ...view.links.map((l) => l.weight))
    const selKey = sel?.kind === 'link' ? `${itemKey(sel.link.a)}|${itemKey(sel.link.b)}` : ''
    const selTopic = sel?.kind === 'topic' ? `topic:${sel.id}` : ''
    view.links.forEach((l) => {
      const ka = itemKey(l.a), kb = itemKey(l.b)
      const on = selKey === `${ka}|${kb}` || selTopic === ka || selTopic === kb
      links.push({ source: `it:${ka}`, target: `it:${kb}`, raw: { link: l }, lineStyle: {
        width: 0.8 + (l.weight / wMax) * 6, curveness: towardCenter(pos.get(ka)!, pos.get(kb)!),
        color: on ? c.accent : c.axis, opacity: on ? 1 : selTopic ? 0.12 : 0.6 } })
    })
    return {
      animationDurationUpdate: 450, animationEasingUpdate: 'cubicOut', textStyle: { fontFamily: CHART_FONT },
      tooltip: {
        backgroundColor: c.tooltipBg, borderColor: c.tooltipBorder, textStyle: { color: c.tooltipText, fontSize: 13 },
        extraCssText: 'max-width:300px;white-space:normal;border-radius:8px;',
        formatter: (p: { dataType: string; data: { raw?: { item?: Item; preview?: Item; link?: Link2; center?: boolean } } }) => {
          const r = p.data.raw
          if (!r) return ''
          if (r.link) {
            const top = r.link.edges.slice().sort((x, y) => y.weight - x.weight)[0]
            return `<div style="font-weight:700">${esc(itemName(r.link.a))} ↔ ${esc(itemName(r.link.b))}</div><div style="color:${c.faint};font-size:12px">${r.link.weight} 條論文關係${top?.label ? ` · 最強：${esc(top.label)}` : ''}<br/>點擊看說明</div>`
          }
          if (r.center) return `<div style="font-weight:700">${esc(node.name)}</div><div style="color:${c.faint};font-size:12px">${node.topics.length} 個子主題${node.id !== tree.root ? ' · 點擊回上一層' : ''}</div>`
          const it = r.item!
          if (it.kind === 'node') {
            const n = tree.nodes[it.id]
            return `<div style="font-weight:700">${esc(n.name)}</div><div style="color:${c.faint};font-size:12px">${n.topics.length} 個子主題 · ${esc(n.summary.slice(0, 60))}<br/>點擊往下展開</div>`
          }
          const t = topicById.get(it.id)!
          return `<div style="font-weight:600">${esc(t.name)}</div><div style="color:${c.faint};font-size:12px">${t.n_papers} 篇論文${r.preview ? '' : ' · 點擊看說明'}</div>`
        },
      },
      series: [{
        type: 'graph', layout: 'none', roam: true, draggable: false,
        // 關係圖的繪圖區只吃 left/top/width/height(不吃 layoutSize);給正方形才不會被壓成橢圓
        left: (box.w - diam) / 2, top: (box.h - diam) / 2, width: diam, height: diam,
        data: nodes, links,
        label: { textBorderColor: dark ? '#11161c' : '#ffffff', textBorderWidth: 3 },
        emphasis: { focus: 'adjacency', label: { show: true }, lineStyle: { opacity: 1 } },
        blur: { itemStyle: { opacity: 0.35 }, lineStyle: { opacity: 0.1 }, label: { opacity: 0.45 } },
      }],
    }
    // colorOf / itemName 只依 areaIdx / dark / tree,已在依賴裡
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tree, node, view, cid, c, dark, areaIdx, topicById, branchColor, sel, box])

  const onEvents = useMemo(() => ({
    click: (p: { data: { raw?: { item?: Item; preview?: Item; link?: Link2; center?: boolean } } }) => {
      const r = p.data.raw
      if (!r) return
      if (r.link) { setSel(r.link.edges.length === 1 ? { kind: 'edge', edge: r.link.edges[0] } : { kind: 'link', link: r.link }); return }
      if (r.center) { const up = parentOf.get(cid); if (up) goTo(up); return }
      // 第二圈的預覽點:展開它所在的群組
      if (r.preview) { goTo(r.preview.id); return }
      const it = r.item!
      if (it.kind === 'node') goTo(it.id)
      else setSel({ kind: 'topic', id: it.id })
    },
    // goTo 依 cid,每次中心變了要換新的 handler
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }), [cid, parentOf])

  if (q.isLoading) return <Spinner />
  if (q.error) return <ErrorState error={q.error} onRetry={() => q.refetch()} />
  if (!d || d.topics.length === 0) return <Empty icon={<Graph size={22} />} title="還沒有主題資料" />
  if (!tree || !node || !view) return <Empty icon={<Graph size={22} />} title="還沒有主題樹">先執行 python -m pipelines.knowledge.topic_tree 自動產生主題樹。</Empty>

  const nameOf = (id: string) => topicById.get(id)?.name ?? id
  const st = sel?.kind === 'topic' ? topicById.get(sel.id) : undefined
  const up = parentOf.get(cid)

  return (
    <div ref={rootRef} className={`tgraph-root${full ? ' is-full' : ''}`}>
      <div className="toolbar tgraph-bar">
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => up && goTo(up)} disabled={!up} title="回到上一層">
          <ArrowLeft size={16} />上一層
        </button>
        <nav className="tgraph-crumbs" aria-label="目前位置">
          {path.map((id, i) => (
            <span key={id}>
              {i > 0 && <CaretRight size={12} aria-hidden />}
              {id === cid
                ? <b style={{ color: branchColor.get(id) }}>{tree.nodes[id].name}</b>
                : <button className="tgraph-link" onClick={() => goTo(id)}>{tree.nodes[id].name}</button>}
            </span>
          ))}
        </nav>
      </div>
      <div className="toolbar tgraph-bar">
        <label className="tgraph-range">
          至少 <b>{minW}</b> 條關係才連線
          <input type="range" min={1} max={10} value={minW} onChange={(e) => setMinW(Number(e.target.value))} />
        </label>
        <span className="tgraph-hint">方塊＝群組（點擊往下展開），圓點＝子主題；點中心回上一層</span>
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => setViewKey((k) => k + 1)} title="回到預設縮放與位置">
          <ArrowCounterClockwise size={16} />重設視角
        </button>
        <button type="button" className="btn btn-ghost btn-sm" onClick={toggleFull} title={full ? '離開全螢幕（Esc）' : '全螢幕'}>
          {full ? <ArrowsIn size={16} /> : <ArrowsOut size={16} />}{full ? '離開全螢幕' : '全螢幕'}
        </button>
      </div>
      <div className="tgraph-wrap">
        <div className="panel kgraph tgraph" ref={boxRef}>
          <ReactECharts key={viewKey} option={option} onEvents={onEvents} style={{ height: '100%', width: '100%' }} notMerge={false} lazyUpdate />
        </div>
        <aside className="panel kside tgraph-side">
          {sel && <button className="kside-x" aria-label={`回到「${node.name}」`} title={`回到「${node.name}」`} onClick={() => setSel(null)}><X size={16} /></button>}
          {!sel && (
            <>
              <div className="kedge-rel" style={{ color: branchColor.get(cid) }}>{cid === tree.root ? '全部主題' : `第 ${node.depth} 層群組`}</div>
              <h3>{node.name}</h3>
              {node.summary && <p>{node.summary}</p>}
              <p className="dim">{node.topics.length} 個子主題 · {node.children.length} 個下層群組</p>
              {view.items.map((it) => it.kind === 'node' ? (
                <button key={itemKey(it)} className="tgraph-item" onClick={() => goTo(it.id)}>
                  <span className="tgraph-item-label" style={{ color: branchColor.get(it.id) }}>▸ {tree.nodes[it.id].name}</span>
                  <span className="tgraph-item-pair">{tree.nodes[it.id].topics.length} 個子主題</span>
                  {tree.nodes[it.id].summary && <span className="tgraph-item-sum">{tree.nodes[it.id].summary}</span>}
                </button>
              ) : (
                <button key={itemKey(it)} className="tgraph-item" onClick={() => setSel({ kind: 'topic', id: it.id })}>
                  <span className="tgraph-item-label">{nameOf(it.id)}</span>
                  <span className="tgraph-item-pair">{topicById.get(it.id)?.n_papers} 篇</span>
                </button>
              ))}
              {view.links.length > 0 && <h4>這一層之間最強的關係</h4>}
              {view.links.slice(0, 6).map((l) => (
                <button key={`${itemKey(l.a)}|${itemKey(l.b)}`} className="tgraph-item"
                  onClick={() => setSel(l.edges.length === 1 ? { kind: 'edge', edge: l.edges[0] } : { kind: 'link', link: l })}>
                  <span className="tgraph-item-label">{itemName(l.a)} ↔ {itemName(l.b)}</span>
                  <span className="tgraph-item-pair">{l.weight} 條論文關係</span>
                </button>
              ))}
            </>
          )}
          {sel?.kind === 'link' && (
            <>
              <div className="kedge-rel">{sel.link.weight} 條論文關係</div>
              <h3>{itemName(sel.link.a)} ↔ {itemName(sel.link.b)}</h3>
              <p className="dim">由以下子主題之間的關係組成，點一條看說明。</p>
              {sel.link.edges.slice().sort((x, y) => y.weight - x.weight).map((e) => (
                <button key={`${e.a}|${e.b}`} className="tgraph-item" onClick={() => setSel({ kind: 'edge', edge: e })}>
                  <span className="tgraph-item-label">{e.label || `${nameOf(e.a)} ↔ ${nameOf(e.b)}`}</span>
                  <span className="tgraph-item-pair">{nameOf(e.a)} ↔ {nameOf(e.b)} · {e.weight} 條</span>
                  {e.summary && <span className="tgraph-item-sum">{firstSentence(e.summary)}</span>}
                </button>
              ))}
            </>
          )}
          {st && (() => {
            const area = d.areas.find((a) => a.id === st.area)
            const nb = edges.filter((e) => e.a === st.id || e.b === st.id).sort((x, y) => y.weight - x.weight)
            return (
              <>
                <div className="kedge-rel" style={{ color: colorOf(st.area) }}>{area?.name ?? '子主題'}</div>
                <h3>{st.name}</h3>
                <p className="dim">{st.n_papers} 篇論文 · 主題內 {st.intra} 條關係</p>
                <p>{st.summary}</p>
                <Link className="btn btn-primary btn-sm" to={topicHref(st.id)}>閱讀主題整合筆記</Link>
                {nb.length > 0 && <h4>和哪些主題相關（{nb.length}）</h4>}
                {nb.map((e) => {
                  const other = e.a === st.id ? e.b : e.a
                  return (
                    <button key={`${e.a}|${e.b}`} className="tgraph-item" onClick={() => setSel({ kind: 'edge', edge: e })}>
                      <span className="tgraph-item-label">{e.label || nameOf(other)}</span>
                      <span className="tgraph-item-pair">{e.label ? `${nameOf(other)} · ` : ''}{e.weight} 條論文關係</span>
                      {e.summary && <span className="tgraph-item-sum">{firstSentence(e.summary)}</span>}
                    </button>
                  )
                })}
              </>
            )
          })()}
          {sel?.kind === 'edge' && (
            <EdgeDetail key={`${sel.edge.a}|${sel.edge.b}`} edge={sel.edge} nameOf={nameOf}
              onTopic={(id) => setSel({ kind: 'topic', id })} />
          )}
        </aside>
      </div>
    </div>
  )
}

const firstSentence = (s: string) => {
  const m = /^.+?[。！？]/.exec(s)
  return m ? m[0] : s
}

function EdgeDetail({ edge, nameOf, onTopic }: {
  edge: TopicGraphEdge; nameOf: (id: string) => string; onTopic: (id: string) => void
}) {
  const c = useChartTokens()
  const q = useQuery({ queryKey: ['topic-link', edge.a, edge.b], queryFn: () => getTopicLink(edge.a, edge.b), staleTime: 60_000 })
  const x = q.data
  return (
    <>
      <div className="kedge-rel">{edge.weight} 條論文關係</div>
      <h3>{edge.label || '兩個主題的連結'}</h3>
      <p className="kside-pair">
        <button className="tgraph-link" onClick={() => onTopic(edge.a)}>{nameOf(edge.a)}</button>
        {' ↔ '}
        <button className="tgraph-link" onClick={() => onTopic(edge.b)}>{nameOf(edge.b)}</button>
      </p>
      {edge.summary
        ? <p className="tgraph-summary">{edge.summary}</p>
        : <p className="dim">這條連線還沒有解讀，以下是論文配對原文。</p>}
      {edge.stale && <p className="dim">解讀產生後兩邊的論文關係有更新，內容可能不完整。</p>}
      <span className="klegend tgraph-rels">
        {Object.entries(edge.relations).sort((p, q2) => q2[1] - p[1]).map(([k, n]) => (
          <span key={k}><i style={{ background: c.cat[REL_COLOR_IDX[k] ?? 3] }} />{REL_LABEL[k] ?? k} {n}</span>
        ))}
      </span>
      {q.isLoading && <TextSkeleton lines={6} />}
      {q.error && <ErrorState error={q.error} onRetry={() => q.refetch()} />}
      {x && x.groups.length > 0 && <h4>兩邊共同在處理的問題</h4>}
      {x?.groups.map((g) => (
        <section key={g.theme} className="tgraph-group">
          <div className="tgraph-group-theme">{g.theme}</div>
          {g.takeaway && <p>{g.takeaway}</p>}
          <details>
            <summary>依據：{g.pairs.length} 組論文配對</summary>
            {g.pairs.map((p) => <PairRow key={`${p.a_paper}|${p.b_paper}`} p={p} />)}
          </details>
        </section>
      ))}
      {x && x.others.length > 0 && (
        <details className="tgraph-others" open={x.groups.length === 0}>
          <summary>{x.groups.length ? '其他' : ''}論文配對（{x.others_total}{x.others.length < x.others_total ? `，顯示信心最高的 ${x.others.length} 組` : ''}）</summary>
          {x.others.map((p) => <PairRow key={`${p.a_paper}|${p.b_paper}`} p={p} />)}
        </details>
      )}
    </>
  )
}

function PairRow({ p }: { p: TopicLinkPair }) {
  const c = useChartTokens()
  const [ac, ai] = splitPid(p.a_paper), [bc, bi] = splitPid(p.b_paper)
  return (
    <div className="tgraph-pair">
      <div className="tgraph-pair-rel" style={{ color: c.cat[REL_COLOR_IDX[p.relation] ?? 3] }}>{REL_LABEL[p.relation] ?? p.relation}</div>
      <div><Link to={paperHref(ac, ai)}>{p.a_title}</Link></div>
      <div><Link to={paperHref(bc, bi)}>{p.b_title}</Link></div>
      {p.insight && <p>{p.insight}</p>}
    </div>
  )
}
