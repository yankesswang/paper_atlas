import { useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import ReactECharts from 'echarts-for-react'
import { ArrowCounterClockwise, ArrowLeft, ArrowsIn, ArrowsOut, CaretDown, CaretRight, Graph, MagnifyingGlassMinus, MagnifyingGlassPlus, Minus, Plus, X } from '@phosphor-icons/react'
import { getTopicGraph, getTopicLink, type TopicGraphEdge, type TopicLinkPair } from '../api/client'
import { paperHref } from './PaperCard'
import { REL_COLOR_IDX, REL_LABEL } from './knowledge'
import { Empty, ErrorState, Spinner, TextSkeleton } from './ui'
import TopicNoteInline, { Rich } from './TopicNoteInline'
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

// 大主題多於類別色票的數量,改用平均分布的色相;深淺依主題調整。
// 一定要用逗號寫法:ECharts(zrender)的色彩解析不認得 `hsl(h s% l%)`,hover 時算提亮色會得到 null,節點就消失、點不到
const areaColor = (i: number, n: number, dark: boolean) =>
  `hsl(${Math.round((i * 360) / Math.max(n, 1) + 215) % 360}, ${dark ? 62 : 55}%, ${dark ? 66 : 44}%)`

// 圈上的項目:下一層群組或子主題
type Item = { kind: 'node'; id: string } | { kind: 'topic'; id: string }
// 兩個項目之間的關係(群組之間 = 底下子主題關係的合計)
type Link2 = { a: Item; b: Item; weight: number; edges: TopicGraphEdge[] }
type Raw = { item?: Item; preview?: Item; link?: Link2; center?: boolean }
const DOUBLE_MS = 400  // 兩次點擊間隔小於這個就當成雙擊
type Sel = { kind: 'topic'; id: string } | { kind: 'edge'; edge: TopicGraphEdge } | { kind: 'link'; link: Link2 } | null

/** scope:哪一場會議的主題(emnlp2026、neurips2026、all…);空字串 = 後端預設 */
export default function TopicGraph({ scope = '' }: { scope?: string }) {
  const c = useChartTokens()
  const dark = useTheme().resolved === 'dark'
  const [minW, setMinW] = useState(2)
  const [sel, setSel] = useState<Sel>(null)  // 右側面板:子主題 / 連線;沒選時看目前所在的群組
  const [center, setCenter] = useState<string | null>(null)
  const [viewKey, setViewKey] = useState(0)  // 換 key 讓圖重新掛載 = 重設縮放與平移
  // 放大中的區域:點一下第一圈的項目先把鏡頭推近那一區(連同它的第二圈),再點一次才往下展開
  const [focus, setFocus] = useState<Item | null>(null)
  const chartRef = useRef<ReactECharts>(null)
  const lastClick = useRef<{ t: number; raw?: Raw }>({ t: 0 })
  // 右側面板換內容(選了別的子主題 / 連線 / 放大區域)時捲回頂端
  const sideRef = useRef<HTMLElement>(null)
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
  const q = useQuery({ queryKey: ['topic-graph', scope], queryFn: () => getTopicGraph(scope), staleTime: 60_000 })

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

  const goTo = (id: string) => { if (id && id !== cid) { setCenter(id); setSel(null); setFocus(null) } }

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
  const fk = focus ? itemKey(focus) : ''
  useEffect(() => { sideRef.current?.scrollTo({ top: 0 }) }, [sel, fk])
  // 群組面板裡展開中的子主題(就地展開整合筆記,不切換面板);換區域 / 換層時收起
  const [openRow, setOpenRow] = useState<string | null>(null)
  useEffect(() => setOpenRow(null), [fk, center])
  // 目前縮放倍率(滾輪、按鈕、放大區域都會改);放大到一定程度才標出第二圈的名稱
  const [zoomLv, setZoomLv] = useState(1)
  const detail = zoomLv >= 1.8

  const { option, regions, hits } = useMemo(() => {
    // 每個第一圈項目放大時的鏡頭:中心(資料座標,比例尺 1:1)與倍率
    const regions = new Map<string, { center: [number, number]; zoom: number }>()
    const hits: { item: Item; x: number; y: number; r: number }[] = []  // 第一圈項目的位置與半徑,給點擊判定用
    if (!tree || !node || !view) return { option: {}, regions, hits }
    // RWD:整張圖跟著圖面大小等比縮放 —— fs 同時放大字級、名稱寬度、節點與間距,
    // 視窗變大時整張圖一起變大,而不是圖變大、字還是一樣小
    const fs = Math.max(0.85, Math.min(1.3, Math.min(box.w, box.h) / 760))
    const LABEL_X = 110 * fs, LABEL_Y = 40 * fs
    const diam = Math.max(220, Math.min(box.w - 2 * LABEL_X, box.h - 2 * LABEL_Y))
    const shrink = Math.min(1.45, Math.max(0.55, diam / 640))
    const F = (n: number) => Math.round(n * fs)
    // 座標直接用像素(錨點放在 ±半徑,比例尺 1:1):第二圈貼近邊緣,第一圈往內,中間留給橫排的名稱
    const EXT = diam / 2, R2 = EXT - 14
    const step = (2 * Math.PI) / Math.max(view.items.length, 1)
    // 名稱一律橫排、最多兩行(約 140px 寬):第一圈和第二圈之間至少留 150px 給左右兩側的名稱;
    // 項目多時第一圈要夠大,左右兩側相鄰項目的垂直間距才放得下兩行字(約 36px)
    const R1 = Math.max(Math.min(R2 * 0.5, R2 - F(150)), Math.min(F(36) / step, R2 - F(150)), 85)
    const angle = new Map<string, number>(), pos = new Map<string, [number, number]>()
    view.items.forEach((it, i) => {
      const a = -Math.PI / 2 + i * step
      angle.set(itemKey(it), a)
      pos.set(itemKey(it), [R1 * Math.cos(a), R1 * Math.sin(a)])
    })
    // 名稱橫排:左右兩側往外靠,只有幾乎正上/正下方的項目才置中放在上/下(避免下方兩個名稱互撞)
    const tidyLabel = (a: number, size = 12, bold = false) => {
      const cx = Math.cos(a), cy = Math.sin(a)
      const side = cx > 0.12 ? 'right' : cx < -0.12 ? 'left' : cy < 0 ? 'top' : 'bottom'
      const vertical = side === 'top' || side === 'bottom'
      return {
        show: true, distance: 6, fontSize: F(size), fontWeight: bold ? 700 : 400, color: c.text, lineHeight: F(size + 4),
        position: side, width: F(vertical ? 130 : 140), overflow: 'break', align: vertical ? 'center' : side === 'right' ? 'left' : 'right',
      }
    }
    // 放大檢視:被點的群組留在原位當中心,底下的項目平均排一圈繞著它(位置變化由 ECharts 動畫帶過去)。
    // 鏡頭倍率固定,圈的螢幕半徑依圖面大小決定,名稱橫排在外側;項目太多才改沿半徑放射
    const FZ = 2
    const focusRing = (n: number) => {
      const many = n > 12
      const screenR = Math.max(110, Math.min(box.w / 2 - F(many ? 150 : 175), box.h / 2 - F(many ? 140 : 60), F(many ? 200 : 170)))
      return { rr: screenR / FZ, many }
    }
    const ringLabel = (a: number, many: boolean) => {
      const deg = (a * 180) / Math.PI, cx = Math.cos(a), cy = Math.sin(a)
      const base = { show: true, distance: 7, fontSize: F(12), color: c.text }
      if (many) return { ...base, position: cx >= 0 ? 'right' : 'left', rotate: cx >= 0 ? -deg : 180 - deg }
      return { ...base, position: cx > 0.3 ? 'right' : cx < -0.3 ? 'left' : cy < 0 ? 'top' : 'bottom', width: F(140), overflow: 'break', lineHeight: F(15) }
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
      const inFocus = fk === itemKey(it)
      const P = pos.get(itemKey(it))!
      const { rr, many } = focusRing(kids.length)
      kids.forEach((k, j) => {
        const id = `pv:${itemKey(k)}`
        let x: number, y: number, lab: object = { show: false }
        if (inFocus) {
          // 從正上方偏半格開始,避開正上/正下方(那兩個位置的名稱最容易壓到線)
          const a = -Math.PI / 2 + ((j + 0.5) * 2 * Math.PI) / kids.length
          x = P[0] + rr * Math.cos(a); y = P[1] + rr * Math.sin(a)
          lab = ringLabel(a, many)
        } else {
          const a = a0 + (kids.length === 1 ? 0 : -spread / 2 + (spread * j) / (kids.length - 1))
          x = R2 * Math.cos(a); y = R2 * Math.sin(a)
          // 用滾輪放大到看得清楚時,第二圈也標名稱(沿半徑往外,小字淡色,不搶第一圈)
          if (detail && !fk) {
            const deg = (a * 180) / Math.PI, right = Math.cos(a) >= 0
            lab = { show: true, distance: 4, fontSize: F(10), color: c.faint, position: right ? 'right' : 'left', rotate: right ? -deg : 180 - deg }
          }
        }
        nodes.push({
          id, name: inFocus && !many ? itemName(k) : clip(itemName(k), 18), x, y, raw: { item: k, preview: it },
          symbol: k.kind === 'node' ? 'roundRect' : 'circle',
          symbolSize: (k.kind === 'node' ? 9 : 5 + Math.sqrt(topicById.get(k.id)?.n_papers ?? 1) * 0.8) * shrink,
          itemStyle: { color: colorItem(it), opacity: inFocus ? 1 : fk ? 0.06 : 0.6 },
          label: lab,
        })
        links.push({ source: `it:${itemKey(it)}`, target: id, silent: true,
          lineStyle: { width: inFocus ? 1.2 : 0.8, color: colorItem(it), opacity: inFocus ? 0.5 : fk ? 0.04 : 0.3, curveness: 0 } })
      })
      regions.set(itemKey(it), { center: P, zoom: FZ })
    })
    // 第一圈
    view.items.forEach((it) => {
      const [x, y] = pos.get(itemKey(it))!
      const size = it.kind === 'node'
        ? 14 + Math.sqrt(tree.nodes[it.id].topics.length) * 5
        : 8 + Math.sqrt(topicById.get(it.id)?.n_papers ?? 1) * 1.5
      const k = itemKey(it), on = fk === k, dim = !!fk && !on
      hits.push({ item: it, x, y, r: (size * shrink) / 2 })
      const lab = tidyLabel(angle.get(k)!, it.kind === 'node' ? 13 : 12, it.kind === 'node' || on)
      nodes.push({
        id: `it:${k}`, name: on ? itemName(it) : clip(itemName(it), it.kind === 'node' ? 20 : 22), x, y, raw: { item: it },
        symbol: it.kind === 'node' ? 'roundRect' : 'circle', symbolSize: size * shrink,
        itemStyle: on
          ? { color: colorItem(it), borderColor: c.tooltipBg, borderWidth: 3, shadowBlur: 14, shadowColor: colorItem(it) }
          : { color: colorItem(it), opacity: dim ? 0.15 : 1 },
        label: on && it.kind === 'node'
          ? { show: true, position: 'bottom', distance: 8, fontSize: F(13), fontWeight: 700, color: c.tooltipText, width: F(160), overflow: 'break', align: 'center' }
          : { ...lab, show: !dim },
      })
      links.push({ source: 'center', target: `it:${k}`, silent: true,
        lineStyle: { width: it.kind === 'node' ? 2 : 1, color: colorItem(it), opacity: on ? 0.5 : dim ? 0.06 : 0.45, curveness: 0 } })
    })
    nodes.push({
      id: 'center', name: node.name, x: 0, y: 0, raw: { center: true },
      symbolSize: 30 * shrink, itemStyle: { color: branchColor.get(cid) ?? c.accent, borderColor: c.tooltipBg, borderWidth: 4, shadowBlur: 16, shadowColor: branchColor.get(cid) ?? c.accent, opacity: fk ? 0.25 : 1 },
      label: { show: !fk, position: 'bottom', distance: 8, fontSize: F(15), fontWeight: 800, color: c.tooltipText, width: F(180), overflow: 'break', align: 'center' },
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
      const on = selKey === `${ka}|${kb}` || selTopic === ka || selTopic === kb || fk === ka || fk === kb
      links.push({ source: `it:${ka}`, target: `it:${kb}`, raw: { link: l }, lineStyle: {
        width: fk ? 1 : 0.8 + (l.weight / wMax) * 6, curveness: towardCenter(pos.get(ka)!, pos.get(kb)!),
        color: on ? c.accent : c.axis, opacity: fk ? (on ? 0.25 : 0.04) : on ? 1 : selTopic ? 0.1 : 0.6 } })
    })
    const option = {
      animationDurationUpdate: 550, animationEasingUpdate: 'cubicInOut', textStyle: { fontFamily: CHART_FONT },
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
          if (r.center) return `<div style="font-weight:700">${esc(node.name)}</div><div style="color:${c.faint};font-size:12px">${node.topics.length} 個子主題${fk ? ' · 點擊縮回全圖' : node.id !== tree.root ? ' · 點擊回上一層' : ''}</div>`
          const it = r.item!
          if (it.kind === 'node') {
            const n = tree.nodes[it.id]
            const hint = r.preview && fk === itemKey(r.preview) ? '雙擊進入' : fk === itemKey(it) ? '雙擊往下展開' : '點擊放大 · 雙擊展開'
            return `<div style="font-weight:700">${esc(n.name)}</div><div style="color:${c.faint};font-size:12px">${n.topics.length} 個子主題 · ${esc(n.summary.slice(0, 60))}<br/>${hint}</div>`
          }
          const t = topicById.get(it.id)!
          return `<div style="font-weight:600">${esc(t.name)}</div><div style="color:${c.faint};font-size:12px">${t.n_papers} 篇論文 · ${r.preview && fk !== itemKey(r.preview) ? '點擊放大這一區' : '點擊看說明'}</div>`
        },
      },
      series: [{
        type: 'graph', layout: 'none', roam: true, draggable: false, scaleLimit: { min: 0.6, max: 5 },
        // 關係圖的繪圖區只吃 left/top/width/height(不吃 layoutSize);給正方形才不會被壓成橢圓
        left: (box.w - diam) / 2, top: (box.h - diam) / 2, width: diam, height: diam,
        data: nodes, links,
        label: { textBorderColor: dark ? '#11161c' : '#ffffff', textBorderWidth: 3 },
        emphasis: { focus: 'adjacency', label: { show: true }, lineStyle: { opacity: 1 } },
        blur: { itemStyle: { opacity: 0.35 }, lineStyle: { opacity: 0.1 }, label: { opacity: 0.45 } },
      }],
    }
    return { option, regions, hits }
    // colorOf / itemName 只依 areaIdx / dark / tree,已在依賴裡
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tree, node, view, cid, c, dark, areaIdx, topicById, branchColor, sel, box, fk, detail])

  // 鏡頭跟著放大區域走:只改 zoom / center,ECharts 會用 animationDurationUpdate 平滑過去。
  // 只在換區域、換層、重設、圖面大小變化時移動,點側欄不會把使用者自己拖過的視角拉回來
  const regionsRef = useRef(regions)
  regionsRef.current = regions
  useEffect(() => {
    const ch = chartRef.current?.getEchartsInstance()
    if (!ch) return
    // 圖還沒有系列(第一次掛載、資料還在載)時不要設,否則 ECharts 會建一個沒有 type 的系列而報錯
    if (!(ch.getOption() as { series?: unknown[] } | undefined)?.series?.length) return
    const r = fk ? regionsRef.current.get(fk) : undefined
    ch.setOption({ series: [{ zoom: r?.zoom ?? 1, center: r?.center ?? [0, 0] }] })
    setZoomLv(r?.zoom ?? 1)
  }, [fk, cid, viewKey, box.w, box.h])
  useEffect(() => {
    if (!focus) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !document.fullscreenElement) setFocus(null) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [focus])

  const onEvents = useMemo(() => ({
    click: (p: { data: { raw?: Raw }; event?: { offsetX: number; offsetY: number } }) => {
      // 雙擊的第二下:鏡頭可能正在移動,游標底下已經換成別的東西 —— 不處理,交給 dblclick 用第一下的目標
      const now = performance.now()
      if (now - lastClick.current.t < DOUBLE_MS) return
      let r = p.data.raw
      // ECharts 把連線畫在節點上面:粗的關係弧經過方塊時會搶走點擊,先確認游標底下是不是第一圈的項目
      if (r?.link && p.event) {
        const hit = hitItem(p.event.offsetX, p.event.offsetY)
        if (hit) r = { item: hit }
      }
      lastClick.current = { t: now, raw: r }
      if (!r) return
      if (r.link) { setSel(r.link.edges.length === 1 ? { kind: 'edge', edge: r.link.edges[0] } : { kind: 'link', link: r.link }); return }
      // 中心:放大中先縮回全圖,否則回上一層
      if (r.center) { if (fk) setFocus(null); else { const up = parentOf.get(cid); if (up) goTo(up) } return }
      const it = r.item!
      // 單擊永遠不換層:群組 = 鏡頭推近這一區;子主題 = 右側看說明,鏡頭不動
      if (r.preview) {
        if (fk !== itemKey(r.preview)) { setFocus(r.preview); setSel(null); return }
        if (it.kind === 'topic') setSel({ kind: 'topic', id: it.id })
        return
      }
      if (it.kind === 'node') { if (fk !== itemKey(it)) { setFocus(it); setSel(null) } }
      else setSel({ kind: 'topic', id: it.id })
    },
    // 雙擊 = 往下展開,目標一律用第一下點到的東西(不是游標現在底下的東西)
    dblclick: () => {
      const r = lastClick.current.raw
      lastClick.current = { t: 0, raw: undefined }
      const it = r?.item
      if (!it || it.kind !== 'node') return
      if (r.preview) { goTo(r.preview.id); setFocus(it) }  // 放大區域裡的下一層群組:進到這一區並放大它
      else goTo(it.id)
    },
    // goTo 依 cid,每次中心變了要換新的 handler
    // eslint-disable-next-line react-hooks/exhaustive-deps
    // 滾輪縮放 / 拖曳平移後同步倍率顯示
    graphroam: () => {
      const z = Number((chartRef.current?.getEchartsInstance().getOption() as { series?: { zoom?: number }[] } | undefined)?.series?.[0]?.zoom) || 1
      setZoomLv((old) => (Math.abs(old - z) > 0.005 ? z : old))
    },
  }), [cid, parentOf, fk, hits])
  // 按鈕縮放:以目前畫面中心為準,倍率乘上 / 除以 1.4(ECharts 用 animationDurationUpdate 平滑過去)
  const zoomBy = (f: number) => {
    const ch = chartRef.current?.getEchartsInstance()
    if (!ch) return
    const z = Math.max(0.6, Math.min(5, zoomLv * f))
    ch.setOption({ series: [{ zoom: z }] })
    setZoomLv(z)
  }
  const resetView = () => {
    const ch = chartRef.current?.getEchartsInstance()
    setFocus(null)
    if (ch) { ch.setOption({ series: [{ zoom: 1, center: [0, 0] }] }); setZoomLv(1) }
  }
  // 螢幕座標 → 落在哪個第一圈項目上(節點會隨縮放以 nodeScaleRatio 0.6 放大)
  const hitItem = (px: number, py: number): Item | null => {
    const ch = chartRef.current?.getEchartsInstance()
    if (!ch) return null
    // 使用者滾輪縮放(graphRoam)也會寫回 series.zoom
    const zoom = Number((ch.getOption() as { series?: { zoom?: number }[] }).series?.[0]?.zoom) || 1
    const scale = (zoom - 1) * 0.6 + 1
    for (const h of hits) {
      const [sx, sy] = ch.convertToPixel({ seriesIndex: 0 }, [h.x, h.y]) as number[]
      if (Math.hypot(px - sx, py - sy) <= h.r * scale + 3) return h.item
    }
    return null
  }
  // 點空白處縮回全圖(拖曳平移不算點擊)
  const onChartReady = (ch: { getZr: () => { on: (ev: string, fn: (e: { target?: unknown }) => void) => void } }) => {
    ch.getZr().on('click', (e) => {
      if (e.target) return
      const now = performance.now()
      if (now - lastClick.current.t < DOUBLE_MS) return  // 雙擊第二下落在空白處:不要縮回
      lastClick.current = { t: now }
      setFocus(null)
    })
  }

  if (q.isLoading) return <Spinner />
  if (q.error) return <ErrorState error={q.error} onRetry={() => q.refetch()} />
  if (!d || d.topics.length === 0) return <Empty icon={<Graph size={22} />} title="還沒有主題資料" />
  if (!tree || !node || !view) return <Empty icon={<Graph size={22} />} title="還沒有主題樹">先執行 python -m pipelines.knowledge.topic_tree 自動產生主題樹。</Empty>

  const nameOf = (id: string) => topicById.get(id)?.name ?? id
  // 群組面板的內容:每一列直接顯示簡介。子主題點一下就地展開整合筆記;
  // 下層群組列出它底下的子主題(點了看該子主題),「進入」才換層
  const groupRows = (items: Item[]) => items.map((k) => {
    const key = itemKey(k)
    if (k.kind === 'node') {
      const g = tree.nodes[k.id]
      return (
        <section key={key} className="tg-row">
          <div className="tg-row-head">
            <span className="tg-row-name" style={{ color: branchColor.get(k.id) }}>{g.name}</span>
            <span className="tg-row-meta">{g.topics.length} 個子主題</span>
            <button type="button" className="tg-row-go" onClick={() => goTo(k.id)} title="進入這一群">進入<CaretRight size={12} /></button>
          </div>
          {g.summary && <p className="tg-row-sum">{g.summary}</p>}
          <div className="tg-chips">
            {g.topics.slice(0, 8).map((tid) => (
              <button type="button" key={tid} onClick={() => setSel({ kind: 'topic', id: tid })}>{nameOf(tid)}</button>
            ))}
            {g.topics.length > 8 && <span>…共 {g.topics.length} 個</span>}
          </div>
        </section>
      )
    }
    const t = topicById.get(k.id), open = openRow === key
    return (
      <section key={key} className={`tg-row${open ? ' is-open' : ''}`}>
        <button type="button" className="tg-row-head tg-row-toggle" aria-expanded={open} onClick={() => setOpenRow(open ? null : key)}>
          <span className="tg-row-name">{nameOf(k.id)}</span>
          <span className="tg-row-meta">{t?.n_papers} 篇</span>
          <CaretDown size={13} className="tg-row-caret" aria-hidden />
        </button>
        {/* 展開時一句話導讀會取代簡介,不重複顯示 */}
        {open ? <TopicNoteInline id={k.id} summary={t?.summary} /> : t?.summary && <p className="tg-row-sum">{t.summary}</p>}
      </section>
    )
  })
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
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => { setFocus(null); setViewKey((k) => k + 1) }} title="回到預設縮放與位置">
          <ArrowCounterClockwise size={16} />重設視角
        </button>
        <button type="button" className="btn btn-ghost btn-sm" onClick={toggleFull} title={full ? '離開全螢幕（Esc）' : '全螢幕'}>
          {full ? <ArrowsIn size={16} /> : <ArrowsOut size={16} />}{full ? '離開全螢幕' : '全螢幕'}
        </button>
      </div>
      {/* 閱讀筆記時(就地展開或選了子主題)側欄加寬 */}
      <div className={`tgraph-wrap${openRow || sel?.kind === 'topic' ? ' is-reading' : ''}`}>
        <div className="panel kgraph tgraph" ref={boxRef}>
          <ReactECharts ref={chartRef} key={viewKey} option={option} onEvents={onEvents} onChartReady={onChartReady}
            style={{ height: '100%', width: '100%' }} notMerge={false} lazyUpdate />
          {focus && (
            <div className="tgraph-focus" key={fk}>
              <MagnifyingGlassPlus size={15} aria-hidden style={{ color: focus.kind === 'node' ? branchColor.get(focus.id) : undefined }} />
              <span className="tgraph-focus-name">{itemName(focus)}</span>
              {focus.kind === 'node' && (
                <button type="button" className="btn btn-primary btn-sm" onClick={() => goTo(focus.id)}>
                  展開這一群<CaretRight size={14} />
                </button>
              )}
              <button type="button" className="btn btn-ghost btn-sm" onClick={() => setFocus(null)} title="縮回全圖（Esc）">
                <MagnifyingGlassMinus size={15} />縮回
              </button>
            </div>
          )}
          <span className="tgraph-hint">滾輪縮放、拖曳平移 · 單擊放大、雙擊展開 · 點空白或 Esc 縮回</span>
          <div className="tgraph-zoom" role="group" aria-label="縮放">
            <button type="button" onClick={() => zoomBy(1 / 1.4)} disabled={zoomLv <= 0.61} title="縮小" aria-label="縮小"><Minus size={14} /></button>
            <button type="button" className="tgraph-zoom-lv" onClick={resetView} title="回到 100%（重設視角）">{Math.round(zoomLv * 100)}%</button>
            <button type="button" onClick={() => zoomBy(1.4)} disabled={zoomLv >= 4.99} title="放大" aria-label="放大"><Plus size={14} /></button>
          </div>
        </div>
        {/* 面板裡的站內連結(論文、主題筆記)一律開新分頁:留在關係網,讀完筆記再回來。
            用捕獲階段攔截,搶在 ObsidianNote 的 SPA 導覽與 <Link> 之前 */}
        <aside className="panel kside tgraph-side" ref={sideRef} onClickCapture={(e) => {
          const a = (e.target as HTMLElement).closest('a')
          const href = a?.getAttribute('href') ?? ''
          if (!href.startsWith('/') || href.startsWith('//')) return
          e.preventDefault()
          e.stopPropagation()
          window.open(href, '_blank', 'noopener')
        }}>
          {sel && <button className="kside-x" aria-label={`回到「${node.name}」`} title={`回到「${node.name}」`} onClick={() => setSel(null)}><X size={16} /></button>}
          {!sel && focus?.kind === 'node' && tree.nodes[focus.id] && (() => {
            const g = tree.nodes[focus.id]
            const kids: Item[] = [...g.children.map((id) => ({ kind: 'node' as const, id })), ...g.leaf_topics.map((id) => ({ kind: 'topic' as const, id }))]
            const rel = view.links.filter((l) => itemKey(l.a) === fk || itemKey(l.b) === fk)
            return (
              <>
                <button className="kside-x" aria-label="縮回全圖" title="縮回全圖" onClick={() => setFocus(null)}><X size={16} /></button>
                <div className="kedge-rel" style={{ color: branchColor.get(g.id) }}>放大檢視 · 第 {g.depth} 層群組</div>
                <h3>{g.name}</h3>
                {g.summary && <p>{g.summary}</p>}
                <p className="dim">{g.topics.length} 個子主題 · {g.children.length} 個下層群組</p>
                <button type="button" className="btn btn-primary btn-sm" onClick={() => goTo(g.id)}>展開這一群<CaretRight size={14} /></button>
                <h4>這一區裡有什麼</h4>
                {groupRows(kids)}
                {rel.length > 0 && <h4>和同層其他群組的關係</h4>}
                {rel.slice(0, 6).map((l) => (
                  <button key={`${itemKey(l.a)}|${itemKey(l.b)}`} className="tgraph-item"
                    onClick={() => setSel(l.edges.length === 1 ? { kind: 'edge', edge: l.edges[0] } : { kind: 'link', link: l })}>
                    <span className="tgraph-item-label">{itemName(itemKey(l.a) === fk ? l.b : l.a)}</span>
                    <span className="tgraph-item-pair">{l.weight} 條論文關係</span>
                  </button>
                ))}
              </>
            )
          })()}
          {!sel && focus?.kind !== 'node' && (
            <>
              <div className="kedge-rel" style={{ color: branchColor.get(cid) }}>{cid === tree.root ? '全部主題' : `第 ${node.depth} 層群組`}</div>
              <h3>{node.name}</h3>
              {node.summary && <p>{node.summary}</p>}
              <p className="dim">{node.topics.length} 個子主題 · {node.children.length} 個下層群組</p>
              <h4>這一層有什麼</h4>
              {groupRows(view.items)}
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
                <TopicNoteInline key={st.id} id={st.id} summary={st.summary} />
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
        ? <div className="tgraph-summary"><Rich text={edge.summary} /></div>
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
          {g.takeaway && <Rich text={g.takeaway} />}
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
      {p.insight && <Rich text={p.insight} />}
    </div>
  )
}
