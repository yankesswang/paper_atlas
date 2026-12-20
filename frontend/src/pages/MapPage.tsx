import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import ReactECharts from 'echarts-for-react'
import { ArrowsCounterClockwise, ArrowSquareOut, Graph, X } from '@phosphor-icons/react'
import { getMap } from '../api/client'
import { openInNewTab } from '../components/newTabLinks'
import { paperHref } from '../components/PaperCard'
import { CompareToggle } from '../components/CompareTray'
import { ErrorState, PageHead, Spinner, fmt } from '../components/ui'
import { CHART_FONT, confLabel, useChartTokens } from '../theme'
import type { MapPoint } from '../types'
import './MapPage.css'

type ColorBy = 'category' | 'conf' | 'note'

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
const titleOf = (p: MapPoint) => (p[8] && p[8].trim()) || p[5]

function median(vals: number[]): number {
  if (!vals.length) return 50
  const s = [...vals].sort((a, b) => a - b)
  const mid = Math.floor(s.length / 2)
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2
}

// 11+ 個穩定且高辨識度的分類色
const EXTRA_COLORS = ['#0ea5e9', '#84cc16', '#ec4899', '#14b8a6', '#f97316', '#a855f7']

export default function MapPage() {
  const nav = useNavigate()
  const c = useChartTokens()
  const chartRef = useRef<ReactECharts>(null)
  const { data, isLoading, error, refetch } = useQuery({ queryKey: ['map'], queryFn: getMap, staleTime: Infinity })

  const [colorBy, setColorBy] = useState<ColorBy>('category')
  const [cat, setCat] = useState('')
  const [conf, setConf] = useState('')
  const [noteOnly, setNoteOnly] = useState(false)
  const [showLabels, setShowLabels] = useState(true)
  const [kw, setKw] = useState('')
  const [debouncedKw, setDebouncedKw] = useState('')
  const [sel, setSel] = useState<MapPoint | null>(null)

  useEffect(() => {
    const id = window.setTimeout(() => setDebouncedKw(kw.trim().toLowerCase()), 200)
    return () => window.clearTimeout(id)
  }, [kw])

  const { categories, confs } = useMemo(() => {
    const cc = new Map<string, number>()
    const vc = new Map<string, number>()
    for (const p of data ?? []) {
      const k = p[4] || '其他'
      cc.set(k, (cc.get(k) ?? 0) + 1)
      vc.set(p[2], (vc.get(p[2]) ?? 0) + 1)
    }
    return {
      categories: [...cc.entries()].sort((a, b) => (a[0] === '其他' ? 1 : b[0] === '其他' ? -1 : b[1] - a[1])),
      confs: [...vc.entries()].sort((a, b) => b[1] - a[1]),
    }
  }, [data])

  const visible = useMemo(() => {
    if (!data) return []
    return data.filter((p) => {
      if (noteOnly && p[7] !== 1) return false
      if (cat && (p[4] || '其他') !== cat) return false
      if (conf && p[2] !== conf) return false
      return true
    })
  }, [data, noteOnly, cat, conf])

  const { matched, matchedSet } = useMemo(() => {
    if (!debouncedKw) return { matched: [] as MapPoint[], matchedSet: null as Set<MapPoint> | null }
    const arr: MapPoint[] = []
    const set = new Set<MapPoint>()
    for (const p of visible) {
      const hay = `${p[5]} ${p[8] ?? ''} ${p[4]} ${p[9] ?? ''}`.toLowerCase()
      if (hay.includes(debouncedKw)) {
        arr.push(p)
        set.add(p)
      }
    }
    return { matched: arr, matchedSet: set }
  }, [visible, debouncedKw])

  const neighbors = useMemo(() => {
    if (!sel || !visible.length) return []
    const [sx, sy] = sel
    const sk = `${sel[2]}:${sel[6]}`
    return visible
      .filter((p) => `${p[2]}:${p[6]}` !== sk)
      .map((p) => ({ p, d2: (p[0] - sx) ** 2 + (p[1] - sy) ** 2 }))
      .sort((a, b) => a.d2 - b.d2)
      .slice(0, 6)
      .map((x) => x.p)
  }, [sel, visible])

  const { option, seriesLookup } = useMemo(() => {
    const lookup = new Map<string, MapPoint[]>()
    if (!data) return { option: {}, seriesLookup: lookup }

    const palette = [...c.cat, ...EXTRA_COLORS]
    const dim = matchedSet !== null
    const groupKey = (p: MapPoint) => {
      if (colorBy === 'category') return p[4] || '其他'
      if (colorBy === 'conf') return confLabel(p[2])
      return p[7] === 1 ? '已寫筆記' : '僅摘要'
    }

    const groups = new Map<string, MapPoint[]>()
    for (const p of visible) {
      const k = groupKey(p)
      const arr = groups.get(k) ?? []
      arr.push(p)
      groups.set(k, arr)
    }

    const sortedGroups = [...groups.entries()].sort((a, b) => {
      if (colorBy === 'note') return a[0] === '已寫筆記' ? 1 : -1
      return b[1].length - a[1].length
    })

    const baseOpacity = dim ? 0.05 : visible.length > 15000 ? 0.45 : 0.68
    const baseSize = visible.length > 15000 ? 3.5 : 4.5

    const series: object[] = sortedGroups.map(([name, pts], idx) => {
      lookup.set(name, pts)
      const color = colorBy === 'note'
        ? (name === '已寫筆記' ? c.cat[0] : '#9aa1ab')
        : palette[idx % palette.length]
      return {
        name,
        type: 'scatter',
        symbolSize: baseSize,
        large: true,
        largeThreshold: 3000,
        progressive: 4000,
        itemStyle: { color, opacity: colorBy === 'note' && name === '僅摘要' ? baseOpacity * 0.45 : baseOpacity },
        data: pts.map((p) => [p[0], p[1]]),
        emphasis: { focus: 'series', itemStyle: { opacity: 0.95 } },
      }
    })

    // 搜尋高亮點疊在最上層
    if (matchedSet && matched.length > 0) {
      lookup.set('__matched__', matched)
      series.push({
        name: '__matched__',
        type: 'scatter',
        symbolSize: 6.5,
        z: 6,
        itemStyle: { color: '#ef4444', borderColor: c.tooltipBg, borderWidth: 0.8, opacity: 0.92 },
        data: matched.map((p) => [p[0], p[1]]),
        legendHoverLink: false,
      })
    }

    // 依分類模式：在各區中位數質心畫出區域名稱標籤
    if (colorBy === 'category' && showLabels && !cat && !dim) {
      const labelData: object[] = []
      sortedGroups.forEach(([name, pts]) => {
        if (name === '其他' || pts.length < 30) return
        const mx = median(pts.map((p) => p[0]))
        const my = median(pts.map((p) => p[1]))
        labelData.push({ value: [mx, my], name })
      })
      if (labelData.length > 0) {
        series.push({
          name: '__labels__',
          type: 'scatter',
          symbolSize: 1,
          silent: true,
          z: 10,
          itemStyle: { opacity: 0 },
          label: {
            show: true,
            formatter: '{b}',
            color: c.text,
            fontSize: 11.5,
            fontWeight: 700,
            backgroundColor: c.tooltipBg,
            borderColor: c.tooltipBorder,
            borderWidth: 1,
            borderRadius: 999,
            padding: [3, 9],
          },
          labelLayout: { hideOverlap: true },
          data: labelData,
        })
      }
    }

    // 選中點的外框標記
    if (sel) {
      lookup.set('__selected__', [sel])
      series.push({
        name: '__selected__',
        type: 'scatter',
        symbolSize: 16,
        z: 12,
        itemStyle: { color: 'transparent', borderColor: c.text, borderWidth: 2.5 },
        data: [[sel[0], sel[1]]],
        silent: true,
      })
    }

    const opt = {
      animation: false,
      textStyle: { fontFamily: CHART_FONT },
      legend: {
        type: 'scroll',
        top: 6,
        left: 12,
        right: 12,
        icon: 'circle',
        itemWidth: 10,
        itemHeight: 10,
        data: sortedGroups.map(([name]) => name),
        textStyle: { color: c.text, fontSize: 12.5 },
        inactiveColor: c.axis,
      },
      grid: { left: 10, right: 10, top: 44, bottom: 10 },
      xAxis: { show: false, min: -2, max: 102 },
      yAxis: { show: false, min: -2, max: 102 },
      tooltip: {
        trigger: 'item',
        backgroundColor: c.tooltipBg,
        borderColor: c.tooltipBorder,
        textStyle: { color: c.tooltipText, fontSize: 12.5 },
        extraCssText: 'max-width:360px;white-space:normal;border-radius:8px;',
        formatter: (pr: { seriesName?: string; dataIndex?: number }) => {
          if (!pr.seriesName || pr.dataIndex == null) return ''
          const arr = lookup.get(pr.seriesName)
          const r = arr?.[pr.dataIndex]
          if (!r) return ''
          const sub = r[9] && r[9] !== '其他 / 綜合' ? ` · ${r[9]}` : ''
          const noteTag = r[7] === 1 ? ' · 有筆記' : ''
          return `<div style="font-weight:600;line-height:1.4;margin-bottom:3px">${esc(titleOf(r))}</div>`
            + `<div style="color:${c.faint}">${esc(confLabel(r[2]))} · ${esc(r[3])}${noteTag}</div>`
            + `<div style="color:${c.faint}">${esc(r[4] || '其他')}${esc(sub)}</div>`
        },
      },
      dataZoom: [
        { type: 'inside', xAxisIndex: 0, filterMode: 'none' },
        { type: 'inside', yAxisIndex: 0, filterMode: 'none' },
      ],
      series,
    }
    return { option: opt, seriesLookup: lookup }
  }, [data, visible, colorBy, c, matched, matchedSet, showLabels, cat, sel])

  const resetZoom = () => {
    const inst = chartRef.current?.getEchartsInstance()
    if (!inst) return
    inst.dispatchAction({ type: 'dataZoom', start: 0, end: 100 })
  }

  return (
    <div className="page" style={{ maxWidth: 1480 }}>
      <PageHead title="研究地圖">
        全庫論文依語意投影到 2D 平面，距離越近主題越相近。滾輪縮放、拖曳平移，點任一點在右側預覽並查看最接近的論文。
      </PageHead>

      <div className="toolbar">
        <div className="seg" role="group" aria-label="上色方式">
          <button type="button" className={colorBy === 'category' ? 'on' : ''} onClick={() => setColorBy('category')}>依分類</button>
          <button type="button" className={colorBy === 'conf' ? 'on' : ''} onClick={() => setColorBy('conf')}>依會議</button>
          <button type="button" className={colorBy === 'note' ? 'on' : ''} onClick={() => setColorBy('note')}>依筆記</button>
        </div>

        <input
          type="search"
          className="input"
          style={{ flex: '1 1 220px', maxWidth: 320, padding: '5px 10px', fontSize: 13 }}
          placeholder="高亮關鍵字（如 RAG、diffusion、safety）…"
          value={kw}
          onChange={(e) => setKw(e.target.value)}
        />
        {matchedSet && <span className="mhi-badge">高亮 {fmt(matched.length)} 篇</span>}

        <select
          className="input"
          aria-label="篩選分類"
          style={{ maxWidth: 190, padding: '5px 8px', fontSize: 13 }}
          value={cat}
          onChange={(e) => setCat(e.target.value)}
        >
          <option value="">全部分類</option>
          {categories.map(([name, cnt]) => <option key={name} value={name}>{name} ({fmt(cnt)})</option>)}
        </select>

        <select
          className="input"
          aria-label="篩選會議"
          style={{ maxWidth: 155, padding: '5px 8px', fontSize: 13 }}
          value={conf}
          onChange={(e) => setConf(e.target.value)}
        >
          <option value="">全部會議</option>
          {confs.map(([name, cnt]) => <option key={name} value={name}>{confLabel(name)} ({fmt(cnt)})</option>)}
        </select>

        <label className="chk"><input type="checkbox" checked={noteOnly} onChange={(e) => setNoteOnly(e.target.checked)} />只看有筆記</label>
        {colorBy === 'category' && !cat && (
          <label className="chk"><input type="checkbox" checked={showLabels} onChange={(e) => setShowLabels(e.target.checked)} />區域名稱</label>
        )}

        <button type="button" className="btn btn-sm" onClick={resetZoom} title="重設縮放" style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
          <ArrowsCounterClockwise size={13} /> 重設視角
        </button>
      </div>

      {isLoading && (
        <div className="panel" style={{ height: 'calc(100dvh - 250px)', minHeight: 460, display: 'grid', placeItems: 'center' }}>
          <Spinner label="載入研究地圖…" />
        </div>
      )}
      {error && <ErrorState error={error} onRetry={() => refetch()} />}

      {data && (
        <>
          <div className="mwrap">
            <div className="panel mcanvas" role="img" aria-label={`研究地圖，顯示 ${fmt(visible.length)} 篇論文`}>
              <ReactECharts
                ref={chartRef}
                option={option}
                notMerge
                style={{ height: '100%', width: '100%' }}
                onEvents={{
                  click: (pr: { seriesName?: string; dataIndex?: number }) => {
                    if (!pr.seriesName || pr.dataIndex == null) return
                    const r = seriesLookup.get(pr.seriesName)?.[pr.dataIndex]
                    if (r) setSel(r)
                  },
                }}
              />
            </div>

            {sel && (
              <aside className="panel mside">
                <button type="button" className="mside-close" aria-label="關閉預覽" onClick={() => setSel(null)}>
                  <X size={16} />
                </button>
                <div className="mside-badges">
                  <span className="mside-badge">{confLabel(sel[2])}</span>
                  {sel[3] && <span className="mside-badge">{sel[3]}</span>}
                  {sel[7] === 1 && <span className="mside-badge note">有筆記</span>}
                </div>
                <h3>{titleOf(sel)}</h3>
                {sel[8] && sel[8] !== sel[5] && <p className="mside-sub">{sel[5]}</p>}
                <p className="mside-sub">
                  {sel[4] || '其他'}{sel[9] && sel[9] !== '其他 / 綜合' ? ` · ${sel[9]}` : ''}
                </p>
                <div className="mside-actions">
                  <button type="button" className="btn btn-primary btn-sm" onClick={() => openInNewTab(paperHref(sel[2], sel[6]))} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                    <ArrowSquareOut size={13} /> {sel[7] === 1 ? '打開筆記' : '打開論文頁'}
                  </button>
                  <button type="button" className="btn btn-sm" onClick={() => nav(`/knowledge?tab=focus&focus=${encodeURIComponent(`${sel[2]}:${sel[6]}`)}`)} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                    <Graph size={13} /> 看知識網脈絡
                  </button>
                  <CompareToggle item={{ id: `${sel[2]}:${sel[6]}`, title: titleOf(sel) }} />
                </div>

                {neighbors.length > 0 && (
                  <div className="mside-near">
                    <h4>地圖上最接近的論文</h4>
                    {neighbors.map((nb) => (
                      <button key={`${nb[2]}:${nb[6]}`} type="button" className="mside-nb" onClick={() => setSel(nb)}>
                        <span className="mside-nb-title">{titleOf(nb)}</span>
                        <span className="mside-nb-meta">
                          {confLabel(nb[2])} · {nb[4] || '其他'}{nb[7] === 1 ? ' · 有筆記' : ''}
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </aside>
            )}
          </div>

          <div className="mstat">
            <span>顯示 <b>{fmt(visible.length)}</b> / {fmt(data.length)} 篇</span>
            <span>點擊圖例可開關單一群組；點擊任一點預覽而不跳頁</span>
          </div>
        </>
      )}
    </div>
  )
}
