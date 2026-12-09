import { useMemo } from 'react'
import { useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import ReactECharts from 'echarts-for-react'
import { getMap } from '../api/client'
import { paperHref } from '../components/PaperCard'
import { ErrorState, PageHead, Spinner, fmt } from '../components/ui'
import { CHART_FONT, confLabel, useChartTokens } from '../theme'
import type { MapPoint } from '../types'

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

// 研究地圖：PCA 2D 散點。點 = [x,y,conf,type,topic,title,id,has_note]，依會議上色。
export default function MapPage() {
  const nav = useNavigate()
  const c = useChartTokens()
  const { data, isLoading, error, refetch } = useQuery({ queryKey: ['map'], queryFn: getMap, staleTime: Infinity })

  const option = useMemo(() => {
    if (!data) return {}
    const byConf = new Map<string, MapPoint[]>()
    for (const p of data) {
      const arr = byConf.get(p[2]) ?? []
      arr.push(p); byConf.set(p[2], arr)
    }
    const series = [...byConf.entries()]
      .sort((a, b) => b[1].length - a[1].length)
      .map(([conf, pts]) => ({
        name: confLabel(conf), type: 'scatter', symbolSize: 4, large: true, largeThreshold: 4000,
        itemStyle: { opacity: 0.7 },
        data: pts.map((p) => ({ value: [p[0], p[1]], raw: p })),
        emphasis: { focus: 'series', itemStyle: { opacity: 1 } },
      }))
    return {
      color: c.cat,
      animation: false, textStyle: { fontFamily: CHART_FONT },
      legend: {
        type: 'scroll', top: 8, left: 12, icon: 'circle', itemWidth: 10, itemHeight: 10,
        textStyle: { color: c.text, fontSize: 13 },
        inactiveColor: c.axis,
      },
      grid: { left: 12, right: 12, top: 48, bottom: 12 },
      xAxis: { show: false, min: 0, max: 100 },
      yAxis: { show: false, min: 0, max: 100 },
      tooltip: {
        backgroundColor: c.tooltipBg, borderColor: c.tooltipBorder,
        textStyle: { color: c.tooltipText, fontSize: 13 },
        extraCssText: 'max-width:360px;white-space:normal;border-radius:8px;',
        formatter: (pr: { data: { raw: MapPoint } }) => {
          const r = pr.data.raw
          return `<div style="font-weight:600;line-height:1.4;margin-bottom:4px">${esc(r[5])}</div>`
            + `<div style="color:${c.faint}">${esc(confLabel(r[2]))} | ${esc(r[3])} | ${esc(r[4].split('->')[0])}</div>`
        },
      },
      dataZoom: [{ type: 'inside', xAxisIndex: 0, filterMode: 'none' }, { type: 'inside', yAxisIndex: 0, filterMode: 'none' }],
      series,
    }
  }, [data, c])

  return (
    <div className="page" style={{ maxWidth: 1400 }}>
      <PageHead title="研究地圖">
        全庫論文依語意投影到平面，距離越近主題越相似。滾輪縮放，點擊圖例切換會議，點任一點開啟論文。
      </PageHead>
      {isLoading && (
        <div className="panel" style={{ height: 'calc(100dvh - 220px)', minHeight: 420, display: 'grid', placeItems: 'center' }}>
          <Spinner label="載入研究地圖…" />
        </div>
      )}
      {error && <ErrorState error={error} onRetry={() => refetch()} />}
      {data && (
        <>
          <div className="panel map-card" role="img" aria-label={`研究地圖，共 ${fmt(data.length)} 篇論文的語意散點圖`}>
            <ReactECharts
              option={option}
              notMerge
              style={{ height: 'calc(100dvh - 240px)', minHeight: 420 }}
              onEvents={{
                click: (p: { data?: { raw?: MapPoint } }) => {
                  const r = p.data?.raw
                  if (r) nav(paperHref(r[2], r[6]))
                },
              }}
            />
          </div>
          <p className="result-count" style={{ marginTop: 10 }}>共 <b>{fmt(data.length)}</b> 個點</p>
        </>
      )}
    </div>
  )
}
