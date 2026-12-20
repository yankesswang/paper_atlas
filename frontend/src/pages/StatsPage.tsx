import { useQuery } from '@tanstack/react-query'
import ReactECharts from 'echarts-for-react'
import { getStats } from '../api/client'
import { ErrorState, PageHead, TextSkeleton, fmt } from '../components/ui'
import ProductMetrics from '../components/ProductMetrics'
import { CHART_FONT, useChartTokens } from '../theme'

type Row = [string, number]

function useBar() {
  const c = useChartTokens()
  return (rows: Row[], labelWidth = 140) => ({
    animation: false, textStyle: { fontFamily: CHART_FONT },
    grid: { left: labelWidth, right: 56, top: 4, bottom: 4 },
    xAxis: { type: 'value', show: false },
    yAxis: {
      type: 'category', data: rows.map((r) => r[0]).reverse(),
      axisLine: { show: false }, axisTick: { show: false },
      axisLabel: { color: c.text, fontSize: 13, width: labelWidth - 12, overflow: 'truncate' },
    },
    series: [{
      type: 'bar', data: rows.map((r) => r[1]).reverse(), barMaxWidth: 18,
      itemStyle: { color: c.accent, borderRadius: [0, 4, 4, 0] },
      // 小資料集直接標數值，省去來回對照座標軸
      label: { show: true, position: 'right', color: c.faint, fontSize: 12, fontFamily: 'Geist Mono Variable, monospace',
        formatter: (p: { value: number }) => fmt(p.value) },
    }],
    tooltip: {
      trigger: 'axis', axisPointer: { type: 'shadow' },
      backgroundColor: c.tooltipBg, borderColor: c.tooltipBorder, textStyle: { color: c.tooltipText },
    },
  })
}

export default function StatsPage() {
  const { data, isLoading, error, refetch } = useQuery({ queryKey: ['stats'], queryFn: getStats })
  const bar = useBar()

  if (error) return <div className="page"><ErrorState error={error} onRetry={() => refetch()} /></div>

  const pct = (n: number) => (data && data.total ? `${((n / data.total) * 100).toFixed(1)}%` : '')
  const confRows: Row[] = data ? Object.entries(data.by_conf).sort((a, b) => b[1] - a[1]) : []
  const typeRows: Row[] = data ? Object.entries(data.by_type).sort((a, b) => b[1] - a[1]) : []
  const topicRows: Row[] = data
    ? Object.entries(data.by_topic)
      .map(([t, m]) => [t, Object.values(m).reduce((s, n) => s + n, 0)] as Row)
      .sort((a, b) => b[1] - a[1]).slice(0, 15)
    : []

  return (
    <div className="page">
      <PageHead title="統計全景">論文庫的組成：來源會議、發表形式與研究主題分布。</PageHead>
      <div className="kpis">
        {[
          { label: '論文總數', value: data?.total, sub: `${confRows.length} 個會議` },
          { label: 'LLM 相關', value: data?.llm_related, sub: data && `佔全庫 ${pct(data.llm_related)}` },
          { label: '深度筆記', value: data?.with_note, sub: data && `佔全庫 ${pct(data.with_note)}` },
        ].map((k) => (
          <div key={k.label} className="panel kpi">
            <div className="label">{k.label}</div>
            {k.value == null ? <TextSkeleton lines={2} /> : (
              <>
                <div className="value">{fmt(k.value)}</div>
                <div className="sub">{k.sub}</div>
              </>
            )}
          </div>
        ))}
      </div>

      <ProductMetrics />

      {isLoading && <div className="panel chart-card"><TextSkeleton lines={8} /></div>}
      {data && (
        <div className="charts fade-in">
          <section className="panel chart-card">
            <h2>依會議</h2>
            <ReactECharts option={bar(confRows, 110)} notMerge style={{ height: Math.max(180, confRows.length * 36) }} />
          </section>
          <section className="panel chart-card">
            <h2>依發表形式</h2>
            <ReactECharts option={bar(typeRows, 90)} notMerge style={{ height: Math.max(180, typeRows.length * 32) }} />
          </section>
          <section className="panel chart-card wide">
            <h2>依主題</h2>
            <p className="cap">前 15 個主題</p>
            <ReactECharts option={bar(topicRows, 200)} notMerge style={{ height: topicRows.length * 30 + 16 }} />
          </section>
        </div>
      )}
    </div>
  )
}
