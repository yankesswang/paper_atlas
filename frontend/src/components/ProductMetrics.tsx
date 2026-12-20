import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api } from '../api/client'
import { TextSkeleton, fmt } from './ui'

type Summary = {
  days: number; total: number; counts: Record<string, number>
  funnel: { step: string; sessions: number }[]
  median_minutes_to_result: number | null; completed_sessions: number
}

const STEP: Record<string, string> = {
  compare_open: '開始比較（從問答或比較籃）', fusion_start: '送出比較', fusion_done: '拿到比較結果',
}
const NAME: Record<string, string> = {
  ...STEP, note_fill_start: '原地補筆記', note_demand_start: '依需求補筆記', fusion_augment_start: '加入新論文更新結論',
  fusion_updates_add: '從提醒加入新論文', fusion_updates_dismiss: '提醒：先不加入',
  writing_check: '引用核對', writing_related: '相關研究草稿', writing_novelty: '撞題檢查',
  writing_experiments: '實驗設計', writing_venues: '投稿建議',
}

/** 產品指標：競品分析第 6、10 週門檻要用的數字（完成比較的人數、耗時中位數、各功能使用次數）。 */
export default function ProductMetrics() {
  const [days, setDays] = useState(30)
  const q = useQuery({
    queryKey: ['event-summary', days],
    queryFn: async () => (await api.get<Summary>('/api/events/summary', { params: { days } })).data,
    staleTime: 60_000,
  })
  const d = q.data
  const first = d?.funnel[0]?.sessions || 0
  return (
    <section className="panel chart-card pm-card">
      <header className="pm-head">
        <h2>產品指標</h2>
        <select className="input" value={days} onChange={(e) => setDays(Number(e.target.value))} aria-label="期間">
          <option value={7}>最近 7 天</option><option value={30}>最近 30 天</option><option value={90}>最近 90 天</option>
        </select>
      </header>
      {!d ? <TextSkeleton lines={4} /> : d.total === 0 ? (
        <p className="dim">這段期間還沒有紀錄。使用「比較引用論文」、比較籃或寫作助手後，這裡會出現數字。</p>
      ) : (
        <>
          <ol className="pm-funnel">
            {d.funnel.map((f) => (
              <li key={f.step}>
                <span>{STEP[f.step] ?? f.step}</span>
                <b>{fmt(f.sessions)}</b>
                <span className="dim">{first ? `${Math.round((f.sessions / first) * 100)}%` : ''}</span>
              </li>
            ))}
          </ol>
          <p className="pm-median">
            從開始比較到拿到結果的中位數：<b>{d.median_minutes_to_result == null ? '尚無資料' : `${d.median_minutes_to_result} 分鐘`}</b>
            <span className="dim">（{d.completed_sessions} 次完成，含等待筆記與推論）</span>
          </p>
          <ul className="pm-counts">
            {Object.entries(d.counts).map(([k, n]) => <li key={k}><span>{NAME[k] ?? k}</span><b>{fmt(n)}</b></li>)}
          </ul>
          <p className="dim pm-foot">以瀏覽階段計（同一分頁算一人次），只記操作名稱與數量，不記問題內容。</p>
        </>
      )}
    </section>
  )
}
