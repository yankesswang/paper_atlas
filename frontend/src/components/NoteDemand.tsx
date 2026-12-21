import { useState } from 'react'
import { Link } from 'react-router-dom'
import { useMutation, useQuery } from '@tanstack/react-query'
import { getNoteDemand, getNoteModels, startPaperNote, type NoteDemandItem } from '../api/client'
import { paperHref } from './PaperCard'
import { Spinner, errMsg } from './ui'
import { track } from '../track'

/** 依需求補筆記：問答裡實際被引用、卻還沒有深度筆記的論文，依被引用次數排序。
 *  一次只能跑一個工作，所以這裡一次送一篇。 */
export default function NoteDemand({ blocked, onStarted }: { blocked: boolean; onStarted: () => void }) {
  const demand = useQuery({ queryKey: ['note-demand'], queryFn: () => getNoteDemand(15), staleTime: 60_000 })
  const models = useQuery({ queryKey: ['gcc-note-models'], queryFn: getNoteModels, staleTime: 30_000, retry: false })
  const [err, setErr] = useState('')
  const start = useMutation({
    mutationFn: (p: NoteDemandItem) => startPaperNote(p.conf, p.pid, models.data!.defaults),
    onSuccess: (_job, p) => { setErr(''); track('note_demand_start', { cited: p.cited }); onStarted(); void demand.refetch() },
    onError: (e) => setErr(errMsg(e)),
  })
  const items = demand.data?.items ?? []
  return (
    <section className="jobs-section" aria-labelledby="note-demand-title">
      <h2 className="section-title" id="note-demand-title">依需求補筆記{items.length ? ` · ${items.length} 篇` : ''}</h2>
      <p className="helper">問答回答實際引用、但還沒有深度筆記的論文。先補這些，比照會議順序補更快提高可比較的論文數。</p>
      {demand.isPending && <Spinner />}
      {demand.data && items.length === 0 && <p className="helper">目前被引用的論文都已有筆記。</p>}
      {items.length > 0 && (
        <ul className="demand-list">
          {items.map((p) => (
            <li key={p.id}>
              <span className="demand-n" title="被多少則回答引用">{p.cited}</span>
              <Link to={paperHref(p.conf, p.pid)} className="demand-title">{p.title_zh || p.title}</Link>
              <span className="tag">{p.venue}</span>
              <button type="button" className="btn btn-sm"
                disabled={blocked || !models.data || start.isPending}
                title={blocked ? '已有工作在進行，完成後才能開始' : undefined}
                onClick={() => start.mutate(p)}>
                生成筆記
              </button>
            </li>
          ))}
        </ul>
      )}
      {models.isError && items.length > 0 && <p className="helper">GCC 目前未連線，暫時無法生成筆記。</p>}
      {err && <p className="field-err" role="alert">{err}</p>}
    </section>
  )
}
